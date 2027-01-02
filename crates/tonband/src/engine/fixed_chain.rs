//! Compact `no_std` fixed-slot serial [`GraphNode`] chain and lock-free slot hot-swap mailbox.
//!
//! Designed for SRAM-constrained MCUs (such as Cortex-M33 / RP2350 with 520 KiB total RAM)
//! where [`crate::engine::AudioThreadState`] DAW routing tables and [`crate::modules::ModuleRegistry`]
//! would exceed flash or heap budgets. Each node still implements the standard [`GraphNode`]
//! contract (`process_buffer`, `handle_midi_event`, `activate`) and shares [`AudioBufferPool`].

use alloc::boxed::Box;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::{
    buffer_pool::AudioBufferPool,
    events::TimedMidiEvent,
    graph::{DataBatch, DataValue, GraphNode, ProcessContext},
};

/// Default cycle-peak hold window in audio blocks (~1 s at 48 kHz / 128-frame blocks).
pub const DEFAULT_CYCLE_PEAK_HOLD_BLOCKS: u32 = 375;

/// Wait-free single-slot hot-swap mailbox for replacing an active audio-thread value from a
/// control thread with **zero allocation and zero deallocation** on the audio thread.
///
/// The control thread allocates `Box::new(value)` and posts it via [`Self::swap_in`]. On its
/// next block, the audio thread calls [`Self::try_swap_rt`] which swaps the new value into its
/// live slot and hands the displaced old value back through the outbox without dropping or
/// allocating. The control thread periodically calls [`Self::poll_reclaim`] to drop retired
/// values off the audio thread.
#[derive(Debug)]
pub struct SlotMailbox<T> {
    inbox: AtomicPtr<T>,
    outbox: AtomicPtr<T>,
}

impl<T> Default for SlotMailbox<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SlotMailbox<T> {
    /// Creates an empty mailbox (`const`-constructible for `static` arrays in firmware).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inbox: AtomicPtr::new(core::ptr::null_mut()),
            outbox: AtomicPtr::new(core::ptr::null_mut()),
        }
    }

    /// Control thread: reclaims and drops any retired value returned by the audio thread.
    /// Returns `true` if a retired value was dropped.
    pub fn poll_reclaim(&self) -> bool {
        if self.outbox.load(Ordering::Acquire).is_null() {
            return false;
        }
        let old = self.outbox.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if old.is_null() {
            return false;
        }
        // SAFETY: `old` was placed into `outbox` via `Box::into_raw` by `try_swap_rt` and
        // exclusively removed by this atomic `swap`.
        drop(unsafe { Box::from_raw(old) });
        true
    }

    /// Control thread: stages `next` for the audio thread to swap in on its next block.
    ///
    /// Reclaims any retired outbox value first, and drops any previously staged inbox value
    /// that the audio thread had not yet picked up.
    pub fn swap_in(&self, next: T) {
        let _reclaimed = self.poll_reclaim();
        let ptr = Box::into_raw(Box::new(next));
        let superseded = self.inbox.swap(ptr, Ordering::AcqRel);
        if !superseded.is_null() {
            // SAFETY: `superseded` was allocated by `swap_in` and never taken by the audio thread.
            drop(unsafe { Box::from_raw(superseded) });
        }
    }

    /// Audio thread (wait-free, zero allocations, zero drops): if a new value is staged and
    /// the outbox is free, swaps it with `live` and returns `true`.
    ///
    /// If the control thread has not yet reclaimed a previously retired value from `outbox`,
    /// the staged value waits safely in `inbox` until the next block.
    #[inline]
    pub fn try_swap_rt(&self, live: &mut T) -> bool {
        if !self.outbox.load(Ordering::Acquire).is_null() {
            return false;
        }
        let ptr = self.inbox.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            return false;
        }
        // SAFETY: `ptr` was allocated via `Box::into_raw` by `swap_in` and exclusively claimed
        // by this atomic `swap`. Swapping in place reuses the exact same `Box<T>` allocation
        // for the retired value without allocating or freeing on the audio thread.
        let mut staged = unsafe { Box::from_raw(ptr) };
        core::mem::swap(&mut *staged, live);
        self.outbox.store(Box::into_raw(staged), Ordering::Release);
        true
    }

    /// Returns `true` when an unconsumed replacement is waiting in the inbox.
    #[inline]
    #[must_use]
    pub fn has_pending(&self) -> bool {
        !self.inbox.load(Ordering::Acquire).is_null()
    }

    /// Returns `true` when a retired value is waiting in the outbox for [`Self::poll_reclaim`].
    #[inline]
    #[must_use]
    pub fn has_retired(&self) -> bool {
        !self.outbox.load(Ordering::Acquire).is_null()
    }

    /// Returns `true` when either a staged inbox value or an unreclaimed retired value is in flight.
    #[inline]
    #[must_use]
    pub fn has_inflight(&self) -> bool {
        self.has_pending() || self.has_retired()
    }

    /// Fallible variant of [`Self::swap_in`] that avoids aborting on OOM.
    ///
    /// # Errors
    /// Returns `Err(next)` if allocating the mailbox wrapper fails on a constrained heap.
    pub fn try_swap_in(&self, next: T) -> Result<(), T> {
        let _reclaimed = self.poll_reclaim();
        let layout = core::alloc::Layout::new::<T>();
        let ptr = if layout.size() == 0 {
            Box::into_raw(Box::new(next))
        } else {
            // SAFETY: `layout.size() > 0`; if non-null, `raw` is exclusively owned, initialized
            // once with `next`, and transferred to `self.inbox` (matching `Box::from_raw`).
            let raw = unsafe { alloc::alloc::alloc(layout).cast::<T>() };
            if raw.is_null() {
                return Err(next);
            }
            // SAFETY: `raw` is valid, aligned, writable memory for `T`.
            unsafe { raw.write(next) };
            raw
        };
        let superseded = self.inbox.swap(ptr, Ordering::AcqRel);
        if !superseded.is_null() {
            // SAFETY: `superseded` was allocated by `swap_in`/`try_swap_in` and never taken by the audio thread.
            drop(unsafe { Box::from_raw(superseded) });
        }
        Ok(())
    }
}

impl<T> Drop for SlotMailbox<T> {
    fn drop(&mut self) {
        let pending = *self.inbox.get_mut();
        if !pending.is_null() {
            // SAFETY: Unique `&mut self` guarantees no concurrent access; pointer came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(pending) });
        }
        let retired = *self.outbox.get_mut();
        if !retired.is_null() {
            // SAFETY: Unique `&mut self` guarantees no concurrent access; pointer came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(retired) });
        }
    }
}

/// Sliding-window CPU cycle peak tracker for adaptive embedded voice budgeting.
#[derive(Debug, Clone, Copy)]
pub struct CpuCyclePeak {
    peak: u32,
    age: u32,
    hold_blocks: u32,
}

impl Default for CpuCyclePeak {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuCyclePeak {
    /// Creates a new tracker with [`DEFAULT_CYCLE_PEAK_HOLD_BLOCKS`] hold duration.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_hold_blocks(DEFAULT_CYCLE_PEAK_HOLD_BLOCKS)
    }

    /// Creates a new tracker holding peaks for `hold_blocks` blocks before decaying.
    #[must_use]
    pub const fn with_hold_blocks(hold_blocks: u32) -> Self {
        Self {
            peak: 0,
            age: 0,
            hold_blocks,
        }
    }

    /// Updates the tracked cycle peak and publishes `peak` (or `0` when `!busy`) to `out`.
    #[inline]
    pub fn update(&mut self, cycles: u32, busy: bool, out: &AtomicU32) {
        self.age = self.age.saturating_add(1);
        if cycles >= self.peak || self.age > self.hold_blocks {
            self.peak = cycles;
            self.age = 0;
        }
        out.store(if busy { self.peak } else { 0 }, Ordering::Relaxed);
    }

    /// Returns the currently held peak cycle count.
    #[inline]
    #[must_use]
    pub const fn peak(&self) -> u32 {
        self.peak
    }
}

/// Configuration for [`FixedChain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedChainConfig {
    /// Sample rate in Hz passed to `GraphNode::activate` and [`ProcessContext`].
    pub sample_rate: f64,
    /// Stereo output channel count (typically `2`).
    pub channels: usize,
    /// Maximum frames per audio block (buffer pool and node `activate` block size).
    pub max_block_frames: usize,
    /// Number of audio buffers pre-warmed in the compact [`AudioBufferPool`].
    pub warm_audio_buffers: usize,
    /// Number of [`DataBatch`] slots carried between nodes.
    pub batch_slots: usize,
    /// Number of pre-warmed [`DataBatch`] containers.
    pub warm_batches: usize,
}

impl FixedChainConfig {
    /// Compact 48 kHz stereo 128-frame MCU configuration.
    #[must_use]
    pub const fn mcu_stereo_48k() -> Self {
        Self {
            sample_rate: 48_000.0,
            channels: 2,
            max_block_frames: 128,
            warm_audio_buffers: 8,
            batch_slots: 4,
            warm_batches: 2,
        }
    }
}

/// Lightweight `no_std` fixed-slot serial [`GraphNode`] runner backed by a compact
/// [`AudioBufferPool`].
///
/// Runs `SLOTS` nodes in order (`slot[0] -> slot[1] -> ... -> slot[SLOTS - 1]`), passing each
/// node's output [`DataBatch`] directly as the next node's input, and copies the final batch's
/// slot `0` stereo audio buffer into the caller's interleaved output slice with zero steady-state
/// heap allocations.
pub struct FixedChain<const SLOTS: usize> {
    pool: AudioBufferPool,
    nodes: [Box<dyn GraphNode>; SLOTS],
    config: FixedChainConfig,
}

impl<const SLOTS: usize> core::fmt::Debug for FixedChain<SLOTS> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FixedChain")
            .field("slots", &SLOTS)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<const SLOTS: usize> FixedChain<SLOTS> {
    /// Builds a new fixed chain, pre-warming a compact [`AudioBufferPool`] and activating every
    /// node with `config.sample_rate` and `config.max_block_frames`.
    #[must_use]
    pub fn new(mut nodes: [Box<dyn GraphNode>; SLOTS], config: FixedChainConfig) -> Self {
        let mut pool = AudioBufferPool::empty_compact();
        let channels = config.channels.max(1);
        pool.warm_audio(
            config.warm_audio_buffers,
            config.max_block_frames * channels,
        );
        pool.warm_data_batches(config.warm_batches, config.batch_slots.max(1));
        for node in &mut nodes {
            node.activate(config.sample_rate, config.max_block_frames);
        }
        Self {
            pool,
            nodes,
            config,
        }
    }

    /// Dispatches a MIDI event directly to `slot` (no-op if `slot >= SLOTS`).
    #[inline]
    pub fn send_midi(&mut self, slot: usize, event: TimedMidiEvent) {
        if let Some(node) = self.nodes.get_mut(slot) {
            node.handle_midi_event(event);
        }
    }

    /// Applies any pending hot-swaps from `mailboxes` into their corresponding slots (zero RT allocs).
    #[inline]
    pub fn poll_mailboxes(
        &mut self,
        mailboxes: &[SlotMailbox<Box<dyn GraphNode>>; SLOTS],
    ) -> usize {
        let mut swapped = 0usize;
        for (node, mailbox) in self.nodes.iter_mut().zip(mailboxes.iter()) {
            if mailbox.try_swap_rt(node) {
                swapped += 1;
            }
        }
        swapped
    }

    /// Returns a mutable reference to slot `index`, if in bounds.
    #[inline]
    #[must_use]
    pub fn node_mut(&mut self, index: usize) -> Option<&mut Box<dyn GraphNode>> {
        self.nodes.get_mut(index)
    }

    /// Returns a mutable reference to the chain's compact [`AudioBufferPool`].
    #[inline]
    #[must_use]
    pub const fn pool_mut(&mut self) -> &mut AudioBufferPool {
        &mut self.pool
    }

    /// Renders interleaved output into `out`, splitting automatically into chunks of at most
    /// `config.max_block_frames`.
    pub fn process_interleaved(&mut self, out: &mut [f32]) {
        let channels = self.config.channels.max(1);
        let max_samples = self.config.max_block_frames.max(1) * channels;
        for chunk in out.chunks_mut(max_samples) {
            self.process_block_interleaved(chunk, channels);
        }
    }

    fn process_block_interleaved(&mut self, out: &mut [f32], channels: usize) {
        let frames = out.len() / channels;
        if frames == 0 {
            out.fill(0.0);
            return;
        }
        let ctx = ProcessContext {
            channels,
            sample_rate: self.config.sample_rate,
            ..ProcessContext::default()
        };
        let mut batch = self.pool.get_data_batch(self.config.batch_slots.max(1));
        for node in &mut self.nodes {
            batch = node.process_buffer(batch, frames, &mut self.pool, &ctx);
        }
        Self::drain_output_batch(&mut self.pool, batch, frames, channels, out);
    }

    fn drain_output_batch(
        pool: &mut AudioBufferPool,
        mut batch: DataBatch,
        frames: usize,
        channels: usize,
        out: &mut [f32],
    ) {
        let target_samples = frames * channels;
        match batch.take(0) {
            Some(DataValue::Audio(buf)) => {
                if buf.silent {
                    out.fill(0.0);
                } else {
                    let raw = buf.as_raw();
                    let n = target_samples.min(raw.len());
                    out[..n].copy_from_slice(&raw[..n]);
                    out[n..].fill(0.0);
                }
                DataValue::Audio(buf).recycle(pool);
            }
            Some(other) => {
                other.recycle(pool);
                out.fill(0.0);
            }
            None => out.fill(0.0),
        }
        for i in 1..batch.as_slice().len() {
            if let Some(val) = batch.take(i) {
                val.recycle(pool);
            }
        }
        pool.return_data_batch(batch);
    }
}

#[cfg(test)]
mod tests {
    use alloc::{string::String, vec};
    use core::sync::atomic::AtomicUsize;

    use super::*;
    use crate::graph::NodeDefinition;

    #[derive(Debug)]
    struct ConstGainNode {
        value: f32,
        drops: Option<&'static AtomicUsize>,
    }

    impl Drop for ConstGainNode {
        fn drop(&mut self) {
            if let Some(counter) = self.drops {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    impl GraphNode for ConstGainNode {
        crate::impl_graph_node_as_any!();

        fn definition(&self) -> NodeDefinition {
            NodeDefinition {
                name: String::from("ConstGain"),
                inputs: vec![],
                outputs: vec![],
            }
        }

        fn process_buffer(
            &mut self,
            mut inputs: DataBatch,
            frames: usize,
            pool: &mut AudioBufferPool,
            ctx: &ProcessContext<'_>,
        ) -> DataBatch {
            let mut buf = match inputs.take(0) {
                Some(DataValue::Audio(b)) => b,
                Some(other) => {
                    other.recycle(pool);
                    pool.get_audio_buffer(frames, ctx.channels)
                }
                None => pool.get_audio_buffer(frames, ctx.channels),
            };
            buf.silent = false;
            for sample in buf.as_raw_mut() {
                *sample += self.value;
            }
            inputs.clear(pool);
            inputs.push(DataValue::Audio(buf));
            inputs
        }
    }

    #[test]
    fn slot_mailbox_swaps_and_reclaims_without_leaks() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        let mailbox: SlotMailbox<Box<dyn GraphNode>> = SlotMailbox::new();
        let mut live: Box<dyn GraphNode> = Box::new(ConstGainNode {
            value: 0.25,
            drops: Some(&DROPS),
        });

        assert!(!mailbox.try_swap_rt(&mut live));
        assert!(!mailbox.poll_reclaim());

        mailbox
            .try_swap_in(Box::new(ConstGainNode {
                value: 0.5,
                drops: Some(&DROPS),
            }))
            .expect("try_swap_in allocates wrapper");
        assert!(mailbox.has_pending());
        assert!(mailbox.has_inflight());
        assert!(!mailbox.has_retired());
        assert!(mailbox.try_swap_rt(&mut live));
        assert!(!mailbox.has_pending());
        assert!(mailbox.has_retired());
        assert!(mailbox.has_inflight());
        // Old value has NOT been dropped yet (waits for control thread reclaim).
        assert_eq!(DROPS.load(Ordering::Relaxed), 0);
        assert!(mailbox.poll_reclaim());
        assert!(!mailbox.has_inflight());
        assert_eq!(DROPS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn fixed_chain_processes_serial_nodes_and_hot_swaps() {
        let cfg = FixedChainConfig::mcu_stereo_48k();
        let mut chain = FixedChain::new(
            [
                Box::new(ConstGainNode {
                    value: 0.25,
                    drops: None,
                }),
                Box::new(ConstGainNode {
                    value: 0.50,
                    drops: None,
                }),
            ],
            cfg,
        );
        let mailboxes: [SlotMailbox<Box<dyn GraphNode>>; 2] =
            [SlotMailbox::new(), SlotMailbox::new()];

        let mut out = [0.0_f32; 256];
        chain.process_interleaved(&mut out);
        assert!(out.iter().all(|&s| (s - 0.75).abs() < 1e-6));

        mailboxes[0].swap_in(Box::new(ConstGainNode {
            value: 0.10,
            drops: None,
        }));
        assert_eq!(chain.poll_mailboxes(&mailboxes), 1);
        assert!(mailboxes[0].poll_reclaim());

        chain.process_interleaved(&mut out);
        assert!(out.iter().all(|&s| (s - 0.60).abs() < 1e-6));
    }

    #[test]
    fn cpu_cycle_peak_tracks_and_decays() {
        let out = AtomicU32::new(0);
        let mut peak = CpuCyclePeak::with_hold_blocks(2);
        peak.update(1000, true, &out);
        assert_eq!(out.load(Ordering::Relaxed), 1000);
        peak.update(400, true, &out);
        assert_eq!(out.load(Ordering::Relaxed), 1000);
        peak.update(400, true, &out);
        assert_eq!(out.load(Ordering::Relaxed), 1000);
        // Hold window exceeded -> decays to latest value
        peak.update(400, true, &out);
        assert_eq!(out.load(Ordering::Relaxed), 400);
        // Idle publishes 0
        peak.update(200, false, &out);
        assert_eq!(out.load(Ordering::Relaxed), 0);
    }
}
