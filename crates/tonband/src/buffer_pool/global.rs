//! Global buffer pool, constants, statics, and bucket-management helpers.

use alloc::{boxed::Box, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use crossbeam_queue::ArrayQueue;

use crate::events::TimedMidiEvent;

/// Maximum block size supported by the pool without reallocation.
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const MAX_FRAMES: usize = 256;
#[cfg(all(
    any(target_arch = "wasm32", target_os = "android", target_os = "ios"),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_FRAMES: usize = 2048;
#[cfg(all(
    feature = "std",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_FRAMES: usize = 8192;
#[cfg(all(
    not(feature = "std"),
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_FRAMES: usize = 256;

/// Maximum channels supported by the pool for pre-allocation.
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const MAX_CHANNELS: usize = 2;
#[cfg(all(
    any(target_arch = "wasm32", target_os = "android", target_os = "ios"),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_CHANNELS: usize = 2;
#[cfg(all(
    feature = "std",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_CHANNELS: usize = 4;
#[cfg(all(
    not(feature = "std"),
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const MAX_CHANNELS: usize = 2;

/// Limit for local buckets before overflowing to global pool.
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const LOCAL_POOL_LIMIT: usize = 32;
#[cfg(all(
    target_arch = "wasm32",
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const LOCAL_POOL_LIMIT: usize = 512;
#[cfg(all(
    any(target_os = "android", target_os = "ios"),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const LOCAL_POOL_LIMIT: usize = 128;
#[cfg(all(
    feature = "std",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const LOCAL_POOL_LIMIT: usize = 1024;
#[cfg(all(
    not(feature = "std"),
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const LOCAL_POOL_LIMIT: usize = 32;

/// Target pre-warm / `ensure_warm` cap for local MIDI buffer buckets.
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const LOCAL_MIDI_LIMIT: usize = 12;
#[cfg(not(any(target_os = "none", feature = "embedded-dsp")))]
pub const LOCAL_MIDI_LIMIT: usize = LOCAL_POOL_LIMIT;

/// Target pre-warm / `ensure_warm` cap for local `DataBatch` (`DataValue` vec) buckets.
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const LOCAL_BATCH_LIMIT: usize = 8;
#[cfg(not(any(target_os = "none", feature = "embedded-dsp")))]
pub const LOCAL_BATCH_LIMIT: usize = LOCAL_POOL_LIMIT;

#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const GLOBAL_POOL_LIMIT: usize = 4;
#[cfg(all(
    any(target_arch = "wasm32", target_os = "android", target_os = "ios"),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const GLOBAL_POOL_LIMIT: usize = 512;
#[cfg(all(
    feature = "std",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const GLOBAL_POOL_LIMIT: usize = 4096;
#[cfg(all(
    not(feature = "std"),
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")),
    not(any(target_os = "none", feature = "embedded-dsp"))
))]
pub const GLOBAL_POOL_LIMIT: usize = 48;

#[cfg(not(any(target_os = "none", feature = "embedded-dsp")))]
pub const NUM_BUCKETS: usize = 32;
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const NUM_BUCKETS: usize = 16;

#[cfg(not(any(target_os = "none", feature = "embedded-dsp")))]
pub const DEFAULT_MIDI_CAPACITY: usize = 64;
#[cfg(any(target_os = "none", feature = "embedded-dsp"))]
pub const DEFAULT_MIDI_CAPACITY: usize = 64;

/// Number of pre-allocated emergency scratch buffers returned when the
/// pool is exhausted and dynamic allocation is disabled.
pub const EMERGENCY_SCRATCH_COUNT: usize = if cfg!(all(
    not(test),
    any(target_os = "none", feature = "embedded-dsp")
)) {
    2
} else {
    4
};

pub static SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);
pub static ALLOW_POOL_EXPANSION: AtomicBool =
    AtomicBool::new(cfg!(not(any(target_os = "none", feature = "embedded-dsp"))));

/// Counter for pool exhaustion events.
pub static POOL_EXHAUSTION_COUNT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// Counter for buffer pool leaks.
pub static POOL_LEAK_COUNT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Returns the number of leaked buffers.
pub fn get_leaked_buffers() -> u32 {
    POOL_LEAK_COUNT.load(Ordering::Relaxed)
}

/// Mutex for serializing pool-related tests.
pub static TEST_MUTEX: spin::Mutex<()> = spin::Mutex::new(());

/// Marks the application as shutting down, suppressing buffer leak panics.
pub fn set_shutdown_flag() {
    SHUTDOWN_FLAG.store(true, Ordering::Relaxed);
}

/// Allows pool expansion in tests.
pub fn set_allow_pool_expansion(allow: bool) {
    ALLOW_POOL_EXPANSION.store(allow, Ordering::Relaxed);
}

/// RAII guard that temporarily disables dynamic buffer pool expansion and restores
/// the previous `ALLOW_POOL_EXPANSION` policy on `Drop`.
#[derive(Debug)]
pub struct PoolExpansionGuard {
    prev_allow: bool,
}

impl PoolExpansionGuard {
    /// Disables dynamic buffer pool expansion until the returned guard is dropped.
    #[must_use]
    pub fn disable() -> Self {
        let prev_allow = ALLOW_POOL_EXPANSION.swap(false, Ordering::Relaxed);
        Self { prev_allow }
    }
}

impl Drop for PoolExpansionGuard {
    fn drop(&mut self) {
        ALLOW_POOL_EXPANSION.store(self.prev_allow, Ordering::Relaxed);
    }
}

#[cfg(not(feature = "std"))]
pub type OnceBucket<T> = spin::Once<Box<ArrayQueue<Vec<T>>>>;
#[cfg(feature = "std")]
pub type OnceBucket<T> = std::sync::OnceLock<Box<ArrayQueue<Vec<T>>>>;

#[inline(always)]
pub fn bucket_get<T>(slot: &OnceBucket<T>) -> Option<&ArrayQueue<Vec<T>>> {
    slot.get().map(Box::as_ref)
}

pub fn bucket_get_or_init<T>(slot: &OnceBucket<T>) -> &ArrayQueue<Vec<T>> {
    #[cfg(feature = "std")]
    {
        slot.get_or_init(|| Box::new(ArrayQueue::new(GLOBAL_POOL_LIMIT)))
            .as_ref()
    }
    #[cfg(not(feature = "std"))]
    {
        slot.call_once(|| Box::new(ArrayQueue::new(GLOBAL_POOL_LIMIT)))
            .as_ref()
    }
}

pub fn ensure_global_bucket<T>(buckets: &[OnceBucket<T>], idx: usize) {
    if let Some(slot) = buckets.get(idx) {
        let _queue = bucket_get_or_init(slot);
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub fn can_alloc_now(allow_expansion: bool) -> bool {
    allow_expansion && !crate::safety::is_in_real_time_context()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub const fn can_alloc_now(allow_expansion: bool) -> bool {
    allow_expansion
}

#[inline(always)]
pub fn drop_or_forget_rt<T>(rejected: Vec<T>) {
    #[cfg(feature = "std")]
    if crate::safety::is_in_real_time_context() {
        core::mem::forget(rejected);
        return;
    }
    drop(rejected);
}

pub struct GlobalBufferPool {
    pub(crate) audio_buckets: Vec<OnceBucket<f32>>,
    pub(crate) midi_buckets: Vec<OnceBucket<TimedMidiEvent>>,
    pub(crate) data_value_buckets: Vec<OnceBucket<crate::graph::DataValue>>,
}

#[cfg(not(feature = "std"))]
static GLOBAL_POOL: spin::Once<GlobalBufferPool> = spin::Once::new();
#[cfg(feature = "std")]
static GLOBAL_POOL: std::sync::OnceLock<GlobalBufferPool> = std::sync::OnceLock::new();

pub fn global_pool() -> &'static GlobalBufferPool {
    #[cfg(feature = "std")]
    {
        GLOBAL_POOL.get_or_init(create_global_pool)
    }
    #[cfg(not(feature = "std"))]
    {
        GLOBAL_POOL.call_once(create_global_pool)
    }
}

fn new_once_buckets<T>() -> Vec<OnceBucket<T>> {
    let mut buckets = Vec::with_capacity(NUM_BUCKETS);
    for _ in 0..NUM_BUCKETS {
        buckets.push(OnceBucket::new());
    }
    buckets
}

fn create_global_pool() -> GlobalBufferPool {
    GlobalBufferPool {
        audio_buckets: new_once_buckets(),
        midi_buckets: new_once_buckets(),
        data_value_buckets: new_once_buckets(),
    }
}

/// Clears the global pool and resets leak counters. Useful for tests.
pub fn clear_global_pool() {
    let global = global_pool();
    for slot in &global.audio_buckets {
        if let Some(bucket) = bucket_get(slot) {
            while bucket.pop().is_some() {}
        }
    }
    for slot in &global.midi_buckets {
        if let Some(bucket) = bucket_get(slot) {
            while bucket.pop().is_some() {}
        }
    }
    for slot in &global.data_value_buckets {
        if let Some(bucket) = bucket_get(slot) {
            while bucket.pop().is_some() {}
        }
    }
    POOL_LEAK_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
    POOL_EXHAUSTION_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
    ALLOW_POOL_EXPANSION.store(true, core::sync::atomic::Ordering::Relaxed);
    SHUTDOWN_FLAG.store(false, core::sync::atomic::Ordering::Relaxed);
}

/// Shared logic for returning a `Vec<T>` to the appropriate global bucket.
/// Increments `POOL_LEAK_COUNT` if the global queue is full.
pub fn return_vec_to_global_buckets<T>(mut vec: Vec<T>, buckets: &[OnceBucket<T>]) {
    vec.clear();
    let cap = vec.capacity();
    if cap == 0 {
        return;
    }
    let idx = cap.ilog2() as usize;
    let Some(slot) = buckets.get(idx) else {
        return;
    };
    let queue = if can_alloc_now(ALLOW_POOL_EXPANSION.load(Ordering::Relaxed)) {
        bucket_get_or_init(slot)
    } else if let Some(existing) = bucket_get(slot) {
        existing
    } else {
        drop_or_forget_rt(vec);
        POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
        return;
    };
    if let Err(rejected) = queue.push(vec) {
        drop_or_forget_rt(rejected);
        POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

/// Flushes all local buckets into the corresponding global `ArrayQueue` buckets.
///
/// Each non-empty local bucket is drained and its buffers pushed to the matching
/// global queue without allocating queues for untouched buckets.
pub fn flush_buckets_to_global<T>(local: &mut [Vec<Vec<T>>], global: &[OnceBucket<T>]) {
    let allow_init = can_alloc_now(ALLOW_POOL_EXPANSION.load(Ordering::Relaxed));
    for (idx, bucket) in local.iter_mut().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let Some(slot) = global.get(idx) else {
            continue;
        };
        let queue = if allow_init {
            Some(bucket_get_or_init(slot))
        } else {
            bucket_get(slot)
        };
        for vec in bucket.drain(..) {
            if let Some(q) = queue {
                if let Err(rejected) = q.push(vec) {
                    drop_or_forget_rt(rejected);
                    POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                drop_or_forget_rt(vec);
                POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Pops a `Vec` with at least `capacity` from local buckets.
///
/// Buckets are indexed by `floor(log2(capacity))`. Within the starting bucket we
/// scan in LIFO order (`rposition`) for cache locality and avoid `swap_remove`
/// (which emits a `memmove` call on `no_std` targets). All higher buckets hold
/// buffers guaranteed `>= capacity`, so a simple `pop()` suffices.
#[inline]
pub fn try_pop_from_local_buckets<T>(
    buckets: &mut [Vec<Vec<T>>],
    capacity: usize,
) -> Option<Vec<T>> {
    let start = capacity.max(1).ilog2() as usize;
    if let Some(bucket) = buckets.get_mut(start)
        && let Some(pos) = bucket.iter().rposition(|v| v.capacity() >= capacity)
    {
        let last = bucket.pop()?;
        if pos == bucket.len() {
            return Some(last);
        }
        return Some(core::mem::replace(&mut bucket[pos], last));
    }
    for bucket in buckets.iter_mut().skip(start + 1) {
        if let Some(vec) = bucket.pop() {
            return Some(vec);
        }
    }
    None
}

/// Scans initialized global `ArrayQueue` buckets for a `Vec` with at least the
/// requested capacity. Never allocates untouched buckets.
#[inline(never)]
pub fn try_pop_from_global_buckets<T>(
    buckets: &[OnceBucket<T>],
    capacity: usize,
) -> Option<Vec<T>> {
    let start = capacity.max(1).ilog2() as usize;
    if let Some(queue) = buckets.get(start).and_then(bucket_get) {
        let count = queue.len();
        for _ in 0..count {
            if let Some(vec) = queue.pop() {
                if vec.capacity() >= capacity {
                    return Some(vec);
                }
                if let Err(rejected) = queue.push(vec) {
                    POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
                    drop_or_forget_rt(rejected);
                }
            } else {
                break;
            }
        }
    }
    for slot in buckets.iter().skip(start + 1) {
        if let Some(vec) = bucket_get(slot).and_then(ArrayQueue::pop) {
            return Some(vec);
        }
    }
    None
}

#[inline(never)]
fn return_to_local_or_global_slow<T>(
    local: &mut [Vec<Vec<T>>],
    global: &[OnceBucket<T>],
    vec: Vec<T>,
    idx: usize,
    local_limit: usize,
    allow_expansion: bool,
    pool_leaks: &mut usize,
) {
    let allow_alloc = can_alloc_now(allow_expansion);
    if idx < local.len() && local[idx].len() < local_limit && allow_alloc {
        let missing = local_limit.saturating_sub(local[idx].capacity());
        if missing > 0 {
            local[idx].reserve_exact(missing);
        }
        local[idx].push(vec);
        return;
    }
    if let Some(slot) = global.get(idx) {
        let queue = if allow_alloc {
            Some(bucket_get_or_init(slot))
        } else {
            bucket_get(slot)
        };
        if let Some(q) = queue {
            match q.push(vec) {
                Ok(()) => return,
                Err(rejected) => drop_or_forget_rt(rejected),
            }
        } else {
            drop_or_forget_rt(vec);
        }
    } else {
        drop_or_forget_rt(vec);
    }
    *pool_leaks = pool_leaks.saturating_add(1);
    POOL_LEAK_COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Returns a `Vec` to the appropriate local bucket, overflowing into the global
/// queue when full (or when the bucket was never reserved and allocation is disallowed).
#[inline]
pub fn return_to_local_or_global<T>(
    local: &mut [Vec<Vec<T>>],
    global: &[OnceBucket<T>],
    vec: Vec<T>,
    local_limit: usize,
    allow_expansion: bool,
    pool_leaks: &mut usize,
) {
    let cap = vec.capacity();
    if cap == 0 {
        return;
    }
    let idx = cap.ilog2() as usize;
    if let Some(bucket) = local.get_mut(idx)
        && bucket.len() < bucket.capacity()
        && bucket.len() < local_limit
    {
        bucket.push(vec);
        return;
    }
    return_to_local_or_global_slow(
        local,
        global,
        vec,
        idx,
        local_limit,
        allow_expansion,
        pool_leaks,
    );
}

/// Interleaves planar audio data (one `Vec` per channel) into a single
/// frame-interleaved buffer: `[ch0_f0, ch1_f0, ch0_f1, ch1_f1, …]`.
///
/// Channels shorter than the first channel are padded with `0.0`.
pub fn interleave_planar(planar: &[Vec<f32>]) -> Vec<f32> {
    let channels = planar.len();
    if channels == 0 {
        return Vec::new();
    }
    let frames = planar[0].len();
    let mut data = Vec::with_capacity(frames * channels);

    // Fast path: stereo is the overwhelmingly common case.
    // Avoids inner-loop branching, `.get()` bounds checks, and
    // per-channel iteration overhead.
    if channels == 2 {
        let (left, right) = (&planar[0], &planar[1]);
        let common = left.len().min(right.len());
        data.resize(frames * 2, 0.0);
        crate::dsp::simd::interleave_stereo(
            &left[..common],
            &right[..common],
            &mut data[..common * 2],
        );
        // Pad if right channel was shorter than left.
        for (i, &l) in left.iter().enumerate().skip(common) {
            data[i * 2] = l;
        }
    } else {
        for i in 0..frames {
            for ch_data in planar {
                data.push(ch_data.get(i).copied().unwrap_or(0.0));
            }
        }
    }
    data
}
