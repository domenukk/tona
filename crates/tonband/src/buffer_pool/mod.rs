//! Lock-free audio buffer pool for real-time allocation.
//!
//! Provides [`crate::buffer_pool::pooled_buffer::PooledBuffer`] — a pool-managed wrapper around `Vec<T>` — and
//! [`AudioBufferPool`], a thread-local pool that vends audio, MIDI, and
//! [`crate::graph::DataValue`] buffers without heap allocation on
//! the real-time audio thread.

/// Global pool structure, constants, statics, and bucket-management helpers.
mod global;
/// Thread-local `AudioBufferPool`.
pub mod pool;
/// `PooledBuffer<T>` wrapper and `Poolable` trait.
pub mod pooled_buffer;

// Re-export all public items for backward compatibility.
pub use global::{
    MAX_CHANNELS, MAX_FRAMES, POOL_EXHAUSTION_COUNT, POOL_LEAK_COUNT, PoolExpansionGuard,
    TEST_MUTEX, clear_global_pool, get_leaked_buffers, set_allow_pool_expansion, set_shutdown_flag,
};
pub use pool::{AudioBufferPool, BufferPoolProfile};
pub use pooled_buffer::{Poolable, PooledBuffer};

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};
    use core::sync::atomic::Ordering;

    use super::{global::*, *};

    fn bucket_len<T>(slot: &OnceBucket<T>) -> usize {
        bucket_get(slot).map_or(0, crossbeam_queue::ArrayQueue::len)
    }

    #[test]
    fn test_shm_ring_buffer_error_handling() {
        #[cfg(feature = "std")]
        let mut pool = AudioBufferPool::new();
        #[cfg(not(feature = "std"))]
        let pool = AudioBufferPool::new();
        // Use an invalidly large size to guarantee an error from shmem_providers
        let result = pool.map_shm_ring_buffer("/tona_test", usize::MAX);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err == "Shared memory mapping is not supported on this platform."
                || err == "Failed to create SHM ring buffer",
            "Unexpected error message: {err}"
        );
    }

    #[test]
    fn test_shm_synchronization_succeeds() {
        let pool = AudioBufferPool::new();
        let sync_result = pool.sync_shm_ring_buffer(42);
        assert!(sync_result.is_ok());
    }

    #[test]
    fn test_buffer_leak_detection() {
        let _guard = TEST_MUTEX.lock();
        // Ensure expansion is allowed for test or we might get empty vec
        set_allow_pool_expansion(true);

        // Use a power-of-2 capacity so the buffer maps to a well-defined
        // global bucket (index = ilog2(128) = 7).
        let cap: usize = 128;
        let idx = cap.ilog2() as usize;

        let global = global_pool();
        let count_before = bucket_len(&global.audio_buckets[idx]);

        // Create a buffer and let it drop — Drop should return it to the
        // global pool rather than counting it as leaked.
        {
            let _buf = PooledBuffer::<f32>::new(vec![0.0_f32; cap]);
        }

        let count_after = bucket_len(&global.audio_buckets[idx]);
        assert!(
            count_after > count_before,
            "Buffer should be returned to global pool on drop, not leaked \
             (bucket {idx}: before={count_before}, after={count_after})"
        );
    }

    #[test]
    fn test_automatic_return_to_global_pool() {
        let _guard = TEST_MUTEX.lock();
        set_allow_pool_expansion(true);

        let cap: usize = 128;
        let idx = cap.ilog2() as usize;

        // Ensure global pool is initialized
        let global = global_pool();

        // Get initial count in global pool for this capacity
        let initial_count = bucket_len(&global.audio_buckets[idx]);

        // Create a buffer and let it drop
        {
            let _buf = PooledBuffer::<f32>::new(vec![0.0; cap]);
        }

        // Check if it was returned to global pool
        let final_count = bucket_len(&global.audio_buckets[idx]);
        assert!(
            final_count > initial_count,
            "Buffer should be returned to global pool on drop"
        );

        // Reset global flag
        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_pool_overflow_dynamic_allocation() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        // Use default() (no prewarm) so we start with empty local buckets.
        let mut pool = AudioBufferPool::default();

        // Request a size that fits the emergency scratch (pre-sized to
        // `MAX_FRAMES * MAX_CHANNELS`). Oversized requests are served by a fresh
        // allocation rather than an undersized scratch, so they never drain it;
        // a fitting request is required to exercise the scratch/exhaustion path.
        let scratch_fit = MAX_FRAMES * MAX_CHANNELS;

        // Drain all emergency scratch buffers. Other threads may repopulate
        // between clears; clear_global_pool() resets counters so only use it here.
        let mut drained = Vec::with_capacity(EMERGENCY_SCRATCH_COUNT + 16);
        for _ in 0..100_000 {
            clear_global_pool();
            set_allow_pool_expansion(false);
            drained.push(pool.get_audio_buffer(scratch_fit, 1));
            if pool.emergency_scratch.is_empty() {
                break;
            }
        }
        assert!(
            pool.emergency_scratch.is_empty(),
            "Emergency scratch pool should be fully drained"
        );
        // The drained buffers are deliberately retained to keep the pool empty;
        // reading their count documents this and satisfies `collection_is_never_read`.
        assert!(!drained.is_empty(), "at least one buffer should be drained");

        // Now drain global one more time and capture the counter AFTER the
        // last reset, so mid_exhaustions reflects a clean baseline.
        clear_global_pool();
        set_allow_pool_expansion(false);
        let mid_exhaustions = POOL_EXHAUSTION_COUNT.load(Ordering::SeqCst);

        // One more allocation with pool truly empty.
        // Drain global buckets directly to avoid resetting the counter.
        let global = global_pool();
        for slot in &global.audio_buckets {
            if let Some(bucket) = bucket_get(slot) {
                while bucket.pop().is_some() {}
            }
        }

        let _extra = pool.get_audio_buffer(scratch_fit, 1);

        let final_exhaustions = POOL_EXHAUSTION_COUNT.load(Ordering::SeqCst);
        assert!(
            final_exhaustions > mid_exhaustions,
            "Pool should increment exhaustion counter when expansion is disabled \
             and even emergency scratch is gone (mid={mid_exhaustions}, final={final_exhaustions})"
        );

        // Reset global flag
        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_get_vec_f32_honors_capacity_when_scratch_undersized() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        // A fresh pool pre-sizes its emergency scratch buffers to exactly
        // `MAX_FRAMES * MAX_CHANNELS`. Request more than that so the scratch
        // cannot satisfy it.
        let mut pool = AudioBufferPool::default();
        let scratch_cap = MAX_FRAMES * MAX_CHANNELS;
        let oversized = scratch_cap * 2 + 1;

        // With expansion disabled and empty buckets, the only pre-allocated
        // source is the (undersized) emergency scratch. get_vec_f32 must still
        // return at least the requested capacity; returning a short vec here is
        // the bug that made clone_f32_with_pool silently drop data.
        let vec = pool.get_vec_f32(oversized);
        assert!(
            vec.capacity() >= oversized,
            "get_vec_f32 must return at least the requested capacity even when the \
             emergency scratch is smaller (requested={oversized}, got_cap={})",
            vec.capacity()
        );

        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_clone_with_pool_preserves_length_for_oversized_buffer() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        let mut pool = AudioBufferPool::default();
        let channels = 2;
        // Total samples deliberately exceed the emergency-scratch size so the
        // clone path hits the oversized-request branch that previously produced
        // an empty buffer (which broke live-looper recording).
        let frames = (MAX_FRAMES * MAX_CHANNELS) + 128;
        let total = frames * channels;

        let mut src = pool.get_audio_buffer(frames, channels);
        assert_eq!(
            src.as_raw().len(),
            total,
            "source buffer must be full length"
        );
        src.as_raw_mut()[total - 1] = 0.75;

        let cloned = src.clone_with_pool(&mut pool);
        assert_eq!(
            cloned.as_raw().len(),
            total,
            "clone_with_pool must preserve length for buffers larger than the pool pre-warm"
        );
        assert_eq!(
            cloned.as_raw()[total - 1],
            0.75,
            "clone_with_pool must copy the sample data, not silently drop it"
        );

        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_try_pop_from_local_empty() {
        let mut buckets: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();
        assert!(try_pop_from_local_buckets(&mut buckets, 64).is_none());
    }

    #[test]
    fn test_try_pop_from_local_exact_match() {
        let mut buckets: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();
        // Capacity 64 → bucket index 6 (2^6 = 64)
        let buf = Vec::<f32>::with_capacity(64);
        buckets[6].push(buf);

        let result = try_pop_from_local_buckets(&mut buckets, 64);
        assert!(result.is_some());
        assert!(result.unwrap().capacity() >= 64);
        assert!(
            buckets[6].is_empty(),
            "buffer should be removed from bucket"
        );
    }

    #[test]
    fn test_try_pop_from_local_larger_bucket() {
        let mut buckets: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();
        // Place a buffer in the last bucket, but request a smaller capacity.
        let last_bucket = NUM_BUCKETS - 1;
        let large_cap = 1 << last_bucket;
        let buf = Vec::<f32>::with_capacity(large_cap);
        buckets[last_bucket].push(buf);

        let result = try_pop_from_local_buckets(&mut buckets, 64);
        assert!(result.is_some());
        assert!(result.unwrap().capacity() >= 64);
    }

    #[cfg(any(feature = "std", target_arch = "wasm32"))]
    #[test]
    fn test_try_pop_from_global_empty() {
        let global = global_pool();
        // This should return None when no buffers match (large capacity request)
        let result = try_pop_from_global_buckets(&global.audio_buckets, 1 << 30);
        assert!(result.is_none());
    }

    #[test]
    fn test_return_to_local_or_global_stores_locally() {
        let _guard = TEST_MUTEX.lock();

        let global = global_pool();
        let mut local: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();

        let buf = Vec::<f32>::with_capacity(128);
        let idx = 128_usize.ilog2() as usize;

        let mut leaks = 0usize;
        return_to_local_or_global(
            &mut local,
            &global.audio_buckets,
            buf,
            LOCAL_POOL_LIMIT,
            true,
            &mut leaks,
        );

        assert_eq!(leaks, 0);
        assert_eq!(local[idx].len(), 1, "buffer should land in local bucket");
    }

    #[test]
    fn test_return_to_local_or_global_overflows_to_global() {
        let _guard = TEST_MUTEX.lock();

        let global = global_pool();
        let mut local: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();

        let idx = 128_usize.ilog2() as usize;

        // Fill local bucket to the limit
        for _ in 0..LOCAL_POOL_LIMIT {
            local[idx].push(Vec::<f32>::with_capacity(128));
        }

        // Ensure room in global bucket when running under small `embedded-dsp` GLOBAL_POOL_LIMIT.
        if let Some(q) = bucket_get(&global.audio_buckets[idx]) {
            drop(q.pop());
        }
        let global_before = bucket_len(&global.audio_buckets[idx]);
        let buf = Vec::<f32>::with_capacity(128);
        let mut leaks = 0usize;
        return_to_local_or_global(
            &mut local,
            &global.audio_buckets,
            buf,
            LOCAL_POOL_LIMIT,
            true,
            &mut leaks,
        );

        assert_eq!(leaks, 0);
        assert_eq!(
            local[idx].len(),
            LOCAL_POOL_LIMIT,
            "local bucket should stay at limit"
        );
        assert!(
            bucket_len(&global.audio_buckets[idx]) > global_before,
            "buffer should overflow to global"
        );
    }

    #[test]
    fn test_return_to_local_zero_capacity_noop() {
        let global = global_pool();
        let mut local: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();

        // Zero-capacity vec should be silently dropped
        let buf = Vec::<f32>::new();
        let mut leaks = 0usize;
        return_to_local_or_global(
            &mut local,
            &global.audio_buckets,
            buf,
            LOCAL_POOL_LIMIT,
            true,
            &mut leaks,
        );

        assert_eq!(leaks, 0);

        let total: usize = local.iter().map(|b| b.len()).sum();
        assert_eq!(total, 0, "zero-capacity vec should not be stored");
    }

    #[test]
    fn test_flush_buckets_to_global() {
        let _guard = TEST_MUTEX.lock();

        let global = global_pool();
        let mut local: Vec<Vec<Vec<f32>>> = core::iter::repeat_with(Vec::new)
            .take(NUM_BUCKETS)
            .collect();

        let idx = 64_usize.ilog2() as usize;
        local[idx].push(Vec::<f32>::with_capacity(64));
        local[idx].push(Vec::<f32>::with_capacity(64));

        set_allow_pool_expansion(true);
        let global_before = bucket_len(&global.audio_buckets[idx]);
        flush_buckets_to_global(&mut local, &global.audio_buckets);

        assert!(local[idx].is_empty(), "local buckets should be drained");
        assert!(
            bucket_len(&global.audio_buckets[idx]) >= global_before + 2,
            "buffers should land in global queue"
        );
    }

    #[test]
    fn test_interleave_planar_empty() {
        let result = interleave_planar(&[]);
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_interleave_planar_mono() {
        let planar = vec![vec![1.0, 2.0, 3.0]];
        let result = interleave_planar(&planar);
        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_interleave_planar_stereo() {
        let planar = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let result = interleave_planar(&planar);
        // Expected: frame0=[ch0,ch1], frame1=[ch0,ch1], frame2=[ch0,ch1]
        assert_eq!(result, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_interleave_planar_mismatched_lengths() {
        // Second channel is shorter — missing samples padded with 0.0
        let planar = vec![vec![1.0, 2.0, 3.0], vec![4.0]];
        let result = interleave_planar(&planar);
        assert_eq!(result, vec![1.0, 4.0, 2.0, 0.0, 3.0, 0.0]);
    }

    #[test]
    fn test_interleave_planar_stereo_empty_channels() {
        // Both channels empty — should produce empty output via stereo fast path
        let planar = vec![vec![], vec![]];
        let result = interleave_planar(&planar);
        assert!(
            result.is_empty(),
            "Empty stereo channels should produce empty output"
        );
    }

    #[test]
    fn test_interleave_planar_stereo_right_longer_ignored() {
        // Right channel is longer than left — extra right samples are silently
        // dropped because frame count is determined by planar[0].len().
        let planar = vec![vec![1.0, 2.0], vec![3.0, 4.0, 5.0, 6.0]];
        let result = interleave_planar(&planar);
        // zip stops at the shorter iterator (left=2 frames), so only 4 samples
        assert_eq!(result, vec![1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn test_interleave_planar_three_channels() {
        // Three channels use the generic path (not the stereo fast path)
        let planar = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let result = interleave_planar(&planar);
        assert_eq!(result, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_interleave_planar_three_channels_mismatched() {
        // Generic path: third channel shorter — padded with 0.0
        let planar = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0], vec![7.0]];
        let result = interleave_planar(&planar);
        assert_eq!(result, vec![1.0, 4.0, 7.0, 2.0, 5.0, 0.0, 3.0, 6.0, 0.0]);
    }

    #[test]
    fn test_interleave_planar_single_empty_channel() {
        // Mono with empty data — zero frames
        let planar = vec![vec![]];
        let result = interleave_planar(&planar);
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_interleave_planar_stereo_single_frame() {
        // Stereo with exactly one frame — exercises the zip path once
        let planar = vec![vec![0.5], vec![-0.5]];
        let result = interleave_planar(&planar);
        assert_eq!(result, vec![0.5, -0.5]);
    }

    #[test]
    fn test_emergency_scratch_buffer_used_on_exhaustion() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        // Use a default (non-prewarmed) pool so we start with empty buckets.
        let mut pool = AudioBufferPool::default();

        // Pre-condition: pool has emergency scratch buffers.
        assert_eq!(
            pool.emergency_scratch.len(),
            EMERGENCY_SCRATCH_COUNT,
            "Pool should start with emergency scratch buffers"
        );

        // Drain repeatedly until we hit the emergency path (other threads
        // may repopulate the global pool between clears).
        let mut held_buffers = Vec::new();
        let initial_emergency = pool.emergency_scratch.len();
        for _ in 0..100_000 {
            clear_global_pool();
            set_allow_pool_expansion(false);
            held_buffers.push(pool.get_vec_f32(64));
            if pool.emergency_scratch.len() < initial_emergency {
                break;
            }
        }
        assert!(
            pool.emergency_scratch.len() < initial_emergency,
            "Emergency scratch pool should shrink after exhaustion fallback"
        );
        // The held buffers are deliberately retained to force the fallback path;
        // reading their count documents this and satisfies `collection_is_never_read`.
        assert!(
            !held_buffers.is_empty(),
            "at least one buffer should be held"
        );

        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_flush_does_not_lose_buffers_under_load() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(true);

        // Create and drop many pools to flood the global pool.
        for _ in 0..100 {
            let pool = AudioBufferPool::new();
            drop(pool);
        }

        // Verify the global pool received buffers (other threads may
        // consume some, so just check non-empty).
        let global = global_pool();
        let count_after: usize = global.audio_buckets.iter().map(bucket_len).sum();
        assert!(
            count_after > 0,
            "Global pool should contain buffers after flushing 100 pools \
             (count={count_after})"
        );

        set_allow_pool_expansion(true);
    }

    /// Stress test for the per-pool expansion policy and the safe (non-`set_len`)
    /// buffer resizing, under a peer thread that hammers the process-global flag.
    ///
    /// Before the fix, `get_audio_buffer` decided its allocation cap by reading
    /// the process-global `ALLOW_POOL_EXPANSION` atomic twice (once for
    /// `max_alloc`, once inside `get_vec_f32`) and then called `Vec::set_len`.
    /// A concurrent toggler flipping the flag between those two reads could make a
    /// smaller-than-requested buffer have its length set beyond its capacity —
    /// undefined behavior / heap corruption. The policy is now a per-pool field
    /// (read consistently under `&mut self`) and the buffer is filled with
    /// `resize`, which can never write past the allocation. This test drives many
    /// oversized allocations across several threads while a peer flips the global
    /// flag, asserting every buffer is exactly the requested length with no
    /// panic/abort.
    #[test]
    fn test_pool_expansion_toggle_stress_is_memory_safe() {
        use std::sync::{Arc, Barrier};

        const ALLOCATOR_THREADS: usize = 8;
        const ITERATIONS: usize = 200;

        let _guard = TEST_MUTEX.lock();

        // Request well beyond the pre-warmed pool sizes to force the expansion /
        // emergency paths that previously performed the unsafe `set_len`.
        let frames = MAX_FRAMES * 2;
        let channels = MAX_CHANNELS;
        let requested_len = frames * channels;

        let barrier = Arc::new(Barrier::new(ALLOCATOR_THREADS + 1));
        let mut handles = Vec::with_capacity(ALLOCATOR_THREADS + 1);

        for _ in 0..ALLOCATOR_THREADS {
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                // Each thread owns its pool. `default()` skips the heavy prewarm;
                // expansion is enabled explicitly so the full requested capacity
                // is honored regardless of the concurrently toggled global flag.
                let mut pool = AudioBufferPool::default();
                pool.set_expansion_policy(true);
                barrier.wait();
                for _ in 0..ITERATIONS {
                    let mut buf = pool.get_audio_buffer(frames, channels);
                    assert_eq!(
                        buf.as_raw().len(),
                        requested_len,
                        "buffer length must equal the requested capacity"
                    );
                    // Touch both ends to confirm the memory is genuinely valid
                    // and writeable (would fault under the old set_len UB).
                    let raw = buf.as_raw_mut();
                    raw[0] = 1.0;
                    raw[requested_len - 1] = -1.0;
                    pool.return_audio_buffer(buf);
                }
            }));
        }

        // Toggler thread: flip the process-global flag as fast as possible to
        // prove it can no longer corrupt in-flight per-pool allocations.
        {
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..(ITERATIONS * ALLOCATOR_THREADS) {
                    set_allow_pool_expansion(i % 2 == 0);
                }
            }));
        }

        for handle in handles {
            handle.join().expect("stress thread panicked");
        }

        // Restore the default global policy for subsequent tests.
        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_midi_and_data_value_emergency_scratch_zero_rt_alloc_and_honors_capacity() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        let mut pool = AudioBufferPool::default();
        pool.set_expansion_policy(false);

        // Drain any concurrent global additions so the emergency scratch path is exercised.
        let global = global_pool();
        for slot in &global.midi_buckets {
            if let Some(b) = bucket_get(slot) {
                while b.pop().is_some() {}
            }
        }
        for slot in &global.data_value_buckets {
            if let Some(b) = bucket_get(slot) {
                while b.pop().is_some() {}
            }
        }

        #[cfg(feature = "std")]
        let rt_guard = crate::safety::RealTimeGuard::new();
        let midi_buf = pool.get_midi_buffer_with_capacity(32);
        let dv_vec = pool.get_data_value_vec(24);
        #[cfg(feature = "std")]
        drop(rt_guard);

        assert!(
            midi_buf.capacity() >= 32,
            "get_midi_buffer_with_capacity must return at least requested capacity (got {})",
            midi_buf.capacity()
        );
        assert!(
            dv_vec.capacity() >= 24,
            "get_data_value_vec must return at least requested capacity (got {})",
            dv_vec.capacity()
        );

        pool.return_midi_buffer(midi_buf);
        pool.return_data_value_vec(dv_vec);
        assert_eq!(pool.emergency_midi_scratch.len(), EMERGENCY_SCRATCH_COUNT);
        assert_eq!(
            pool.emergency_data_value_scratch.len(),
            EMERGENCY_SCRATCH_COUNT
        );

        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_midi_buffer_exhaustion_returns_clamped_buffer_when_expansion_disabled() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        let mut pool = AudioBufferPool::default();
        pool.set_expansion_policy(false);

        // Request capacity larger than MIDI_SCRATCH_CAPACITY with expansion disabled:
        // must NOT panic or allocate on the RT thread; returns clamped emergency buffer.
        let before = global::POOL_EXHAUSTION_COUNT.load(core::sync::atomic::Ordering::Relaxed);
        let pool_before = pool.exhaustion_count();
        let oversized = pool.get_midi_buffer_with_capacity(pool::MIDI_SCRATCH_CAPACITY * 4);
        let after = global::POOL_EXHAUSTION_COUNT.load(core::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "exhaustion counter must increment");
        assert_eq!(pool.exhaustion_count(), pool_before + 1);
        assert_eq!(oversized.capacity(), pool::MIDI_SCRATCH_CAPACITY);
        pool.return_midi_buffer(oversized);

        set_allow_pool_expansion(true);
    }

    #[test]
    fn test_per_pool_exhaustion_count_isolated_across_pools() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();

        let mut rt_pool = AudioBufferPool::new();
        rt_pool.ensure_warm(16);
        rt_pool.set_expansion_policy(false);
        assert_eq!(rt_pool.exhaustion_count(), 0);

        let mut exhausted_pool = AudioBufferPool::default();
        exhausted_pool.set_expansion_policy(false);
        let global_before = POOL_EXHAUSTION_COUNT.load(Ordering::SeqCst);

        let oversized_frames = MAX_FRAMES * MAX_CHANNELS * 2;
        let _oversized_audio = exhausted_pool.get_audio_buffer(oversized_frames, 1);
        let oversized_midi =
            exhausted_pool.get_midi_buffer_with_capacity(pool::MIDI_SCRATCH_CAPACITY * 4);
        exhausted_pool.return_midi_buffer(oversized_midi);

        let global_after = POOL_EXHAUSTION_COUNT.load(Ordering::SeqCst);
        assert!(global_after >= global_before + 2);
        assert_eq!(exhausted_pool.exhaustion_count(), 2);

        let buf = rt_pool.get_audio_buffer(256, 2);
        rt_pool.return_audio_buffer(buf);
        assert_eq!(
            rt_pool.exhaustion_count(),
            0,
            "Unrelated pool exhaustions must never pollute steady-state per-pool exhaustion_count"
        );
    }

    #[test]
    fn test_compact_pool_warm_lazy_buckets_lifo_and_in_flight_count() {
        let _guard = TEST_MUTEX.lock();
        clear_global_pool();
        set_allow_pool_expansion(false);

        let mut pool = AudioBufferPool::empty_compact();
        assert!(pool.audio_buckets.iter().all(|b| b.capacity() == 0));
        assert!(pool.midi_buckets.iter().all(|b| b.capacity() == 0));
        assert!(pool.data_value_buckets.iter().all(|b| b.capacity() == 0));
        assert_eq!(pool.emergency_scratch.capacity(), 0);
        assert_eq!(pool.in_flight_count(), 0);

        pool.warm_audio(4, 256);
        pool.warm_data_batches(2, 6);
        assert_eq!(pool.in_flight_count(), 0);
        assert_eq!(pool.stats().audio_pool_free, 4);
        assert_eq!(pool.stats().midi_pool_free, 0);
        assert_eq!(pool.stats().data_batch_pool_free, 2);
        let allocated_audio_buckets = pool
            .audio_buckets
            .iter()
            .filter(|b| b.capacity() > 0)
            .count();
        assert_eq!(allocated_audio_buckets, 1);
        let idx256 = 256_usize.ilog2() as usize;
        assert_eq!(
            pool.audio_buckets[idx256].capacity(),
            4,
            "compact warm_audio must reserve exact requested slot count"
        );
        let idx6 = 6_usize.ilog2() as usize;
        assert_eq!(
            pool.data_value_buckets[idx6].capacity(),
            2,
            "compact warm_data_batches must reserve exact requested slot count"
        );

        let a = pool.get_audio_buffer(128, 2);
        assert!(a.silent);
        assert!(a.as_raw().iter().all(|&s| s == 0.0));
        let b = pool.get_stereo_audio_buffer_from_planar(&[0.25, -0.5], &[0.75, -1.0]);
        assert!(!b.silent);
        assert_eq!(b.channels, 2);
        assert_eq!(b.as_raw(), &[0.25, 0.75, -0.5, -1.0]);
        let b_ptr = b.as_raw().as_ptr();
        assert_eq!(pool.in_flight_count(), 2);
        pool.return_audio_buffer(a);
        pool.return_audio_buffer(b);
        assert_eq!(pool.in_flight_count(), 0);
        assert_eq!(pool.emergency_scratch.capacity(), 0);
        let c = pool.get_audio_buffer(128, 2);
        assert_eq!(c.as_raw().as_ptr(), b_ptr, "local bucket pop must be LIFO");
        pool.return_audio_buffer(c);

        // Returning an un-reserved bucket size with expansion disabled must not reserve locally.
        let unreserved = Vec::<f32>::with_capacity(64);
        let idx64 = 64_usize.ilog2() as usize;
        let mut leaks = 0usize;
        return_to_local_or_global(
            &mut pool.audio_buckets,
            &global_pool().audio_buckets,
            unreserved,
            LOCAL_POOL_LIMIT,
            false,
            &mut leaks,
        );
        assert_eq!(pool.audio_buckets[idx64].capacity(), 0);
        assert_eq!(pool.exhaustion_count(), 0);

        let prewarmed = AudioBufferPool::new();
        assert_eq!(prewarmed.in_flight_count(), 0);
        set_allow_pool_expansion(true);

        // Regression: `get_stereo_audio_buffer_from_planar` must reserve at least
        // `requested_samples` when an undersized buffer is recycled on an expanding pool,
        // and `warm_audio` on a compact pool must grow capacity when called with a larger count.
        let mut growing = AudioBufferPool::empty_compact();
        growing.warm_audio(4, 256);
        assert_eq!(growing.audio_buckets[idx256].capacity(), 4);
        growing.warm_audio(6, 256);
        assert_eq!(growing.audio_buckets[idx256].capacity(), 6);
        assert_eq!(growing.audio_buckets[idx256].len(), 6);

        let mut expanding = AudioBufferPool::empty_compact();
        expanding.set_expansion_policy(true);
        expanding.audio_buckets[idx256].push(Vec::with_capacity(6));
        let left = [0.5_f32; 8];
        let right = [-0.5_f32; 8];
        // Popping an empty bucket or undersized emergency scratch must never panic.
        expanding.emergency_scratch.push(Vec::with_capacity(10));
        expanding.audio_buckets[idx256].clear();
        let out = expanding.get_stereo_audio_buffer_from_planar(&left, &right);
        assert_eq!(out.as_raw().len(), 16);
        assert_eq!(out.as_raw()[0], 0.5);
        assert_eq!(out.as_raw()[15], -0.5);
    }

    /// A bus's first contribution: interleaved `gain * sample` straight into a fresh buffer,
    /// the same values the zeroed buffer plus `+= gain * sample` gives (but `-0.0`), and as
    /// many frames as the shorter side.
    #[test]
    fn planar_scaled_interleaves_the_gained_samples() {
        const GAIN: f32 = 0.37;
        let _guard = TEST_MUTEX.lock();
        let mut pool = AudioBufferPool::empty_compact();
        let left = [0.25f32, -0.5, 1.0];
        let right = [0.75f32, -1.0];
        let b = pool.get_stereo_audio_buffer_from_planar_scaled(&left, &right, GAIN);
        assert!(!b.silent);
        assert_eq!(b.channels, 2);
        let mut want = pool.get_audio_buffer(2, 2);
        for (pair, (&l, &r)) in want.as_raw_mut().as_chunks_mut::<2>().0.iter_mut().zip(left.iter().zip(&right)) {
            pair[0] += GAIN * l;
            pair[1] += GAIN * r;
        }
        assert_eq!(b.as_raw(), want.as_raw());
        pool.return_audio_buffer(b);
        pool.return_audio_buffer(want);
        assert_eq!(pool.in_flight_count(), 0);
    }
}
