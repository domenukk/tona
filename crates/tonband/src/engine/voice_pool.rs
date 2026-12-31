//! Fixed-capacity, zero-allocation polyphonic voice pool for embedded and real-time synths.
//!
//! Centralizes the canonical voice allocation & stealing policy shared across polyphonic
//! instruments without heap allocations, `Vec`, or dynamic dispatch:
//! 1. Same-note retrigger on an already-active voice within `0..cap`.
//! 2. Inactive voice that has rested longest (smallest `age`).
//! 3. Releasing voice (`is_active() && !is_gated()`) with smallest `age`.
//! 4. Active gated voice with smallest `age`.

/// Voice state interface queried by [`VoicePool`] for allocation, stealing, and overload shedding.
pub trait PoolVoice {
    /// Returns `true` while the voice is sounding (gated or releasing).
    fn is_active(&self) -> bool;
    /// Returns `true` while the key is still held down (not yet released).
    fn is_gated(&self) -> bool;
    /// Returns the MIDI note currently assigned to this voice.
    fn note(&self) -> u8;
    /// Returns the monotonic trigger age assigned at note-on.
    fn age(&self) -> u32;
}

/// Allocation result returned by [`VoicePool::alloc_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceAlloc {
    /// Chosen voice array index in `0..N`.
    pub index: usize,
    /// Fresh monotonic trigger age to record on the newly started voice.
    pub age: u32,
}

/// Fixed-capacity `no_std` polyphonic voice pool with deterministic stealing and overload shedding.
#[derive(Debug, Clone)]
pub struct VoicePool<V, const N: usize> {
    voices: [V; N],
    age_counter: u32,
}

impl<V, const N: usize> VoicePool<V, N> {
    /// Creates a new voice pool from a pre-initialized voice array.
    #[inline]
    #[must_use]
    pub const fn new(voices: [V; N]) -> Self {
        Self {
            voices,
            age_counter: 0,
        }
    }

    /// Initializes a [`VoicePool`] directly at `dst` without staging `[V; N]` on the stack.
    ///
    /// # Safety
    /// `dst` must point to valid, writable, properly aligned uninitialized memory for `Self`.
    #[inline]
    pub unsafe fn init_in_place(dst: *mut Self, mut make_voice: impl FnMut(usize) -> V) {
        // SAFETY: Caller guarantees `dst` is valid, aligned, writable memory for `Self`;
        // every array slot `0..N` and `age_counter` are initialized exactly once.
        unsafe {
            let vp = core::ptr::addr_of_mut!((*dst).voices).cast::<V>();
            for i in 0..N {
                vp.add(i).write(make_voice(i));
            }
            core::ptr::addr_of_mut!((*dst).age_counter).write(0);
        }
    }

    /// Shared slice of all `N` voice slots.
    #[inline]
    #[must_use]
    pub const fn voices(&self) -> &[V; N] {
        &self.voices
    }

    /// Mutable slice of all `N` voice slots.
    #[inline]
    #[must_use]
    pub const fn voices_mut(&mut self) -> &mut [V; N] {
        &mut self.voices
    }

    /// Advances and returns the monotonic trigger age counter.
    #[inline]
    pub const fn next_age(&mut self) -> u32 {
        self.age_counter = self.age_counter.wrapping_add(1);
        self.age_counter
    }

    /// Resets every voice slot using `make_voice` and resets the trigger age counter.
    #[inline]
    pub fn reset(&mut self, mut make_voice: impl FnMut(usize) -> V) {
        for (i, slot) in self.voices.iter_mut().enumerate() {
            *slot = make_voice(i);
        }
        self.age_counter = 0;
    }
}

impl<V: PoolVoice, const N: usize> VoicePool<V, N> {
    /// True if any voice slot is currently active (gated or releasing).
    #[inline]
    #[must_use]
    pub fn any_active(&self) -> bool {
        self.voices.iter().any(PoolVoice::is_active)
    }

    /// True if any voice slot currently has its key held down.
    #[inline]
    #[must_use]
    pub fn any_gated(&self) -> bool {
        self.voices.iter().any(PoolVoice::is_gated)
    }

    /// Number of currently active voices.
    #[inline]
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.voices.iter().filter(|v| v.is_active()).count()
    }

    /// Selects a voice slot in `0..cap.clamp(1, N)` using same-note retrigger, longest-rested
    /// idle slot, oldest releasing slot, or oldest gated slot, and advances the trigger age.
    #[inline]
    #[must_use]
    pub fn alloc_slot(&mut self, note: u8, cap: usize) -> VoiceAlloc {
        let limit = cap.min(N);
        if limit == 0 {
            return VoiceAlloc {
                index: 0,
                age: self.next_age(),
            };
        }
        let mut idle_idx: Option<usize> = None;
        let mut idle_age = u32::MAX;
        let mut rel_idx: Option<usize> = None;
        let mut rel_age = u32::MAX;
        let mut old_idx: Option<usize> = None;
        let mut old_age = u32::MAX;

        for (i, v) in self.voices[..limit].iter().enumerate() {
            let active = v.is_active();
            if active && v.note() == note {
                return VoiceAlloc {
                    index: i,
                    age: self.next_age(),
                };
            }
            let v_age = v.age();
            if !active {
                if idle_idx.is_none() || v_age < idle_age {
                    idle_idx = Some(i);
                    idle_age = v_age;
                }
            } else if !v.is_gated() && (rel_idx.is_none() || v_age < rel_age) {
                rel_idx = Some(i);
                rel_age = v_age;
            }
            if old_idx.is_none() || v_age < old_age {
                old_idx = Some(i);
                old_age = v_age;
            }
        }
        let index = idle_idx.or(rel_idx).or(old_idx).unwrap_or(0);
        VoiceAlloc {
            index,
            age: self.next_age(),
        }
    }

    /// Selects the best active voice to silence on CPU overload: oldest releasing voice first,
    /// otherwise oldest active gated voice (`None` when all voices are idle).
    #[inline]
    #[must_use]
    pub fn pick_shed_index(&self) -> Option<usize> {
        let mut rel_idx: Option<usize> = None;
        let mut rel_age = u32::MAX;
        let mut act_idx: Option<usize> = None;
        let mut act_age = u32::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.is_active() {
                continue;
            }
            let v_age = v.age();
            if !v.is_gated() && (rel_idx.is_none() || v_age < rel_age) {
                rel_idx = Some(i);
                rel_age = v_age;
            }
            if act_idx.is_none() || v_age < act_age {
                act_idx = Some(i);
                act_age = v_age;
            }
        }
        rel_idx.or(act_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Default)]
    struct StubVoice {
        active: bool,
        gated: bool,
        note: u8,
        age: u32,
    }

    impl PoolVoice for StubVoice {
        fn is_active(&self) -> bool {
            self.active
        }
        fn is_gated(&self) -> bool {
            self.gated
        }
        fn note(&self) -> u8 {
            self.note
        }
        fn age(&self) -> u32 {
            self.age
        }
    }

    #[test]
    fn voice_pool_retriggers_steals_and_sheds_deterministically() {
        let mut pool = VoicePool::new([StubVoice::default(); 4]);
        // Fill 3 slots under cap = 3.
        for (expected_idx, note) in [(0, 60), (1, 64), (2, 67)] {
            let alloc = pool.alloc_slot(note, 3);
            assert_eq!(alloc.index, expected_idx);
            pool.voices_mut()[alloc.index] = StubVoice {
                active: true,
                gated: true,
                note,
                age: alloc.age,
            };
        }
        // Same note retriggers slot 1 without stealing.
        let retrig = pool.alloc_slot(64, 3);
        assert_eq!(retrig.index, 1);
        pool.voices_mut()[retrig.index].age = retrig.age;

        // Release slot 2; next new note steals releasing slot 2 before older gated slot 0.
        pool.voices_mut()[2].gated = false;
        assert_eq!(pool.pick_shed_index(), Some(2));
        let stolen_rel = pool.alloc_slot(72, 3);
        assert_eq!(stolen_rel.index, 2);
        pool.voices_mut()[2] = StubVoice {
            active: true,
            gated: true,
            note: 72,
            age: stolen_rel.age,
        };

        // All gated inside cap = 3 -> steals oldest gated slot 0 (slot 1 was retriggered newer).
        assert_eq!(pool.pick_shed_index(), Some(0));
        let stolen_old = pool.alloc_slot(76, 3);
        assert_eq!(stolen_old.index, 0);
    }

    #[test]
    fn voice_pool_init_in_place_initializes_every_slot() {
        let mut slot = core::mem::MaybeUninit::<VoicePool<StubVoice, 4>>::uninit();
        // SAFETY: `slot` is valid aligned storage for `VoicePool`.
        unsafe {
            VoicePool::init_in_place(slot.as_mut_ptr(), |i| StubVoice {
                active: false,
                gated: false,
                note: 60 + i as u8,
                age: 0,
            });
            let pool = slot.assume_init();
            assert_eq!(pool.voices()[3].note, 63);
            assert!(!pool.any_active());
        }
    }
}
