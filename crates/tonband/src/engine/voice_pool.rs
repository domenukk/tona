//! Fixed-capacity, zero-allocation polyphonic voice pool for embedded and real-time synths.
//!
//! Centralizes the canonical voice allocation & stealing policy shared across polyphonic
//! instruments without heap allocations, `Vec`, or dynamic dispatch:
//! 1. Same-note retrigger on an already-active voice within `0..cap`.
//! 2. Inactive voice that has rested longest (smallest `age`).
//! 3. Releasing voice (`is_active() && !is_gated()`) with smallest `age`.
//! 4. Active gated voice with smallest `age`.

use crate::events::MidiNote;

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

/// Entry stored inside a fixed-capacity monophonic last-note-priority [`NoteStack`].
pub trait StackNote: Copy {
    /// Strongly typed note identifier used for deduplication and removal.
    type Key: Copy + PartialEq;

    /// Returns the note identifier identifying this entry.
    fn note(self) -> Self::Key;
}

impl StackNote for u8 {
    type Key = Self;

    #[inline(always)]
    fn note(self) -> Self::Key {
        self
    }
}

impl StackNote for MidiNote {
    type Key = Self;

    #[inline(always)]
    fn note(self) -> Self::Key {
        self
    }
}

/// Raw `u8` MIDI note paired with velocity for legacy monophonic held-note stacks.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HeldNote {
    pub note: u8,
    pub velocity: f32,
}

impl StackNote for HeldNote {
    type Key = u8;

    #[inline(always)]
    fn note(self) -> Self::Key {
        self.note
    }
}

/// Strongly typed [`MidiNote`] paired with velocity for monophonic held-note stacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldMidiNote {
    pub note: MidiNote,
    pub velocity: f32,
}

impl HeldMidiNote {
    /// Unread fill value for [`NoteStack::new`] initialization.
    pub const EMPTY: Self = Self {
        note: MidiNote::MIN,
        velocity: 0.0,
    };

    /// Creates a held note entry for `note` and `velocity`.
    #[inline(always)]
    #[must_use]
    pub const fn new(note: MidiNote, velocity: f32) -> Self {
        Self { note, velocity }
    }
}

impl StackNote for HeldMidiNote {
    type Key = MidiNote;

    #[inline(always)]
    fn note(self) -> Self::Key {
        self.note
    }
}

/// Fixed-capacity `no_std` last-note-priority stack for monophonic and legato synths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoteStack<T: StackNote, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: StackNote, const N: usize> NoteStack<T, N> {
    /// Creates an empty stack backed by `fill` sentinel values.
    #[inline]
    #[must_use]
    pub const fn new(fill: T) -> Self {
        Self {
            items: [fill; N],
            len: 0,
        }
    }

    /// Number of currently held notes in the stack.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no notes are held.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the most recently pressed held note, if any.
    #[inline]
    #[must_use]
    pub const fn top(&self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            Some(self.items[self.len - 1])
        }
    }

    /// Clears all held notes from the stack.
    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Removes `note` if present while preserving press order of remaining notes.
    #[inline]
    pub fn remove(&mut self, note: T::Key) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.items[i].note() == note {
                let mut j = i;
                while j + 1 < self.len {
                    self.items[j] = self.items[j + 1];
                    j += 1;
                }
                self.len -= 1;
                return true;
            }
            i += 1;
        }
        false
    }

    /// Pushes `entry` to the top of the stack (moving any existing duplicate to the top
    /// and evicting the oldest entry if the stack is full).
    #[inline]
    pub fn push(&mut self, entry: T) {
        if N == 0 {
            return;
        }
        let _removed = self.remove(entry.note());
        if self.len == N {
            let mut j = 0;
            while j + 1 < N {
                self.items[j] = self.items[j + 1];
                j += 1;
            }
            self.len -= 1;
        }
        self.items[self.len] = entry;
        self.len += 1;
    }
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

    /// Zero-initializes a [`VoicePool`] directly at `dst` and runs `init_voice` on each slot
    /// without staging `[V; N]` on the stack (ideal for large voice buffers on MCUs).
    ///
    /// # Safety
    /// `dst` must point to valid, writable, properly aligned memory for `Self`, and an all-zero
    /// bit pattern must be valid for `V` prior to `init_voice` running.
    #[inline]
    pub unsafe fn init_in_place_zeroed(dst: *mut Self, mut init_voice: impl FnMut(usize, &mut V)) {
        // SAFETY: Caller guarantees `dst` is valid writable storage and all-zero is valid for `V`.
        unsafe {
            let vp = core::ptr::addr_of_mut!((*dst).voices).cast::<V>();
            core::ptr::write_bytes(vp, 0, N);
            for i in 0..N {
                init_voice(i, &mut *vp.add(i));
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
        self.pick_victim_excluding(None)
    }

    /// Selects the oldest active voice (preferring releasing over gated), optionally skipping
    /// `exclude` (such as a slot currently being allocated).
    #[inline]
    #[must_use]
    pub fn pick_victim_excluding(&self, exclude: Option<usize>) -> Option<usize> {
        let mut rel_idx: Option<usize> = None;
        let mut rel_age = u32::MAX;
        let mut act_idx: Option<usize> = None;
        let mut act_age = u32::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if exclude == Some(i) || !v.is_active() {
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

    /// Silences oldest active voices other than `keep_index` until `used_cost + want_cost <= budget`
    /// or fewer than `min_others` other active voices remain.
    #[inline]
    pub fn evict_for_budget(
        &mut self,
        keep_index: usize,
        want_cost: u32,
        budget: u32,
        min_others: usize,
        mut cost_of: impl FnMut(&V) -> u32,
        mut silence: impl FnMut(&mut V),
    ) {
        loop {
            let mut used = 0u32;
            let mut others = 0usize;
            for (i, v) in self.voices.iter().enumerate() {
                if i != keep_index && v.is_active() {
                    used = used.saturating_add(cost_of(v));
                    others += 1;
                }
            }
            if used.saturating_add(want_cost) <= budget || others < min_others {
                break;
            }
            let Some(victim) = self.pick_victim_excluding(Some(keep_index)) else {
                break;
            };
            silence(&mut self.voices[victim]);
        }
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

    #[test]
    fn note_stack_preserves_last_note_priority_and_budget_eviction() {
        let mut stack = NoteStack::<HeldNote, 3>::new(HeldNote::default());
        assert!(stack.is_empty());
        stack.push(HeldNote {
            note: 60,
            velocity: 0.7,
        });
        stack.push(HeldNote {
            note: 64,
            velocity: 0.8,
        });
        stack.push(HeldNote {
            note: 67,
            velocity: 0.9,
        });
        stack.push(HeldNote {
            note: 72,
            velocity: 1.0,
        });
        assert_eq!(stack.len(), 3);
        assert_eq!(stack.top().map(StackNote::note), Some(72));
        assert!(stack.remove(72));
        assert_eq!(stack.top().map(StackNote::note), Some(67));
        // Duplicate push promotes note 64 above 67 without growing length.
        stack.push(HeldNote {
            note: 64,
            velocity: 0.5,
        });
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.top().map(StackNote::note), Some(64));

        let mut pool = VoicePool::new([StubVoice::default(); 4]);
        for i in 0..3 {
            let a = pool.alloc_slot(60 + i as u8, 4);
            pool.voices_mut()[a.index] = StubVoice {
                active: true,
                gated: i != 1,
                note: 60 + i as u8,
                age: a.age,
            };
        }
        // Budget 300 with 100 cost/voice and want=100 must evict releasing voice 1 first,
        // leaving voices 0 and 2 (200 + 100 <= 300).
        pool.evict_for_budget(
            3,
            100,
            300,
            1,
            |_| 100,
            |v| {
                v.active = false;
                v.gated = false;
            },
        );
        assert!(!pool.voices()[1].active);
        assert!(pool.voices()[0].active && pool.voices()[2].active);
    }

    #[test]
    fn midi_note_is_zero_cost_and_niche_optimized_in_note_stack() {
        assert_eq!(core::mem::size_of::<MidiNote>(), 1);
        assert_eq!(core::mem::size_of::<Option<MidiNote>>(), 1);
        assert_eq!(MidiNote::MIN.as_u8(), 0);
        assert_eq!(MidiNote::MAX.as_u8(), 127);
        assert_eq!(MidiNote::C3.as_u8(), 48);
        assert_eq!(MidiNote::C4.as_u8(), 60);
        assert_eq!(MidiNote::A4.as_u8(), 69);
        assert_eq!(MidiNote::try_new(127), Some(MidiNote::MAX));
        assert_eq!(MidiNote::try_new(128), None);
        assert_eq!(MidiNote::new_clamped(250), MidiNote::MAX);
        assert_eq!(MidiNote::from_u7(0x80 | MidiNote::C4.as_u8()), MidiNote::C4);
        assert!(MidiNote::C3 < MidiNote::C4 && MidiNote::C4 < MidiNote::A4);

        assert_eq!(MidiNote::encode_option(None), 0);
        assert_eq!(MidiNote::decode_option(0), None);
        assert_eq!(MidiNote::decode_option(129), None);
        for raw in 0..=MidiNote::MAX_RAW {
            let note = MidiNote::try_new(raw).expect("valid 7-bit note");
            assert_eq!(note.as_u8(), raw);
            let encoded = MidiNote::encode_option(Some(note));
            assert_eq!(MidiNote::decode_option(encoded), Some(note));
        }

        let mut stack = NoteStack::<HeldMidiNote, 3>::new(HeldMidiNote::EMPTY);
        stack.push(HeldMidiNote::new(MidiNote::C3, 0.7));
        stack.push(HeldMidiNote::new(MidiNote::C4, 0.9));
        stack.push(HeldMidiNote::new(MidiNote::A4, 1.0));
        assert_eq!(stack.top(), Some(HeldMidiNote::new(MidiNote::A4, 1.0)));
        assert!(!stack.remove(MidiNote::MIN));
        assert!(stack.remove(MidiNote::A4));
        assert_eq!(stack.top().map(StackNote::note), Some(MidiNote::C4));
    }
}
