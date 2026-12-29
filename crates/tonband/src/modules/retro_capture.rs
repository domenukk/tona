//! Zero-allocation circular retroactive MIDI note capture ring.
//!
//! Continuously records unrecorded live performance events across up to 32 instrument slots
//! without heap allocation. When the musician requests retroactive capture, the most recent
//! coherent phrase is extracted up to a configurable bar span, splitting at idle gaps or
//! transport clock-mode transitions.

/// Clock domain active when a retroactive event was recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RetroClockMode {
    /// Free-running idle clock while transport is stopped.
    #[default]
    Stopped,
    /// Bar-aligned transport clock while transport is playing.
    Playing,
}

/// One captured note slot inside [`RetroCapture`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetroNoteEvent {
    /// Monotonic tick in the active clock domain.
    pub tick: u32,
    /// Note duration in ticks (updated on note-off).
    pub len: u16,
    /// Instrument/track slot index.
    pub slot: u8,
    /// MIDI note number (`0..=127`).
    pub note: u8,
    /// Quantized velocity level or raw MIDI velocity byte.
    pub vel: u8,
    /// Bitmask of `FLAG_USED`, `FLAG_OPEN`, and `FLAG_PLAYING`.
    pub flags: u8,
}

impl RetroNoteEvent {
    /// Entry holds a valid captured note.
    pub const FLAG_USED: u8 = 1;
    /// Note is still held (`note_off` not yet received).
    pub const FLAG_OPEN: u8 = 2;
    /// Note was recorded while transport was playing.
    pub const FLAG_PLAYING: u8 = 4;

    /// Returns `true` when this ring entry holds an active note.
    #[inline]
    #[must_use]
    pub const fn is_used(self) -> bool {
        (self.flags & Self::FLAG_USED) != 0
    }

    /// Returns `true` when this note is still held open.
    #[inline]
    #[must_use]
    pub const fn is_open(self) -> bool {
        (self.flags & Self::FLAG_OPEN) != 0
    }

    /// Returns `true` when this note was recorded against the playing transport clock.
    #[inline]
    #[must_use]
    pub const fn from_playing(self) -> bool {
        (self.flags & Self::FLAG_PLAYING) != 0
    }
}

/// Input specification for recording a live note-on into [`RetroCapture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetroNoteOn {
    pub slot: u8,
    pub note: u8,
    pub vel: u8,
    pub tick: u32,
    pub initial_len: u16,
    /// If `true` (e.g., drums), the note closes immediately instead of tracking gate release.
    pub one_shot: bool,
    pub clock_mode: RetroClockMode,
}

/// Parameters controlling how open notes are closed on note-off or transport pause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetroCloseParams {
    pub now_tick: u32,
    pub clock_mode: RetroClockMode,
    pub min_len: u32,
    pub max_len: u32,
    pub fallback_len: u32,
}

/// Phrase boundary configuration for [`RetroCapture::extract_phrase_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetroPhraseConfig {
    /// Ticks per bar (used to compute bar-aligned phrase spans when playing).
    pub bar_ticks: u32,
    /// Maximum phrase span in ticks (e.g., `4 * bar_ticks`).
    pub max_span_ticks: u32,
    /// Maximum silent gap between adjacent notes before starting a new phrase.
    pub gap_split_ticks: u32,
    /// Optional quantization grid in ticks applied to playing-mode timestamps during boundary checks.
    pub quant_grid: Option<u32>,
}

/// Summary returned by [`RetroCapture::extract_phrase_into`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetroPhraseResult {
    /// Number of events written into the caller's output slice (in chronological order).
    pub count: usize,
    /// Earliest (optionally quantized if `from_playing`) tick of the extracted phrase.
    pub earliest_tick: u32,
    /// `true` if the phrase was recorded while transport was playing.
    pub from_playing: bool,
}

#[inline]
const fn snap_tick(tick: u32, grid: Option<u32>) -> u32 {
    match grid {
        Some(g) if g > 0 => (tick + g / 2) / g * g,
        _ => tick,
    }
}

/// Fixed-capacity, zero-heap circular retroactive note capture ring.
///
/// All-zero memory is a valid empty [`RetroCapture`] (matching [`Self::new`]), enabling direct
/// zero-initialized placement inside large embedded audio state structs.
#[derive(Debug, Clone, Copy)]
pub struct RetroCapture<const CAP: usize = 64, const SLOTS: usize = 4> {
    events: [RetroNoteEvent; CAP],
    head: usize,
    active_mask: u32,
}

impl<const CAP: usize, const SLOTS: usize> Default for RetroCapture<CAP, SLOTS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize, const SLOTS: usize> RetroCapture<CAP, SLOTS> {
    /// Creates an empty retroactive capture ring.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            events: [RetroNoteEvent {
                tick: 0,
                len: 0,
                slot: 0,
                note: 0,
                vel: 0,
                flags: 0,
            }; CAP],
            head: 0,
            active_mask: 0,
        }
    }

    /// Returns the bitmask of slots (`bit s`) that currently contain at least one captured note.
    #[inline]
    #[must_use]
    pub const fn active_slot_mask(&self) -> u32 {
        self.active_mask
    }

    /// Clears every entry across all slots.
    pub fn clear_all(&mut self) {
        self.events.fill(RetroNoteEvent::default());
        self.head = 0;
        self.active_mask = 0;
    }

    fn recompute_mask(&mut self) -> u32 {
        let mut mask = 0u32;
        for ev in &self.events {
            let s = usize::from(ev.slot);
            if ev.is_used() && s < SLOTS && s < 32 {
                mask |= 1u32 << s;
            }
        }
        self.active_mask = mask;
        mask
    }

    /// Clears all captured notes belonging to `slot` and returns the updated slot bitmask.
    pub fn clear_slot(&mut self, slot: u8) -> u32 {
        for ev in &mut self.events {
            if ev.is_used() && ev.slot == slot {
                ev.flags = 0;
            }
        }
        self.recompute_mask()
    }

    /// Records a note-on event, automatically closing any previously held instance of the same
    /// melodic note on `spec.slot`. Returns the updated active-slot bitmask.
    pub fn note_on(&mut self, spec: RetroNoteOn, close_existing: RetroCloseParams) -> u32 {
        let slot_idx = usize::from(spec.slot);
        if CAP == 0 || slot_idx >= SLOTS || slot_idx >= 32 {
            return self.active_mask;
        }
        if !spec.one_shot {
            self.note_off(spec.slot, spec.note, close_existing);
        }
        let idx = self.head % CAP;
        self.head = (idx + 1) % CAP;
        let overwritten = self.events[idx];
        let mut flags = RetroNoteEvent::FLAG_USED;
        if !spec.one_shot {
            flags |= RetroNoteEvent::FLAG_OPEN;
        }
        if spec.clock_mode == RetroClockMode::Playing {
            flags |= RetroNoteEvent::FLAG_PLAYING;
        }
        self.events[idx] = RetroNoteEvent {
            tick: spec.tick,
            len: spec.initial_len,
            slot: spec.slot,
            note: spec.note,
            vel: spec.vel,
            flags,
        };
        if overwritten.is_used() && overwritten.slot != spec.slot {
            self.recompute_mask()
        } else {
            self.active_mask |= 1u32 << slot_idx;
            self.active_mask
        }
    }

    /// Closes any currently held note matching `(slot, note)`.
    pub fn note_off(&mut self, slot: u8, note: u8, params: RetroCloseParams) {
        let playing = params.clock_mode == RetroClockMode::Playing;
        let mask = RetroNoteEvent::FLAG_USED | RetroNoteEvent::FLAG_OPEN;
        for ev in &mut self.events {
            if (ev.flags & mask) == mask && ev.slot == slot && ev.note == note {
                let same_clock = ev.from_playing() == playing && params.now_tick >= ev.tick;
                let dur = if same_clock {
                    (params.now_tick - ev.tick).clamp(params.min_len, params.max_len)
                } else {
                    params.fallback_len
                };
                ev.len = dur.min(u32::from(u16::MAX)) as u16;
                ev.flags &= !RetroNoteEvent::FLAG_OPEN;
            }
        }
    }

    /// Closes all currently held notes on `slot`.
    pub fn close_slot(&mut self, slot: u8, params: RetroCloseParams) {
        let playing = params.clock_mode == RetroClockMode::Playing;
        let mask = RetroNoteEvent::FLAG_USED | RetroNoteEvent::FLAG_OPEN;
        for ev in &mut self.events {
            if (ev.flags & mask) == mask && ev.slot == slot {
                let same_clock = ev.from_playing() == playing && params.now_tick >= ev.tick;
                let dur = if same_clock {
                    (params.now_tick - ev.tick).clamp(params.min_len, params.max_len)
                } else {
                    params.fallback_len
                };
                ev.len = dur.min(u32::from(u16::MAX)) as u16;
                ev.flags &= !RetroNoteEvent::FLAG_OPEN;
            }
        }
    }

    /// Closes all currently held notes across all slots.
    pub fn close_all(&mut self, params: RetroCloseParams) {
        for s in 0..SLOTS.min(32) {
            self.close_slot(s as u8, params);
        }
    }

    /// Extracts the most recent coherent phrase on `slot` into `out` in chronological order
    /// (earliest to latest).
    #[must_use]
    pub fn extract_phrase_into(
        &self,
        slot: u8,
        cfg: RetroPhraseConfig,
        out: &mut [RetroNoteEvent],
    ) -> RetroPhraseResult {
        if CAP == 0 || out.is_empty() || usize::from(slot) >= SLOTS {
            return RetroPhraseResult::default();
        }
        let bar = cfg.bar_ticks.max(1);
        let max_out = out.len().min(CAP);
        let mut count = 0usize;
        let mut mode_play: Option<bool> = None;
        let mut newest_tick = 0u32;
        let mut prev_tick = 0u32;

        for step in 0..CAP {
            if count >= max_out {
                break;
            }
            let idx = (self.head + CAP - 1 - step) % CAP;
            let ev = self.events[idx];
            if !ev.is_used() || ev.slot != slot {
                continue;
            }
            let ev_play = ev.from_playing();
            let t = if ev_play {
                snap_tick(ev.tick, cfg.quant_grid)
            } else {
                ev.tick
            };
            if let Some(mp) = mode_play {
                if ev_play != mp || t > prev_tick {
                    break;
                }
                let gap = prev_tick - t;
                let bar_anchor = if ev_play { (t / bar) * bar } else { t };
                let span = newest_tick.saturating_sub(bar_anchor);
                if gap > cfg.gap_split_ticks || span >= cfg.max_span_ticks {
                    break;
                }
            } else {
                mode_play = Some(ev_play);
                newest_tick = t;
            }
            prev_tick = t;
            out[count] = ev;
            count += 1;
        }
        out[..count].reverse();
        RetroPhraseResult {
            count,
            earliest_tick: prev_tick,
            from_playing: matches!(mode_play, Some(true)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BAR: u32 = 96;

    fn close_at(now_tick: u32, clock_mode: RetroClockMode) -> RetroCloseParams {
        RetroCloseParams {
            now_tick,
            clock_mode,
            min_len: 3,
            max_len: 384,
            fallback_len: 6,
        }
    }

    #[test]
    fn test_retro_capture_gap_split_and_chronological_order() {
        let mut cap = RetroCapture::<16, 4>::new();
        // Old phrase at tick 0
        cap.note_on(
            RetroNoteOn {
                slot: 1,
                note: 48,
                vel: 2,
                tick: 0,
                initial_len: 6,
                one_shot: false,
                clock_mode: RetroClockMode::Playing,
            },
            close_at(0, RetroClockMode::Playing),
        );
        cap.note_off(1, 48, close_at(12, RetroClockMode::Playing));

        // New phrase after >2-bar gap
        cap.note_on(
            RetroNoteOn {
                slot: 1,
                note: 60,
                vel: 2,
                tick: 4 * BAR,
                initial_len: 6,
                one_shot: false,
                clock_mode: RetroClockMode::Playing,
            },
            close_at(4 * BAR, RetroClockMode::Playing),
        );
        cap.note_off(1, 60, close_at(4 * BAR + 24, RetroClockMode::Playing));
        cap.note_on(
            RetroNoteOn {
                slot: 1,
                note: 64,
                vel: 3,
                tick: 4 * BAR + 24,
                initial_len: 6,
                one_shot: false,
                clock_mode: RetroClockMode::Playing,
            },
            close_at(4 * BAR + 24, RetroClockMode::Playing),
        );
        cap.note_off(1, 64, close_at(4 * BAR + 48, RetroClockMode::Playing));

        assert_eq!(cap.active_slot_mask(), 1 << 1);
        let mut out = [RetroNoteEvent::default(); 16];
        let res = cap.extract_phrase_into(
            1,
            RetroPhraseConfig {
                bar_ticks: BAR,
                max_span_ticks: 4 * BAR,
                gap_split_ticks: 2 * BAR,
                quant_grid: None,
            },
            &mut out,
        );
        assert_eq!(res.count, 2);
        assert!(res.from_playing);
        assert_eq!(res.earliest_tick, 4 * BAR);
        assert_eq!(out[0].note, 60);
        assert_eq!(out[0].len, 24);
        assert_eq!(out[1].note, 64);
        assert_eq!(out[1].len, 24);
    }

    #[test]
    fn test_retro_capture_ring_overwrite_updates_slot_mask() {
        let mut cap = RetroCapture::<4, 4>::new();
        cap.note_on(
            RetroNoteOn {
                slot: 0,
                note: 36,
                vel: 2,
                tick: 0,
                initial_len: 6,
                one_shot: true,
                clock_mode: RetroClockMode::Stopped,
            },
            close_at(0, RetroClockMode::Stopped),
        );
        assert_eq!(cap.active_slot_mask(), 0b0001);
        for i in 0..4u32 {
            cap.note_on(
                RetroNoteOn {
                    slot: 2,
                    note: 60 + i as u8,
                    vel: 2,
                    tick: i * 12,
                    initial_len: 6,
                    one_shot: true,
                    clock_mode: RetroClockMode::Stopped,
                },
                close_at(i * 12, RetroClockMode::Stopped),
            );
        }
        assert_eq!(cap.active_slot_mask(), 0b0100);
    }
}
