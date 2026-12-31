#[derive(Debug)]
pub struct MidiClockSync {
    last_tick_us: u64,
    ema_delta_us: f32,
    count: usize,
}

impl MidiClockSync {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_tick_us: 0,
            ema_delta_us: 0.0,
            count: 0,
        }
    }
}

impl Default for MidiClockSync {
    fn default() -> Self {
        Self::new()
    }
}

impl MidiClockSync {
    pub fn process_tick(&mut self, now_us: u64) -> Option<f32> {
        if self.last_tick_us != 0 {
            let delta = now_us.saturating_sub(self.last_tick_us) as u32;

            if delta < 200_000 {
                let delta_f32 = delta as f32;
                if self.count == 0 {
                    self.ema_delta_us = delta_f32;
                } else {
                    let alpha = if self.count < 12 { 0.3 } else { 0.1 };
                    self.ema_delta_us = (alpha * delta_f32) + ((1.0 - alpha) * self.ema_delta_us);
                }

                self.count += 1;
            } else {
                self.count = 0;
            }
        }
        self.last_tick_us = now_us;

        if self.count >= 2 {
            let us_per_beat = self.ema_delta_us * 24.0;
            if us_per_beat > 0.0 {
                let bpm = 60_000_000.0 / us_per_beat;
                return Some(bpm.clamp(20.0, 300.0));
            }
        }
        None
    }

    pub const fn reset_sync(&mut self) {
        self.last_tick_us = 0;
        self.count = 0;
    }
}

/// Milliseconds per minute divided by 24 PPQN (`60_000 / 24 = 2_500`), mapping a sliding
/// window of MIDI clock intervals directly to BPM: `bpm = intervals * 2500.0 / span_ms`.
const MIDI_CLOCK_MS_BPM_FACTOR: f32 = 2_500.0;

/// Sliding-window 24-PPQN MIDI clock tempo estimator for millisecond-resolution hardware clocks.
///
/// Averages clock intervals over up to `WINDOW` ticks (typically `24`, one quarter note) so
/// 1 ms USB/timer quantization jitter cancels out to sub-0.1 BPM stability with zero heap usage.
#[derive(Debug, Clone)]
pub struct MidiClockWindow<const WINDOW: usize> {
    ring: [u32; WINDOW],
    idx: usize,
    count: u32,
    last_ms: u32,
    timeout_ms: u32,
    min_ticks_for_lock: u32,
    min_bpm: f32,
    max_bpm: f32,
}

impl<const WINDOW: usize> MidiClockWindow<WINDOW> {
    /// Creates a new sliding-window 24-PPQN clock tracker.
    #[must_use]
    pub const fn new(timeout_ms: u32, min_ticks_for_lock: u32, min_bpm: f32, max_bpm: f32) -> Self {
        Self {
            ring: [0; WINDOW],
            idx: 0,
            count: 0,
            last_ms: 0,
            timeout_ms,
            min_ticks_for_lock,
            min_bpm,
            max_bpm,
        }
    }

    /// Number of consecutive ticks received since the last timeout or reset.
    #[inline]
    #[must_use]
    pub const fn tick_count(&self) -> u32 {
        self.count
    }

    /// Resets all sliding-window history.
    #[inline]
    pub const fn reset(&mut self) {
        self.ring = [0; WINDOW];
        self.idx = 0;
        self.count = 0;
        self.last_ms = 0;
    }

    /// Records one `0xF8` MIDI clock tick at millisecond timestamp `now_ms` and returns the
    /// estimated BPM when locked and within `[min_bpm, max_bpm]`.
    pub fn process_tick_ms(&mut self, now_ms: u32) -> Option<f32> {
        if WINDOW == 0 {
            return None;
        }
        if self.last_ms != 0 && now_ms.wrapping_sub(self.last_ms) > self.timeout_ms {
            self.count = 0;
            self.idx = 0;
        }
        self.last_ms = now_ms.max(1);
        let idx = self.idx;
        let prev = self.ring[idx];
        self.ring[idx] = now_ms;
        self.idx = (idx + 1) % WINDOW;
        self.count = self.count.saturating_add(1);

        let (span_ms, intervals) = if self.count > WINDOW as u32 {
            (now_ms.wrapping_sub(prev), WINDOW as u32)
        } else if self.count >= self.min_ticks_for_lock {
            let first = self.ring[0];
            (now_ms.wrapping_sub(first), self.count - 1)
        } else {
            return None;
        };

        if span_ms == 0 || intervals == 0 {
            return None;
        }
        let bpm = (intervals as f32 * MIDI_CLOCK_MS_BPM_FACTOR) / span_ms as f32;
        if (self.min_bpm..=self.max_bpm).contains(&bpm) {
            Some(bpm)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_clock_window_locks_at_120_bpm_and_resets_after_timeout() {
        let mut clk = MidiClockWindow::<24>::new(1_500, 6, 30.0, 240.0);
        let mut locked = None;
        // 120 BPM = 24 ticks / 500 ms -> ~20.833 ms per tick.
        for i in 0..30u32 {
            let ts = (i * 500) / 24;
            let res = clk.process_tick_ms(ts);
            if i >= 5 {
                locked = res;
            }
        }
        let bpm = locked.expect("expected clock lock at 120 BPM");
        assert!((bpm - 120.0).abs() < 1.0, "expected ~120 BPM, got {bpm}");

        // Gap exceeding timeout clears lock until enough fresh ticks arrive.
        assert!(clk.process_tick_ms(10_000).is_none());
        assert_eq!(clk.tick_count(), 1);
    }
}
