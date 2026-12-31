//! Dynamic Low Frequency Oscillator (LFO) Modulation Generator.
//!
//! Provides syncable, poly-waveform modulation with DAW metric subdivision sync,
//! free-running Hz modes, and phase re-triggering.

use core::fmt::Debug;

use serde::{Deserialize, Serialize};

use crate::fast_math::{fmod_pos_f32, trig::fast_sin_norm};

/// LFO periodic waveform shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum LfoWaveform {
    /// Pure sinusoidal modulation.
    #[default]
    Sine = 0,
    /// Linear ramp triangle.
    Triangle = 1,
    /// Ascending sawtooth.
    SawUp = 2,
    /// Descending sawtooth.
    SawDown = 3,
    /// Bipolar square wave.
    Square = 4,
    /// Stepped random sample and hold.
    SampleAndHold = 5,
    /// Smooth exponential decay (`+1.0 -> -1.0`), ideal for pump/sidechain or one-shot envelopes.
    ExpDecay = 6,
}

impl LfoWaveform {
    /// All waveform variants in discriminant order.
    pub const ALL: [Self; 7] = [
        Self::Sine,
        Self::Triangle,
        Self::SawUp,
        Self::SawDown,
        Self::Square,
        Self::SampleAndHold,
        Self::ExpDecay,
    ];

    /// Converts a raw index into a waveform (defaults to [`Self::Sine`]).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Triangle,
            2 => Self::SawUp,
            3 => Self::SawDown,
            4 => Self::Square,
            5 => Self::SampleAndHold,
            6 => Self::ExpDecay,
            _ => Self::Sine,
        }
    }

    /// Evaluates `waveform` at normalized phase `phase` in `[0.0, 1.0)` (pure `f32`, `0` soft-float).
    #[inline]
    #[must_use]
    pub fn sample_at(self, phase: f32, sh_val: f32) -> f32 {
        self.sample_at_with(phase, sh_val, fast_sin_norm)
    }

    /// Evaluates `waveform` at normalized phase `phase` in `[0.0, 1.0)` using a caller-supplied
    /// normalized sine function `sin_norm(0..1)` (allowing SRAM-resident LUTs on bare-metal MCUs).
    #[inline]
    #[must_use]
    pub fn sample_at_with<S: Fn(f32) -> f32>(self, phase: f32, sh_val: f32, sin_norm: S) -> f32 {
        match self {
            Self::Sine => sin_norm(phase),
            Self::Triangle => {
                if phase < 0.5 {
                    4.0 * phase - 1.0
                } else {
                    3.0 - 4.0 * phase
                }
            }
            Self::SawUp => 2.0 * phase - 1.0,
            Self::SawDown => 1.0 - 2.0 * phase,
            Self::Square => {
                if phase < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            Self::SampleAndHold => sh_val,
            Self::ExpDecay => {
                let inv = (1.0 - phase).clamp(0.0, 1.0);
                let curve = inv * inv * inv;
                2.0 * curve - 1.0
            }
        }
    }
}

/// How an [`LfoModulator`] resets or stops its cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum LfoTrigMode {
    /// Runs continuously without resetting.
    #[default]
    Free = 0,
    /// Resets phase to 0 on bar boundaries.
    Sync = 1,
    /// Resets phase to 0 on every note trigger.
    Note = 2,
    /// Runs one cycle on each note trigger, then holds its resting end value (`-1.0`).
    OneShot = 3,
}

impl LfoTrigMode {
    /// All trigger modes in discriminant order.
    pub const ALL: [Self; 4] = [Self::Free, Self::Sync, Self::Note, Self::OneShot];

    /// Converts a raw index into a trigger mode (defaults to [`Self::Free`]).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Sync,
            2 => Self::Note,
            3 => Self::OneShot,
            _ => Self::Free,
        }
    }
}

/// DAW musical beat sync subdivisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SyncSubdivision {
    ThirtySecond = 0,
    Sixteenth = 1,
    Eighth = 2,
    Quarter = 3,
    Half = 4,
    OneBar = 5,
    TwoBars = 6,
    FourBars = 7,
    EightBars = 8,
    SixteenthTriplet = 9,
    EighthTriplet = 10,
}

/// Default time-signature numerator (`4/4`).
const DEFAULT_TIME_SIG_NUMERATOR: u16 = 4;
/// Default time-signature denominator (`4/4`).
const DEFAULT_TIME_SIG_DENOMINATOR: u16 = 4;
/// Quarter notes per whole note used to convert denominator to beat units.
const QUARTER_NOTES_PER_WHOLE_F64: f64 = 4.0;
/// Quarter notes per whole note in `f32` (`0` soft-float).
const QUARTER_NOTES_PER_WHOLE_F32: f32 = 4.0;

impl SyncSubdivision {
    /// Converts subdivision to length in quarter-note beats using a `4/4` time signature.
    #[must_use]
    pub const fn to_beats(self) -> f64 {
        self.to_beats_with_time_sig(DEFAULT_TIME_SIG_NUMERATOR, DEFAULT_TIME_SIG_DENOMINATOR)
    }

    /// Converts subdivision to length in quarter-note beats respecting `numerator/denominator`.
    ///
    /// Bar-based subdivisions (`OneBar`..`EightBars`) scale by `numerator * 4.0 / denominator`
    /// so `OneBar` equals `3.0` beats in `3/4`, `5.0` beats in `5/4`, and `3.5` beats in `7/8`.
    #[must_use]
    pub const fn to_beats_with_time_sig(self, numerator: u16, denominator: u16) -> f64 {
        let num = if numerator == 0 {
            DEFAULT_TIME_SIG_NUMERATOR
        } else {
            numerator
        } as f64;
        let den = if denominator == 0 {
            DEFAULT_TIME_SIG_DENOMINATOR
        } else {
            denominator
        } as f64;
        let bar_beats = num * QUARTER_NOTES_PER_WHOLE_F64 / den;
        match self {
            Self::ThirtySecond => 0.125,
            Self::Sixteenth => 0.25,
            Self::Eighth => 0.5,
            Self::Quarter => 1.0,
            Self::Half => 2.0,
            Self::OneBar => bar_beats,
            Self::TwoBars => bar_beats * 2.0,
            Self::FourBars => bar_beats * 4.0,
            Self::EightBars => bar_beats * 8.0,
            Self::SixteenthTriplet => 1.0 / 6.0,
            Self::EighthTriplet => 1.0 / 3.0,
        }
    }

    /// Converts subdivision to length in quarter-note beats as `f32` (`0` soft-float).
    #[must_use]
    pub const fn to_beats_f32(self) -> f32 {
        self.to_beats_f32_with_time_sig(DEFAULT_TIME_SIG_NUMERATOR, DEFAULT_TIME_SIG_DENOMINATOR)
    }

    /// Converts subdivision to length in quarter-note beats as `f32` respecting `numerator/denominator`.
    #[must_use]
    pub const fn to_beats_f32_with_time_sig(self, numerator: u16, denominator: u16) -> f32 {
        let num = if numerator == 0 {
            DEFAULT_TIME_SIG_NUMERATOR
        } else {
            numerator
        } as f32;
        let den = if denominator == 0 {
            DEFAULT_TIME_SIG_DENOMINATOR
        } else {
            denominator
        } as f32;
        let bar_beats = num * QUARTER_NOTES_PER_WHOLE_F32 / den;
        match self {
            Self::ThirtySecond => 0.125,
            Self::Sixteenth => 0.25,
            Self::Eighth => 0.5,
            Self::Quarter => 1.0,
            Self::Half => 2.0,
            Self::OneBar => bar_beats,
            Self::TwoBars => bar_beats * 2.0,
            Self::FourBars => bar_beats * 4.0,
            Self::EightBars => bar_beats * 8.0,
            Self::SixteenthTriplet => 1.0 / 6.0,
            Self::EighthTriplet => 1.0 / 3.0,
        }
    }
}

/// Low Frequency Oscillator state and generator.
#[derive(Debug, Clone)]
pub struct LfoModulator {
    pub waveform: LfoWaveform,
    pub is_synced: bool,
    pub sync_rate: SyncSubdivision,
    pub free_frequency_hz: f32,
    pub trig_mode: LfoTrigMode,
    pub phase: f32, // [0.0, 1.0)
    pub current_output: f32,
    sample_and_hold_val: f32,
    rng_state: u64,
    one_shot_done: bool,
}

impl Default for LfoModulator {
    fn default() -> Self {
        Self::new_const()
    }
}

impl LfoModulator {
    /// Const constructor for static or fixed-array initialization without heap allocation.
    #[must_use]
    pub const fn new_const() -> Self {
        Self {
            waveform: LfoWaveform::Sine,
            is_synced: true,
            sync_rate: SyncSubdivision::Quarter,
            free_frequency_hz: 2.0,
            trig_mode: LfoTrigMode::Free,
            phase: 0.0,
            current_output: 0.0,
            sample_and_hold_val: 0.0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            one_shot_done: false,
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets LFO phase to 0.0 on note-on trigger (and arms [`LfoTrigMode::OneShot`]).
    pub fn retrigger(&mut self) {
        self.retrigger_with_sin(fast_sin_norm);
    }

    /// Resets LFO phase to 0.0 using a caller-supplied normalized sine `sin_norm(0..1)`.
    pub fn retrigger_with_sin<S: Fn(f32) -> f32>(&mut self, sin_norm: S) {
        self.phase = 0.0;
        self.one_shot_done = false;
        self.sample_and_hold_val = self.next_random();
        self.current_output = self
            .waveform
            .sample_at_with(0.0, self.sample_and_hold_val, sin_norm);
    }

    /// Resets phase when [`Self::trig_mode`] is [`LfoTrigMode::Sync`].
    pub fn sync_to_bar(&mut self) {
        self.sync_to_bar_with_sin(fast_sin_norm);
    }

    /// Resets phase on bar boundaries using a caller-supplied normalized sine `sin_norm(0..1)`.
    pub fn sync_to_bar_with_sin<S: Fn(f32) -> f32>(&mut self, sin_norm: S) {
        if self.trig_mode == LfoTrigMode::Sync {
            self.retrigger_with_sin(sin_norm);
        }
    }

    /// Retriggers phase when [`Self::trig_mode`] is [`LfoTrigMode::Note`] or [`LfoTrigMode::OneShot`].
    pub fn on_note_trigger(&mut self) {
        self.on_note_trigger_with_sin(fast_sin_norm);
    }

    /// Retriggers phase on note events using a caller-supplied normalized sine `sin_norm(0..1)`.
    pub fn on_note_trigger_with_sin<S: Fn(f32) -> f32>(&mut self, sin_norm: S) {
        if matches!(self.trig_mode, LfoTrigMode::Note | LfoTrigMode::OneShot) {
            self.retrigger_with_sin(sin_norm);
        }
    }

    /// Advances the LFO phase by one audio sample and returns the current output in `[-1.0, 1.0]`.
    pub fn advance_sample(&mut self, sample_rate: f32, bpm: f64) -> f32 {
        self.advance_sample_f32(sample_rate, crate::fast_math::f64_to_f32_soft_free(bpm))
    }

    /// Pure-`f32` sample advance (`0` soft-float calls on Cortex-M33) assuming `4/4`.
    pub fn advance_sample_f32(&mut self, sample_rate: f32, bpm: f32) -> f32 {
        self.advance_sample_f32_with_time_sig(
            sample_rate,
            bpm,
            DEFAULT_TIME_SIG_NUMERATOR,
            DEFAULT_TIME_SIG_DENOMINATOR,
        )
    }

    /// Pure-`f32` sample advance respecting the active `numerator/denominator` time signature.
    pub fn advance_sample_f32_with_time_sig(
        &mut self,
        sample_rate: f32,
        bpm: f32,
        numerator: u16,
        denominator: u16,
    ) -> f32 {
        self.advance_block_f32_with_time_sig(1, sample_rate, bpm, numerator, denominator)
    }

    /// Pure-`f32` block advance (`0` soft-float, `0` `fmodf`) respecting `numerator/denominator`.
    pub fn advance_block_f32_with_time_sig(
        &mut self,
        block_frames: u16,
        sample_rate: f32,
        bpm: f32,
        numerator: u16,
        denominator: u16,
    ) -> f32 {
        self.advance_block_f32_with_time_sig_and_sin(
            block_frames,
            sample_rate,
            bpm,
            numerator,
            denominator,
            fast_sin_norm,
        )
    }

    /// Pure-`f32` block advance (`0` soft-float, `0` `fmodf`, `0` XIP Flash LUT reads) using a
    /// caller-supplied normalized sine function `sin_norm(0..1)`.
    pub fn advance_block_f32_with_time_sig_and_sin<S: Fn(f32) -> f32>(
        &mut self,
        block_frames: u16,
        sample_rate: f32,
        bpm: f32,
        numerator: u16,
        denominator: u16,
        sin_norm: S,
    ) -> f32 {
        const SECONDS_PER_MINUTE_F32: f32 = 60.0;
        if self.trig_mode == LfoTrigMode::OneShot && self.one_shot_done {
            self.current_output = 0.0;
            return self.current_output;
        }
        let freq = if self.is_synced {
            let beats_per_cycle = self
                .sync_rate
                .to_beats_f32_with_time_sig(numerator, denominator);
            (bpm / SECONDS_PER_MINUTE_F32) / beats_per_cycle
        } else {
            self.free_frequency_hz
        };

        let phase_inc = (freq * f32::from(block_frames) / sample_rate.max(1.0)).max(0.0);
        let next = self.phase + phase_inc;
        if next >= 1.0 {
            if self.trig_mode == LfoTrigMode::OneShot {
                self.phase = 0.0;
                self.one_shot_done = true;
                self.current_output = 0.0;
                return self.current_output;
            }
            self.phase = fmod_pos_f32(next, 1.0);
            self.sample_and_hold_val = self.next_random();
        } else {
            self.phase = next;
        }

        self.current_output =
            self.waveform
                .sample_at_with(self.phase, self.sample_and_hold_val, sin_norm);
        self.current_output
    }

    fn next_random(&mut self) -> f32 {
        const INV_U32_MAX: f32 = 1.0 / (u32::MAX as f32);
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        let normalized = (self.rng_state as u32) as f32 * INV_U32_MAX;
        normalized * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lfo_sine_waveform_generation() {
        let mut lfo = LfoModulator::new();
        lfo.is_synced = false;
        lfo.free_frequency_hz = 100.0;
        lfo.waveform = LfoWaveform::Sine;
        lfo.retrigger();

        let sample_rate = 1000.0;
        let mut min_val = 1.0f32;
        let mut max_val = -1.0f32;

        for _ in 0..10 {
            let val = lfo.advance_sample(sample_rate, 120.0);
            min_val = min_val.min(val);
            max_val = max_val.max(val);
        }

        assert!(min_val >= -1.0);
        assert!(max_val <= 1.0);
    }

    #[test]
    fn test_lfo_custom_quarter_lut_sine_and_sh() {
        use crate::fast_math::trig::{QUARTER_WAVE_SIN_LUT, sin_quarter_lut};

        let mut a = LfoModulator::new();
        let mut b = LfoModulator::new();
        a.waveform = LfoWaveform::Sine;
        b.waveform = LfoWaveform::Sine;
        a.sync_rate = SyncSubdivision::Quarter;
        b.sync_rate = SyncSubdivision::Quarter;

        for _ in 0..32 {
            let va = a.advance_block_f32_with_time_sig(128, 48_000.0, 120.0, 4, 4);
            let vb = b.advance_block_f32_with_time_sig_and_sin(128, 48_000.0, 120.0, 4, 4, |p| {
                sin_quarter_lut(&QUARTER_WAVE_SIN_LUT, p)
            });
            assert!((va - vb).abs() < 1e-6, "va={va} vs vb={vb}");
        }

        let mut sh = LfoModulator::new();
        sh.waveform = LfoWaveform::SampleAndHold;
        sh.is_synced = false;
        sh.free_frequency_hz = 250.0;
        for _ in 0..16 {
            let v = sh.advance_block_f32_with_time_sig_and_sin(128, 48_000.0, 120.0, 4, 4, |p| {
                sin_quarter_lut(&QUARTER_WAVE_SIN_LUT, p)
            });
            assert!((-1.0..=1.0).contains(&v), "S&H out of range: {v}");
        }
    }
}
