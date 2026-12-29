//! Zero-allocation 6-operator FM voice engine with 32 classic algorithms, 4-rate/4-level
//! log-domain envelopes, keyboard rate/level scaling, and direct `.syx` voice conversion.
//!
//! Operates in pure `no_std` with 32-bit phase accumulators and a `16`-frame control rate.
//! Callers on desktop/host can use [`SixOpVoiceState::render`] directly, while bare-metal MCUs
//! can pass an SRAM-resident sine lookup table through [`SixOpVoiceState::render_with_sin`].

pub use super::syx::{SIX_OP_COUNT, SixOpOperator, SixOpVoice};
use crate::fast_math::{exp::fast_exp2, trig::fast_sin_u32};

/// Control-rate sub-block length used for per-operator envelope stepping and gain ramping.
pub const SIX_OP_SUB_BLOCK: usize = 16;

const TWO_POW_32: f32 = 4_294_967_296.0;
const PHASE_DEV_SCALE: f32 = 16_777_216.0;
/// Full-level modulator phase excursion in cycles (`4 * pi` radians modulation index).
const MOD_CYCLES: f32 = 2.0;
/// Maximum feedback phase excursion at level 7 in cycles (halving per integer step down).
const FB_CYCLES: f32 = 0.25;
/// Attenuation per integer level step in octaves (`0.75 dB` = `1/8` octave per step).
const STEP_OCTAVE: f32 = 0.125;
const MAX_LEVEL_STEPS: f32 = 99.0;
const EG_RATE_DECADE_DIV: f32 = 1.0 / 6.8;
const EG_FASTEST_SECONDS: f32 = 0.001;
const MIN_KEY_MIDI: i32 = 21;
const RATE_SCALE_SLOPE: f32 = 0.06 / 6.8;
const KLS_GROUP_DIV: f32 = 1.0 / 3.0;
const KLS_LIN_SCALE: f32 = 0.08;
const KLS_EXP_SLOPE: f32 = 0.2;
const KLS_EXP_SCALE: f32 = 0.032;
const MAX_OP_FREQ_HZ: f32 = 20_000.0;
const SOUNDING_AMP_FLOOR: f32 = 1.0e-4;
const VOICE_BASE_GAIN: f32 = 0.3;
const AM_MAX_STEPS: f32 = 40.0;
const EG_STAGE_DONE: u8 = 5;
const EG_STAGE_RELEASE: u8 = 4;
const HALF_SCALE: f32 = 0.5;
const A4_HZ: f32 = 440.0;
const A4_MIDI: f32 = 69.0;
const INV_SEMITONES_PER_OCTAVE: f32 = 1.0 / 12.0;

const FIXED_FREQ_DECADES: [f32; 4] = [1.0, 10.0, 100.0, 1_000.0];
const FIXED_FINE_OCTAVES: f32 = 3.288 / 99.0;
const RATIO_FINE_STEP: f32 = 0.01;
const DETUNE_CENTS_PER_STEP: f32 = 1.2 / 1_200.0;
const AMS_WEIGHTS: [f32; 4] = [0.0, 0.3, 0.6, 1.0];
const PMS_SEMITONES: [f32; 8] = [0.0, 0.1, 0.2, 0.35, 0.6, 1.0, 2.4, 6.0];

/// Feedback routing for a 6-operator algorithm (`src` operator output feeds into `dst` phase).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SixOpFeedback {
    /// Zero-based source operator index (`0..6`).
    pub src: u8,
    /// Zero-based destination operator index (`0..6`).
    pub dst: u8,
}

/// Complete modulation topology for one of the 32 classic 6-operator FM algorithms.
///
/// Operators are 0-based (`OP1 = 0 .. OP6 = 5`). Every forward modulator has a strictly higher
/// index than the operator it modulates, so evaluating `OP6` down to `OP1` resolves all
/// feed-forward inputs without buffering extra latency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SixOpAlgorithm {
    /// Bitmask of operators modulating each operator `k` (`bit j` means `OP(j+1) -> OP(k+1)`).
    pub mods: [u8; SIX_OP_COUNT],
    /// Bitmask of carrier operators summed into the voice output.
    pub carriers: u8,
    /// Feedback loop source and destination (equal for self-feedback; distinct for cross-op loops).
    pub fb: SixOpFeedback,
}

const fn make_alg(
    mods: [&[u8]; SIX_OP_COUNT],
    carriers: &[u8],
    fb_src_1: u8,
    fb_dst_1: u8,
) -> SixOpAlgorithm {
    let mut m = [0u8; SIX_OP_COUNT];
    let mut k = 0;
    while k < SIX_OP_COUNT {
        let mut j = 0;
        while j < mods[k].len() {
            m[k] |= 1 << (mods[k][j] - 1);
            j += 1;
        }
        k += 1;
    }
    let mut c = 0u8;
    let mut j = 0;
    while j < carriers.len() {
        c |= 1 << (carriers[j] - 1);
        j += 1;
    }
    SixOpAlgorithm {
        mods: m,
        carriers: c,
        fb: SixOpFeedback {
            src: fb_src_1 - 1,
            dst: fb_dst_1 - 1,
        },
    }
}

const NO_MODS: &[u8] = &[];

/// The 32 classic 6-operator FM routing algorithms (indexed `0..32` for algorithms `1..=32`).
pub const SIX_OP_ALGORITHMS: [SixOpAlgorithm; 32] = [
    /*  1 */ make_alg([&[2], NO_MODS, &[4], &[5], &[6], NO_MODS], &[1, 3], 6, 6),
    /*  2 */ make_alg([&[2], NO_MODS, &[4], &[5], &[6], NO_MODS], &[1, 3], 2, 2),
    /*  3 */ make_alg([&[2], &[3], NO_MODS, &[5], &[6], NO_MODS], &[1, 4], 6, 6),
    /*  4 */ make_alg([&[2], &[3], NO_MODS, &[5], &[6], NO_MODS], &[1, 4], 4, 6),
    /*  5 */
    make_alg(
        [&[2], NO_MODS, &[4], NO_MODS, &[6], NO_MODS],
        &[1, 3, 5],
        6,
        6,
    ),
    /*  6 */
    make_alg(
        [&[2], NO_MODS, &[4], NO_MODS, &[6], NO_MODS],
        &[1, 3, 5],
        5,
        6,
    ),
    /*  7 */
    make_alg(
        [&[2], NO_MODS, &[4, 5], NO_MODS, &[6], NO_MODS],
        &[1, 3],
        6,
        6,
    ),
    /*  8 */
    make_alg(
        [&[2], NO_MODS, &[4, 5], NO_MODS, &[6], NO_MODS],
        &[1, 3],
        4,
        4,
    ),
    /*  9 */
    make_alg(
        [&[2], NO_MODS, &[4, 5], NO_MODS, &[6], NO_MODS],
        &[1, 3],
        2,
        2,
    ),
    /* 10 */
    make_alg(
        [&[2], &[3], NO_MODS, &[5, 6], NO_MODS, NO_MODS],
        &[1, 4],
        3,
        3,
    ),
    /* 11 */
    make_alg(
        [&[2], &[3], NO_MODS, &[5, 6], NO_MODS, NO_MODS],
        &[1, 4],
        6,
        6,
    ),
    /* 12 */
    make_alg(
        [&[2], NO_MODS, &[4, 5, 6], NO_MODS, NO_MODS, NO_MODS],
        &[1, 3],
        2,
        2,
    ),
    /* 13 */
    make_alg(
        [&[2], NO_MODS, &[4, 5, 6], NO_MODS, NO_MODS, NO_MODS],
        &[1, 3],
        6,
        6,
    ),
    /* 14 */
    make_alg(
        [&[2], NO_MODS, &[4], &[5, 6], NO_MODS, NO_MODS],
        &[1, 3],
        6,
        6,
    ),
    /* 15 */
    make_alg(
        [&[2], NO_MODS, &[4], &[5, 6], NO_MODS, NO_MODS],
        &[1, 3],
        2,
        2,
    ),
    /* 16 */
    make_alg(
        [&[2, 3, 5], NO_MODS, &[4], NO_MODS, &[6], NO_MODS],
        &[1],
        6,
        6,
    ),
    /* 17 */
    make_alg(
        [&[2, 3, 5], NO_MODS, &[4], NO_MODS, &[6], NO_MODS],
        &[1],
        2,
        2,
    ),
    /* 18 */
    make_alg(
        [&[2, 3, 4], NO_MODS, NO_MODS, &[5], &[6], NO_MODS],
        &[1],
        3,
        3,
    ),
    /* 19 */ make_alg([&[2], &[3], NO_MODS, &[6], &[6], NO_MODS], &[1, 4, 5], 6, 6),
    /* 20 */
    make_alg(
        [&[3], &[3], NO_MODS, &[5, 6], NO_MODS, NO_MODS],
        &[1, 2, 4],
        3,
        3,
    ),
    /* 21 */
    make_alg(
        [&[3], &[3], NO_MODS, &[6], &[6], NO_MODS],
        &[1, 2, 4, 5],
        3,
        3,
    ),
    /* 22 */
    make_alg(
        [&[2], NO_MODS, &[6], &[6], &[6], NO_MODS],
        &[1, 3, 4, 5],
        6,
        6,
    ),
    /* 23 */
    make_alg(
        [NO_MODS, &[3], NO_MODS, &[6], &[6], NO_MODS],
        &[1, 2, 4, 5],
        6,
        6,
    ),
    /* 24 */
    make_alg(
        [NO_MODS, NO_MODS, &[6], &[6], &[6], NO_MODS],
        &[1, 2, 3, 4, 5],
        6,
        6,
    ),
    /* 25 */
    make_alg(
        [NO_MODS, NO_MODS, NO_MODS, &[6], &[6], NO_MODS],
        &[1, 2, 3, 4, 5],
        6,
        6,
    ),
    /* 26 */
    make_alg(
        [NO_MODS, &[3], NO_MODS, &[5, 6], NO_MODS, NO_MODS],
        &[1, 2, 4],
        6,
        6,
    ),
    /* 27 */
    make_alg(
        [NO_MODS, &[3], NO_MODS, &[5, 6], NO_MODS, NO_MODS],
        &[1, 2, 4],
        3,
        3,
    ),
    /* 28 */
    make_alg(
        [&[2], NO_MODS, &[4], &[5], NO_MODS, NO_MODS],
        &[1, 3, 6],
        5,
        5,
    ),
    /* 29 */
    make_alg(
        [NO_MODS, NO_MODS, &[4], NO_MODS, &[6], NO_MODS],
        &[1, 2, 3, 5],
        6,
        6,
    ),
    /* 30 */
    make_alg(
        [NO_MODS, NO_MODS, &[4], &[5], NO_MODS, NO_MODS],
        &[1, 2, 3, 6],
        5,
        5,
    ),
    /* 31 */
    make_alg(
        [NO_MODS, NO_MODS, NO_MODS, NO_MODS, &[6], NO_MODS],
        &[1, 2, 3, 4, 5],
        6,
        6,
    ),
    /* 32 */
    make_alg(
        [NO_MODS, NO_MODS, NO_MODS, NO_MODS, NO_MODS, NO_MODS],
        &[1, 2, 3, 4, 5, 6],
        6,
        6,
    ),
];

/// Keyboard level-scaling curve shapes (`-LIN`, `-EXP`, `+EXP`, `+LIN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SixOpLevelCurve {
    /// Linear attenuation away from the break point.
    #[default]
    NegLin = 0,
    /// Exponential attenuation away from the break point.
    NegExp = 1,
    /// Exponential boost away from the break point.
    PosExp = 2,
    /// Linear boost away from the break point.
    PosLin = 3,
}

impl SixOpLevelCurve {
    /// Converts a 2-bit packed curve index (`0..=3`) to [`SixOpLevelCurve`].
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v & 3 {
            1 => Self::NegExp,
            2 => Self::PosExp,
            3 => Self::PosLin,
            _ => Self::NegLin,
        }
    }
}

/// Converts a `0..=99` operator rate to log-domain envelope steps per `sub_block_frames` chunk.
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
pub fn six_op_eg_speed(rate: f32, sample_rate: f32, sub_block_frames: usize) -> f32 {
    let full = EG_FASTEST_SECONDS
        * fast_exp2((MAX_LEVEL_STEPS - rate.clamp(0.0, MAX_LEVEL_STEPS)) * EG_RATE_DECADE_DIV);
    MAX_LEVEL_STEPS * sub_block_frames as f32 / (full * sample_rate.max(1.0))
}

/// Computes an operator's frequency ratio (or fixed Hz when `fixed == true`) from panel controls.
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
pub fn six_op_freq_mult(fixed: bool, coarse: f32, fine: f32, detune: f32) -> f32 {
    if fixed {
        FIXED_FREQ_DECADES[(coarse as usize) & 3] * fast_exp2(fine * FIXED_FINE_OCTAVES)
    } else {
        let base = if coarse < HALF_SCALE {
            HALF_SCALE
        } else {
            coarse
        };
        base * (1.0 + fine * RATIO_FINE_STEP) * fast_exp2(detune * DETUNE_CENTS_PER_STEP)
    }
}

/// Maps `amp_mod_sens` (`0..=3`) to normalized amplitude modulation depth weight.
#[inline]
#[must_use]
pub const fn six_op_ams_weight(ams: usize) -> f32 {
    let idx = if ams > 3 { 3 } else { ams };
    AMS_WEIGHTS[idx]
}

/// Computes half the feedback phase-cycle multiplier for `fb` in `0..=7`
/// (the two previous feedback outputs are summed directly without an extra multiply by `0.5`).
#[inline]
#[must_use]
pub fn six_op_feedback_half(fb: i32) -> f32 {
    if fb <= 0 {
        0.0
    } else {
        HALF_SCALE * FB_CYCLES * fast_exp2((fb.min(7) - 7) as f32)
    }
}

/// Computes full-depth pitch modulation excursion in semitones from `pms` (`0..=7`) and `pmd` (`0..=99`).
#[inline]
#[must_use]
pub fn six_op_pm_semis(pms: i32, pmd: f32) -> f32 {
    let idx = pms.clamp(0, 7) as usize;
    PMS_SEMITONES[idx] * pmd * (1.0 / MAX_LEVEL_STEPS)
}

/// Computes full-depth amplitude modulation attenuation in log steps from `amd` (`0..=99`).
#[inline]
#[must_use]
pub fn six_op_am_steps(amd: f32) -> f32 {
    AM_MAX_STEPS * amd * (1.0 / MAX_LEVEL_STEPS)
}

/// Computes master voice output gain from `volume` (`0..=99`).
#[inline]
#[must_use]
pub fn six_op_volume_gain(volume: f32) -> f32 {
    VOICE_BASE_GAIN * fast_exp2(-(MAX_LEVEL_STEPS - volume) * STEP_OCTAVE)
}

/// Precomputed block-rate parameters for one operator inside [`SixOpVoiceParams`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SixOpOpParams {
    /// Ratio multiplier of key frequency (`fixed == false`) or fixed frequency in Hz (`fixed == true`).
    pub mult: f32,
    pub fixed: bool,
    /// Attenuation from `output_level` (`99.0 - level`; `>= 99.0` is silent).
    pub out_att: f32,
    /// Envelope step speeds `[R1..R4]` per [`SIX_OP_SUB_BLOCK`] chunk.
    pub speed: [f32; 4],
    /// Envelope target levels `[L1..L4]` (`0.0..=99.0`).
    pub lvl: [f32; 4],
    /// Keyboard rate scaling (`0.0..=7.0`).
    pub rate_scaling: f32,
    /// Keyboard level-scaling break point as a MIDI note number (`21 + bp_raw`; `60 = C4`).
    pub break_point: i32,
    pub left_depth: f32,
    pub right_depth: f32,
    pub left_curve: SixOpLevelCurve,
    pub right_curve: SixOpLevelCurve,
    /// Normalized amplitude modulation weight (`0.0`, `0.3`, `0.6`, `1.0`).
    pub amp_mod_sens: f32,
    pub enabled: bool,
}

impl SixOpOpParams {
    /// Converts a decoded `.syx` [`SixOpOperator`] into block-rate synthesis parameters.
    #[must_use]
    pub fn from_syx_operator(
        op: &SixOpOperator,
        enabled: bool,
        sample_rate: f32,
        sub_block_frames: usize,
    ) -> Self {
        let mut speed = [0.0f32; 4];
        let mut lvl = [0.0f32; 4];
        for s in 0..4 {
            speed[s] = six_op_eg_speed(f32::from(op.eg_rates[s]), sample_rate, sub_block_frames);
            lvl[s] = f32::from(op.eg_levels[s]);
        }
        Self {
            mult: six_op_freq_mult(
                op.fixed_mode,
                f32::from(op.coarse),
                f32::from(op.fine),
                f32::from(op.detune),
            ),
            fixed: op.fixed_mode,
            out_att: MAX_LEVEL_STEPS - f32::from(op.output_level),
            speed,
            lvl,
            rate_scaling: f32::from(op.rate_scaling),
            break_point: i32::from(op.break_point) + MIN_KEY_MIDI,
            left_depth: f32::from(op.left_depth),
            right_depth: f32::from(op.right_depth),
            left_curve: SixOpLevelCurve::from_u8(op.left_curve),
            right_curve: SixOpLevelCurve::from_u8(op.right_curve),
            amp_mod_sens: six_op_ams_weight(usize::from(op.amp_mod_sens)),
            enabled: enabled && op.output_level > 0,
        }
    }
}

/// Computes keyboard level scaling attenuation in level steps for `midi_note`
/// (positive values attenuate; negative values boost up to full level).
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
pub fn six_op_level_scaling(op: &SixOpOpParams, midi_note: i32) -> f32 {
    let delta = midi_note - op.break_point;
    let (depth, curve) = if delta >= 0 {
        (op.right_depth, op.right_curve)
    } else {
        (op.left_depth, op.left_curve)
    };
    if depth <= 0.0 {
        return 0.0;
    }
    let groups = delta.abs() as f32 * KLS_GROUP_DIV;
    let amount = match curve {
        SixOpLevelCurve::NegLin | SixOpLevelCurve::PosLin => groups * depth * KLS_LIN_SCALE,
        SixOpLevelCurve::NegExp | SixOpLevelCurve::PosExp => {
            (fast_exp2(groups * KLS_EXP_SLOPE) - 1.0) * depth * KLS_EXP_SCALE
        }
    };
    match curve {
        SixOpLevelCurve::NegLin | SixOpLevelCurve::NegExp => amount,
        SixOpLevelCurve::PosExp | SixOpLevelCurve::PosLin => -amount,
    }
}

/// Complete block-rate voice parameters shared across all active voices of a 6-operator patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SixOpVoiceParams {
    pub ops: [SixOpOpParams; SIX_OP_COUNT],
    pub alg: SixOpAlgorithm,
    pub fb_half: f32,
    pub transpose: f32,
    pub pm_semis: f32,
    pub am_steps: f32,
    pub gain: f32,
}

impl SixOpVoiceParams {
    /// Builds block-rate synthesis parameters directly from a decoded `.syx` [`SixOpVoice`].
    #[must_use]
    pub fn from_syx_voice(
        voice: &SixOpVoice,
        op_enabled: [bool; SIX_OP_COUNT],
        volume_0_99: f32,
        sample_rate: f32,
        sub_block_frames: usize,
    ) -> Self {
        let mut ops = [SixOpOpParams::default(); SIX_OP_COUNT];
        for (k, dst) in ops.iter_mut().enumerate() {
            *dst = SixOpOpParams::from_syx_operator(
                &voice.ops[k],
                op_enabled[k],
                sample_rate,
                sub_block_frames,
            );
        }
        Self {
            ops,
            alg: SIX_OP_ALGORITHMS[usize::from(voice.algorithm & 31)],
            fb_half: six_op_feedback_half(i32::from(voice.feedback)),
            transpose: f32::from(voice.transpose),
            pm_semis: six_op_pm_semis(
                i32::from(voice.pitch_mod_sens),
                f32::from(voice.lfo_pitch_mod_depth),
            ),
            am_steps: six_op_am_steps(f32::from(voice.lfo_amp_mod_depth)),
            gain: six_op_volume_gain(volume_0_99),
        }
    }
}

/// Per-chunk modulation and timing input passed to [`SixOpVoiceState::render`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SixOpRenderInput {
    /// Pitch LFO multiplicative factor (`1.0` = neutral).
    pub vib: f32,
    /// Amplitude LFO level (`0.0..=1.0`).
    pub am: f32,
    /// Additional real-time pitch offset in semitones (e.g., tape brake or pitch bend).
    pub pitch_offset_semis: f32,
    /// Reciprocal sample rate (`1.0 / sample_rate`).
    pub inv_sample_rate: f32,
}

impl Default for SixOpRenderInput {
    fn default() -> Self {
        Self {
            vib: 1.0,
            am: 0.0,
            pitch_offset_semis: 0.0,
            inv_sample_rate: 1.0 / 48_000.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SixOpRuntime {
    ph: u32,
    lvl: f32,
    stage: u8,
    amp: f32,
    rate_scale_mult: f32,
    key_level_scale: f32,
}

/// Per-voice state for a 6-operator FM synthesizer (zero heap, `Copy`).
#[derive(Debug, Clone, Copy)]
pub struct SixOpVoiceState {
    pub note: i32,
    pub gate: bool,
    pub age: u32,
    ops: [SixOpRuntime; SIX_OP_COUNT],
    fb: [f32; 2],
    active: bool,
}

impl Default for SixOpVoiceState {
    fn default() -> Self {
        Self::new()
    }
}

struct ModOpStep {
    step: u32,
    da: f32,
    has_fb: bool,
    fb_half: f32,
}

impl SixOpVoiceState {
    #[inline(always)]
    fn render_mod_op<F: Fn(u32) -> f32>(
        yk: &mut [f32],
        mod_src: &[f32],
        phase: &mut u32,
        amp: &mut f32,
        fb: &mut [f32; 2],
        cfg: ModOpStep,
        sin_u32: &F,
    ) {
        let mut p = *phase;
        let mut a = *amp;
        if cfg.has_fb {
            let [mut fb1, mut fb2] = *fb;
            for (v, &mn) in yk.iter_mut().zip(mod_src) {
                p = p.wrapping_add(cfg.step);
                let dev = mn * MOD_CYCLES + (fb1 + fb2) * cfg.fb_half;
                a += cfg.da;
                let o = sin_u32(p.wrapping_add(((dev * PHASE_DEV_SCALE) as i32 as u32) << 8)) * a;
                fb2 = fb1;
                fb1 = o;
                *v = o;
            }
            *fb = [fb1, fb2];
        } else {
            const MOD_DEV_SCALE: f32 = MOD_CYCLES * PHASE_DEV_SCALE;
            for (v, &mn) in yk.iter_mut().zip(mod_src) {
                p = p.wrapping_add(cfg.step);
                a += cfg.da;
                *v = sin_u32(p.wrapping_add(((mn * MOD_DEV_SCALE) as i32 as u32) << 8)) * a;
            }
        }
        *phase = p;
        *amp = a;
    }

    /// Creates an idle voice ready for [`Self::note_on`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            note: -1,
            gate: false,
            age: 0,
            ops: [SixOpRuntime {
                ph: 0,
                lvl: 0.0,
                stage: EG_STAGE_DONE,
                amp: 0.0,
                rate_scale_mult: 1.0,
                key_level_scale: 0.0,
            }; SIX_OP_COUNT],
            fb: [0.0; 2],
            active: false,
        }
    }

    /// Returns `true` while the voice is gated or any carrier envelope is still decaying.
    #[inline]
    #[must_use]
    pub const fn active(&self) -> bool {
        self.active
    }

    /// Triggers a note; active voices retrigger smoothly from their current envelope levels,
    /// while idle voices initialize from each operator's `L4` level.
    pub fn note_on(&mut self, note: i32, age: u32, params: &SixOpVoiceParams) {
        let fresh = !self.active;
        for (op, ctl) in self.ops.iter_mut().zip(params.ops.iter()) {
            if fresh {
                op.lvl = ctl.lvl[3];
                op.amp = 0.0;
                op.ph = 0;
            }
            op.stage = 0;
            op.rate_scale_mult = fast_exp2(
                ctl.rate_scaling * (note - MIN_KEY_MIDI).max(0) as f32 * RATE_SCALE_SLOPE,
            );
            op.key_level_scale = six_op_level_scaling(ctl, note);
        }
        if fresh {
            self.fb = [0.0; 2];
        }
        self.note = note;
        self.gate = true;
        self.age = age;
        self.active = true;
    }

    /// Releases the voice, advancing all active operator envelopes into stage 4 (`R4 -> L4`).
    #[inline]
    pub const fn note_off(&mut self) {
        if self.gate {
            self.gate = false;
            let mut k = 0;
            while k < SIX_OP_COUNT {
                if self.ops[k].stage < EG_STAGE_DONE {
                    self.ops[k].stage = EG_STAGE_RELEASE;
                }
                k += 1;
            }
        }
    }

    /// Immediately silences the voice without waiting for envelope release.
    #[inline]
    pub const fn silence(&mut self) {
        self.gate = false;
        self.active = false;
        let mut k = 0;
        while k < SIX_OP_COUNT {
            self.ops[k].stage = EG_STAGE_DONE;
            self.ops[k].amp = 0.0;
            k += 1;
        }
    }

    /// Additively renders into `out` using `tonband`'s built-in [`fast_sin_u32`].
    #[inline]
    pub fn render(&mut self, params: &SixOpVoiceParams, input: SixOpRenderInput, out: &mut [f32]) {
        self.render_with_sin(params, input, out, fast_sin_u32);
    }

    /// Additively renders a single sub-block (`<= SIX_OP_SUB_BLOCK` frames) using a caller-provided
    /// 32-bit phase sine evaluator `sin_u32(phase)` (ideal for bare-metal MCU hot loops).
    #[inline(always)]
    pub fn render_sub_block_with_sin<F: Fn(u32) -> f32>(
        &mut self,
        params: &SixOpVoiceParams,
        input: SixOpRenderInput,
        out: &mut [f32],
        sin_u32: F,
    ) {
        self.render_chunk_with_sin(params, input, out, &sin_u32);
    }

    /// Additively renders into `out` with a caller-provided 32-bit phase sine evaluator
    /// `sin_u32(phase)` (allowing bare-metal MCUs to pass an SRAM-resident LUT).
    #[inline(always)]
    pub fn render_with_sin<F: Fn(u32) -> f32>(
        &mut self,
        params: &SixOpVoiceParams,
        input: SixOpRenderInput,
        out: &mut [f32],
        sin_u32: F,
    ) {
        let mut offset = 0;
        while offset < out.len() {
            let chunk_len = (out.len() - offset).min(SIX_OP_SUB_BLOCK);
            self.render_chunk_with_sin(
                params,
                input,
                &mut out[offset..offset + chunk_len],
                &sin_u32,
            );
            offset += chunk_len;
        }
    }

    #[inline(always)]
    fn render_chunk_with_sin<F: Fn(u32) -> f32>(
        &mut self,
        params: &SixOpVoiceParams,
        input: SixOpRenderInput,
        out: &mut [f32],
        sin_u32: &F,
    ) {
        let len = out.len().min(SIX_OP_SUB_BLOCK);
        if len == 0 {
            return;
        }
        let key_hz = A4_HZ
            * fast_exp2(
                (self.note as f32 + params.transpose + input.pitch_offset_semis - A4_MIDI)
                    * INV_SEMITONES_PER_OCTAVE,
            );
        let mut inc = [0u32; SIX_OP_COUNT];
        let mut damp = [0.0f32; SIX_OP_COUNT];
        let mut amp = [0.0f32; SIX_OP_COUNT];
        let mut live = 0u8;
        let mut sounding = false;
        let inv_len = if len == SIX_OP_SUB_BLOCK {
            1.0 / SIX_OP_SUB_BLOCK as f32
        } else {
            1.0 / len as f32
        };

        for k in 0..SIX_OP_COUNT {
            let oc = &params.ops[k];
            let op = &mut self.ops[k];
            let seg = match op.stage {
                0..=2 => Some(usize::from(op.stage)),
                EG_STAGE_RELEASE => Some(3),
                _ => None,
            };
            if let Some(i) = seg {
                let target = oc.lvl[i];
                let sp = oc.speed[i] * op.rate_scale_mult;
                op.lvl = if op.lvl < target {
                    (op.lvl + sp).min(target)
                } else {
                    (op.lvl - sp).max(target)
                };
                if op.lvl == target {
                    op.stage = if op.stage == EG_STAGE_RELEASE {
                        EG_STAGE_DONE
                    } else {
                        op.stage + 1
                    };
                }
            }
            let target_amp = if !oc.enabled || op.lvl < HALF_SCALE {
                0.0
            } else {
                let att = (MAX_LEVEL_STEPS - op.lvl)
                    + (oc.out_att + op.key_level_scale).max(0.0)
                    + oc.amp_mod_sens * params.am_steps * input.am;
                fast_exp2(-att * STEP_OCTAVE)
            };
            amp[k] = op.amp;
            damp[k] = (target_amp - op.amp) * inv_len;
            op.amp = target_amp;
            if target_amp > 0.0 || amp[k] > 0.0 {
                live |= 1 << k;
            }
            if (params.alg.carriers >> k) & 1 != 0
                && op.stage != EG_STAGE_DONE
                && target_amp > SOUNDING_AMP_FLOOR
            {
                sounding = true;
            }
            let hz = if oc.fixed { oc.mult } else { key_hz * oc.mult } * input.vib;
            inc[k] = (hz.min(MAX_OP_FREQ_HZ) * input.inv_sample_rate * TWO_POW_32) as u32;
        }

        let mods = params.alg.mods;
        let car = params.alg.carriers & live;
        let fb_src = usize::from(params.alg.fb.src);
        let fb_dst = usize::from(params.alg.fb.dst);
        let fb_half = params.fb_half;
        let mut ph = [0u32; SIX_OP_COUNT];
        for (dst, op) in ph.iter_mut().zip(self.ops.iter()) {
            *dst = op.ph;
        }
        let [mut fb1, mut fb2] = self.fb;
        let gain = params.gain;
        let out_slice = &mut out[..len];

        if fb_src == fb_dst || fb_half == 0.0 {
            let mut y = [[0.0f32; SIX_OP_SUB_BLOCK]; SIX_OP_COUNT];
            for k in (0..SIX_OP_COUNT).rev() {
                if (live >> k) & 1 == 0 {
                    continue;
                }
                let mut p = ph[k];
                let step = inc[k];
                let mut a = amp[k];
                let da = damp[k];
                let mod_mask = mods[k] & live;
                if mod_mask == 0 && (k != fb_dst || fb_half == 0.0) {
                    for v in &mut y[k][..len] {
                        p = p.wrapping_add(step);
                        a += da;
                        *v = sin_u32(p) * a;
                    }
                    ph[k] = p;
                    continue;
                }
                let mod_cfg = ModOpStep {
                    step,
                    da,
                    has_fb: k == fb_dst && fb_half != 0.0,
                    fb_half,
                };
                if mod_mask.is_power_of_two() {
                    let j = (mod_mask.trailing_zeros() as usize).min(SIX_OP_COUNT - 1);
                    if j != k {
                        let (mod_src, yk) = if j > k {
                            let (lo, hi) = y.split_at_mut(j);
                            (&hi[0][..len], &mut lo[k][..len])
                        } else {
                            let (lo, hi) = y.split_at_mut(k);
                            (&lo[j][..len], &mut hi[0][..len])
                        };
                        let mut fb_pair = [fb1, fb2];
                        Self::render_mod_op(
                            yk,
                            mod_src,
                            &mut p,
                            &mut a,
                            &mut fb_pair,
                            mod_cfg,
                            sin_u32,
                        );
                        [fb1, fb2] = fb_pair;
                        ph[k] = p;
                        continue;
                    }
                }
                let mut m = [0.0f32; SIX_OP_SUB_BLOCK];
                let mut mm = mod_mask;
                while mm != 0 {
                    let j = (mm.trailing_zeros() as usize).min(SIX_OP_COUNT - 1);
                    for (acc, &src) in m[..len].iter_mut().zip(&y[j][..len]) {
                        *acc += src;
                    }
                    mm &= mm - 1;
                }
                let mut fb_pair = [fb1, fb2];
                Self::render_mod_op(
                    &mut y[k][..len],
                    &m[..len],
                    &mut p,
                    &mut a,
                    &mut fb_pair,
                    mod_cfg,
                    sin_u32,
                );
                [fb1, fb2] = fb_pair;
                ph[k] = p;
            }
            let mut cm = car;
            while cm != 0 {
                let j = (cm.trailing_zeros() as usize).min(SIX_OP_COUNT - 1);
                for (dst, &src) in out_slice.iter_mut().zip(&y[j][..len]) {
                    *dst += src * gain;
                }
                cm &= cm - 1;
            }
        } else {
            for dst in out_slice.iter_mut() {
                let mut y = [0.0f32; SIX_OP_COUNT];
                for k in (0..SIX_OP_COUNT).rev() {
                    if (live >> k) & 1 == 0 {
                        continue;
                    }
                    let mut m = 0.0f32;
                    let mut mm = mods[k] & live;
                    while mm != 0 {
                        let j = (mm.trailing_zeros() as usize).min(SIX_OP_COUNT - 1);
                        m += y[j];
                        mm &= mm - 1;
                    }
                    let mut dev = m * MOD_CYCLES;
                    if k == fb_dst {
                        dev += (fb1 + fb2) * fb_half;
                    }
                    ph[k] = ph[k].wrapping_add(inc[k]);
                    let p = ph[k].wrapping_add(((dev * PHASE_DEV_SCALE) as i32 as u32) << 8);
                    amp[k] += damp[k];
                    y[k] = sin_u32(p) * amp[k];
                }
                fb2 = fb1;
                fb1 = y[fb_src];
                let mut sum = 0.0f32;
                let mut cm = car;
                while cm != 0 {
                    let j = (cm.trailing_zeros() as usize).min(SIX_OP_COUNT - 1);
                    sum += y[j];
                    cm &= cm - 1;
                }
                *dst += sum * gain;
            }
        }

        for (op, &p) in self.ops.iter_mut().zip(ph.iter()) {
            op.ph = p;
        }
        self.fb = [fb1, fb2];
        if !sounding && !self.gate {
            self.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::fm::syx::{SIX_OP_SYX_LEN, encode_bulk_dump, parse_bulk_voice};

    #[test]
    fn test_all_32_algorithms_render_finite_audio_from_syx() {
        let mut syx_voice = SixOpVoice::default();
        syx_voice.feedback = 6;
        for (idx, op) in syx_voice.ops.iter_mut().enumerate() {
            op.output_level = 90;
            op.coarse = (idx as u8) + 1;
            op.eg_rates = [99, 60, 50, 75];
            op.eg_levels = [99, 85, 75, 0];
        }
        let mut dump = [0u8; SIX_OP_SYX_LEN];
        for alg in 0..32u8 {
            syx_voice.algorithm = alg;
            encode_bulk_dump(&[syx_voice], &mut dump);
            let parsed = parse_bulk_voice(&dump, 0).expect("valid syx voice");
            let params = SixOpVoiceParams::from_syx_voice(
                &parsed,
                [true; SIX_OP_COUNT],
                90.0,
                48_000.0,
                SIX_OP_SUB_BLOCK,
            );
            let mut voice = SixOpVoiceState::new();
            voice.note_on(60, 1, &params);
            let mut out = [0.0f32; 64];
            voice.render(&params, SixOpRenderInput::default(), &mut out);
            assert!(
                out.iter().all(|s| s.is_finite()),
                "algorithm {} produced non-finite output",
                alg + 1
            );
            let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            assert!(peak > 0.05, "algorithm {} peak too quiet: {peak}", alg + 1);
        }
    }

    #[test]
    fn test_six_op_release_decays_to_inactive() {
        let mut syx_voice = SixOpVoice::default();
        syx_voice.ops[0].output_level = 99;
        syx_voice.ops[0].eg_rates = [99, 99, 99, 85];
        syx_voice.ops[0].eg_levels = [99, 99, 99, 0];
        let params = SixOpVoiceParams::from_syx_voice(
            &syx_voice,
            [true; SIX_OP_COUNT],
            90.0,
            48_000.0,
            SIX_OP_SUB_BLOCK,
        );
        let mut voice = SixOpVoiceState::new();
        voice.note_on(64, 1, &params);
        let mut buf = [0.0f32; SIX_OP_SUB_BLOCK];
        voice.render(&params, SixOpRenderInput::default(), &mut buf);
        assert!(voice.active());
        voice.note_off();
        for _ in 0..400 {
            buf.fill(0.0);
            voice.render(&params, SixOpRenderInput::default(), &mut buf);
            if !voice.active() {
                break;
            }
        }
        assert!(!voice.active(), "voice should deactivate after release");
    }
}
