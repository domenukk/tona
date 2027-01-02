//! Zero-heap master performance FX processor.
//!
//! Includes a DJ LP/HP filter, musical companded bit/SR crusher with clean sub-bass
//! preservation and resonant DAC reconstruction filter, analog tape/vinyl wow+flutter+warmth
//! processor, 4-stage quadrature stereo phaser, bar-synced stereo bandpass riser, synced/free
//! chopper gate, and tape-brake helpers.

mod crush;
mod tape;

pub use crush::PerfCrushParams;
pub use tape::PerfTapeParams;

use crush::{CRUSH_WET_EPS, CrushState};
use tape::{TAPE_RNG_SEED_L, TAPE_RNG_SEED_R, TAPE_WET_EPS, TapeState};

use crate::{
    dsp::{
        filter::{TptSvfCoeffs, TptSvfState},
        math::cubic_sat,
    },
    fast_math::{
        FastMathExt,
        exact::{clamp_f32, fmod_pos_f32, max_f32, min_f32},
        exp::fast_exp2,
        trig::fast_sin_norm,
    },
};

const RISER_RNG_SEED_L: u32 = 0x1234_5678;
const RISER_RNG_SEED_R: u32 = 0x9E37_79B9;
const GATE_DUTY: f32 = 0.48;
const PHASER_STAGES: usize = 4;
const PHASER_RATE_HZ: f32 = 0.65;

const DJ_LP_BASE_HZ: f32 = 140.0;
const DJ_LP_OCTAVES: f32 = 6.8;
const DJ_HP_BASE_HZ: f32 = 32.0;
const DJ_HP_OCTAVES: f32 = 6.6;

const LP_OPEN_HZ: f32 = 18_000.0;
const HP_OPEN_HZ: f32 = 22.0;
const FILTER_GLIDE_OPEN: f32 = 0.22;
const FILTER_GLIDE_CLOSE: f32 = 0.35;
const LP_BYPASS_EPS: f32 = 0.015;
const HP_BYPASS_EPS: f32 = 0.0015;
const MIN_BPM: f32 = 40.0;
const TAPE_BRAKE_MIN_VEL: f32 = 0.05;
const TAPE_BRAKE_UNITY_EPS: f32 = 0.998;
const TAPE_BRAKE_MIN_SEMIS: f32 = -24.0;
const SEMITONES_PER_OCTAVE: f32 = 12.0;

/// Computes the tape-stop pitch offset in semitones (`0.0` at unity speed, smoothly down to `-24.0`).
#[inline]
#[must_use]
pub fn tape_brake_semis(velocity: f32) -> f32 {
    let clamped = clamp_f32(velocity, TAPE_BRAKE_MIN_VEL, 1.0);
    if clamped >= TAPE_BRAKE_UNITY_EPS {
        0.0
    } else {
        clamp_f32(
            SEMITONES_PER_OCTAVE * clamped.fast_log2(),
            TAPE_BRAKE_MIN_SEMIS,
            0.0,
        )
    }
}

/// Computes `base * 2^oct`, outlined on bare-metal MCUs to keep `.ram_text` compact.
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
fn exp2_hz(base: f32, oct: f32) -> f32 {
    base * fast_exp2(oct)
}

/// Computes TPT SVF coefficients, outlined on bare-metal MCUs to avoid duplicating the division.
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
fn svf_coeffs(g: f32, k: f32) -> TptSvfCoeffs {
    TptSvfCoeffs::from_g_k(g, k)
}

/// Computes the pre-warped SVF gain `g`, outlined on bare-metal MCUs.
#[cfg_attr(target_os = "none", inline(never))]
#[must_use]
fn svf_g_with<T: Fn(f32) -> f32>(hz: f32, inv_fs: f32, tan_pi: &T) -> f32 {
    clamp_f32(tan_pi(clamp_f32(hz * inv_fs, 0.0004, 0.36)), 0.001, 2.2)
}

/// Computes the DJ low-pass cutoff frequency (Hz) for bipolar DJ filter `dj in [-1.0, 0.0)`.
#[inline]
#[must_use]
pub fn dj_lowpass_hz(dj: f32) -> f32 {
    exp2_hz(DJ_LP_BASE_HZ, (1.0 + dj) * DJ_LP_OCTAVES)
}

/// Computes the DJ high-pass cutoff frequency (Hz) for bipolar DJ filter `dj in (0.0, 1.0]`.
#[inline]
#[must_use]
pub fn dj_highpass_hz(dj: f32) -> f32 {
    exp2_hz(DJ_HP_BASE_HZ, dj * DJ_HP_OCTAVES)
}

/// Gate / rhythmic chopper mode for [`MasterPerfFx`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum PerfGateMode {
    /// Gate bypassed (`1.0` gain).
    #[default]
    Off,
    /// Full mute (`0.0` gain, smoothed by gate envelope).
    FullMute,
    /// Rhythmic slice chopper with `slice_ticks` period and `floor` gain during the off phase.
    Slice { slice_ticks: u32, floor: f32 },
}

/// Stereo bandpass noise riser settings for [`MasterPerfFx`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerfRiserInput {
    pub active: bool,
    /// Normalized riser progress (`0.0..=1.0`) driven by transport when playing.
    pub playing_level: f32,
    /// Free-running riser duration in bars when transport is stopped.
    pub free_bars: f32,
}

/// Optional XY-pad stereo filter sweep override for [`MasterPerfFx`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerfXyFilter {
    /// Normalized X position (`0.0..=1.0`; `< 0.45` sweeps LP, `> 0.55` sweeps HP).
    pub x: f32,
}

/// Zero-copy borrowed references to optional [`PerfCrushParams`] and [`PerfTapeParams`]
/// presets, avoiding stack copies on constrained MCU targets.
#[derive(Debug, Clone, Copy, Default)]
pub struct PerfFxRefs<'a> {
    pub crush: Option<&'a PerfCrushParams>,
    pub tape: Option<&'a PerfTapeParams>,
}

/// Block-rate control snapshot passed to [`MasterPerfFx::process`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerfFxInput {
    pub sample_rate: f32,
    pub bpm: f32,
    pub playing: bool,
    pub transport_ticks: u32,
    pub ppq: u32,
    /// Optional Lo-Fi bit-depth and sample-rate crusher applied before filters and gate.
    pub crush: Option<PerfCrushParams>,
    /// Optional analog tape / vinyl wow+flutter+warmth processor.
    pub tape: Option<PerfTapeParams>,
    /// Bipolar master DJ filter (`-1.0` LP .. `0.0` off .. `+1.0` HP).
    pub dj_filter: f32,
    /// Optional punch-in low-pass cutoff (Hz).
    pub low_cut_hz: Option<f32>,
    /// Optional punch-in high-pass cutoff (Hz).
    pub high_cut_hz: Option<f32>,
    /// Optional XY-pad filter sweep (`None` when inactive or targeting a synth directly).
    pub xy_filter: Option<PerfXyFilter>,
    /// Tape brake playback speed (`0.05..=1.0`; `< 0.98` applies subtle tape-head darkening).
    pub tape_brake_vel: f32,
    /// Optional 4-stage quadrature stereo phaser depth (`0.25..=1.5`).
    pub warp_depth: Option<f32>,
    pub riser: PerfRiserInput,
    pub gate: PerfGateMode,
}

impl Default for PerfFxInput {
    fn default() -> Self {
        Self {
            sample_rate: 48_000.0,
            bpm: 120.0,
            playing: false,
            transport_ticks: 0,
            ppq: 24,
            crush: None,
            tape: None,
            dj_filter: 0.0,
            low_cut_hz: None,
            high_cut_hz: None,
            xy_filter: None,
            tape_brake_vel: 1.0,
            warp_depth: None,
            riser: PerfRiserInput::default(),
            gate: PerfGateMode::Off,
        }
    }
}

#[inline(always)]
fn xorshift32_bipolar(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as i32) as f32 * (1.0 / 2_147_483_648.0)
}

#[cfg_attr(target_os = "none", inline(never))]
fn phaser_channel(
    buf: &mut [f32],
    ap: &mut [f32; PHASER_STAGES],
    fb_state: &mut f32,
    coeff: f32,
    fb: f32,
    mix: f32,
) {
    let mut fbs = *fb_state;
    for sample in buf.iter_mut() {
        let x = *sample;
        let mut y = cubic_sat(x + fbs * fb);
        for st in ap.iter_mut() {
            let o = -coeff * y + *st;
            *st = y + coeff * o;
            y = o;
        }
        fbs = y;
        *sample = x + mix * (y - x);
    }
    *fb_state = fbs;
}

#[cfg_attr(target_os = "none", inline(never))]
fn svf_channel(buf: &mut [f32], st: &mut TptSvfState, coeffs: TptSvfCoeffs, highpass: bool) {
    if highpass {
        for sample in buf.iter_mut() {
            *sample = st.tick_hp(*sample, coeffs);
        }
    } else {
        for sample in buf.iter_mut() {
            *sample = st.tick_lp(*sample, coeffs);
        }
    }
}

struct SvfBandUpdate {
    want: bool,
    target_g: f32,
    open_g: f32,
    bypass_eps: f32,
    k: f32,
    highpass: bool,
}

#[cfg_attr(target_os = "none", inline(never))]
fn step_svf_band(
    l: &mut [f32],
    r: &mut [f32],
    g: &mut f32,
    st_l: &mut TptSvfState,
    st_r: &mut TptSvfState,
    u: &SvfBandUpdate,
) {
    let alpha = if u.want {
        FILTER_GLIDE_CLOSE
    } else {
        FILTER_GLIDE_OPEN
    };
    *g += (u.target_g - *g) * alpha;
    if !u.want && (*g - u.open_g).abs() <= u.bypass_eps {
        *g = u.open_g;
        *st_l = TptSvfState::ZERO;
        *st_r = TptSvfState::ZERO;
    } else {
        let coeffs = svf_coeffs(*g, u.k);
        svf_channel(l, st_l, coeffs, u.highpass);
        svf_channel(r, st_r, coeffs, u.highpass);
    }
}

#[cfg_attr(target_os = "none", inline(never))]
fn riser_channel(
    buf: &mut [f32],
    st: &mut TptSvfState,
    rng: &mut u32,
    coeffs: TptSvfCoeffs,
    gain: f32,
) {
    for sample in buf.iter_mut() {
        let n = xorshift32_bipolar(rng);
        *sample += cubic_sat(st.tick_bp(n, coeffs) * gain);
    }
}

/// Zero-heap stereo master performance FX processor.
#[derive(Debug, Clone)]
pub struct MasterPerfFx {
    lp_l: TptSvfState,
    lp_r: TptSvfState,
    lp_g: f32,
    hp_g: f32,
    hp_l: TptSvfState,
    hp_r: TptSvfState,
    gate_env: f32,
    gate_free_ticks: f32,
    riser_amt: f32,
    riser_l: TptSvfState,
    riser_r: TptSvfState,
    rng_l: u32,
    rng_r: u32,
    warp_ph: f32,
    warp_wet: f32,
    ap_l: [f32; PHASER_STAGES],
    ap_r: [f32; PHASER_STAGES],
    fb_l: f32,
    fb_r: f32,
    crush: CrushState,
    tape: TapeState,
}

impl Default for MasterPerfFx {
    fn default() -> Self {
        Self::new()
    }
}

impl MasterPerfFx {
    /// Creates a new zero-heap performance FX processor at open/bypassed defaults.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lp_l: TptSvfState::ZERO,
            lp_r: TptSvfState::ZERO,
            lp_g: 2.2,
            hp_g: 0.0014,
            hp_l: TptSvfState::ZERO,
            hp_r: TptSvfState::ZERO,
            gate_env: 1.0,
            gate_free_ticks: 0.0,
            riser_amt: 0.0,
            riser_l: TptSvfState::ZERO,
            riser_r: TptSvfState::ZERO,
            rng_l: RISER_RNG_SEED_L,
            rng_r: RISER_RNG_SEED_R,
            warp_ph: 0.0,
            warp_wet: 0.0,
            ap_l: [0.0; PHASER_STAGES],
            ap_r: [0.0; PHASER_STAGES],
            fb_l: 0.0,
            fb_r: 0.0,
            crush: CrushState::new(),
            tape: TapeState::new(),
        }
    }

    /// Initializes `MasterPerfFx` directly in uninitialized memory without staging the 1 KiB
    /// tape ring buffer on the caller's stack (important on constrained MCU stacks).
    pub fn init_in_place(slot: &mut core::mem::MaybeUninit<Self>) {
        let ptr = slot.as_mut_ptr();
        // SAFETY: Every field of `MasterPerfFx` is valid when zero-initialized (integers, floats,
        // and arrays thereof), and all non-zero defaults are explicitly written immediately below.
        unsafe {
            ptr.write_bytes(0, 1);
            core::ptr::addr_of_mut!((*ptr).lp_g).write(2.2);
            core::ptr::addr_of_mut!((*ptr).hp_g).write(0.0014);
            core::ptr::addr_of_mut!((*ptr).gate_env).write(1.0);
            core::ptr::addr_of_mut!((*ptr).rng_l).write(RISER_RNG_SEED_L);
            core::ptr::addr_of_mut!((*ptr).rng_r).write(RISER_RNG_SEED_R);
            core::ptr::addr_of_mut!((*ptr).crush.phase).write(1.0);
            core::ptr::addr_of_mut!((*ptr).crush.last).write(PerfCrushParams::NEUTRAL);
            core::ptr::addr_of_mut!((*ptr).tape.rng).write([TAPE_RNG_SEED_L, TAPE_RNG_SEED_R]);
            core::ptr::addr_of_mut!((*ptr).tape.last).write(PerfTapeParams::NEUTRAL);
        }
    }

    /// Resets all filter, phaser, riser, crusher, tape, and gate envelopes to their idle state.
    pub fn reset(&mut self, sample_rate: f32) {
        let sr = max_f32(sample_rate, 1.0);
        self.lp_l = TptSvfState::ZERO;
        self.lp_r = TptSvfState::ZERO;
        self.lp_g = clamp_f32(
            Self::default_tan_pi(clamp_f32(LP_OPEN_HZ / sr, 0.0004, 0.36)),
            0.001,
            2.2,
        );
        self.hp_g = clamp_f32(
            Self::default_tan_pi(clamp_f32(HP_OPEN_HZ / sr, 0.0004, 0.36)),
            0.001,
            2.2,
        );
        self.hp_l = TptSvfState::ZERO;
        self.hp_r = TptSvfState::ZERO;
        self.gate_env = 1.0;
        self.gate_free_ticks = 0.0;
        self.riser_amt = 0.0;
        self.riser_l = TptSvfState::ZERO;
        self.riser_r = TptSvfState::ZERO;
        self.warp_wet = 0.0;
        self.ap_l = [0.0; PHASER_STAGES];
        self.ap_r = [0.0; PHASER_STAGES];
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.crush.reset();
        self.tape.reset();
    }

    #[inline(always)]
    fn default_tan_pi(norm_freq: f32) -> f32 {
        crate::fast_math::trig::fast_tan_for_filter(norm_freq, 1.0)
    }

    #[cfg_attr(target_os = "none", inline(never))]
    fn chop(&self, ticks: u32, floor: f32, playing: bool, transport_ticks: u32) -> f32 {
        let period = ticks.max(1);
        let len = period as f32;
        let pos = if playing {
            (transport_ticks % period) as f32
        } else {
            fmod_pos_f32(self.gate_free_ticks, len)
        };
        if (pos / len) < GATE_DUTY { 1.0 } else { floor }
    }

    /// Processes stereo buffers `(l, r)` in place using `tonband`'s built-in fast trig.
    #[inline]
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], input: PerfFxInput) {
        self.process_with_trig(l, r, input, fast_sin_norm, Self::default_tan_pi);
    }

    /// Processes stereo buffers `(l, r)` in place with caller-supplied normalized sine `sin2pi(0..1)`
    /// and pre-warp `tan_pi(f / fs)` functions (allowing SRAM-resident LUTs on bare-metal MCUs).
    #[inline]
    pub fn process_with_trig<S, T>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        input: PerfFxInput,
        sin2pi: S,
        tan_pi: T,
    ) where
        S: Fn(f32) -> f32,
        T: Fn(f32) -> f32,
    {
        let refs = PerfFxRefs {
            crush: input.crush.as_ref(),
            tape: input.tape.as_ref(),
        };
        self.process_inner::<true, S, T>(l, r, &input, refs, sin2pi, tan_pi);
    }

    /// Zero-copy stereo processing entry point for constrained MCU targets.
    ///
    /// Takes `crush` and `tape` by reference via [`PerfFxRefs`] (avoiding stack copies from
    /// static preset tables) and gates the 4-stage stereo phaser via `ENABLE_PHASER`.
    #[inline]
    pub fn process_with_trig_refs<const ENABLE_PHASER: bool, S, T>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        input: &PerfFxInput,
        refs: PerfFxRefs<'_>,
        sin2pi: S,
        tan_pi: T,
    ) where
        S: Fn(f32) -> f32,
        T: Fn(f32) -> f32,
    {
        self.process_inner::<ENABLE_PHASER, S, T>(l, r, input, refs, sin2pi, tan_pi);
    }

    #[inline(always)]
    fn process_inner<const ENABLE_PHASER: bool, S, T>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        input: &PerfFxInput,
        refs: PerfFxRefs<'_>,
        sin2pi: S,
        tan_pi: T,
    ) where
        S: Fn(f32) -> f32,
        T: Fn(f32) -> f32,
    {
        let frames = l.len().min(r.len());
        if frames == 0 {
            return;
        }
        let (l, r) = (&mut l[..frames], &mut r[..frames]);
        let fs = max_f32(input.sample_rate, 1.0);
        let inv_fs = 1.0 / fs;
        let dt_blk = frames as f32 * inv_fs;

        // 1) Musical Lo-Fi bit/SR crusher before filters/gate (smooth engage/release crossfade)
        if refs.crush.is_some() || self.crush.wet > CRUSH_WET_EPS {
            self.crush.step_block(l, r, refs.crush, inv_fs, &tan_pi);
        }

        // 2) Analog tape / vinyl sim (zero idle cost; 2.67 ms prime prevents engage dip)
        if refs.tape.is_some() || self.tape.wet > TAPE_WET_EPS {
            self.tape.step_block(l, r, refs.tape, fs, &sin2pi);
        }
        let bpm = max_f32(input.bpm, MIN_BPM);
        let ppq = input.ppq.max(1);

        let gate_active = !matches!(input.gate, PerfGateMode::Off);
        if !input.playing && gate_active {
            let wrap = (4 * ppq) as f32;
            self.gate_free_ticks += frames as f32 * bpm * (ppq as f32 / (60.0 * fs));
            if self.gate_free_ticks >= wrap {
                self.gate_free_ticks -= wrap;
            }
        }

        let mut lp_hz = LP_OPEN_HZ;
        let mut lp_k = 1.25f32;
        let mut hp_hz = HP_OPEN_HZ;
        let mut hp_k = 1.30f32;
        let mut want_lp = false;
        let mut want_hp = false;

        if input.dj_filter < -0.02 {
            want_lp = true;
            let u = 1.0 + input.dj_filter;
            lp_hz = dj_lowpass_hz(input.dj_filter);
            lp_k = 0.25 + u * 0.85;
        } else if input.dj_filter > 0.02 {
            want_hp = true;
            hp_hz = dj_highpass_hz(input.dj_filter);
            hp_k = 0.30 + (1.0 - input.dj_filter) * 0.85;
        }

        if let Some(xy) = input.xy_filter {
            if xy.x < 0.45 {
                want_lp = true;
                let u = clamp_f32(xy.x / 0.45, 0.0, 1.0);
                lp_hz = min_f32(lp_hz, exp2_hz(130.0, u * 6.8));
                lp_k = min_f32(lp_k, 0.28);
            } else if xy.x > 0.55 {
                want_hp = true;
                let u = clamp_f32((xy.x - 0.55) / 0.45, 0.0, 1.0);
                hp_hz = max_f32(hp_hz, exp2_hz(38.0, u * 6.5));
                hp_k = min_f32(hp_k, 0.32);
            }
        }

        if let Some(hz) = input.low_cut_hz {
            want_lp = true;
            lp_hz = min_f32(lp_hz, hz);
            lp_k = 0.24;
        }
        if let Some(hz) = input.high_cut_hz {
            want_hp = true;
            hp_hz = max_f32(hp_hz, hz);
            hp_k = 0.32;
        }
        if input.tape_brake_vel < 0.98 {
            want_lp = true;
            let tape_hz = exp2_hz(480.0, input.tape_brake_vel * 5.2);
            lp_hz = min_f32(lp_hz, tape_hz);
            lp_k = min_f32(lp_k, 0.85);
        }

        if input.riser.active {
            if input.playing {
                self.riser_amt += (input.riser.playing_level - self.riser_amt) * 0.35;
            } else {
                let bars = max_f32(input.riser.free_bars, 1.0);
                let dur_sec = bars * 4.0 * 60.0 / bpm;
                self.riser_amt = min_f32(self.riser_amt + dt_blk / dur_sec, 1.0);
            }
            want_hp = true;
            hp_hz = max_f32(hp_hz, 60.0 + self.riser_amt * 1500.0);
        } else if self.riser_amt > 0.0 {
            self.riser_amt = max_f32(self.riser_amt - dt_blk * 4.5, 0.0);
        }

        let lp_open_g = svf_g_with(LP_OPEN_HZ, inv_fs, &tan_pi);
        let hp_open_g = svf_g_with(HP_OPEN_HZ, inv_fs, &tan_pi);
        let lp_gliding = (lp_open_g - self.lp_g).abs() > LP_BYPASS_EPS;
        let hp_gliding = (self.hp_g - hp_open_g).abs() > HP_BYPASS_EPS;
        let use_lp = want_lp || lp_gliding;
        let use_hp = want_hp || hp_gliding;

        if ENABLE_PHASER {
            if input.warp_depth.is_some() {
                self.warp_wet = min_f32(self.warp_wet + 0.18, 1.0);
            } else if self.warp_wet > 0.0 {
                self.warp_wet = max_f32(self.warp_wet - 0.14, 0.0);
            }
        }

        let phaser_on = ENABLE_PHASER && self.warp_wet > 0.001;
        if !use_lp
            && !use_hp
            && !gate_active
            && !phaser_on
            && self.riser_amt <= 0.001
            && self.gate_env >= 0.999
        {
            return;
        }

        if use_lp {
            let target_g = if want_lp {
                svf_g_with(lp_hz, inv_fs, &tan_pi)
            } else {
                lp_open_g
            };
            step_svf_band(
                l,
                r,
                &mut self.lp_g,
                &mut self.lp_l,
                &mut self.lp_r,
                &SvfBandUpdate {
                    want: want_lp,
                    target_g,
                    open_g: lp_open_g,
                    bypass_eps: LP_BYPASS_EPS,
                    k: lp_k,
                    highpass: false,
                },
            );
        }

        if use_hp {
            let target_g = if want_hp {
                svf_g_with(hp_hz, inv_fs, &tan_pi)
            } else {
                hp_open_g
            };
            step_svf_band(
                l,
                r,
                &mut self.hp_g,
                &mut self.hp_l,
                &mut self.hp_r,
                &SvfBandUpdate {
                    want: want_hp,
                    target_g,
                    open_g: hp_open_g,
                    bypass_eps: HP_BYPASS_EPS,
                    k: hp_k,
                    highpass: true,
                },
            );
        }

        if phaser_on {
            let depth = clamp_f32(input.warp_depth.unwrap_or(0.8), 0.25, 1.5);
            let rate = PHASER_RATE_HZ * (0.7 + 0.6 * depth);
            let fb = min_f32(0.32 + 0.26 * depth, 0.68);
            let mix = 0.52 * self.warp_wet * min_f32(depth, 1.0);
            self.warp_ph += rate * dt_blk;
            if self.warp_ph >= 1.0 {
                self.warp_ph -= 1.0;
            }
            let ph = self.warp_ph;
            let qph = if ph >= 0.75 { ph - 0.75 } else { ph + 0.25 };
            let cl = 0.14 + 0.72 * (0.5 + 0.5 * sin2pi(ph));
            let cr = 0.14 + 0.72 * (0.5 + 0.5 * sin2pi(qph));
            phaser_channel(l, &mut self.ap_l, &mut self.fb_l, cl, fb, mix);
            phaser_channel(r, &mut self.ap_r, &mut self.fb_r, cr, fb, mix);
        }

        let target_gate = match input.gate {
            PerfGateMode::Off => 1.0,
            PerfGateMode::FullMute => 0.0,
            PerfGateMode::Slice { slice_ticks, floor } => {
                self.chop(slice_ticks, floor, input.playing, input.transport_ticks)
            }
        };
        if target_gate < 0.999 || self.gate_env < 0.999 {
            for (sl, sr) in l.iter_mut().zip(r.iter_mut()) {
                self.gate_env += (target_gate - self.gate_env) * 0.04;
                *sl *= self.gate_env;
                *sr *= self.gate_env;
            }
        }

        if self.riser_amt > 0.002 {
            let coeffs = svf_coeffs(
                svf_g_with(exp2_hz(240.0, self.riser_amt * 4.8), inv_fs, &tan_pi),
                0.20,
            );
            let r_gain = self.riser_amt * 0.22;
            riser_channel(l, &mut self.riser_l, &mut self.rng_l, coeffs, r_gain);
            riser_channel(r, &mut self.riser_r, &mut self.rng_r, coeffs, r_gain);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::TAU;

    use super::*;

    #[test]
    fn test_perf_fx_bypass_is_bit_exact() {
        let mut fx = MasterPerfFx::new();
        fx.reset(48_000.0);
        let orig_l = [0.25_f32, -0.5, 0.75, -0.1];
        let orig_r = [-0.2_f32, 0.4, -0.6, 0.3];
        let mut l = orig_l;
        let mut r = orig_r;
        fx.process(&mut l, &mut r, PerfFxInput::default());
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);
    }

    #[test]
    fn test_perf_fx_lp_phaser_gate_and_riser() {
        let mut fx = MasterPerfFx::new();
        fx.reset(48_000.0);
        let mut l = [0.0f32; 128];
        let mut r = [0.0f32; 128];
        for i in 0..128 {
            l[i] = if i % 2 == 0 { 0.5 } else { -0.5 };
            r[i] = l[i];
        }
        let input = PerfFxInput {
            dj_filter: -0.9,
            warp_depth: Some(1.0),
            riser: PerfRiserInput {
                active: true,
                playing_level: 0.8,
                free_bars: 2.0,
            },
            playing: true,
            ..PerfFxInput::default()
        };
        for _ in 0..10 {
            fx.process(&mut l, &mut r, input);
        }
        assert!(l.iter().all(|x| x.is_finite()) && r.iter().all(|x| x.is_finite()));

        // Gate mute drives energy near zero smoothly when riser is inactive.
        let mut gate_fx = MasterPerfFx::new();
        gate_fx.reset(48_000.0);
        let mute_in = PerfFxInput {
            gate: PerfGateMode::FullMute,
            ..PerfFxInput::default()
        };
        for _ in 0..3 {
            l.fill(0.5);
            r.fill(0.5);
            gate_fx.process(&mut l, &mut r, mute_in);
        }
        assert!(l[127].abs() < 0.005, "expected muted tail, got {}", l[127]);
        assert!((tape_brake_semis(1.0)).abs() < 1e-6);
        assert!((tape_brake_semis(0.5) + 12.0).abs() < 0.1);
    }

    #[test]
    fn test_perf_fx_crush_compands_preserves_sub_and_resets_cleanly() {
        let mut fx = MasterPerfFx::new();
        fx.reset(48_000.0);
        let spec = PerfCrushParams {
            rate_step: 0.25,
            levels: 12.0,
            inv_levels: 1.0 / 12.0,
            compand_mu: 6.0,
            drive: 1.6,
            dac_hz: 5200.0,
            dac_k: 0.72,
            sub_keep: 0.85,
            wet: 0.95,
            makeup: 1.1,
        };
        let input = PerfFxInput {
            crush: Some(spec),
            ..PerfFxInput::default()
        };
        let mut l = [0.0f32; 128];
        let mut r = [0.0f32; 128];
        let mut phase = 0.0f32;
        for _ in 0..8 {
            for i in 0..128 {
                let s = 0.5 * (phase * 55.0 * TAU / 48_000.0).sin()
                    + 0.25 * (phase * 1800.0 * TAU / 48_000.0).sin();
                l[i] = s;
                r[i] = s;
                phase += 1.0;
            }
            fx.process(&mut l, &mut r, input);
            assert!(l.iter().all(|x| x.is_finite()) && r.iter().all(|x| x.is_finite()));
        }
        let peak = l.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(
            peak > 0.35 && peak < 1.2,
            "crushed signal peak out of bounds: {peak}"
        );

        // Turning crush off fades out cleanly and leaves subsequent blocks bit-exact.
        for _ in 0..5 {
            l.fill(0.0);
            r.fill(0.0);
            fx.process(&mut l, &mut r, PerfFxInput::default());
        }
        let orig = [0.123_f32, -0.456, 0.789, 0.0];
        let mut cl = orig;
        let mut cr = orig;
        fx.process(&mut cl, &mut cr, PerfFxInput::default());
        assert_eq!(cl, orig);
        assert_eq!(cr, orig);
    }

    #[test]
    fn test_perf_fx_tape_modulates_warms_and_bypasses_cleanly() {
        let mut fx = MasterPerfFx::new();
        fx.reset(48_000.0);
        let spec = PerfTapeParams {
            wow_hz: 0.72,
            wow_ms: 1.85,
            flutter_hz: 5.8,
            flutter_ms: 0.34,
            drive: 1.65,
            tone_hz: 5200.0,
            hiss: 0.004,
            crackle: 0.35,
            wet: 0.92,
        };
        let input = PerfFxInput {
            tape: Some(spec),
            ..PerfFxInput::default()
        };
        let mut l = [0.0f32; 128];
        let mut r = [0.0f32; 128];
        let mut phase = 0.0f32;
        let mut stereo_diff = 0.0f32;
        for blk in 0..16 {
            for i in 0..128 {
                let s = 0.45 * (phase * 440.0 * TAU / 48_000.0).sin();
                l[i] = s;
                r[i] = s;
                phase += 1.0;
            }
            fx.process(&mut l, &mut r, input);
            assert!(l.iter().all(|x| x.is_finite()) && r.iter().all(|x| x.is_finite()));
            if blk >= 8 {
                for i in 0..128 {
                    stereo_diff = stereo_diff.max((l[i] - r[i]).abs());
                }
            }
        }
        assert!(
            stereo_diff > 0.01,
            "quadrature wow/flutter should introduce stereo tape movement, got {stereo_diff}"
        );

        // Disengaging tape fades smoothly back to bit-exact bypass.
        for _ in 0..8 {
            l.fill(0.0);
            r.fill(0.0);
            fx.process(&mut l, &mut r, PerfFxInput::default());
        }
        let orig = [0.22_f32, -0.33, 0.44, -0.11];
        let mut tl = orig;
        let mut tr = orig;
        fx.process(&mut tl, &mut tr, PerfFxInput::default());
        assert_eq!(tl, orig);
        assert_eq!(tr, orig);
    }
}
