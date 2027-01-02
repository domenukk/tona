//! Zero-heap analog cassette and vinyl simulator (`1.0 KiB` stereo `i16` ring) for
//! [`super::MasterPerfFx`].

use core::f32::consts::TAU;

use crate::{
    dsp::math::cubic_sat,
    fast_math::exact::{clamp_f32, max_f32, min_f32},
};

use super::xorshift32_bipolar;

pub(super) const TAPE_RNG_SEED_L: u32 = 0xA5A5_1357;
pub(super) const TAPE_RNG_SEED_R: u32 = 0x5A5A_2468;

const TAPE_BUF_LEN: usize = 256;
const TAPE_BUF_MASK: usize = TAPE_BUF_LEN - 1;
const TAPE_BASE_DELAY_U16: u16 = 128;
const TAPE_BASE_DELAY: f32 = TAPE_BASE_DELAY_U16 as f32;
const TAPE_MIN_DELAY: f32 = 6.0;
const TAPE_MAX_DELAY: f32 = 248.0;
const TAPE_MAX_SWING_MS: f32 = 2.0;
const TAPE_MAX_FLUTTER_MS: f32 = 0.5;
const TAPE_STEREO_PHASE_OFFSET: f32 = 0.25;
const TAPE_ASYM_BIAS: f32 = 0.12;
const TAPE_DRIVE_COMP: f32 = 0.45;
const TAPE_I16_SCALE: f32 = 32_767.0;
const TAPE_INV_I16_SCALE: f32 = 1.0 / TAPE_I16_SCALE;
const TAPE_WET_RISE: f32 = 0.25;
const TAPE_WET_FALL: f32 = 0.25;
pub(super) const TAPE_WET_EPS: f32 = 0.001;
const TAPE_CRACKLE_THRESH_BASE: f32 = 0.999_45;
const TAPE_CRACKLE_THRESH_SPAN: f32 = 0.001_1;
const TAPE_CRACKLE_AMP: f32 = 0.085;
const TAPE_MS_TO_SEC: f32 = 0.001;

/// Analog cassette / vinyl sim settings for [`super::MasterPerfFx`].
///
/// Combines dual-LFO stereo wow & flutter modulation (`256`-sample `i16` ring = `1.0 KiB`),
/// warm asymmetric tape saturation, tape-head HF rolloff, and subtle hiss/dust crackle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerfTapeParams {
    /// Slow wow LFO frequency in Hz (e.g. `0.55` for 33⅓ RPM / cassette).
    pub wow_hz: f32,
    /// Slow wow modulation depth in milliseconds (`0.0..=2.0`).
    pub wow_ms: f32,
    /// Fast flutter LFO frequency in Hz (e.g. `5.8`).
    pub flutter_hz: f32,
    /// Fast flutter modulation depth in milliseconds (`0.0..=0.5`).
    pub flutter_ms: f32,
    /// Warm asymmetric tape saturation drive (`1.0..=2.5`).
    pub drive: f32,
    /// Tape-head high-frequency rolloff cutoff in Hz (`2400.0..=12000.0`).
    pub tone_hz: f32,
    /// Analog tape hiss floor level (`0.0..=0.015`).
    pub hiss: f32,
    /// Vinyl dust crackle intensity (`0.0..=1.0`, `0.0` = clean tape).
    pub crackle: f32,
    /// Wet/dry mix in `0.0..=1.0`.
    pub wet: f32,
}

impl PerfTapeParams {
    pub(super) const NEUTRAL: Self = Self {
        wow_hz: 0.55,
        wow_ms: 0.0,
        flutter_hz: 5.5,
        flutter_ms: 0.0,
        drive: 1.0,
        tone_hz: 12_000.0,
        hiss: 0.0,
        crackle: 0.0,
        wet: 0.0,
    };
}

#[inline(always)]
fn tape_to_i16(x: f32) -> i16 {
    (cubic_sat(x) * TAPE_I16_SCALE) as i32 as i16
}

struct TapeRun {
    tone_alpha: f32,
    drive: f32,
    comp: f32,
    hiss: f32,
    crackle: f32,
    crackle_thresh: f32,
    w0: f32,
    dwet: f32,
    d0: f32,
    dd: f32,
    crackle_sign: f32,
}

#[inline(always)]
const fn wrap_phase(p: f32) -> f32 {
    if p >= 1.0 { p - 1.0 } else { p }
}

#[cfg_attr(target_os = "none", inline(never))]
fn tape_delay_at<S: Fn(f32) -> f32>(
    wp: f32,
    fp: f32,
    off: f32,
    wow_smp: f32,
    flut_smp: f32,
    sin2pi: &S,
) -> f32 {
    clamp_f32(
        TAPE_BASE_DELAY
            + wow_smp * sin2pi(wrap_phase(wp + off))
            + flut_smp * sin2pi(wrap_phase(fp + off)),
        TAPE_MIN_DELAY,
        TAPE_MAX_DELAY,
    )
}

#[cfg_attr(target_os = "none", inline(never))]
fn tape_channel(
    audio: &mut [f32],
    ring: &mut [i16; TAPE_BUF_LEN],
    lp: &mut f32,
    rng: &mut u32,
    mut w: usize,
    p: &TapeRun,
) -> usize {
    let mut wet = p.w0;
    let mut d = p.d0;
    let mut lp_s = *lp;
    for sample in audio.iter_mut() {
        wet += p.dwet;
        let x = *sample;
        let wi = w & TAPE_BUF_MASK;
        ring[wi] = tape_to_i16(x);
        d += p.dd;
        if wet > TAPE_WET_EPS {
            let idx = d as usize;
            let frac = d - idx as f32;
            let p0 = wi.wrapping_sub(idx) & TAPE_BUF_MASK;
            let p1 = p0.wrapping_sub(1) & TAPE_BUF_MASK;
            let a = f32::from(ring[p0]);
            let b = f32::from(ring[p1]);
            let r_smp = (a + frac * (b - a)) * TAPE_INV_I16_SCALE;
            let sat = cubic_sat(r_smp * p.drive + TAPE_ASYM_BIAS * r_smp * r_smp) * p.comp;
            let mut n = 0.0f32;
            if p.hiss > 0.0 || p.crackle > 0.0 {
                let rv = xorshift32_bipolar(rng);
                n = rv * p.hiss;
                if p.crackle > 0.0 && rv > p.crackle_thresh {
                    n += p.crackle_sign * TAPE_CRACKLE_AMP * p.crackle;
                }
            }
            lp_s += p.tone_alpha * ((sat + n) - lp_s);
            *sample = x + wet * (lp_s - x);
        } else {
            lp_s = x;
        }
        w = wi + 1;
    }
    *lp = lp_s;
    w & TAPE_BUF_MASK
}

/// Internal state for the zero-heap analog tape / vinyl sim (`1.0 KiB` stereo `i16` ring).
#[derive(Debug, Clone)]
pub(super) struct TapeState {
    buf: [[i16; TAPE_BUF_LEN]; 2],
    w_pos: u16,
    primed: u16,
    wow_ph: f32,
    flut_ph: f32,
    lp: [f32; 2],
    pub(super) wet: f32,
    pub(super) rng: [u32; 2],
    pub(super) last: PerfTapeParams,
}

impl TapeState {
    pub(super) const fn new() -> Self {
        Self {
            buf: [[0; TAPE_BUF_LEN]; 2],
            w_pos: 0,
            primed: 0,
            wow_ph: 0.0,
            flut_ph: 0.0,
            lp: [0.0; 2],
            wet: 0.0,
            rng: [TAPE_RNG_SEED_L, TAPE_RNG_SEED_R],
            last: PerfTapeParams::NEUTRAL,
        }
    }

    #[inline]
    pub(super) fn reset(&mut self) {
        self.buf[0].fill(0);
        self.buf[1].fill(0);
        self.w_pos = 0;
        self.primed = 0;
        self.lp = [0.0; 2];
        self.wet = 0.0;
    }

    /// Stereo analog tape / vinyl sim block step: handles 2.67 ms prime, quadrature wow/flutter
    /// LFOs, `i16` ring modulation, warm asymmetric saturation, head rolloff, and hiss/crackle.
    /// `l` and `r` must have equal non-zero length.
    #[cfg_attr(target_os = "none", inline(never))]
    pub(super) fn step_block<S: Fn(f32) -> f32>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        active: Option<&PerfTapeParams>,
        fs: f32,
        sin2pi: &S,
    ) {
        let frames = l.len();
        let inv_fs = 1.0 / fs;
        let dt_blk = frames as f32 * inv_fs;
        let is_on = if let Some(s) = active {
            self.last = *s;
            true
        } else {
            false
        };
        let spec = &self.last;
        let w0 = self.wet;
        let primed_before = self.primed >= TAPE_BASE_DELAY_U16;
        let add_p = frames.min(TAPE_BASE_DELAY_U16 as usize) as u16;
        self.primed = (self.primed + add_p).min(TAPE_BASE_DELAY_U16);
        let w1 = if is_on {
            if primed_before {
                min_f32(w0 + TAPE_WET_RISE, clamp_f32(spec.wet, 0.0, 1.0))
            } else {
                0.0
            }
        } else {
            max_f32(w0 - TAPE_WET_FALL, 0.0)
        };
        self.wet = w1;

        let wp0 = self.wow_ph;
        let wp1 = wrap_phase(wp0 + spec.wow_hz * dt_blk);
        self.wow_ph = wp1;
        let fp0 = self.flut_ph;
        let fp1 = wrap_phase(fp0 + spec.flutter_hz * dt_blk);
        self.flut_ph = fp1;

        let wow_smp = clamp_f32(spec.wow_ms, 0.0, TAPE_MAX_SWING_MS) * TAPE_MS_TO_SEC * fs;
        let flut_smp = clamp_f32(spec.flutter_ms, 0.0, TAPE_MAX_FLUTTER_MS) * TAPE_MS_TO_SEC * fs;
        let inv_n = 1.0 / frames as f32;
        let omega = clamp_f32(TAU * spec.tone_hz * inv_fs, 0.02, 2.5);
        let drive = max_f32(spec.drive, 1.0);
        let crackle = clamp_f32(spec.crackle, 0.0, 1.0);
        let d0_l = tape_delay_at(wp0, fp0, 0.0, wow_smp, flut_smp, sin2pi);
        let d1_l = tape_delay_at(wp1, fp1, 0.0, wow_smp, flut_smp, sin2pi);
        let mut run = TapeRun {
            tone_alpha: omega / (1.0 + omega),
            drive,
            comp: 1.0 / (1.0 + TAPE_DRIVE_COMP * (drive - 1.0)),
            hiss: spec.hiss,
            crackle,
            crackle_thresh: TAPE_CRACKLE_THRESH_BASE - crackle * TAPE_CRACKLE_THRESH_SPAN,
            w0,
            dwet: (w1 - w0) * inv_n,
            d0: d0_l,
            dd: (d1_l - d0_l) * inv_n,
            crackle_sign: 1.0,
        };

        let w_start = usize::from(self.w_pos);
        let next_w = tape_channel(
            l,
            &mut self.buf[0],
            &mut self.lp[0],
            &mut self.rng[0],
            w_start,
            &run,
        );
        let d0_r = tape_delay_at(wp0, fp0, TAPE_STEREO_PHASE_OFFSET, wow_smp, flut_smp, sin2pi);
        let d1_r = tape_delay_at(wp1, fp1, TAPE_STEREO_PHASE_OFFSET, wow_smp, flut_smp, sin2pi);
        run.d0 = d0_r;
        run.dd = (d1_r - d0_r) * inv_n;
        run.crackle_sign = -1.0;
        let _ = tape_channel(
            r,
            &mut self.buf[1],
            &mut self.lp[1],
            &mut self.rng[1],
            w_start,
            &run,
        );

        self.w_pos = next_w as u16;
        if !is_on && w1 <= TAPE_WET_EPS {
            self.primed = 0;
            self.lp = [0.0; 2];
            self.wet = 0.0;
        }
    }
}
