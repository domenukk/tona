//! Sub-preserving companded bit-depth and sample-rate crusher for [`super::MasterPerfFx`].

use core::f32::consts::TAU;

use crate::{
    dsp::{
        filter::{TptSvfCoeffs, TptSvfState},
        math::cubic_sat,
    },
    fast_math::exact::{clamp_f32, max_f32, min_f32},
};

use super::{svf_coeffs, svf_g_with};

const CRUSH_ROUND_HALF: f32 = 0.5;
const CRUSH_SUB_SPLIT_HZ: f32 = 125.0;
const CRUSH_MIN_RATE_STEP: f32 = 0.03;
const CRUSH_MAX_RATE_STEP: f32 = 1.0;
const CRUSH_WET_RISE: f32 = 0.35;
const CRUSH_WET_FALL: f32 = 0.35;
pub(super) const CRUSH_WET_EPS: f32 = 0.001;

/// Lo-Fi bit-depth and sample-rate crusher settings for [`super::MasterPerfFx`].
///
/// Splits clean sub-bass (`< 125 Hz`), applies warm pre-drive + rational μ-law companded
/// quantization on a fractional sample-rate clock, and shapes aliases through a resonant
/// 2-pole analog DAC reconstruction low-pass filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerfCrushParams {
    /// Fractional sample-rate decimation step (`target_sr / sample_rate`, e.g. `0.42` for ~20 kHz).
    pub rate_step: f32,
    /// Quantization levels per unit amplitude (e.g. `24.0` for vintage 12-bit, `5.0` for 4-bit).
    pub levels: f32,
    /// Precomputed reciprocal `1.0 / levels` to avoid per-sample division.
    pub inv_levels: f32,
    /// Rational μ-law companding depth (`0.0` = linear, `5.0..=8.0` = smooth vintage PCM tails).
    pub compand_mu: f32,
    /// Pre-quantization warm saturation drive (`>= 1.0`).
    pub drive: f32,
    /// Post-DAC 2-pole resonant reconstruction low-pass cutoff (Hz).
    pub dac_hz: f32,
    /// Post-DAC 2-pole SVF damping `k = 1 / Q` (e.g. `0.55..=0.85` for analog Curtis bite).
    pub dac_k: f32,
    /// Clean sub-bass preservation blend (`0.0..=1.0`) so kicks keep punching underneath.
    pub sub_keep: f32,
    /// Wet/dry mix in `0.0..=1.0`.
    pub wet: f32,
    /// Output makeup gain applied to the crushed band.
    pub makeup: f32,
}

impl PerfCrushParams {
    pub(super) const NEUTRAL: Self = Self {
        rate_step: 1.0,
        levels: 24.0,
        inv_levels: 1.0 / 24.0,
        compand_mu: 0.0,
        drive: 1.0,
        dac_hz: 12_000.0,
        dac_k: 1.0,
        sub_keep: 0.0,
        wet: 0.0,
        makeup: 1.0,
    };
}

/// Rational μ-law-style companding + uniform quantization + exact analytical inverse.
/// Gives quiet reverb tails smooth resolution (zero noise-gate chatter) while peaks bite.
#[inline(always)]
fn quantize_compand(x: f32, levels: f32, inv_levels: f32, mu: f32) -> f32 {
    let c = clamp_f32(x, -1.0, 1.0);
    let a = c.abs();
    let u = if mu > 0.0 {
        let m = (1.0 + mu) * a / (1.0 + mu * a);
        if c < 0.0 { -m } else { m }
    } else {
        c
    };
    let sc = u * levels;
    let round_bias = if sc >= 0.0 {
        CRUSH_ROUND_HALF
    } else {
        -CRUSH_ROUND_HALF
    };
    let q = ((sc + round_bias) as i32) as f32 * inv_levels;
    if mu > 0.0 {
        let qa = min_f32(q.abs(), 1.0);
        let y = qa / (1.0 + mu * (1.0 - qa));
        if q < 0.0 { -y } else { y }
    } else {
        q
    }
}

struct CrushRun {
    dac_coeffs: TptSvfCoeffs,
    sub_alpha: f32,
    rate_step: f32,
    mu: f32,
    drive: f32,
    sub_keep: f32,
    w0: f32,
    dwet: f32,
}

#[cfg_attr(target_os = "none", inline(never))]
fn crush_channel(
    buf: &mut [f32],
    sub: &mut f32,
    hold: &mut f32,
    dac: &mut TptSvfState,
    mut ph: f32,
    spec: &PerfCrushParams,
    run: &CrushRun,
) -> f32 {
    let mut wet = run.w0;
    let mut s = *sub;
    let mut h = *hold;
    for sample in buf.iter_mut() {
        wet += run.dwet;
        let x = *sample;
        s += run.sub_alpha * (x - s);
        let sub_b = s * run.sub_keep;
        let hi = x - sub_b;
        ph += run.rate_step;
        if ph >= 1.0 {
            ph -= 1.0;
            h = quantize_compand(
                cubic_sat(hi * run.drive),
                spec.levels,
                spec.inv_levels,
                run.mu,
            );
        }
        let w = dac.tick_lp(h, run.dac_coeffs) * spec.makeup + sub_b;
        *sample = x + wet * (w - x);
    }
    *sub = s;
    *hold = h;
    ph
}

/// Internal state for the companded sub-preserving bit/SR crusher.
#[derive(Debug, Clone)]
pub(super) struct CrushState {
    pub(super) phase: f32,
    hold: [f32; 2],
    sub: [f32; 2],
    dac: [TptSvfState; 2],
    pub(super) wet: f32,
    pub(super) last: PerfCrushParams,
}

impl CrushState {
    pub(super) const fn new() -> Self {
        Self {
            phase: 1.0,
            hold: [0.0; 2],
            sub: [0.0; 2],
            dac: [TptSvfState::ZERO; 2],
            wet: 0.0,
            last: PerfCrushParams::NEUTRAL,
        }
    }

    #[inline]
    pub(super) const fn reset(&mut self) {
        self.phase = 1.0;
        self.hold = [0.0; 2];
        self.sub = [0.0; 2];
        self.dac = [TptSvfState::ZERO; 2];
        self.wet = 0.0;
    }

    /// Stereo sub-preserving companded bit/SR crusher with smooth engage/release fade and
    /// resonant 2-pole analog DAC reconstruction filter. `l` and `r` must have equal non-zero len.
    #[cfg_attr(target_os = "none", inline(never))]
    pub(super) fn step_block<T: Fn(f32) -> f32>(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        active: Option<&PerfCrushParams>,
        inv_fs: f32,
        tan_pi: &T,
    ) {
        let frames = l.len();
        let w0 = self.wet;
        let (w1, disarm) = if let Some(s) = active {
            self.last = *s;
            (min_f32(w0 + CRUSH_WET_RISE, clamp_f32(s.wet, 0.0, 1.0)), false)
        } else {
            let next = max_f32(w0 - CRUSH_WET_FALL, 0.0);
            (next, next <= CRUSH_WET_EPS)
        };
        self.wet = w1;
        let spec = &self.last;
        let run = CrushRun {
            dac_coeffs: svf_coeffs(svf_g_with(spec.dac_hz, inv_fs, tan_pi), spec.dac_k),
            sub_alpha: clamp_f32(CRUSH_SUB_SPLIT_HZ * TAU * inv_fs, 0.002, 0.2),
            rate_step: clamp_f32(spec.rate_step, CRUSH_MIN_RATE_STEP, CRUSH_MAX_RATE_STEP),
            mu: max_f32(spec.compand_mu, 0.0),
            drive: max_f32(spec.drive, 1.0),
            sub_keep: clamp_f32(spec.sub_keep, 0.0, 1.0),
            w0,
            dwet: (w1 - w0) / frames as f32,
        };
        let ph = self.phase;
        let next_ph = crush_channel(
            l,
            &mut self.sub[0],
            &mut self.hold[0],
            &mut self.dac[0],
            ph,
            spec,
            &run,
        );
        let _ = crush_channel(
            r,
            &mut self.sub[1],
            &mut self.hold[1],
            &mut self.dac[1],
            ph,
            spec,
            &run,
        );
        self.phase = next_ph;
        if disarm {
            self.reset();
        }
    }
}
