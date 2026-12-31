//! Compact, zero-allocation, pure-`f32` synthesizer building blocks for embedded MCUs
//! and real-time voice engines:
//! - [`SubBlockAdsr`]: control-rate exponential ADSR supporting both multiplier (`exp(-dt/tau)`)
//!   and lerp-step (`1 - exp(-dt/tau)`) coefficient forms with click-free retrigger.
//! - [`BlepDco`]: 32-bit phase-accumulator `PolyBLEP` saw / pulse / triangle / sub-octave / noise
//!   oscillator sharing [`crate::dsp::blep::poly_blep_u32_inv`].
//! - [`CompactTptLadder4`]: 4-pole zero-delay-feedback TPT resonant ladder filter with
//!   sub-block cutoff & feedback-denominator gliding and input-clip or driven-loop saturation.
//! - [`SavContact`]: Bilbao/Ducceschi energy-stable Scalar Auxiliary Variable (`a = 3/2`)
//!   Hertzian contact solver for mallets and barriers.
//! - [`TwoPoleResonator`] / [`StereoResonatorBank`]: unit-peak 2-pole RBJ bandpass resonators
//!   for modal tubes and acoustic body banks.

use crate::dsp::{biquad::BiquadCoeffs, blep::poly_blep_u32_inv, math::cubic_sat};
use crate::fast_math::{fast_exp2, sqrt_f32};

const TWO32: f32 = 4_294_967_296.0;
const PHASE_SIGN_BIT: u32 = 0x8000_0000;
const Q31_TO_F32: f32 = 1.0 / 2_147_483_648.0;
const TRI_SLOPE: f32 = 2.0;
const SAV_HERTZ_SCALE: f32 = 1.25;
const SAV_QUARTER: f32 = 0.25;
const SAV_HALF: f32 = 0.5;
const RESONATOR_MAX_NYQUIST_RATIO: f32 = 0.45;
const RESONATOR_MID_SCALE: f32 = 0.5;
const DB_TO_LOG2_AMP: f32 = core::f32::consts::LOG2_10 / 20.0;

#[cfg(target_os = "none")]
#[inline(always)]
const fn biquad_real_to_f32(x: f32) -> f32 {
    x
}

#[cfg(not(target_os = "none"))]
#[inline(always)]
const fn biquad_real_to_f32(x: f64) -> f32 {
    x as f32
}

// ── Control-rate ADSR ────────────────────────────────────────────────────────

/// Envelope stage for [`SubBlockAdsr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AdsrStage {
    #[default]
    Off = 0,
    Attack = 1,
    Decay = 2,
    Release = 3,
}

/// Exponential ADSR coefficients in decay-multiplier form (`mul = exp(-sub_block / (fs * tau))`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AdsrMulCoeffs {
    /// Overshoot target above `1.0` for concave analog-style attack (e.g. `1.3`).
    pub attack_target: f32,
    pub attack_mul: f32,
    pub decay_mul: f32,
    pub sustain: f32,
    pub release_mul: f32,
}

/// Exponential ADSR coefficients in lerp-step form (`step = 1 - exp(-sub_block / (fs * tau))`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AdsrStepCoeffs {
    /// Overshoot target above `1.0` for concave analog-style attack (e.g. `1.25`).
    pub attack_target: f32,
    pub attack_step: f32,
    pub decay_step: f32,
    pub sustain: f32,
    pub release_step: f32,
}

/// Compact 8-byte control-rate exponential ADSR evaluated once per sub-block.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SubBlockAdsr {
    pub stage: AdsrStage,
    pub level: f32,
}

impl SubBlockAdsr {
    /// Idle (off, zero level) envelope constant.
    pub const IDLE: Self = Self {
        stage: AdsrStage::Off,
        level: 0.0,
    };

    /// Creates an idle envelope.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::IDLE
    }

    /// True while the envelope is in Attack, Decay, or Release.
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !matches!(self.stage, AdsrStage::Off)
    }

    /// True while the envelope is in its Release stage.
    #[inline]
    #[must_use]
    pub const fn is_releasing(&self) -> bool {
        matches!(self.stage, AdsrStage::Release)
    }

    /// Starts attack from the current level (click-free voice stealing / retrigger).
    #[inline]
    pub const fn trigger(&mut self) {
        self.stage = AdsrStage::Attack;
    }

    /// Resets level to `0.0` and enters Attack (ideal for filter / modulation envelopes).
    #[inline]
    pub const fn trigger_from_zero(&mut self) {
        self.level = 0.0;
        self.stage = AdsrStage::Attack;
    }

    /// Enters Release if currently active.
    #[inline]
    pub const fn release(&mut self) {
        if self.is_active() {
            self.stage = AdsrStage::Release;
        }
    }

    /// Immediately forces the envelope to [`AdsrStage::Off`] with zero level.
    #[inline]
    pub const fn silence(&mut self) {
        self.stage = AdsrStage::Off;
        self.level = 0.0;
    }

    /// Advances one sub-block using decay-multiplier coefficients (`a + (lvl - a) * c`).
    ///
    /// Call [`Self::finish_release_if_below`] after applying any parallel gate ramp if the voice
    /// should remain active while another gate envelope finishes.
    #[inline(always)]
    pub fn tick_mul(&mut self, c: &AdsrMulCoeffs) -> f32 {
        match self.stage {
            AdsrStage::Attack => {
                self.level = c.attack_target + (self.level - c.attack_target) * c.attack_mul;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = AdsrStage::Decay;
                }
            }
            AdsrStage::Decay => {
                self.level = c.sustain + (self.level - c.sustain) * c.decay_mul;
            }
            AdsrStage::Release => {
                self.level *= c.release_mul;
            }
            AdsrStage::Off => {}
        }
        self.level
    }

    /// Transitions from Release to Off (clamping level to `0.0`) once `level < eps`.
    /// Returns `true` if the envelope transitioned to Off.
    #[inline(always)]
    pub fn finish_release_if_below(&mut self, eps: f32) -> bool {
        if matches!(self.stage, AdsrStage::Release) && self.level < eps {
            self.stage = AdsrStage::Off;
            self.level = 0.0;
            true
        } else {
            false
        }
    }

    /// Advances one sub-block using lerp-step coefficients (`lvl += (target - lvl) * step`),
    /// automatically entering [`AdsrStage::Off`] during Release when `level < eps`.
    #[inline(always)]
    pub fn tick_step(&mut self, c: &AdsrStepCoeffs, eps: f32) -> f32 {
        match self.stage {
            AdsrStage::Attack => {
                self.level += (c.attack_target - self.level) * c.attack_step;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = AdsrStage::Decay;
                }
            }
            AdsrStage::Decay => {
                self.level += (c.sustain - self.level) * c.decay_step;
            }
            AdsrStage::Release => {
                self.level -= self.level * c.release_step;
                if self.level < eps {
                    self.level = 0.0;
                    self.stage = AdsrStage::Off;
                }
            }
            AdsrStage::Off => {}
        }
        self.level
    }
}

// ── PolyBLEP 32-bit Phase-Accumulator DCO ────────────────────────────────────

/// Per-waveform linear mix gains for [`BlepDco`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BlepDcoMix {
    pub saw: f32,
    pub pulse: f32,
    pub tri: f32,
    pub sub: f32,
    pub noise: f32,
}

/// Sub-block precomputed oscillator step parameters for [`BlepDco::next_sample`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BlepDcoBlock {
    pub inc: u32,
    pub inc2: u32,
    pub inv_inc: f32,
    pub pulse_width_u32: u32,
    pub pulse_dc: f32,
    pub mix: BlepDcoMix,
}

impl BlepDcoBlock {
    /// Precomputes integer phase increment, reciprocal, and DC-corrected pulse width for one sub-block.
    #[inline(always)]
    #[must_use]
    pub fn new(freq_hz: f32, inv_sample_rate: f32, pulse_width_frac: f32, mix: BlepDcoMix) -> Self {
        let inc = (freq_hz * inv_sample_rate * TWO32) as u32;
        let inc2 = inc.wrapping_mul(2);
        let inv_inc = if inc != 0 { 1.0 / inc as f32 } else { 0.0 };
        let pulse_width_u32 = (pulse_width_frac * TWO32) as u32;
        let pulse_dc = 2.0 * pulse_width_frac - 1.0;
        Self {
            inc,
            inc2,
            inv_inc,
            pulse_width_u32,
            pulse_dc,
            mix,
        }
    }
}

/// Zero-heap 32-bit phase-accumulator `PolyBLEP` DCO with phase-locked sub-octave square divider.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlepDco {
    pub phase: u32,
    pub sub_polarity: f32,
}

impl Default for BlepDco {
    fn default() -> Self {
        Self::new()
    }
}

impl BlepDco {
    /// Creates a reset DCO at phase `0` with positive sub-octave polarity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: 0,
            sub_polarity: 1.0,
        }
    }

    /// Resets phase to `0` (preserving `sub_polarity` or resetting it when `reset_sub` is true).
    #[inline]
    pub const fn reset(&mut self, reset_sub: bool) {
        self.phase = 0;
        if reset_sub {
            self.sub_polarity = 1.0;
        }
    }

    /// Advances the oscillator by one sample and returns the mixed saw/pulse/tri/sub/noise output.
    ///
    /// `next_noise` is invoked only when `blk.mix.noise != 0.0`.
    #[inline(always)]
    pub fn next_sample(&mut self, blk: &BlepDcoBlock, mut next_noise: impl FnMut() -> f32) -> f32 {
        self.phase = self.phase.wrapping_add(blk.inc);
        let r = poly_blep_u32_inv(self.phase, blk.inc, blk.inc2, blk.inv_inc);
        let wrapped = self.phase < blk.inc;
        if wrapped {
            self.sub_polarity = -self.sub_polarity;
        }
        let mut x = 0.0;
        if blk.mix.saw != 0.0 || blk.mix.tri != 0.0 {
            let raw = ((self.phase ^ PHASE_SIGN_BIT) as i32) as f32 * Q31_TO_F32;
            if blk.mix.saw != 0.0 {
                x += blk.mix.saw * (raw - r);
            }
            if blk.mix.tri != 0.0 {
                x += blk.mix.tri * (1.0 - TRI_SLOPE * raw.abs());
            }
        }
        if blk.mix.pulse != 0.0 {
            let pulse = (if self.phase < blk.pulse_width_u32 {
                1.0
            } else {
                -1.0
            }) + r
                - poly_blep_u32_inv(
                    self.phase.wrapping_sub(blk.pulse_width_u32),
                    blk.inc,
                    blk.inc2,
                    blk.inv_inc,
                )
                - blk.pulse_dc;
            x += blk.mix.pulse * pulse;
        }
        if blk.mix.sub != 0.0 {
            let sub_s = self.sub_polarity
                + if wrapped {
                    self.sub_polarity * r
                } else {
                    -self.sub_polarity * r
                };
            x += blk.mix.sub * sub_s;
        }
        if blk.mix.noise != 0.0 {
            x += blk.mix.noise * next_noise();
        }
        x
    }
}

// ── 4-Pole TPT Resonant Ladder Filter ────────────────────────────────────────

/// Per-sub-block glided cutoff (`g / (1 + g)`) and zero-delay feedback denominator
/// (`1 / (1 + k * g^4)`) for [`CompactTptLadder4`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LadderBlockRamp {
    pub gg: f32,
    pub g_step: f32,
    pub den: f32,
    pub den_step: f32,
    pub k: f32,
}

impl LadderBlockRamp {
    /// Advances `gg` and `den` by one sample step inside a sub-block loop.
    #[inline(always)]
    pub fn step(&mut self) {
        self.gg += self.g_step;
        self.den += self.den_step;
    }
}

/// Zero-heap 4-pole ZDF/TPT resonant low-pass ladder filter with single-`cubic_sat` saturation
/// and per-sub-block coefficient gliding (`0` per-sample divisions).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompactTptLadder4 {
    pub s: [f32; 4],
    pub gcut: f32,
}

impl CompactTptLadder4 {
    /// Creates a cleared ladder filter.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            s: [0.0; 4],
            gcut: 0.0,
        }
    }

    /// Clears the four integrator states (and optionally clears the cutoff glide memory).
    #[inline]
    pub const fn reset(&mut self, reset_cutoff: bool) {
        self.s = [0.0; 4];
        if reset_cutoff {
            self.gcut = 0.0;
        }
    }

    /// Prepares a linear cutoff & feedback-denominator ramp for a sub-block of length `1 / inv_sub`.
    ///
    /// `tan_g` is the pre-warped `tan(π * fc / fs)` gain; `k` is the resonance feedback (`0..~4.2`).
    #[inline(always)]
    pub fn prepare_block(&mut self, tan_g: f32, k: f32, inv_sub: f32) -> LadderBlockRamp {
        let gt = tan_g / (1.0 + tan_g);
        let g0 = if self.gcut > 0.0 { self.gcut } else { gt };
        self.gcut = gt;
        let g0_2 = g0 * g0;
        let gt_2 = gt * gt;
        let den0 = 1.0 / (1.0 + k * g0_2 * g0_2);
        let den1 = 1.0 / (1.0 + k * gt_2 * gt_2);
        LadderBlockRamp {
            gg: g0,
            g_step: (gt - g0) * inv_sub,
            den: den0,
            den_step: (den1 - den0) * inv_sub,
            k,
        }
    }

    #[inline(always)]
    fn feedback_sum(&self, gg: f32) -> f32 {
        (1.0 - gg) * (self.s[3] + gg * (self.s[2] + gg * (self.s[1] + gg * self.s[0])))
    }

    #[inline(always)]
    fn tick_stages(&mut self, u: f32, gg: f32) -> f32 {
        let v1 = (u - self.s[0]) * gg;
        let y1 = v1 + self.s[0];
        self.s[0] = y1 + v1;

        let v2 = (y1 - self.s[1]) * gg;
        let y2 = v2 + self.s[1];
        self.s[1] = y2 + v2;

        let v3 = (y2 - self.s[2]) * gg;
        let y3 = v3 + self.s[2];
        self.s[2] = y3 + v3;

        let v4 = (y3 - self.s[3]) * gg;
        let y4 = v4 + self.s[3];
        self.s[3] = y4 + v4;
        y4
    }

    /// Processes one sample with linear ZDF solution and soft-clipped feedback input
    /// (`y4 = (g^4 * x + sum) * den; u = cubic_sat(x - k * y4)` — IR3109 / Juno character).
    #[inline(always)]
    pub fn tick_input_clip(&mut self, x: f32, ramp: &mut LadderBlockRamp) -> f32 {
        ramp.step();
        let gg = ramp.gg;
        let g2 = gg * gg;
        let g4 = g2 * g2;
        let sum = self.feedback_sum(gg);
        let y4 = (g4 * x + sum) * ramp.den;
        let u = cubic_sat(x - ramp.k * y4);
        self.tick_stages(u, gg)
    }

    /// Processes one sample with pre-filter drive folded into the ZDF feedback saturation
    /// (`u = cubic_sat((x * drive - k * sum) * den)` — aggressive monosynth ladder character).
    #[inline(always)]
    pub fn tick_driven_loop(&mut self, x: f32, drive: f32, ramp: &mut LadderBlockRamp) -> f32 {
        ramp.step();
        let gg = ramp.gg;
        let sum = self.feedback_sum(gg);
        let u = cubic_sat((x * drive - ramp.k * sum) * ramp.den);
        self.tick_stages(u, gg)
    }
}

// ── Energy-stable SAV Hertzian contact solver ────────────────────────────────

/// Scalar Auxiliary Variable (SAV) energy-stable Hertzian contact solver (`a = 3/2`).
///
/// Tracks `psi = sqrt(2V)` at the previous half-step along with current and prior
/// penetration `eta`, giving a closed-form linear update that stays energy-stable
/// for arbitrary contact stiffness.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SavContact {
    pub psi: f32,
    pub eta: f32,
    pub eta_prev: f32,
}

impl SavContact {
    /// Zeroed contact state (no penetration, zero auxiliary energy).
    pub const ZERO: Self = Self {
        psi: 0.0,
        eta: 0.0,
        eta_prev: 0.0,
    };

    /// Creates a zeroed contact state.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::ZERO
    }

    /// Computes the closed-form contact force for this step and advances state.
    ///
    /// `free_eta` is the penetration if no contact force acted, `compliance` is the
    /// penetration drop per unit force, and `stiffness` is the `a = 3/2` stiffness `K`.
    #[inline(always)]
    pub fn step_force(&mut self, free_eta: f32, compliance: f32, stiffness: f32) -> f32 {
        let g = if self.eta > 0.0 {
            sqrt_f32(SAV_HERTZ_SCALE * stiffness) * sqrt_f32(sqrt_f32(self.eta))
        } else {
            0.0
        };
        let gg4 = SAV_QUARTER * g * g;
        let force = (g * self.psi + gg4 * (free_eta - self.eta_prev)) / (1.0 + compliance * gg4);
        let next = free_eta - compliance * force;
        self.psi += SAV_HALF * g * (next - self.eta_prev);
        if self.eta <= 0.0 && next <= 0.0 {
            self.psi = 0.0;
        }
        self.eta_prev = self.eta;
        self.eta = next;
        force
    }
}

// ── Unit-peak 2-pole RBJ bandpass resonators ─────────────────────────────────

/// Compact 2-pole RBJ unit-peak bandpass resonator coefficients for
/// `y[n] = b0 * (x[n] - x[n - 2]) + a1 * y[n - 1] - a2 * y[n - 2]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResonatorCoeffs {
    pub b0: f32,
    pub a1: f32,
    pub a2: f32,
}

impl ResonatorCoeffs {
    /// Zeroed (bypassed) resonator coefficients.
    pub const ZERO: Self = Self {
        b0: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// Designs a constant-0-dB-peak RBJ bandpass resonator at `freq_hz` and quality `q`.
    #[inline]
    #[must_use]
    pub fn bandpass(sample_rate: f32, freq_hz: f32, q: f32) -> Self {
        let clamped_hz = freq_hz.min(sample_rate * RESONATOR_MAX_NYQUIST_RATIO);
        let c = BiquadCoeffs::bandpass(sample_rate, clamped_hz, q);
        Self {
            b0: biquad_real_to_f32(c.b0),
            a1: -biquad_real_to_f32(c.a1),
            a2: biquad_real_to_f32(c.a2),
        }
    }
}

/// Single unit-peak 2-pole resonator with dry/wet mix (e.g. a marimba/bar tube resonator).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPoleResonator {
    on: bool,
    coeffs: ResonatorCoeffs,
    dry: f32,
    wet: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Default for TwoPoleResonator {
    fn default() -> Self {
        Self::OFF
    }
}

impl TwoPoleResonator {
    /// Bypassed resonator constant.
    pub const OFF: Self = Self {
        on: false,
        coeffs: ResonatorCoeffs::ZERO,
        dry: 1.0,
        wet: 0.0,
        x1: 0.0,
        x2: 0.0,
        y1: 0.0,
        y2: 0.0,
    };

    /// Builds an active resonator tuned to `freq_hz` with quality `q` and explicit dry/wet gains.
    #[inline]
    #[must_use]
    pub fn at(sample_rate: f32, freq_hz: f32, q: f32, dry: f32, wet: f32) -> Self {
        Self {
            on: true,
            coeffs: ResonatorCoeffs::bandpass(sample_rate, freq_hz, q),
            dry,
            wet,
            ..Self::OFF
        }
    }

    /// True while the resonator is enabled.
    #[inline]
    #[must_use]
    pub const fn is_on(&self) -> bool {
        self.on
    }

    /// Clears delay state while keeping coefficients and mix settings.
    #[inline]
    pub const fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Processes a single sample through the resonator and dry/wet mix.
    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let y =
            self.coeffs.b0 * (x - self.x2) + self.coeffs.a1 * self.y1 - self.coeffs.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        self.dry * x + self.wet * y
    }
}

/// Static specification of one resonant mode in a [`StereoResonatorBank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResonatorBandSpec {
    pub freq_hz: f32,
    pub q: f32,
    pub gain_db: f32,
}

/// Mixing parameters for [`StereoResonatorBank::configure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResonatorBankMix {
    pub sample_rate: f32,
    pub norm: f32,
    pub amount: f32,
    pub dry_at_full: f32,
    pub cross_feed: f32,
}

/// Parallel `N`-band stereo acoustic body resonator bank driven by stereo mid.
///
/// Even bands lean left and odd bands lean right, cross-blended by `cross_feed` to create
/// natural modal radiation width without heap allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoResonatorBank<const N: usize> {
    on: bool,
    b0: [f32; N],
    a1: [f32; N],
    a2: [f32; N],
    gain: [f32; N],
    dry: f32,
    cross_feed: f32,
    x1: f32,
    x2: f32,
    y1: [f32; N],
    y2: [f32; N],
}

impl<const N: usize> Default for StereoResonatorBank<N> {
    fn default() -> Self {
        Self::OFF
    }
}

impl<const N: usize> StereoResonatorBank<N> {
    /// Bypassed bank constant.
    pub const OFF: Self = Self {
        on: false,
        b0: [0.0; N],
        a1: [0.0; N],
        a2: [0.0; N],
        gain: [0.0; N],
        dry: 1.0,
        cross_feed: 0.0,
        x1: 0.0,
        x2: 0.0,
        y1: [0.0; N],
        y2: [0.0; N],
    };

    /// True while the bank is active.
    #[inline]
    #[must_use]
    pub const fn is_on(&self) -> bool {
        self.on
    }

    /// Disables and clears the resonator bank.
    #[inline]
    pub const fn disable(&mut self) {
        *self = Self::OFF;
    }

    /// Configures the bank from static mode specs, preserving ringing state if already active.
    pub fn configure(&mut self, bands: &[ResonatorBandSpec; N], mix: ResonatorBankMix) {
        if mix.amount <= 0.0 {
            self.disable();
            return;
        }
        if !self.on {
            *self = Self::OFF;
        }
        self.on = true;
        let amount = mix.amount.clamp(0.0, 1.0);
        let cross = mix.cross_feed.clamp(0.0, 1.0);
        self.dry = 1.0 - (1.0 - mix.dry_at_full) * amount;
        self.cross_feed = cross;
        let wet = amount * mix.norm / (1.0 + cross);
        for (i, band) in bands.iter().enumerate() {
            let c = ResonatorCoeffs::bandpass(mix.sample_rate, band.freq_hz, band.q);
            self.b0[i] = c.b0;
            self.a1[i] = c.a1;
            self.a2[i] = c.a2;
            self.gain[i] = wet * fast_exp2(band.gain_db * DB_TO_LOG2_AMP);
        }
    }

    /// Clears delay states while preserving coefficients and mix gains.
    #[inline]
    pub const fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = [0.0; N];
        self.y2 = [0.0; N];
    }

    /// Runs `left` and `right` through the bank in place.
    #[cfg_attr(target_os = "none", inline(never))]
    pub fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let (b0, a1, a2, gain) = (self.b0, self.a1, self.a2, self.gain);
        let (mut y1, mut y2) = (self.y1, self.y2);
        let (mut x1, mut x2) = (self.x1, self.x2);
        let dry = self.dry;
        let cross = self.cross_feed;
        let mut i = 0;
        while i < n {
            let x = RESONATOR_MID_SCALE * (left[i] + right[i]);
            let d = x - x2;
            let (mut even, mut odd) = (0.0_f32, 0.0_f32);
            let mut k = 0;
            while k + 1 < N {
                let ye = b0[k] * d + a1[k] * y1[k] - a2[k] * y2[k];
                y2[k] = y1[k];
                y1[k] = ye;
                even += gain[k] * ye;
                let j = k + 1;
                let yo = b0[j] * d + a1[j] * y1[j] - a2[j] * y2[j];
                y2[j] = y1[j];
                y1[j] = yo;
                odd += gain[j] * yo;
                k += 2;
            }
            if k < N {
                let ye = b0[k] * d + a1[k] * y1[k] - a2[k] * y2[k];
                y2[k] = y1[k];
                y1[k] = ye;
                even += gain[k] * ye;
            }
            x2 = x1;
            x1 = x;
            left[i] = dry * left[i] + even + cross * odd;
            right[i] = dry * right[i] + odd + cross * even;
            i += 1;
        }
        self.y1 = y1;
        self.y2 = y2;
        self.x1 = x1;
        self.x2 = x2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_math::trig::fast_tan_for_filter;

    #[test]
    fn sub_block_adsr_mul_and_step_lifecycle() {
        let mut mul_env = SubBlockAdsr::new();
        let c = AdsrMulCoeffs {
            attack_target: 1.3,
            attack_mul: 0.7,
            decay_mul: 0.8,
            sustain: 0.5,
            release_mul: 0.6,
        };
        assert!(!mul_env.is_active());
        mul_env.trigger();
        for _ in 0..16 {
            mul_env.tick_mul(&c);
        }
        assert_eq!(mul_env.stage, AdsrStage::Decay);
        assert!((mul_env.level - 0.5).abs() < 0.05);
        mul_env.release();
        let mut stopped = false;
        for _ in 0..64 {
            mul_env.tick_mul(&c);
            if mul_env.finish_release_if_below(1e-4) {
                stopped = true;
                break;
            }
        }
        assert!(stopped && !mul_env.is_active() && mul_env.level == 0.0);

        let mut step_env = SubBlockAdsr::new();
        let sc = AdsrStepCoeffs {
            attack_target: 1.25,
            attack_step: 0.35,
            decay_step: 0.25,
            sustain: 0.4,
            release_step: 0.4,
        };
        step_env.trigger();
        for _ in 0..16 {
            step_env.tick_step(&sc, 1e-4);
        }
        assert_eq!(step_env.stage, AdsrStage::Decay);
        step_env.release();
        for _ in 0..64 {
            step_env.tick_step(&sc, 1e-4);
        }
        assert!(!step_env.is_active());
    }

    #[test]
    fn blep_dco_generates_bounded_finite_mix() {
        let mut dco = BlepDco::new();
        let blk = BlepDcoBlock::new(
            440.0,
            1.0 / 48_000.0,
            0.35,
            BlepDcoMix {
                saw: 0.5,
                pulse: 0.5,
                tri: 0.25,
                sub: 0.5,
                noise: 0.1,
            },
        );
        let mut peak = 0.0_f32;
        for _ in 0..512 {
            let s = dco.next_sample(&blk, || 0.25);
            assert!(s.is_finite());
            peak = peak.max(s.abs());
        }
        assert!(peak > 0.2 && peak < 2.5, "unexpected DCO peak {peak}");
    }

    #[test]
    fn compact_tpt_ladder4_attenuates_high_frequencies_and_stays_stable() {
        let mut lp = CompactTptLadder4::new();
        let tan_g = fast_tan_for_filter(300.0, 1.0 / 48_000.0);
        let mut dc_out = 0.0_f32;
        for _ in 0..64 {
            let mut ramp = lp.prepare_block(tan_g, 0.0, 1.0 / 16.0);
            for _ in 0..16 {
                dc_out = lp.tick_input_clip(0.1, &mut ramp);
            }
        }
        assert!(
            (dc_out - cubic_sat(0.1)).abs() < 1e-3,
            "DC gain drifted: {dc_out} vs {}",
            cubic_sat(0.1)
        );

        // Nyquist alternating signal must be strongly attenuated at 300 Hz cutoff.
        let mut nyq_peak = 0.0_f32;
        let mut lp2 = CompactTptLadder4::new();
        for blk in 0..8 {
            let mut ramp = lp2.prepare_block(tan_g, 3.8, 1.0 / 16.0);
            for i in 0..16 {
                let x = if (blk * 16 + i) % 2 == 0 { 0.8 } else { -0.8 };
                let y = lp2.tick_driven_loop(x, 2.0, &mut ramp);
                assert!(y.is_finite());
                nyq_peak = nyq_peak.max(y.abs());
            }
        }
        assert!(nyq_peak < 0.02, "Nyquist leaked through ladder: {nyq_peak}");
    }

    #[test]
    fn sav_contact_bounces_without_blowup() {
        let mut contact = SavContact::new();
        let mut y = 0.0_f32;
        let mut yp = -0.02_f32;
        let mut peak_force = 0.0_f32;
        for _ in 0..128 {
            let y_free = 2.0 * y - yp;
            let f = contact.step_force(y_free, 0.05, 50_000.0);
            assert!(f.is_finite());
            peak_force = peak_force.max(f.abs());
            yp = y;
            y = y_free - 0.05 * f;
        }
        assert!(peak_force > 0.01 && peak_force < 1_000.0);
    }

    #[test]
    fn resonators_boost_center_frequency_and_preserve_stereo_width() {
        let mut tube = TwoPoleResonator::at(24_000.0, 1_000.0, 16.0, 0.0, 1.0);
        let mut peak_at_fc = 0.0_f32;
        for i in 0..512 {
            let x = libm::sinf(core::f32::consts::TAU * 1_000.0 * (i as f32) / 24_000.0);
            let y = tube.process(x);
            if i > 256 {
                peak_at_fc = peak_at_fc.max(y.abs());
            }
        }
        assert!(
            (peak_at_fc - 1.0).abs() < 0.05,
            "unit-peak resonator gain drifted: {peak_at_fc}"
        );

        let bands = [
            ResonatorBandSpec {
                freq_hz: 200.0,
                q: 10.0,
                gain_db: 3.0,
            },
            ResonatorBandSpec {
                freq_hz: 450.0,
                q: 10.0,
                gain_db: 3.0,
            },
            ResonatorBandSpec {
                freq_hz: 900.0,
                q: 8.0,
                gain_db: 0.0,
            },
            ResonatorBandSpec {
                freq_hz: 1_800.0,
                q: 5.0,
                gain_db: -2.0,
            },
        ];
        let mut bank = StereoResonatorBank::<4>::OFF;
        bank.configure(
            &bands,
            ResonatorBankMix {
                sample_rate: 24_000.0,
                norm: 1.4,
                amount: 0.8,
                dry_at_full: 0.25,
                cross_feed: 0.55,
            },
        );
        assert!(bank.is_on());
        let mut l = [0.0_f32; 64];
        let mut r = [0.0_f32; 64];
        l[0] = 1.0;
        r[0] = 1.0;
        bank.process_in_place(&mut l, &mut r);
        let diff_energy: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        assert!(diff_energy > 1e-4, "stereo bank should produce L/R spread");
    }
}
