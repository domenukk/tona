//! Compact zero-allocation-RT stereo room processors: `i16`-backed ping-pong delay
//! and 24 kHz half-rate modulated Dattorro figure-eight plate reverb.
//!
//! Designed for both embedded MCUs (512 KiB SRAM budgets where a single contiguous
//! [`CompactRoomBuffers`] box prevents allocator fragmentation) and low-CPU host mixing.

use alloc::boxed::Box;

use crate::{
    dsp::math::cubic_sat,
    fast_math::trig::fast_sin_norm,
    resample::polyphase_iir::{
        HIIR_2X_STAGE_COEFFS_A0, HIIR_2X_STAGE_COEFFS_A1, HalfBandDownsampler, HalfBandUpsampler,
    },
};

/// Stereo sample pair returned by compact delay readers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompactStereoSample {
    pub l: f32,
    pub r: f32,
}

const I16_FULL_SCALE: f32 = 32_767.0;
const INV_I16_FULL_SCALE: f32 = 1.0 / I16_FULL_SCALE;
const HALF_MONO_SCALE: f32 = 0.5;
const DELAY_GLIDE_SNAP: f32 = 1.0e-4;
const DEFAULT_DELAY_GLIDE: f32 = 0.0005;

/// Default delay line capacity (`36,000` samples = `0.75 s` at `48 kHz`, `144 KiB` stereo in `i16`).
pub const DEFAULT_COMPACT_DELAY_LEN: usize = 36_000;

/// Quantizes a float sample through smooth [`cubic_sat`] into signed 16-bit delay storage.
#[inline(always)]
#[must_use]
fn to_i16_sat(x: f32) -> i16 {
    (cubic_sat(x) * I16_FULL_SCALE) as i16
}

/// Stereo `i16` circular delay line buffers (`2 * N * 2` bytes).
#[repr(C)]
pub struct CompactDelayLines<const N: usize = DEFAULT_COMPACT_DELAY_LEN> {
    pub l: [i16; N],
    pub r: [i16; N],
}

impl<const N: usize> core::fmt::Debug for CompactDelayLines<N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompactDelayLines")
            .field("len", &N)
            .finish_non_exhaustive()
    }
}

impl<const N: usize> CompactDelayLines<N> {
    /// Allocates zero-initialized delay lines directly on the heap without stack staging.
    #[must_use]
    pub fn new_zeroed_box() -> Box<Self> {
        // SAFETY: `CompactDelayLines` contains only plain `[i16; N]` arrays where all-zero bits are valid.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }

    /// Zeroes both delay lines in place without reallocating.
    pub fn clear(&mut self) {
        self.l.fill(0);
        self.r.fill(0);
    }
}

/// Block-rate parameters for [`CompactPingPongDelay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactPingPongParams {
    /// Target delay length in samples (clamped to `[1.0, N - 4]`).
    pub delay_samples: f32,
    /// Feedback gain (`0.0..=0.95`).
    pub feedback: f32,
    /// One-pole low-pass feedback damping (`0.0` bright .. `0.95` dark).
    pub damping: f32,
    /// Cross-feed stereo ping-pong amount (`0.0` dual-mono .. `1.0` full ping-pong).
    pub ping_pong: f32,
    /// Per-sample exponential time-glide coefficient (default `0.0005`).
    pub glide_coeff: f32,
}

impl Default for CompactPingPongParams {
    fn default() -> Self {
        Self {
            delay_samples: 24_000.0,
            feedback: 0.368,
            damping: 0.39,
            ping_pong: 1.0,
            glide_coeff: DEFAULT_DELAY_GLIDE,
        }
    }
}

/// Lightweight stereo ping-pong delay state paired with external [`CompactDelayLines`].
///
/// Separates the tiny scalar state (`24` bytes) from the bulk `i16` storage so callers
/// can pack delay and reverb lines into one contiguous [`CompactRoomBuffers`] allocation.
#[derive(Debug, Clone, Copy)]
pub struct CompactPingPongDelay<const N: usize = DEFAULT_COMPACT_DELAY_LEN> {
    write_idx: usize,
    cur_delay: f32,
    lp: [f32; 2],
}

const DEFAULT_INITIAL_DELAY_SAMPLES: f32 = 24_000.0;

impl<const N: usize> Default for CompactPingPongDelay<N> {
    fn default() -> Self {
        Self::new(DEFAULT_INITIAL_DELAY_SAMPLES)
    }
}

impl<const N: usize> CompactPingPongDelay<N> {
    #[inline]
    const fn max_delay_samples() -> f32 {
        let max_len = N.saturating_sub(4);
        (if max_len > 1 { max_len } else { 1 }) as f32
    }

    #[inline]
    const fn clamp_delay(delay_samples: f32) -> f32 {
        let max = Self::max_delay_samples();
        if delay_samples >= 1.0 {
            if delay_samples <= max {
                delay_samples
            } else {
                max
            }
        } else {
            1.0
        }
    }

    /// Creates a new delay state initialized at `initial_delay_samples`
    /// (clamped to `[1.0, (N.saturating_sub(4)).max(1)]`).
    #[inline]
    #[must_use]
    pub const fn new(initial_delay_samples: f32) -> Self {
        Self {
            write_idx: 0,
            cur_delay: Self::clamp_delay(initial_delay_samples),
            lp: [0.0; 2],
        }
    }

    /// Resets filter state and snaps delay length to `target_delay_samples`
    /// (clamped to `[1.0, (N.saturating_sub(4)).max(1)]`).
    #[inline]
    pub const fn reset(&mut self, target_delay_samples: f32) {
        self.lp = [0.0; 2];
        self.cur_delay = Self::clamp_delay(target_delay_samples);
    }

    /// Sets the current smoothed delay position immediately (no glide),
    /// clamped to `[1.0, (N.saturating_sub(4)).max(1)]`.
    #[inline]
    pub const fn snap_delay(&mut self, delay_samples: f32) {
        self.cur_delay = Self::clamp_delay(delay_samples);
    }

    #[inline(always)]
    fn interp_pair(
        lines: &CompactDelayLines<N>,
        i: usize,
        j: usize,
        frac: f32,
    ) -> CompactStereoSample {
        let al = f32::from(lines.l[i]);
        let ar = f32::from(lines.r[i]);
        CompactStereoSample {
            l: (al + frac * (f32::from(lines.l[j]) - al)) * INV_I16_FULL_SCALE,
            r: (ar + frac * (f32::from(lines.r[j]) - ar)) * INV_I16_FULL_SCALE,
        }
    }

    #[inline(always)]
    fn read_pair(lines: &CompactDelayLines<N>, w: usize, delay: f32) -> CompactStereoSample {
        let mut pos = w as f32 - delay;
        if pos < 0.0 {
            pos += N as f32;
        }
        let i = (pos as usize).min(N - 1);
        let frac = pos - i as f32;
        let j = if i + 1 >= N { 0 } else { i + 1 };
        Self::interp_pair(lines, i, j, frac)
    }

    #[inline(always)]
    fn split_disjoint_slices(
        buf: &mut [i16; N],
        ri: usize,
        w: usize,
        n: usize,
    ) -> (&[i16], &mut [i16]) {
        if ri < w {
            let (before_w, from_w) = buf.split_at_mut(w);
            (&before_w[ri..=(ri + n)], &mut from_w[..n])
        } else {
            let (before_ri, from_ri) = buf.split_at_mut(ri);
            (&from_ri[..=n], &mut before_ri[w..w + n])
        }
    }

    /// Processes a stereo send block in place: `l`/`r` contain send inputs on entry and
    /// receive wet echo returns on exit (avoids extra scratch buffers on small MCUs).
    #[inline(always)]
    pub fn process_send_in_place(
        &mut self,
        lines: &mut CompactDelayLines<N>,
        l: &mut [f32],
        r: &mut [f32],
        params: CompactPingPongParams,
    ) {
        let n = l.len().min(r.len());
        if N == 0 || n == 0 {
            return;
        }
        let target = Self::clamp_delay(params.delay_samples);
        let fb = params.feedback;
        let one_m_dmp = 1.0 - params.damping;
        let pp = params.ping_pong;
        let one_m_pp = 1.0 - pp;
        let glide = params.glide_coeff;

        let mut cur = Self::clamp_delay(self.cur_delay);
        let mut w = self.write_idx;
        if w >= N {
            w = 0;
        }
        let [mut lp0, mut lp1] = self.lp;

        let steady = (cur - target).abs() < DELAY_GLIDE_SNAP;
        if steady {
            cur = target;
            let mut pos = w as f32 - cur;
            if pos < 0.0 {
                pos += N as f32;
            }
            let mut ri = (pos as usize).min(N - 1);
            let frac = pos - ri as f32;

            // Fast non-wrapping disjoint path (>99% of steady blocks): single upfront slice
            // check, zero per-sample bounds checks or ring wrap branches.
            let disjoint = ri + n < N && w + n <= N && (ri + n < w || w + n <= ri);
            if disjoint {
                let (rd_l, wr_l) = Self::split_disjoint_slices(&mut lines.l, ri, w, n);
                let (rd_r, wr_r) = Self::split_disjoint_slices(&mut lines.r, ri, w, n);
                for (((sl, sr), (pair_l, pair_r)), (dst_l, dst_r)) in l[..n]
                    .iter_mut()
                    .zip(&mut r[..n])
                    .zip(rd_l.windows(2).zip(rd_r.windows(2)))
                    .zip(wr_l.iter_mut().zip(wr_r.iter_mut()))
                {
                    let xl = *sl;
                    let xr = *sr;
                    let al = f32::from(pair_l[0]);
                    let ar = f32::from(pair_r[0]);
                    let dl = (al + frac * (f32::from(pair_l[1]) - al)) * INV_I16_FULL_SCALE;
                    let dr = (ar + frac * (f32::from(pair_r[1]) - ar)) * INV_I16_FULL_SCALE;
                    lp0 += (dl - lp0) * one_m_dmp;
                    lp1 += (dr - lp1) * one_m_dmp;
                    let mono = xl * HALF_MONO_SCALE + xr * HALF_MONO_SCALE;
                    let wl = pp * (mono + fb * lp1) + one_m_pp * (xl + fb * lp0);
                    let wr = pp * (fb * lp0) + one_m_pp * (xr + fb * lp1);
                    *dst_l = to_i16_sat(wl);
                    *dst_r = to_i16_sat(wr);
                    *sl = dl;
                    *sr = dr;
                }
                w += n;
                if w >= N {
                    w = 0;
                }
            } else {
                for (sl, sr) in l[..n].iter_mut().zip(&mut r[..n]) {
                    let xl = *sl;
                    let xr = *sr;
                    let rj = if ri + 1 >= N { 0 } else { ri + 1 };
                    let CompactStereoSample { l: dl, r: dr } =
                        Self::interp_pair(lines, ri, rj, frac);
                    ri = rj;
                    lp0 += (dl - lp0) * one_m_dmp;
                    lp1 += (dr - lp1) * one_m_dmp;
                    let mono = xl * HALF_MONO_SCALE + xr * HALF_MONO_SCALE;
                    let wl = pp * (mono + fb * lp1) + one_m_pp * (xl + fb * lp0);
                    let wr = pp * (fb * lp0) + one_m_pp * (xr + fb * lp1);
                    lines.l[w] = to_i16_sat(wl);
                    lines.r[w] = to_i16_sat(wr);
                    w += 1;
                    if w >= N {
                        w = 0;
                    }
                    *sl = dl;
                    *sr = dr;
                }
            }
        } else {
            for (sl, sr) in l[..n].iter_mut().zip(&mut r[..n]) {
                let xl = *sl;
                let xr = *sr;
                cur += (target - cur) * glide;
                let CompactStereoSample { l: dl, r: dr } = Self::read_pair(lines, w, cur);
                lp0 += (dl - lp0) * one_m_dmp;
                lp1 += (dr - lp1) * one_m_dmp;
                let mono = xl * HALF_MONO_SCALE + xr * HALF_MONO_SCALE;
                let wl = pp * (mono + fb * lp1) + one_m_pp * (xl + fb * lp0);
                let wr = pp * (fb * lp0) + one_m_pp * (xr + fb * lp1);
                lines.l[w] = to_i16_sat(wl);
                lines.r[w] = to_i16_sat(wr);
                w += 1;
                if w >= N {
                    w = 0;
                }
                *sl = dl;
                *sr = dr;
            }
        }
        self.cur_delay = cur;
        self.write_idx = w;
        self.lp = [lp0, lp1];
    }

    /// Processes a stereo send block (`in_l`, `in_r`), writing wet echo returns into
    /// (`out_l`, `out_r`). Uses a steady-state integer-step fast path whenever `cur_delay`
    /// has converged to `params.delay_samples`.
    #[inline(always)]
    pub fn process_send_block(
        &mut self,
        lines: &mut CompactDelayLines<N>,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        params: CompactPingPongParams,
    ) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        out_l[..n].copy_from_slice(&in_l[..n]);
        out_r[..n].copy_from_slice(&in_r[..n]);
        self.process_send_in_place(lines, &mut out_l[..n], &mut out_r[..n], params);
    }

    /// In-place wet mix (`l += wet_mix * echo_l`, `r += wet_mix * echo_r`) for single-insert chains.
    #[inline(always)]
    pub fn process_insert_in_place(
        &mut self,
        lines: &mut CompactDelayLines<N>,
        l: &mut [f32],
        r: &mut [f32],
        wet_mix: f32,
        params: CompactPingPongParams,
    ) {
        let n = l.len().min(r.len());
        if N == 0 || n == 0 {
            return;
        }
        let target = Self::clamp_delay(params.delay_samples);
        let fb = params.feedback;
        let one_m_dmp = 1.0 - params.damping;
        let pp = params.ping_pong;
        let one_m_pp = 1.0 - pp;
        let glide = params.glide_coeff;

        let mut cur = Self::clamp_delay(self.cur_delay);
        let mut w = self.write_idx;
        let [mut lp0, mut lp1] = self.lp;
        for (x, y) in l[..n].iter_mut().zip(r[..n].iter_mut()) {
            cur += (target - cur) * glide;
            let CompactStereoSample { l: dl, r: dr } = Self::read_pair(lines, w, cur);
            lp0 += (dl - lp0) * one_m_dmp;
            lp1 += (dr - lp1) * one_m_dmp;
            let mono = *x * HALF_MONO_SCALE + *y * HALF_MONO_SCALE;
            let wl = pp * (mono + fb * lp1) + one_m_pp * (*x + fb * lp0);
            let wr = pp * (fb * lp0) + one_m_pp * (*y + fb * lp1);
            lines.l[w] = to_i16_sat(wl);
            lines.r[w] = to_i16_sat(wr);
            w += 1;
            if w >= N {
                w = 0;
            }
            *x += wet_mix * dl;
            *y += wet_mix * dr;
        }
        self.cur_delay = cur;
        self.write_idx = w;
        self.lp = [lp0, lp1];
    }
}

// ── 24 kHz Half-Rate Modulated Dattorro Plate Reverb ───────────────────────────

/// Maximum pre-delay samples in the 24 kHz plate tank (`~85 ms`).
pub const COMPACT_PLATE_MAX_PREDELAY: u32 = 2_040;
/// Sub-chunk frames processed per pass inside [`CompactPlateReverb`] (keeps Core-1 stack small).
const PLATE_SCRATCH_CHUNK: usize = 64;
const PLATE_HALF_CHUNK: usize = PLATE_SCRATCH_CHUNK / 2;
const PLATE_HB_SECTIONS: usize = 3;

// Dattorro plate tap lengths scaled from 29,761 Hz to 24 kHz.
const EXC: f32 = 14.0;
const IN1: u32 = 115;
const IN2: u32 = 87;
const IN3: u32 = 306;
const IN4: u32 = 224;
const A1L: u32 = 542;
const A1R: u32 = 732;
const D1L: u32 = 3_591;
const D1R: u32 = 3_401;
const A2L: u32 = 1_452;
const A2R: u32 = 2_142;
const D2L: u32 = 3_000;
const D2R: u32 = 2_551;

const A1_N: usize = 1_024;
const A2L_N: usize = 2_048;
const A2R_N: usize = 4_096;
const TANK_N: usize = 4_096;
const PRE_N: usize = 2_048;

const _: () = {
    assert!((A1R + EXC as u32 + 1) < A1_N as u32);
    assert!(A2L < A2L_N as u32);
    assert!(A2R < A2R_N as u32);
    assert!(D1L < TANK_N as u32);
    assert!(D1R < TANK_N as u32);
    assert!(D2L < TANK_N as u32);
    assert!(D2R < TANK_N as u32);
    assert!(COMPACT_PLATE_MAX_PREDELAY < PRE_N as u32);
};

const INPUT_BW_ALPHA: f32 = 0.85;
const INPUT_DIFF1_GAIN: f32 = 0.75;
const INPUT_DIFF2_GAIN: f32 = 0.625;
const TANK_MOD_AP_GAIN: f32 = -0.7;
const TANK_DECAY_AP_GAIN: f32 = 0.5;
const TANK_LFO_RATE_HZ: f32 = 0.8;
const QUARTER_CYCLE: f32 = 0.25;

// Dattorro output tap offsets at 24 kHz.
const TAP_L0: u32 = 215;
const TAP_L1: u32 = 2_399;
const TAP_L2: u32 = 1_543;
const TAP_L3: u32 = 1_610;
const TAP_L4: u32 = 1_605;
const TAP_L5: u32 = 151;
const TAP_L6: u32 = 860;

const TAP_R0: u32 = 285;
const TAP_R1: u32 = 2_925;
const TAP_R2: u32 = 991;
const TAP_R3: u32 = 2_156;
const TAP_R4: u32 = 1_703;
const TAP_R5: u32 = 270;
const TAP_R6: u32 = 98;

/// Heap-allocated Dattorro figure-eight tank delay lines (~106 KiB).
#[repr(C)]
pub struct CompactPlateTank {
    in1: [f32; 128],
    in2: [f32; 128],
    in3: [f32; 512],
    in4: [f32; 256],
    a1: [[f32; A1_N]; 2],
    d1: [[f32; TANK_N]; 2],
    a2l: [f32; A2L_N],
    a2r: [f32; A2R_N],
    d2: [[f32; TANK_N]; 2],
    pre: [f32; PRE_N],
}

impl core::fmt::Debug for CompactPlateTank {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompactPlateTank")
            .field("tank_len", &TANK_N)
            .field("pre_len", &PRE_N)
            .finish_non_exhaustive()
    }
}

impl CompactPlateTank {
    /// Allocates a zero-initialized tank directly on the heap without stack staging.
    #[must_use]
    pub fn new_zeroed_box() -> Box<Self> {
        // SAFETY: `CompactPlateTank` contains only plain `[f32; N]` arrays where all-zero bits are valid.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }

    /// Zeroes all tank delay buffers in place.
    pub fn clear(&mut self) {
        self.in1.fill(0.0);
        self.in2.fill(0.0);
        self.in3.fill(0.0);
        self.in4.fill(0.0);
        self.a1[0].fill(0.0);
        self.a1[1].fill(0.0);
        self.d1[0].fill(0.0);
        self.d1[1].fill(0.0);
        self.a2l.fill(0.0);
        self.a2r.fill(0.0);
        self.d2[0].fill(0.0);
        self.d2[1].fill(0.0);
        self.pre.fill(0.0);
    }
}

/// Contiguous single-box allocation packing both [`CompactDelayLines`] and [`CompactPlateTank`]
/// (`~250 KiB` total for `DELAY_N = 36_000`) to avoid allocator fragmentation on small MCUs.
#[repr(C)]
#[derive(Debug)]
pub struct CompactRoomBuffers<const DELAY_N: usize = DEFAULT_COMPACT_DELAY_LEN> {
    pub delay: CompactDelayLines<DELAY_N>,
    pub plate: CompactPlateTank,
}

impl<const DELAY_N: usize> CompactRoomBuffers<DELAY_N> {
    /// Allocates both room delay lines and plate tank in one contiguous zeroed heap block.
    #[must_use]
    pub fn new_zeroed_box() -> Box<Self> {
        // SAFETY: Both `delay` and `plate` consist solely of `i16`/`f32` arrays where zero bits are valid.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }

    /// Zeroes both delay and plate buffers in place.
    pub fn clear(&mut self) {
        self.delay.clear();
        self.plate.clear();
    }
}

/// Resampling quality for [`CompactPlateReverb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompactPlateQuality {
    /// Polyphase half-band IIR (`HIIR`) band-limited 48 kHz <-> 24 kHz conversion.
    #[default]
    Hq,
    /// Legacy pair-averaging / linear midpoint resampling.
    Classic,
}

/// Block-rate parameters for [`CompactPlateReverb`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactPlateParams {
    /// Tank feedback decay (`0.25..=0.98`).
    pub decay: f32,
    /// Tank damping (`0.02..=0.82`; higher = darker).
    pub damping: f32,
    /// Pre-delay in 24 kHz tank samples (`0..=2040`, up to ~85 ms).
    pub pre_delay_samples: u32,
    /// Reciprocal host sample rate (`1.0 / 48_000.0`).
    pub inv_sample_rate: f32,
    /// Resampling quality (`Hq` HIIR or `Classic`).
    pub quality: CompactPlateQuality,
}

impl Default for CompactPlateParams {
    fn default() -> Self {
        Self {
            decay: 0.688,
            damping: 0.34,
            pre_delay_samples: 204,
            inv_sample_rate: 1.0 / 48_000.0,
            quality: CompactPlateQuality::Hq,
        }
    }
}

#[derive(Clone, Copy)]
struct ModTap {
    idx: u32,
    frac: f32,
}

impl ModTap {
    #[inline(always)]
    fn from_delay(d: f32) -> Self {
        let idx = d as u32;
        Self {
            idx,
            frac: d - idx as f32,
        }
    }
}

#[derive(Clone, Copy)]
struct TankStepParams {
    m0: f32,
    m1: f32,
    dec: f32,
    damp: f32,
    pre_d: u32,
}

#[inline(always)]
fn rd<const N: usize>(b: &[f32; N], n: u32, d: u32) -> f32 {
    b[(n.wrapping_sub(d) as usize) & (N - 1)]
}

#[inline(always)]
fn wr<const N: usize>(b: &mut [f32; N], n: u32, x: f32) {
    b[(n as usize) & (N - 1)] = x;
}

#[inline(always)]
fn ap<const N: usize>(b: &mut [f32; N], n: u32, d: u32, x: f32, g: f32) -> f32 {
    let y = rd(b, n, d);
    let v = x - g * y;
    wr(b, n, v);
    y + g * v
}

#[inline(always)]
fn ap_mod_split<const N: usize>(b: &mut [f32; N], n: u32, tap: ModTap, x: f32, g: f32) -> f32 {
    let a = rd(b, n, tap.idx);
    let c = rd(b, n, tap.idx.wrapping_add(1));
    let y = a + tap.frac * (c - a);
    let v = x - g * y;
    wr(b, n, v);
    y + g * v
}

/// Dry/wet routing and optional mono send source for [`CompactPlateReverb`].
#[derive(Debug, Clone, Copy)]
pub struct CompactPlateMix<'a> {
    /// Optional mono send buffer (if `None`, `l + r` is summed as the reverb input).
    pub src_mono: Option<&'a [f32]>,
    /// Dry signal multiplier (`1.0` = additive send return onto existing stereo bus).
    pub dry: f32,
    /// Wet plate return multiplier.
    pub wet: f32,
}

impl<'a> CompactPlateMix<'a> {
    /// In-place wet/dry mix reading `(l + r)` directly from the destination stereo buffers.
    #[inline]
    #[must_use]
    pub const fn in_place(dry: f32, wet: f32) -> Self {
        Self {
            src_mono: None,
            dry,
            wet,
        }
    }

    /// Send-bus return mixing a separate mono send slice into the stereo bus.
    #[inline]
    #[must_use]
    pub const fn from_mono(src_mono: &'a [f32], dry: f32, wet: f32) -> Self {
        Self {
            src_mono: Some(src_mono),
            dry,
            wet,
        }
    }
}

/// Scalar + resampler state for the 24 kHz half-rate modulated Dattorro plate reverb.
#[derive(Debug, Clone, Copy)]
pub struct CompactPlateReverb {
    n: u32,
    lp: f32,
    last: [f32; 2],
    ph: f32,
    dmp: [f32; 2],
    classic_prev_y: [f32; 2],
    down: HalfBandDownsampler<PLATE_HB_SECTIONS>,
    up: [HalfBandUpsampler<PLATE_HB_SECTIONS>; 2],
}

impl Default for CompactPlateReverb {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactPlateReverb {
    /// Creates a new zero-initialized plate reverb state.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        let up = HalfBandUpsampler::new(HIIR_2X_STAGE_COEFFS_A0, HIIR_2X_STAGE_COEFFS_A1);
        Self {
            n: 0,
            lp: 0.0,
            last: [0.0; 2],
            ph: 0.0,
            dmp: [0.0; 2],
            classic_prev_y: [0.0; 2],
            down: HalfBandDownsampler::new(HIIR_2X_STAGE_COEFFS_A0, HIIR_2X_STAGE_COEFFS_A1),
            up: [up; 2],
        }
    }

    /// Resets filter and resampler state (call [`CompactPlateTank::clear`] to clear delay lines).
    #[inline]
    pub const fn reset(&mut self) {
        self.lp = 0.0;
        self.last = [0.0; 2];
        self.dmp = [0.0; 2];
        self.classic_prev_y = [0.0; 2];
        self.down.reset();
        self.up[0].reset();
        self.up[1].reset();
    }

    /// Runs the plate reverb on `l`/`r` (even block length) using `tonband`'s default fast sine LFO:
    /// writes `l * mix.dry + rev_l * mix.wet`, `r * mix.dry + rev_r * mix.wet`.
    #[inline]
    pub fn mix_block(
        &mut self,
        tank: &mut CompactPlateTank,
        l: &mut [f32],
        r: &mut [f32],
        mix: CompactPlateMix<'_>,
        params: CompactPlateParams,
    ) {
        self.mix_block_with_sin(tank, l, r, mix, params, fast_sin_norm);
    }

    /// Runs the plate reverb with a caller-provided normalized sine function `sin2pi(phase_0_1)`
    /// (allowing bare-metal MCUs to supply an SRAM-resident LUT with zero XIP flash traffic).
    #[inline(always)]
    pub fn mix_block_with_sin<F: Fn(f32) -> f32>(
        &mut self,
        tank: &mut CompactPlateTank,
        l: &mut [f32],
        r: &mut [f32],
        mix: CompactPlateMix<'_>,
        params: CompactPlateParams,
        sin2pi: F,
    ) {
        let CompactPlateMix { src_mono, dry, wet } = mix;
        let mut n = l.len().min(r.len());
        if let Some(sm) = src_mono {
            n = n.min(sm.len());
        }
        let dec = params.decay;
        let damp = 1.0 - params.damping;
        let pre_d = params.pre_delay_samples.min(COMPACT_PLATE_MAX_PREDELAY);
        self.ph += TANK_LFO_RATE_HZ * params.inv_sample_rate * n as f32;
        if self.ph >= 1.0 {
            self.ph -= 1.0;
        }
        let mut q = self.ph + QUARTER_CYCLE;
        if q >= 1.0 {
            q -= 1.0;
        }
        let half_exc = EXC * HALF_MONO_SCALE;
        let m0 = A1L as f32 + half_exc * (1.0 + sin2pi(self.ph));
        let m1 = A1R as f32 + half_exc * (1.0 + sin2pi(q));
        let hq = params.quality == CompactPlateQuality::Hq;
        let mut o = 0usize;
        while o + 1 < n {
            let len = (n - o).min(PLATE_SCRATCH_CHUNK) & !1;
            let half = len / 2;
            let (cl, cr) = (&mut l[o..o + len], &mut r[o..o + len]);
            let mut x24 = [0.0f32; PLATE_HALF_CHUNK];
            let mut yl = [0.0f32; PLATE_HALF_CHUNK];
            let mut yr = [0.0f32; PLATE_HALF_CHUNK];

            if hq && let Some(sm) = src_mono {
                self.down
                    .process_scaled_block(&sm[o..o + len], HALF_MONO_SCALE, &mut x24[..half]);
            } else if hq {
                let mut down = self.down;
                for ((pl, pr), x) in cl
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(cr.as_chunks::<2>().0.iter())
                    .zip(&mut x24[..half])
                {
                    let even = pl[0] + pr[0];
                    let odd = pl[1] + pr[1];
                    *x = down.process_scaled(even, odd, HALF_MONO_SCALE);
                }
                self.down = down;
            } else {
                const QUARTER_SUM_SCALE: f32 = 0.25;
                if let Some(sm) = src_mono {
                    for (pair, x) in sm[o..o + len]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(&mut x24[..half])
                    {
                        *x = QUARTER_SUM_SCALE * (pair[0] + pair[1]);
                    }
                } else {
                    for ((pl, pr), x) in cl
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(cr.as_chunks::<2>().0.iter())
                        .zip(&mut x24[..half])
                    {
                        *x = QUARTER_SUM_SCALE * (pl[0] + pr[0] + pl[1] + pr[1]);
                    }
                }
            }

            self.step_tank(
                tank,
                &x24[..half],
                &mut yl[..half],
                &mut yr[..half],
                TankStepParams {
                    m0,
                    m1,
                    dec,
                    damp,
                    pre_d,
                },
            );

            if hq {
                let mut u = [0.0f32; PLATE_SCRATCH_CHUNK];
                for (ch_idx, (dst, src24)) in [(&mut *cl, &yl[..half]), (&mut *cr, &yr[..half])]
                    .into_iter()
                    .enumerate()
                {
                    self.up[ch_idx].process_block(src24, &mut u[..len]);
                    if (dry - 1.0).abs() <= f32::EPSILON {
                        for (d, &s) in dst.iter_mut().zip(&u[..len]) {
                            *d += s * wet;
                        }
                    } else {
                        for (d, &s) in dst.iter_mut().zip(&u[..len]) {
                            *d = *d * dry + s * wet;
                        }
                    }
                }
            } else {
                let [mut pyl, mut pyr] = self.classic_prev_y;
                let half_wet = HALF_MONO_SCALE * wet;
                for ((pl, pr), (&a, &b)) in cl
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(cr.as_chunks_mut::<2>().0.iter_mut())
                    .zip(yl[..half].iter().zip(&yr[..half]))
                {
                    pl[0] = pl[0] * dry + (pyl + a) * half_wet;
                    pr[0] = pr[0] * dry + (pyr + b) * half_wet;
                    pl[1] = pl[1] * dry + a * wet;
                    pr[1] = pr[1] * dry + b * wet;
                    pyl = a;
                    pyr = b;
                }
                self.classic_prev_y = [pyl, pyr];
            }
            o += len;
        }
    }

    #[inline(always)]
    fn step_tank(
        &mut self,
        rv: &mut CompactPlateTank,
        x24: &[f32],
        yl: &mut [f32],
        yr: &mut [f32],
        params: TankStepParams,
    ) {
        let TankStepParams {
            m0,
            m1,
            dec,
            damp,
            pre_d,
        } = params;
        let tap0 = ModTap::from_delay(m0);
        let tap1 = ModTap::from_delay(m1);
        let mut lp = self.lp;
        let [mut last0, mut last1] = self.last;
        let [mut dm0, mut dm1] = self.dmp;
        let mut t = self.n;
        for ((&xin, dst_l), dst_r) in x24.iter().zip(yl.iter_mut()).zip(yr.iter_mut()) {
            wr(&mut rv.pre, t, xin);
            let x = rd(&rv.pre, t, pre_d);
            lp += (x - lp) * INPUT_BW_ALPHA;
            let x = ap(&mut rv.in1, t, IN1, lp, INPUT_DIFF1_GAIN);
            let x = ap(&mut rv.in2, t, IN2, x, INPUT_DIFF1_GAIN);
            let x = ap(&mut rv.in3, t, IN3, x, INPUT_DIFF2_GAIN);
            let x = ap(&mut rv.in4, t, IN4, x, INPUT_DIFF2_GAIN);

            let a = ap_mod_split(&mut rv.a1[0], t, tap0, x + last1 * dec, TANK_MOD_AP_GAIN);
            let b = ap_mod_split(&mut rv.a1[1], t, tap1, x + last0 * dec, TANK_MOD_AP_GAIN);
            wr(&mut rv.d1[0], t, a);
            wr(&mut rv.d1[1], t, b);
            dm0 += (rd(&rv.d1[0], t, D1L) - dm0) * damp;
            dm1 += (rd(&rv.d1[1], t, D1R) - dm1) * damp;
            let a = ap(&mut rv.a2l, t, A2L, dm0 * dec, TANK_DECAY_AP_GAIN);
            let b = ap(&mut rv.a2r, t, A2R, dm1 * dec, TANK_DECAY_AP_GAIN);
            wr(&mut rv.d2[0], t, a);
            wr(&mut rv.d2[1], t, b);
            last0 = rd(&rv.d2[0], t, D2L);
            last1 = rd(&rv.d2[1], t, D2R);

            *dst_l = rd(&rv.d1[1], t, TAP_L0) + rd(&rv.d1[1], t, TAP_L1) - rd(&rv.a2r, t, TAP_L2)
                + rd(&rv.d2[1], t, TAP_L3)
                - rd(&rv.d1[0], t, TAP_L4)
                - rd(&rv.a2l, t, TAP_L5)
                - rd(&rv.d2[0], t, TAP_L6);
            *dst_r = rd(&rv.d1[0], t, TAP_R0) + rd(&rv.d1[0], t, TAP_R1) - rd(&rv.a2l, t, TAP_R2)
                + rd(&rv.d2[0], t, TAP_R3)
                - rd(&rv.d1[1], t, TAP_R4)
                - rd(&rv.a2r, t, TAP_R5)
                - rd(&rv.d2[1], t, TAP_R6);
            t = t.wrapping_add(1);
        }
        self.n = t;
        self.lp = lp;
        self.last = [last0, last1];
        self.dmp = [dm0, dm1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compact_ping_pong_delay_alternates_channels() {
        let mut lines = CompactDelayLines::<1024>::new_zeroed_box();
        let mut dly = CompactPingPongDelay::<1024>::new(64.0);
        let params = CompactPingPongParams {
            delay_samples: 64.0,
            feedback: 0.6,
            damping: 0.1,
            ping_pong: 1.0,
            glide_coeff: 0.0005,
        };
        let mut in_l = [0.0f32; 256];
        let in_r = [0.0f32; 256];
        in_l[0] = 1.0;
        let mut out_l = [0.0f32; 256];
        let mut out_r = [0.0f32; 256];
        dly.process_send_block(&mut lines, &in_l, &in_r, &mut out_l, &mut out_r, params);

        assert!(
            out_l[64].abs() > 0.4 && out_r[64].abs() < 1e-4,
            "first echo should appear on L at 64: L={}, R={}",
            out_l[64],
            out_r[64]
        );
        assert!(
            out_r[128].abs() > 0.15,
            "second echo should bounce to R at 128: R={}",
            out_r[128]
        );
    }

    #[test]
    fn test_compact_plate_reverb_impulse_tail_and_decorrelation() {
        let mut room = CompactRoomBuffers::<1024>::new_zeroed_box();
        let mut plate = CompactPlateReverb::new();
        let params = CompactPlateParams {
            decay: 0.72,
            damping: 0.3,
            pre_delay_samples: 120,
            inv_sample_rate: 1.0 / 48_000.0,
            quality: CompactPlateQuality::Hq,
        };
        let mut l = [0.0f32; 128];
        let mut r = [0.0f32; 128];
        l[0] = 1.0;
        r[0] = 1.0;
        let mut energy_l = 0.0f32;
        let mut energy_r = 0.0f32;
        let mut diff_energy = 0.0f32;
        for blk in 0..40 {
            if blk > 0 {
                l.fill(0.0);
                r.fill(0.0);
            }
            plate.mix_block(
                &mut room.plate,
                &mut l,
                &mut r,
                CompactPlateMix::in_place(0.0, 0.6),
                params,
            );
            for i in 0..128 {
                assert!(l[i].is_finite() && r[i].is_finite());
                energy_l += l[i] * l[i];
                energy_r += r[i] * r[i];
                let d = l[i] - r[i];
                diff_energy += d * d;
            }
        }
        assert!(energy_l > 0.01 && energy_r > 0.01, "expected audible tail");
        assert!(
            diff_energy > 0.005,
            "expected decorrelated stereo plate output"
        );
    }

    #[test]
    fn test_compact_ping_pong_delay_clamps_small_ring_and_invalid_delays() {
        let mut lines = CompactDelayLines::<4096>::new_zeroed_box();
        let mut dly = CompactPingPongDelay::<4096>::default();
        let params = CompactPingPongParams {
            delay_samples: 512.0,
            feedback: 0.45,
            damping: 0.2,
            ping_pong: 1.0,
            glide_coeff: 0.0005,
        };
        let mut l = [0.0f32; 128];
        let mut r = [0.0f32; 128];
        l[0] = 0.05;
        for blk in 0..80 {
            if blk > 0 {
                l.fill(0.0);
                r.fill(0.0);
            }
            dly.process_send_in_place(&mut lines, &mut l, &mut r, params);
            for (&sl, &sr) in l.iter().zip(&r) {
                assert!(
                    sl.is_finite() && sr.is_finite() && sl.abs() <= 0.1 && sr.abs() <= 0.1,
                    "small-ring default delay exploded: L={sl}, R={sr}"
                );
            }
        }

        // Also verify reset/snap_delay/new clamp huge, negative, and NaN delays.
        dly.reset(99_999.0);
        assert!((dly.cur_delay - 4092.0).abs() <= f32::EPSILON);
        dly.snap_delay(-12.0);
        assert!((dly.cur_delay - 1.0).abs() <= f32::EPSILON);
        dly.snap_delay(f32::NAN);
        assert!((dly.cur_delay - 1.0).abs() <= f32::EPSILON);
        let nan_dly = CompactPingPongDelay::<4096>::new(f32::NAN);
        assert!((nan_dly.cur_delay - 1.0).abs() <= f32::EPSILON);
    }

    #[test]
    fn test_compact_plate_reverb_bounds_short_mono_send_without_panicking() {
        let mut room = CompactRoomBuffers::<1024>::new_zeroed_box();
        for quality in [CompactPlateQuality::Hq, CompactPlateQuality::Classic] {
            let mut plate = CompactPlateReverb::new();
            room.clear();
            let params = CompactPlateParams {
                decay: 0.7,
                damping: 0.3,
                pre_delay_samples: 64,
                inv_sample_rate: 1.0 / 48_000.0,
                quality,
            };
            let mut short_mono = [0.0f32; 32];
            short_mono[0] = 0.5;
            let mut l = [0.0f32; 64];
            let mut r = [0.0f32; 64];
            plate.mix_block(
                &mut room.plate,
                &mut l,
                &mut r,
                CompactPlateMix::from_mono(&short_mono, 1.0, 0.5),
                params,
            );
            for (&sl, &sr) in l.iter().zip(&r) {
                assert!(sl.is_finite() && sr.is_finite());
            }
            // Tail past short_mono.len() must stay untouched.
            assert!(l[32..].iter().all(|&s| s == 0.0));
            assert!(r[32..].iter().all(|&s| s == 0.0));
        }
    }

    #[test]
    fn test_compact_ping_pong_delay_disjoint_and_wrap_match_sample_by_sample() {
        const N: usize = 512;
        for delay_samples in [37.25_f32, 160.5_f32, 311.75_f32] {
            let params = CompactPingPongParams {
                delay_samples,
                feedback: 0.58,
                damping: 0.27,
                ping_pong: 0.85,
                glide_coeff: 0.0005,
            };
            let mut lines_blk = CompactDelayLines::<N>::new_zeroed_box();
            let mut dly_blk = CompactPingPongDelay::<N>::new(delay_samples);
            let mut lines_ref = CompactDelayLines::<N>::new_zeroed_box();
            let mut dly_ref = CompactPingPongDelay::<N>::new(delay_samples);

            // Process 16 blocks of 128 samples (> 4 full ring wraps) exercising
            // ri < w, w < ri, wrap-around boundaries, and short-delay overlap.
            for blk in 0..16u32 {
                let mut l_blk = [0.0f32; 128];
                let mut r_blk = [0.0f32; 128];
                for i in 0..128 {
                    let t = (blk * 128 + i as u32) as f32;
                    l_blk[i] = (t * 0.031).sin() * 0.4;
                    r_blk[i] = (t * 0.047).cos() * 0.35;
                }
                let mut l_ref = l_blk;
                let mut r_ref = r_blk;

                dly_blk.process_send_in_place(&mut lines_blk, &mut l_blk, &mut r_blk, params);
                for i in 0..128 {
                    dly_ref.process_send_in_place(
                        &mut lines_ref,
                        &mut l_ref[i..=i],
                        &mut r_ref[i..=i],
                        params,
                    );
                }
                for i in 0..128 {
                    assert!(
                        (l_blk[i] - l_ref[i]).abs() <= 1e-6 && (r_blk[i] - r_ref[i]).abs() <= 1e-6,
                        "delay={delay_samples} blk={blk} i={i}: blk=({},{}) ref=({},{})",
                        l_blk[i],
                        r_blk[i],
                        l_ref[i],
                        r_ref[i]
                    );
                }
            }
        }
    }
}
