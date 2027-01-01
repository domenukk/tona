#[cfg(feature = "simd")]
use wide::f32x8;

/// Magnitude bound at which `0.9 + 0.1 * over / (0.1 + over)` saturates to `1.0` within `< 1e-7`.
const SOFT_CLIP_MAX_ABS: f32 = 1.0e6;
const SOFT_CLIP_THRESHOLD: f32 = 0.9;
const SOFT_CLIP_HEADROOM: f32 = 0.1;
const SOFT_CLIP_INV_HEADROOM: f32 = 1.0 / SOFT_CLIP_HEADROOM;

/// Fast soft-clip approximation for SIMD.
///
/// Returns `x` with zero divisions when all 8 lanes lie inside the linear region `[-0.9, 0.9]`,
/// saturates `±Inf -> ±1.0`, sanitizes `NaN -> 0.0`, and evaluates a single SIMD division above `0.9`.
#[cfg(feature = "simd")]
#[inline(always)]
#[must_use]
pub fn soft_clip_vec(x: f32x8) -> f32x8 {
    const TWO: f32x8 = f32x8::from_array([2.0; 8]);
    let x = x.simd_eq(x) & x;
    let abs_x = x.abs();
    let threshold = f32x8::splat(SOFT_CLIP_THRESHOLD);
    if !abs_x.simd_gt(threshold).any() {
        return x;
    }
    let clamped_abs = abs_x.min(f32x8::splat(SOFT_CLIP_MAX_ABS));
    let headroom = f32x8::splat(SOFT_CLIP_HEADROOM);
    let over = (clamped_abs - threshold).max(f32x8::ZERO);
    let denom = headroom + over;
    let r0 = denom.recip();
    let inv_denom = r0 * (-denom).mul_add(r0, TWO);
    let limited = (over * headroom).mul_add(inv_denom, threshold);
    let result_abs = clamped_abs.min(limited);
    x.simd_lt(f32x8::ZERO).select(-result_abs, result_abs)
}

/// Fast soft-clip for scalar. Uses `fast_reciprocal` to avoid division.
///
/// Sanitizes `NaN -> 0.0` and saturates `|x| >= SOFT_CLIP_MAX_ABS` (including `±Inf`) to `±1.0`.
#[inline]
#[must_use]
pub fn soft_clip(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    let abs_x = crate::fast_math::ieee754::fast_absf(x);
    if abs_x <= SOFT_CLIP_THRESHOLD {
        return x;
    }
    if abs_x >= SOFT_CLIP_MAX_ABS {
        return crate::fast_math::ieee754::fast_signf(x);
    }
    let over = abs_x - SOFT_CLIP_THRESHOLD;
    // 1.0 - 0.1 / (1.0 + 10.0 * over) with ~4 cycle fast_reciprocal instead of fdiv
    let denom = 1.0 + SOFT_CLIP_INV_HEADROOM * over;
    let limited = 1.0 - SOFT_CLIP_HEADROOM * crate::fast_math::ieee754::fast_reciprocal(denom);
    if x >= 0.0 { limited } else { -limited }
}

/// Knee threshold where the smooth cubic saturator [`cubic_sat`] reaches `±1.0` with zero slope.
pub const CUBIC_SAT_KNEE: f32 = 1.5;
/// Cubic saturation coefficient `4 / 27` giving `cubic_sat(±1.5) = ±1.0` and `cubic_sat'(0) = 1.0`.
pub const CUBIC_SAT_COEFF: f32 = 4.0 / 27.0;
/// Threshold below which [`cubic_sat_adaa`] evaluates the midpoint instead of dividing by `x - prev`.
const CUBIC_SAT_ADAA_EPS: f32 = 1.0e-4;
const CUBIC_SAT_ADAA_HALF: f32 = 0.5;
const CUBIC_SAT_ADAA_QUARTER_COEFF: f32 = 0.25 * CUBIC_SAT_COEFF;

/// Branchless smooth cubic soft clipper: unit slope at `0`, reaches exact `±1.0` at `±1.5`.
///
/// Zero divisions: it clamps with `vmaxnm`/`vminnm` on ARM `FPv5` (see
/// [`crate::fast_math::clamp_f32`]); a NaN input saturates to `-1.0`.
#[inline(always)]
#[must_use]
pub fn cubic_sat(x: f32) -> f32 {
    let c = crate::fast_math::clamp_f32(x, -CUBIC_SAT_KNEE, CUBIC_SAT_KNEE);
    c - CUBIC_SAT_COEFF * c * c * c
}

/// First antiderivative `F(x) = ∫_0^x cubic_sat(t) dt` used by [`cubic_sat_adaa`].
#[inline(always)]
#[must_use]
pub fn cubic_sat_antiderivative(x: f32) -> f32 {
    let c = x.clamp(-CUBIC_SAT_KNEE, CUBIC_SAT_KNEE);
    let c2 = c * c;
    c2 * (CUBIC_SAT_ADAA_HALF - CUBIC_SAT_ADAA_QUARTER_COEFF * c2)
        + (x.abs() - CUBIC_SAT_KNEE).max(0.0)
}

/// First-order Antiderivative Anti-Aliasing (ADAA1) cubic soft clipper.
///
/// Computes the exact average `(F(x) - F(prev)) / (x - prev)` using a division-free
/// algebraic closed form whenever both consecutive samples remain inside `[-1.5, 1.5]`
/// or saturate on the same side, falling back to the general antiderivative quotient
/// only on samples that cross `±1.5`.
#[inline(always)]
pub fn cubic_sat_adaa(x: f32, prev: &mut f32) -> f32 {
    let a = x;
    let b = *prev;
    *prev = x;
    let aa = a.abs();
    let ab = b.abs();
    if aa <= CUBIC_SAT_KNEE && ab <= CUBIC_SAT_KNEE {
        (a + b) * (CUBIC_SAT_ADAA_HALF - CUBIC_SAT_ADAA_QUARTER_COEFF * (a * a + b * b))
    } else if aa > CUBIC_SAT_KNEE && ab > CUBIC_SAT_KNEE && (a > 0.0) == (b > 0.0) {
        if a > 0.0 { 1.0 } else { -1.0 }
    } else {
        let d = a - b;
        if d.abs() > CUBIC_SAT_ADAA_EPS {
            (cubic_sat_antiderivative(a) - cubic_sat_antiderivative(b)) / d
        } else {
            cubic_sat(b + CUBIC_SAT_ADAA_HALF * d)
        }
    }
}

const LAGRANGE_HALF: f32 = 0.5;
const LAGRANGE_INV_SIX: f32 = 1.0 / 6.0;

/// 4-point, 3rd-order Hermite interpolation.
/// y0, y1, y2, y3 are samples at indices -1, 0, 1, 2. x is fraction in [0, 1).
#[inline]
#[must_use]
pub fn hermite_interp(y0: f32, y1: f32, y2: f32, y3: f32, x: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * x + c2) * x + c1) * x + c0
}

/// 4-point, 3rd-order Lagrange polynomial interpolation.
///
/// `y0`, `y1`, `y2`, and `y3` are samples at indices `-1`, `0`, `1`, and `2`, and `t` is the
/// fractional offset past `y1` in `[0, 1)`.
#[inline(always)]
#[must_use]
pub fn lagrange4_interp(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let tm1 = t - 1.0;
    let tm2 = t - 2.0;
    let tp1 = t + 1.0;
    let c0 = -t * tm1 * tm2 * LAGRANGE_INV_SIX;
    let c1 = tp1 * tm1 * tm2 * LAGRANGE_HALF;
    let c2 = -tp1 * t * tm2 * LAGRANGE_HALF;
    let c3 = tp1 * t * tm1 * LAGRANGE_INV_SIX;
    c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3
}

/// Number of Newton-Raphson iterations for Bezier `t→x` root finding.
const BEZIER_NEWTON_ITERATIONS: u32 = 8;

/// Interpolate between two values using a [`crate::data_model::CurveType`].
///
/// `v1` and `v2` are the start and end values, `t` is the normalized
/// position in `[0, 1]`.
#[must_use]
pub fn interpolate_curve(
    v1: f32,
    v2: f32,
    t: f32,
    curve: &crate::data_model::automation::CurveType,
) -> f32 {
    use crate::data_model::automation::CurveType;
    match curve {
        CurveType::Linear => v1 + (v2 - v1) * t,
        CurveType::Exponential => {
            let factor = 2.0_f32;
            let t_exp = if factor.abs() > 0.0 {
                (crate::fast_math::fast_exp(factor * t) - 1.0)
                    / (crate::fast_math::fast_exp(factor) - 1.0)
            } else {
                t
            };
            v1 + (v2 - v1) * t_exp
        }
        CurveType::Hold => v1,
        CurveType::Bezier {
            control_x1,
            control_y1,
            control_x2,
            control_y2,
        } => {
            let mut u = f64::from(t);
            for _ in 0..BEZIER_NEWTON_ITERATIONS {
                let mt = 1.0 - u;
                let x = 3.0 * mt * mt * u * control_x1 + 3.0 * mt * u * u * control_x2 + u * u * u;
                let dx = 3.0 * mt * mt * control_x1
                    + 6.0 * u * mt * (control_x2 - control_x1)
                    + 3.0 * u * u * (1.0 - control_x2);
                if dx.abs() < 1e-6 {
                    break;
                }
                u -= (x - f64::from(t)) / dx;
                u = u.clamp(0.0, 1.0);
            }
            let mt = 1.0 - u;
            let y = 3.0 * mt * mt * u * control_y1 + 3.0 * mt * u * u * control_y2 + u * u * u;
            let t_y = y as f32;
            v1 + (v2 - v1) * t_y
        }
    }
}

/// Compute a Hann window of the given size.
///
/// Returns a `Vec<f32>` of `size` elements, where each element is
/// the Hann window coefficient for that position. Uses `cos_exact_f32`
/// for `no_std` compatibility without `f64` promotion.
#[must_use]
pub fn hann_window(size: usize) -> alloc::vec::Vec<f32> {
    if size == 1 {
        return alloc::vec![1.0];
    }
    (0..size)
        .map(|i| {
            0.5 * (1.0
                - crate::fast_math::cos_exact_f32(
                    2.0 * core::f32::consts::PI * i as f32 / (size as f32 - 1.0),
                ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soft_clip() {
        // Gentle soft clip: linear up to 0.9, then saturating
        assert!((soft_clip(0.0)).abs() < 1e-5, "zero passes through");
        // Below threshold: passes through unchanged
        assert!((soft_clip(0.5) - 0.5).abs() < 1e-5, "0.5 passes through");
        assert!((soft_clip(0.89) - 0.89).abs() < 1e-3, "0.89 passes through");
        // Above threshold: soft limited
        // soft_clip(1.0) = 0.9 + 0.1 * (1.0) / (1 + 1.0) = 0.95
        assert!((soft_clip(1.0) - 0.95).abs() < 1e-3, "1.0 -> ~0.95");
        assert!((soft_clip(-1.0) - (-0.95)).abs() < 1e-3, "-1.0 -> ~-0.95");
        // Large values saturate towards 1.0
        assert!(soft_clip(100.0) < 1.0);
        assert!(soft_clip(100.0) > 0.99);
        assert!(soft_clip(-100.0) > -1.0);
        assert!(soft_clip(-100.0) < -0.99);
    }

    #[test]
    fn test_hermite_interp() {
        let y0 = 0.0;
        let y1 = 1.0;
        let y2 = 0.0;
        let y3 = -1.0;

        assert_eq!(hermite_interp(y0, y1, y2, y3, 0.0), y1);

        let close_to_y2 = hermite_interp(y0, y1, y2, y3, 0.999);
        assert!((close_to_y2 - y2).abs() < 0.01);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn test_soft_clip_vec() {
        // Below threshold: passes through
        let x_low = f32x8::splat(0.5);
        let res_low = soft_clip_vec(x_low);
        let arr_low = res_low.to_array();
        for (i, &v) in arr_low.iter().enumerate() {
            assert!(
                (v - 0.5).abs() < 1e-5,
                "lane {i}: 0.5 should pass through, got {v}"
            );
        }

        // Above threshold: soft limited to ~0.95
        let x = f32x8::splat(1.0);
        let res = soft_clip_vec(x);
        let arr = res.to_array();
        for (i, &v) in arr.iter().enumerate() {
            assert!(
                (v - 0.95).abs() < 0.01,
                "lane {i}: 1.0 should soft clip to ~0.95, got {v}"
            );
        }
    }

    #[test]
    fn test_soft_clip_large_values_saturate() {
        // soft_clip should approach ±1.0 for very large inputs
        let large_pos = soft_clip(1e35);
        assert!(
            (large_pos - 1.0).abs() < 0.01,
            "soft_clip of very large positive should be ~1.0, got {large_pos}"
        );

        let large_neg = soft_clip(-1e35);
        assert!(
            (large_neg - (-1.0)).abs() < 0.01,
            "soft_clip of very large negative should be ~-1.0, got {large_neg}"
        );
    }

    #[test]
    fn test_hermite_interp_at_midpoint() {
        // For evenly spaced ramp data, midpoint should be reasonable
        let y0 = 0.0;
        let y1 = 1.0;
        let y2 = 2.0;
        let y3 = 3.0;

        let mid = hermite_interp(y0, y1, y2, y3, 0.5);
        // For a linear ramp, Hermite should give ~1.5 at midpoint
        assert!(
            (mid - 1.5).abs() < 0.01,
            "Hermite midpoint of linear ramp should be ~1.5, got {mid}"
        );
    }

    #[test]
    fn test_lagrange4_interp_exact_on_cubic() {
        let poly = |x: f32| 0.5 * x * x * x - 0.3 * x * x + 1.2 * x - 0.4;
        let (y0, y1, y2, y3) = (poly(-1.0), poly(0.0), poly(1.0), poly(2.0));
        for &t in &[0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let got = lagrange4_interp(y0, y1, y2, y3, t);
            let want = poly(t);
            assert!(
                (got - want).abs() < 1e-6,
                "lagrange4({t}): got {got}, want {want}"
            );
        }
    }

    #[test]
    fn test_hann_window_endpoints() {
        let w = hann_window(256);
        assert_eq!(w.len(), 256);
        // Hann window should be ~0 at the endpoints
        assert!(w[0].abs() < 1e-6, "First sample should be ~0, got {}", w[0]);
        assert!(
            w[255].abs() < 1e-6,
            "Last sample should be ~0, got {}",
            w[255]
        );
    }

    #[test]
    fn test_hann_window_peak() {
        let w = hann_window(256);
        // Peak should be ~1.0 at the center
        assert!(
            (w[127] - 1.0).abs() < 0.01,
            "Center should be ~1.0, got {}",
            w[127]
        );
    }

    #[test]
    fn test_hann_window_symmetry() {
        let w = hann_window(128);
        for i in 0..64 {
            assert!(
                (w[i] - w[127 - i]).abs() < 1e-6,
                "Hann window should be symmetric: w[{i}]={} != w[{}]={}",
                w[i],
                127 - i,
                w[127 - i]
            );
        }
    }

    #[test]
    fn test_cubic_sat_and_adaa_identities() {
        assert_eq!(cubic_sat(0.0), 0.0);
        assert!((cubic_sat(CUBIC_SAT_KNEE) - 1.0).abs() < 1e-6);
        assert!((cubic_sat(-CUBIC_SAT_KNEE) + 1.0).abs() < 1e-6);
        assert!((cubic_sat(10.0) - 1.0).abs() < 1e-6);
        assert!((cubic_sat(-10.0) + 1.0).abs() < 1e-6);

        // Verify antiderivative finite difference matches cubic_sat across the knee
        let h = 1.0e-3_f32;
        for i in -30..=30 {
            let x = i as f32 * 0.1;
            let deriv =
                (cubic_sat_antiderivative(x + h) - cubic_sat_antiderivative(x - h)) / (2.0 * h);
            assert!(
                (deriv - cubic_sat(x)).abs() < 1e-3,
                "dF/dx at {x}: got {deriv}, expected {}",
                cubic_sat(x)
            );
        }

        // Verify ADAA1 closed-form matches general antiderivative quotient inside knee,
        // across knee crossings, and in saturation.
        let mut prev = 0.0_f32;
        for &sample in &[0.0_f32, 0.4, 1.2, 2.5, 4.0, -0.3, -2.2, -3.5, 0.0] {
            let p_before = prev;
            let out = cubic_sat_adaa(sample, &mut prev);
            assert!(out.is_finite() && (-1.0001..=1.0001).contains(&out));
            if (sample - p_before).abs() > 1e-3 {
                let want = (cubic_sat_antiderivative(sample) - cubic_sat_antiderivative(p_before))
                    / (sample - p_before);
                assert!(
                    (out - want).abs() < 1e-5,
                    "ADAA mismatch for {p_before} -> {sample}: got {out}, want {want}"
                );
            }
        }
    }
}
