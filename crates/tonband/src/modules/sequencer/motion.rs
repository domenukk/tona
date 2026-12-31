//! Allocation-free, lock-free, pure-`f32` per-clip step motion / parameter-lock lanes.
//!
//! Stores normalized values (`0.0..=1.0`) as strongly-typed [`MotionPoint`] bytes (`0` = empty,
//! `1..=255` = quantized value) inside fixed-size `STEPS`-element arrays so Core-0 UI edits and
//! Core-1 real-time playback share state with zero allocation and zero soft-float math.

use core::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

use crate::fast_math::floor_f32;

const MAX_QUANT: f32 = 254.0;
const INV_MAX_QUANT: f32 = 1.0 / MAX_QUANT;
const META_TARGET_MASK: u8 = 0x1F;
const META_SMOOTH_BIT: u8 = 1 << 5;
const META_ENABLED_BIT: u8 = 1 << 6;

/// Interpolation curve between populated steps of a motion lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MotionInterp {
    /// Hold each populated step's value until the next populated step (parameter lock).
    #[default]
    Step = 0,
    /// Linearly interpolate between adjacent populated steps (wrapping around loop length).
    Smooth = 1,
}

impl MotionInterp {
    /// Toggles between [`Self::Step`] and [`Self::Smooth`].
    #[inline]
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Step => Self::Smooth,
            Self::Smooth => Self::Step,
        }
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Step => "STEP",
            Self::Smooth => "SMTH",
        }
    }
}

/// Strongly-typed single step automation point (`0` = empty, `1..=255` = normalized `0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct MotionPoint(pub u8);

impl MotionPoint {
    /// Unpopulated step (transparent; passes through base value or holds previous point).
    pub const EMPTY: Self = Self(0);

    /// Encodes a normalized value clamped to `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn from_norm(value: f32) -> Self {
        let clamped = value.clamp(0.0, 1.0);
        let scaled = floor_f32(clamped * MAX_QUANT + 0.5);
        let mut q = 0u8;
        while q < u8::MAX - 1 && f32::from(q) + 0.5 < scaled {
            q += 1;
        }
        Self(q + 1)
    }

    /// Decodes into `Some(0.0..=1.0)`, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn to_norm(self) -> Option<f32> {
        self.0.checked_sub(1).map(|q| f32::from(q) * INV_MAX_QUANT)
    }

    /// Returns `true` when this step holds a recorded/locked point.
    #[inline]
    #[must_use]
    pub const fn is_some(self) -> bool {
        self.0 != 0
    }
}

/// Packed metadata byte for a motion lane (target `0..=31`, interpolation mode, enabled flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionLaneMeta {
    pub target: u8,
    pub interp: MotionInterp,
    pub enabled: bool,
}

impl Default for MotionLaneMeta {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl MotionLaneMeta {
    /// Disabled/unassigned step-mode metadata (`target = 0`, `Step`, `enabled = true`).
    pub const DEFAULT: Self = Self {
        target: 0,
        interp: MotionInterp::Step,
        enabled: true,
    };

    /// Packs into a single byte.
    #[inline]
    #[must_use]
    pub const fn pack(self) -> u8 {
        (self.target & META_TARGET_MASK)
            | if matches!(self.interp, MotionInterp::Smooth) {
                META_SMOOTH_BIT
            } else {
                0
            }
            | if self.enabled { META_ENABLED_BIT } else { 0 }
    }

    /// Unpacks from a single byte.
    #[inline]
    #[must_use]
    pub const fn unpack(raw: u8) -> Self {
        Self {
            target: raw & META_TARGET_MASK,
            interp: if (raw & META_SMOOTH_BIT) != 0 {
                MotionInterp::Smooth
            } else {
                MotionInterp::Step
            },
            enabled: (raw & META_ENABLED_BIT) != 0,
        }
    }
}

/// Plain serializable snapshot of an [`AtomicMotionLane`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionLaneSnapshot<const STEPS: usize> {
    pub meta: MotionLaneMeta,
    pub points: [MotionPoint; STEPS],
}

impl<const STEPS: usize> Default for MotionLaneSnapshot<STEPS> {
    fn default() -> Self {
        Self {
            meta: MotionLaneMeta::DEFAULT,
            points: [MotionPoint::EMPTY; STEPS],
        }
    }
}

/// Lock-free fixed-size step automation lane shared between UI and audio thread.
#[derive(Debug)]
pub struct AtomicMotionLane<const STEPS: usize> {
    meta: AtomicU8,
    has_data: AtomicBool,
    points: [AtomicU8; STEPS],
}

impl<const STEPS: usize> Default for AtomicMotionLane<STEPS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const STEPS: usize> AtomicMotionLane<STEPS> {
    /// Creates an empty motion lane with zero heap allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            meta: AtomicU8::new(MotionLaneMeta::DEFAULT.pack()),
            has_data: AtomicBool::new(false),
            points: [const { AtomicU8::new(0) }; STEPS],
        }
    }

    /// Reads current lane metadata.
    #[inline]
    #[must_use]
    pub fn meta(&self) -> MotionLaneMeta {
        MotionLaneMeta::unpack(self.meta.load(Relaxed))
    }

    /// Updates lane metadata.
    #[inline]
    pub fn set_meta(&self, meta: MotionLaneMeta) {
        self.meta.store(meta.pack(), Relaxed);
    }

    /// Returns `true` when at least one step contains a value.
    #[inline]
    #[must_use]
    pub fn has_data(&self) -> bool {
        self.has_data.load(Relaxed)
    }

    /// Reads the point at `step` (`0..STEPS`).
    #[inline]
    #[must_use]
    pub fn get(&self, step: usize) -> MotionPoint {
        if step < STEPS {
            MotionPoint(self.points[step].load(Relaxed))
        } else {
            MotionPoint::EMPTY
        }
    }

    /// Writes `point` at `step` (`0..STEPS`).
    pub fn set(&self, step: usize, point: MotionPoint) {
        if step >= STEPS {
            return;
        }
        let prev = self.points[step].swap(point.0, Relaxed);
        if prev != point.0 {
            if point.is_some() {
                self.has_data.store(true, Relaxed);
            } else {
                self.recompute_has_data();
            }
        }
    }

    /// Clears steps in `[start..end)` clamped to `STEPS`.
    pub fn clear_range(&self, start: usize, end: usize) {
        let hi = end.min(STEPS);
        for p in &self.points[start.min(hi)..hi] {
            p.store(0, Relaxed);
        }
        self.recompute_has_data();
    }

    /// Clears every step in the lane while keeping metadata intact.
    pub fn clear(&self) {
        for p in &self.points {
            p.store(0, Relaxed);
        }
        self.has_data.store(false, Relaxed);
    }

    fn recompute_has_data(&self) {
        let any = self.points.iter().any(|p| p.load(Relaxed) != 0);
        self.has_data.store(any, Relaxed);
    }

    /// Captures a snapshot of metadata and all steps.
    #[must_use]
    pub fn snapshot(&self) -> MotionLaneSnapshot<STEPS> {
        MotionLaneSnapshot {
            meta: self.meta(),
            points: core::array::from_fn(|i| MotionPoint(self.points[i].load(Relaxed))),
        }
    }

    /// Restores metadata and all steps from a snapshot.
    pub fn restore(&self, snap: &MotionLaneSnapshot<STEPS>) {
        self.meta.store(snap.meta.pack(), Relaxed);
        let mut any = false;
        for (dst, &src) in self.points.iter().zip(&snap.points) {
            dst.store(src.0, Relaxed);
            any |= src.is_some();
        }
        self.has_data.store(any, Relaxed);
    }

    /// Evaluates the lane at fractional 16th-note position `step_pos` wrapped within `loop_steps`.
    /// Returns `None` when disabled, empty, or unassigned (`target == 0`).
    #[must_use]
    pub fn sample_at_f32(&self, step_pos: f32, loop_steps: u16) -> Option<(u8, f32)> {
        if !self.has_data.load(Relaxed) || STEPS == 0 {
            return None;
        }
        let meta = self.meta();
        if !meta.enabled || meta.target == 0 {
            return None;
        }
        let max_steps = u16::try_from(STEPS).unwrap_or(u16::MAX);
        let len_u16 = loop_steps.clamp(1, max_steps);
        let len = usize::from(len_u16);
        let len_f = f32::from(len_u16);
        let clamped = crate::fast_math::fmod_pos_f32(step_pos.max(0.0), len_f);
        let whole = floor_f32(clamped);
        let frac = clamped - whole;
        let mut base_i = 0usize;
        while base_i + 1 < len && f32::from(u16::try_from(base_i).unwrap_or(u16::MAX)) + 0.5 < whole {
            base_i += 1;
        }

        // Locate most recent populated step at or before `base_i`.
        let mut prev_dist: u16 = 0;
        let mut prev_val = None;
        while usize::from(prev_dist) < len {
            let idx = (base_i + len - usize::from(prev_dist)) % len;
            if let Some(v) = MotionPoint(self.points[idx].load(Relaxed)).to_norm() {
                prev_val = Some(v);
                break;
            }
            prev_dist = prev_dist.saturating_add(1);
        }
        let v0 = prev_val?;
        if meta.interp == MotionInterp::Step {
            return Some((meta.target, v0));
        }
        // Locate next populated step strictly after `base_i` for smooth glide.
        let mut next_dist: u16 = 1;
        let mut next_val = v0;
        while usize::from(next_dist) <= len {
            let idx = (base_i + usize::from(next_dist)) % len;
            if let Some(v) = MotionPoint(self.points[idx].load(Relaxed)).to_norm() {
                next_val = v;
                break;
            }
            next_dist = next_dist.saturating_add(1);
        }
        let span = f32::from(prev_dist.saturating_add(next_dist).max(1));
        let t = ((f32::from(prev_dist) + frac) / span).clamp(0.0, 1.0);
        Some((meta.target, v0 + (next_val - v0) * t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_and_smooth_sampling_wrap_cleanly() {
        let lane: AtomicMotionLane<16> = AtomicMotionLane::new();
        lane.set_meta(MotionLaneMeta {
            target: 1,
            interp: MotionInterp::Step,
            enabled: true,
        });
        assert_eq!(lane.sample_at_f32(0.0, 16), None);
        lane.set(0, MotionPoint::from_norm(0.0));
        lane.set(4, MotionPoint::from_norm(1.0));
        let (t, v) = lane.sample_at_f32(2.5, 8).expect("step value");
        assert_eq!(t, 1);
        assert!(v < 0.01);

        lane.set_meta(MotionLaneMeta {
            target: 1,
            interp: MotionInterp::Smooth,
            enabled: true,
        });
        let (_, mid) = lane.sample_at_f32(2.0, 8).expect("smooth midpoint");
        assert!((mid - 0.5).abs() < 0.02, "mid={mid}");
        let (_, wrap_mid) = lane.sample_at_f32(6.0, 8).expect("smooth wrap midpoint");
        assert!((wrap_mid - 0.5).abs() < 0.02, "wrap_mid={wrap_mid}");
    }
}
