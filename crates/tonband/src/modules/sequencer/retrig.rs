//! Allocation-free, pure-`f32` step trigger packing and multi-hit retrigger/ratchet engine.
//!
//! Designed for both desktop sequencers and tight `no_std` MCU targets (e.g. Cortex-M33).
//! Packs an independent 6-bit [`TrigCode`] (combining [`TrigCondition`] and probability)
//! alongside a 10-bit [`RetrigSpec`] (count, rate curve, velocity ramp, and pitch step)
//! into a single [`PackedStepExt`] (`u16`).

use crate::data_model::{TrigCondition, TrigContext};

const TRIG_MASK: u16 = 0x003F;
const RETRIG_SHIFT: u16 = 6;
const COUNT_MASK: u16 = 0x0007;
const RATE_SHIFT: u16 = 3;
const RATE_MASK: u16 = 0x0007;
const RAMP_SHIFT: u16 = 6;
const RAMP_MASK: u16 = 0x0003;
const PITCH_SHIFT: u16 = 8;
const PITCH_MASK: u16 = 0x0003;

const RETRIG_COUNTS: [u8; 8] = [1, 2, 3, 4, 5, 6, 8, 12];
const ACCEL_FACTOR: f32 = 0.72;
const DECEL_FACTOR: f32 = 1.32;
const MIN_INTERVAL_FRAC: f32 = 0.125;
const MAX_INTERVAL_FRAC: f32 = 2.0;
const VEL_FLOOR: f32 = 0.12;
const MIDI_MIN: i32 = 0;
const MIDI_MAX: i32 = 127;

/// Timing subdivision or expressive curve for a [`RetrigSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RetrigRate {
    Sixteenth = 0,
    SixteenthTriplet = 1,
    #[default]
    ThirtySecond = 2,
    ThirtySecondTriplet = 3,
    SixtyFourth = 4,
    /// Accelerating rush roll (each hit arrives faster than the previous).
    Accel = 5,
    /// Decelerating bouncing-ball roll (each hit arrives slower than the previous).
    Decel = 6,
}

impl RetrigRate {
    /// Converts a raw 3-bit code to a rate (defaults to [`Self::ThirtySecond`]).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Sixteenth,
            1 => Self::SixteenthTriplet,
            3 => Self::ThirtySecondTriplet,
            4 => Self::SixtyFourth,
            5 => Self::Accel,
            6 => Self::Decel,
            _ => Self::ThirtySecond,
        }
    }

    /// Initial interval expressed as a fraction of one 16th-note step (`step_ticks`).
    #[inline]
    #[must_use]
    pub const fn initial_step_fraction(self) -> f32 {
        match self {
            Self::Sixteenth => 1.0,
            Self::SixteenthTriplet => 2.0 / 3.0,
            Self::ThirtySecond => 0.5,
            Self::ThirtySecondTriplet => 1.0 / 3.0,
            Self::SixtyFourth => 0.25,
            Self::Accel => 0.65,
            Self::Decel => 0.28,
        }
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sixteenth => "1/16",
            Self::SixteenthTriplet => "16T",
            Self::ThirtySecond => "1/32",
            Self::ThirtySecondTriplet => "32T",
            Self::SixtyFourth => "1/64",
            Self::Accel => "ACC",
            Self::Decel => "BNC",
        }
    }
}

/// Velocity contour applied across consecutive retrigger hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RetrigRamp {
    #[default]
    Flat = 0,
    FadeIn = 1,
    FadeOut = 2,
    AccentFirst = 3,
}

impl RetrigRamp {
    /// Converts a raw 2-bit code to a velocity ramp.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::FadeIn,
            2 => Self::FadeOut,
            3 => Self::AccentFirst,
            _ => Self::Flat,
        }
    }

    /// Evaluates normalized velocity multiplier (`0.12..=1.0`) for hit `index` of `total`.
    #[inline]
    #[must_use]
    pub fn gain_for(self, index: u8, total: u8) -> f32 {
        let denom = f32::from(total.saturating_sub(1).max(1));
        let t = (f32::from(index) / denom).clamp(0.0, 1.0);
        let g = match self {
            Self::Flat => 1.0,
            Self::FadeIn => 0.40 + 0.60 * t,
            Self::FadeOut => 1.0 - 0.65 * t,
            Self::AccentFirst => {
                if index == 0 {
                    1.0
                } else {
                    0.72
                }
            }
        };
        g.clamp(VEL_FLOOR, 1.0)
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Flat => "FLAT",
            Self::FadeIn => "UP",
            Self::FadeOut => "DN",
            Self::AccentFirst => "ACC",
        }
    }
}

/// Optional per-hit pitch offset across consecutive retrigger hits (melodic tracks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RetrigPitch {
    #[default]
    Unison = 0,
    UpFifth = 1,
    OctUp = 2,
    OctDn = 3,
}

impl RetrigPitch {
    /// Converts a raw 2-bit code to a pitch step.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            1 => Self::UpFifth,
            2 => Self::OctUp,
            3 => Self::OctDn,
            _ => Self::Unison,
        }
    }

    /// Semitone shift applied per repeat hit.
    #[inline]
    #[must_use]
    pub const fn semitones(self) -> i8 {
        match self {
            Self::Unison => 0,
            Self::UpFifth => 7,
            Self::OctUp => 12,
            Self::OctDn => -12,
        }
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unison => "0",
            Self::UpFifth => "+7",
            Self::OctUp => "+12",
            Self::OctDn => "-12",
        }
    }
}

/// Compact 10-bit specification for a single note's multi-hit retrigger/ratchet burst.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RetrigSpec {
    /// Index into `[1, 2, 3, 4, 5, 6, 8, 12]` (`0` = off / single hit).
    pub count_idx: u8,
    pub rate: RetrigRate,
    pub ramp: RetrigRamp,
    pub pitch: RetrigPitch,
}

impl RetrigSpec {
    /// Disabled retrigger (normal single hit).
    pub const OFF: Self = Self {
        count_idx: 0,
        rate: RetrigRate::ThirtySecond,
        ramp: RetrigRamp::Flat,
        pitch: RetrigPitch::Unison,
    };

    /// Total hits including the initial note (`1` when off, up to `12`).
    #[inline]
    #[must_use]
    pub const fn total_hits(self) -> u8 {
        RETRIG_COUNTS[(self.count_idx as usize) & 7]
    }

    /// Returns `true` when this spec produces at least one extra repeat hit.
    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        (self.count_idx & 7) != 0
    }

    /// Packs into the low 10 bits of a `u16` (`0` when disabled).
    #[inline]
    #[must_use]
    pub const fn pack10(self) -> u16 {
        let c = (self.count_idx as u16) & COUNT_MASK;
        if c == 0 {
            return 0;
        }
        c | ((self.rate as u16 & RATE_MASK) << RATE_SHIFT)
            | ((self.ramp as u16 & RAMP_MASK) << RAMP_SHIFT)
            | ((self.pitch as u16 & PITCH_MASK) << PITCH_SHIFT)
    }

    /// Unpacks from the low 10 bits of `bits`.
    #[inline]
    #[must_use]
    pub const fn unpack10(bits: u16) -> Self {
        let c = (bits & COUNT_MASK) as u8;
        if c == 0 {
            return Self::OFF;
        }
        Self {
            count_idx: c,
            rate: RetrigRate::from_u8(((bits >> RATE_SHIFT) & RATE_MASK) as u8),
            ramp: RetrigRamp::from_u8(((bits >> RAMP_SHIFT) & RAMP_MASK) as u8),
            pitch: RetrigPitch::from_u8(((bits >> PITCH_SHIFT) & PITCH_MASK) as u8),
        }
    }
}

/// Curated one-swipe retrigger presets for quick hardware editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RetrigPreset {
    #[default]
    Off = 0,
    X2 = 1,
    X3 = 2,
    X4 = 3,
    Triplet3 = 4,
    Fast4 = 5,
    RollUp = 6,
    Bounce = 7,
    OctUp3 = 8,
}

impl RetrigPreset {
    /// All presets in browsing order.
    pub const ALL: [Self; 9] = [
        Self::Off,
        Self::X2,
        Self::X3,
        Self::X4,
        Self::Triplet3,
        Self::Fast4,
        Self::RollUp,
        Self::Bounce,
        Self::OctUp3,
    ];

    /// Converts preset index (clamped/wrapped via `rem_euclid`) to a preset.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        Self::ALL[(raw as usize) % Self::ALL.len()]
    }

    /// Expands this preset into its underlying [`RetrigSpec`].
    #[inline]
    #[must_use]
    pub const fn spec(self) -> RetrigSpec {
        match self {
            Self::Off => RetrigSpec::OFF,
            Self::X2 => RetrigSpec {
                count_idx: 1,
                rate: RetrigRate::ThirtySecond,
                ramp: RetrigRamp::AccentFirst,
                pitch: RetrigPitch::Unison,
            },
            Self::X3 => RetrigSpec {
                count_idx: 2,
                rate: RetrigRate::ThirtySecond,
                ramp: RetrigRamp::FadeOut,
                pitch: RetrigPitch::Unison,
            },
            Self::X4 => RetrigSpec {
                count_idx: 3,
                rate: RetrigRate::SixtyFourth,
                ramp: RetrigRamp::FadeIn,
                pitch: RetrigPitch::Unison,
            },
            Self::Triplet3 => RetrigSpec {
                count_idx: 2,
                rate: RetrigRate::ThirtySecondTriplet,
                ramp: RetrigRamp::Flat,
                pitch: RetrigPitch::Unison,
            },
            Self::Fast4 => RetrigSpec {
                count_idx: 5,
                rate: RetrigRate::SixtyFourth,
                ramp: RetrigRamp::FadeOut,
                pitch: RetrigPitch::Unison,
            },
            Self::RollUp => RetrigSpec {
                count_idx: 3,
                rate: RetrigRate::Accel,
                ramp: RetrigRamp::FadeIn,
                pitch: RetrigPitch::Unison,
            },
            Self::Bounce => RetrigSpec {
                count_idx: 4,
                rate: RetrigRate::Decel,
                ramp: RetrigRamp::FadeOut,
                pitch: RetrigPitch::Unison,
            },
            Self::OctUp3 => RetrigSpec {
                count_idx: 2,
                rate: RetrigRate::ThirtySecond,
                ramp: RetrigRamp::AccentFirst,
                pitch: RetrigPitch::OctUp,
            },
        }
    }

    /// Finds the closest matching preset for `spec`.
    #[must_use]
    pub fn from_spec(spec: RetrigSpec) -> Self {
        let packed = spec.pack10();
        for preset in Self::ALL {
            if preset.spec().pack10() == packed {
                return preset;
            }
        }
        match spec.total_hits() {
            0 | 1 => Self::Off,
            2 => Self::X2,
            3 => Self::X3,
            4 => Self::X4,
            _ => Self::Fast4,
        }
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::X2 => "X2",
            Self::X3 => "X3",
            Self::X4 => "X4",
            Self::Triplet3 => "3T",
            Self::Fast4 => "X6",
            Self::RollUp => "ROLL+",
            Self::Bounce => "BNC",
            Self::OctUp3 => "OCT+",
        }
    }
}

/// Compact 6-bit catalog of trigger conditions & probabilities (`0..=34`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct TrigCode(pub u8);

impl TrigCode {
    /// Always fire (`100%`).
    pub const ALWAYS: Self = Self(0);
    /// Total valid catalog entries.
    pub const COUNT: u8 = 35;

    const TABLE: [(TrigCondition, u8, &'static str); Self::COUNT as usize] = [
        (TrigCondition::Always, 100, "ALL"),
        (TrigCondition::Always, 50, "50%"),
        (TrigCondition::Always, 25, "25%"),
        (TrigCondition::Always, 75, "75%"),
        (TrigCondition::Always, 10, "10%"),
        (TrigCondition::Always, 33, "33%"),
        (TrigCondition::Always, 66, "66%"),
        (TrigCondition::Always, 90, "90%"),
        (TrigCondition::Always, 5, "5%"),
        (TrigCondition::Always, 95, "95%"),
        (TrigCondition::First, 100, "1ST"),
        (TrigCondition::NotFirst, 100, "!1ST"),
        (TrigCondition::Fill, 100, "FILL"),
        (TrigCondition::NotFill, 100, "!FILL"),
        (TrigCondition::Pre, 100, "PRE"),
        (TrigCondition::NotPre, 100, "!PRE"),
        (TrigCondition::Neighbour, 100, "NEI"),
        (TrigCondition::NotNeighbour, 100, "!NEI"),
        (TrigCondition::Cycle(1, 2), 100, "1:2"),
        (TrigCondition::Cycle(2, 2), 100, "2:2"),
        (TrigCondition::Cycle(1, 3), 100, "1:3"),
        (TrigCondition::Cycle(2, 3), 100, "2:3"),
        (TrigCondition::Cycle(3, 3), 100, "3:3"),
        (TrigCondition::Cycle(1, 4), 100, "1:4"),
        (TrigCondition::Cycle(2, 4), 100, "2:4"),
        (TrigCondition::Cycle(3, 4), 100, "3:4"),
        (TrigCondition::Cycle(4, 4), 100, "4:4"),
        (TrigCondition::Cycle(1, 8), 100, "1:8"),
        (TrigCondition::Cycle(2, 8), 100, "2:8"),
        (TrigCondition::Cycle(3, 8), 100, "3:8"),
        (TrigCondition::Cycle(4, 8), 100, "4:8"),
        (TrigCondition::Cycle(5, 8), 100, "5:8"),
        (TrigCondition::Cycle(6, 8), 100, "6:8"),
        (TrigCondition::Cycle(7, 8), 100, "7:8"),
        (TrigCondition::Cycle(8, 8), 100, "8:8"),
    ];

    /// Creates a valid [`TrigCode`] clamped to `0..COUNT`.
    #[inline]
    #[must_use]
    pub const fn new(raw: u8) -> Self {
        if raw < Self::COUNT {
            Self(raw)
        } else {
            Self::ALWAYS
        }
    }

    /// Steps through the catalog by `det` with clamping.
    #[inline]
    #[must_use]
    pub const fn stepped(self, det: i32) -> Self {
        let next = self.0 as i32 + det;
        if next <= 0 {
            Self(0)
        } else if next >= Self::COUNT as i32 {
            Self(Self::COUNT - 1)
        } else {
            Self(next as u8)
        }
    }

    /// Decodes into `(TrigCondition, probability_pct)`.
    #[inline]
    #[must_use]
    pub const fn decode(self) -> (TrigCondition, u8) {
        let idx = if self.0 < Self::COUNT {
            self.0 as usize
        } else {
            0
        };
        let entry = Self::TABLE[idx];
        (entry.0, entry.1)
    }

    /// Short uppercase display label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        let idx = if self.0 < Self::COUNT {
            self.0 as usize
        } else {
            0
        };
        Self::TABLE[idx].2
    }

    /// Returns `true` when this code is non-trivial (`!= ALWAYS`).
    #[inline]
    #[must_use]
    pub const fn is_conditional(self) -> bool {
        self.0 != 0
    }

    /// Evaluates both the [`TrigCondition`] and probability under `ctx`.
    #[inline]
    #[must_use]
    pub fn evaluate(self, ctx: TrigContext) -> bool {
        if self.0 == 0 {
            return true;
        }
        let (cond, prob) = self.decode();
        if !cond.evaluate(ctx) {
            return false;
        }
        if prob >= 100 {
            true
        } else {
            (ctx.random_coin * 100.0) < f32::from(prob)
        }
    }
}

/// Packed 16-bit per-note trigger + retrigger extension (`0` = plain unconditional single hit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct PackedStepExt(pub u16);

impl PackedStepExt {
    /// Plain unconditional single hit.
    pub const EMPTY: Self = Self(0);

    /// Packs `trig` (low 6 bits) and `retrig` (high 10 bits).
    #[inline]
    #[must_use]
    pub const fn pack(trig: TrigCode, retrig: RetrigSpec) -> Self {
        Self((trig.0 as u16 & TRIG_MASK) | (retrig.pack10() << RETRIG_SHIFT))
    }

    /// Extracts the [`TrigCode`].
    #[inline]
    #[must_use]
    pub const fn trig(self) -> TrigCode {
        TrigCode::new((self.0 & TRIG_MASK) as u8)
    }

    /// Extracts the [`RetrigSpec`].
    #[inline]
    #[must_use]
    pub const fn retrig(self) -> RetrigSpec {
        RetrigSpec::unpack10(self.0 >> RETRIG_SHIFT)
    }

    /// Returns `true` when neither condition nor retrigger is set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// A scheduled hit emitted by [`RetrigQueue::advance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetrigHit {
    pub slot: u8,
    pub tag: u8,
    pub note: u8,
    pub velocity: f32,
    pub gate_ticks: f32,
}

/// Parameters for scheduling a [`RetrigSpec`] burst on [`RetrigQueue::push_spec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetrigRequest {
    pub slot: u8,
    pub tag: u8,
    pub note: u8,
    pub velocity: f32,
    pub step_ticks: f32,
    pub min_gate: f32,
    pub melodic: bool,
    pub spec: RetrigSpec,
}

#[derive(Debug, Clone, Copy, Default)]
struct RetrigEntry {
    active: bool,
    slot: u8,
    tag: u8,
    base_note: u8,
    base_vel: f32,
    remaining: u8,
    next_index: u8,
    total_hits: u8,
    delay_ticks: f32,
    interval_ticks: f32,
    rate: RetrigRate,
    ramp: RetrigRamp,
    pitch: RetrigPitch,
    melodic: bool,
    gate_ticks: f32,
}

/// Fixed-capacity, zero-allocation retrigger scheduler for Core-1 audio playback.
#[derive(Debug, Clone)]
pub struct RetrigQueue<const CAP: usize> {
    entries: [RetrigEntry; CAP],
}

impl<const CAP: usize> Default for RetrigQueue<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> RetrigQueue<CAP> {
    /// Creates an empty retrigger queue.
    #[must_use]
    pub const fn new() -> Self {
        const EMPTY: RetrigEntry = RetrigEntry {
            active: false,
            slot: 0,
            tag: 0,
            base_note: 0,
            base_vel: 0.0,
            remaining: 0,
            next_index: 0,
            total_hits: 0,
            delay_ticks: 0.0,
            interval_ticks: 0.0,
            rate: RetrigRate::ThirtySecond,
            ramp: RetrigRamp::Flat,
            pitch: RetrigPitch::Unison,
            melodic: false,
            gate_ticks: 0.0,
        };
        Self {
            entries: [EMPTY; CAP],
        }
    }

    /// Clears all pending retriggers.
    pub fn clear(&mut self) {
        for e in &mut self.entries {
            e.active = false;
        }
    }

    /// Cancels all pending retriggers matching `tag`.
    pub fn cancel_tagged(&mut self, tag: u8) {
        for e in &mut self.entries {
            if e.active && e.tag == tag {
                e.active = false;
            }
        }
    }

    /// Cancels all pending retriggers on `slot`.
    pub fn cancel_slot(&mut self, slot: u8) {
        for e in &mut self.entries {
            if e.active && e.slot == slot {
                e.active = false;
            }
        }
    }

    /// Schedules the follow-up hits (`1..total_hits`) of `req.spec` (hit `0` is emitted immediately by caller).
    pub fn push_spec(&mut self, req: RetrigRequest) {
        let total = req.spec.total_hits();
        if total <= 1 {
            return;
        }
        let interval = (req.spec.rate.initial_step_fraction() * req.step_ticks).max(req.min_gate);
        self.insert(RetrigEntry {
            active: true,
            slot: req.slot,
            tag: req.tag,
            base_note: req.note,
            base_vel: req.velocity.clamp(0.0, 1.0),
            remaining: total - 1,
            next_index: 1,
            total_hits: total,
            delay_ticks: interval,
            interval_ticks: interval,
            rate: req.spec.rate,
            ramp: req.spec.ramp,
            pitch: req.spec.pitch,
            melodic: req.melodic,
            gate_ticks: (interval * 0.85).max(req.min_gate),
        });
    }

    /// Schedules a single delayed echo hit (used by performance echo / chaos sparkles).
    pub fn push_single(&mut self, hit: RetrigHit, delay_ticks: f32) {
        self.insert(RetrigEntry {
            active: true,
            slot: hit.slot,
            tag: hit.tag,
            base_note: hit.note,
            base_vel: hit.velocity.clamp(0.0, 1.0),
            remaining: 1,
            next_index: 0,
            total_hits: 1,
            delay_ticks: delay_ticks.max(0.0),
            interval_ticks: delay_ticks.max(1.0),
            rate: RetrigRate::ThirtySecond,
            ramp: RetrigRamp::Flat,
            pitch: RetrigPitch::Unison,
            melodic: false,
            gate_ticks: hit.gate_ticks,
        });
    }

    fn insert(&mut self, entry: RetrigEntry) {
        for slot in &mut self.entries {
            if !slot.active {
                *slot = entry;
                return;
            }
        }
        // Evict the entry closest to finishing when saturated.
        if CAP > 0 {
            let mut best = 0usize;
            for i in 1..CAP {
                if self.entries[i].remaining < self.entries[best].remaining {
                    best = i;
                }
            }
            self.entries[best] = entry;
        }
    }

    /// Advances all active entries by `dt_ticks` and invokes `emit` for every due hit.
    pub fn advance(&mut self, dt_ticks: f32, step_ticks: f32, mut emit: impl FnMut(RetrigHit)) {
        if dt_ticks <= 0.0 {
            return;
        }
        let min_int = (step_ticks * MIN_INTERVAL_FRAC).max(1.0);
        let max_int = (step_ticks * MAX_INTERVAL_FRAC).max(min_int);
        for e in &mut self.entries {
            if !e.active {
                continue;
            }
            e.delay_ticks -= dt_ticks;
            while e.active && e.delay_ticks <= 0.0 {
                let vel = (e.base_vel * e.ramp.gain_for(e.next_index, e.total_hits))
                    .clamp(VEL_FLOOR, 1.0);
                let note = if e.melodic && e.pitch != RetrigPitch::Unison {
                    let shift = i32::from(e.pitch.semitones()) * i32::from(e.next_index);
                    (i32::from(e.base_note) + shift).clamp(MIDI_MIN, MIDI_MAX) as u8
                } else {
                    e.base_note
                };
                emit(RetrigHit {
                    slot: e.slot,
                    tag: e.tag,
                    note,
                    velocity: vel,
                    gate_ticks: e.gate_ticks,
                });
                e.remaining = e.remaining.saturating_sub(1);
                e.next_index = e.next_index.saturating_add(1);
                if e.remaining == 0 {
                    e.active = false;
                } else {
                    let scale = match e.rate {
                        RetrigRate::Accel => ACCEL_FACTOR,
                        RetrigRate::Decel => DECEL_FACTOR,
                        _ => 1.0,
                    };
                    e.interval_ticks = (e.interval_ticks * scale).clamp(min_int, max_int);
                    e.gate_ticks = e.interval_ticks * 0.85;
                    e.delay_ticks += e.interval_ticks;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_step_ext_roundtrips_all_fields() {
        let trig = TrigCode(26); // 4:4
        let spec = RetrigSpec {
            count_idx: 3,
            rate: RetrigRate::Accel,
            ramp: RetrigRamp::FadeIn,
            pitch: RetrigPitch::OctUp,
        };
        let packed = PackedStepExt::pack(trig, spec);
        assert_eq!(packed.trig(), trig);
        assert_eq!(packed.retrig(), spec);
        assert_eq!(TrigCode::ALWAYS.label(), "ALL");
        assert_eq!(trig.label(), "4:4");
    }

    #[test]
    fn retrig_queue_emits_expected_hits_and_ramps() {
        let mut q: RetrigQueue<8> = RetrigQueue::new();
        q.push_spec(RetrigRequest {
            slot: 0,
            tag: 0,
            note: 60,
            velocity: 1.0,
            step_ticks: 24.0,
            min_gate: 4.0,
            melodic: true,
            spec: RetrigPreset::OctUp3.spec(),
        });
        let mut hits = alloc::vec::Vec::new();
        for _ in 0..40 {
            q.advance(1.0, 24.0, |h| hits.push(h));
        }
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].note, 72);
        assert_eq!(hits[1].note, 84);
    }

    #[test]
    fn retrig_queue_cancels_by_tag() {
        let mut q: RetrigQueue<8> = RetrigQueue::new();
        q.push_single(
            RetrigHit {
                slot: 0,
                tag: 1,
                note: 60,
                velocity: 0.8,
                gate_ticks: 6.0,
            },
            10.0,
        );
        q.push_single(
            RetrigHit {
                slot: 0,
                tag: 0,
                note: 64,
                velocity: 0.8,
                gate_ticks: 6.0,
            },
            10.0,
        );
        q.cancel_tagged(1);
        let mut notes = alloc::vec::Vec::new();
        q.advance(20.0, 24.0, |h| notes.push(h.note));
        assert_eq!(notes, [64]);
    }
}
