//! Zero-allocation pattern/chord arpeggiator primitives and classic step arpeggiator.
//!
//! Provides two `no_std`, zero-heap arpeggiator cores suitable for both embedded hardware
//! sequencers and host audio plugins:
//! - **Pattern / chord arpeggiator** ([`StepSymbol`], [`StepPattern`], [`FACTORY_GROOVE_PATTERNS`],
//!   [`ChordPool`], [`resolve_pattern_arp_chord`]): polymetric 1..16-step groove patterns with
//!   accents, ghosts, ties, ratchets, octave jumps, relative chord-group offsets, and Euclidean
//!   pattern generation.
//! - **Classic step arpeggiator** ([`StepArp`], [`StepArpMode`]): held/latched note pool with
//!   `Up`, `Down`, `UpDown`, `AsPlayed`, and `Random` traversal across configurable octave spans.

use crate::modules::euclidean::generate_euclidean_rotated_into;

/// Default maximum steps in a [`StepPattern`].
pub const MAX_PATTERN_STEPS: usize = 16;
const OCTAVE_SEMITONES: i32 = 12;
const MAX_MIDI_NOTE: i32 = 127;
const EUCLID_SCRATCH_CAP: usize = 32;
const DEFAULT_STEP_ARP_SEED: u32 = 0x0123_4567;
const XORSHIFT_A: u32 = 13;
const XORSHIFT_B: u32 = 17;
const XORSHIFT_C: u32 = 5;

/// Single step symbol inside a [`StepPattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSymbol(pub u8);

/// All 15 step symbols in canonical encoder order (index = 4-bit storage code).
pub const ALL_STEP_SYMBOLS: [StepSymbol; 15] = [
    StepSymbol(b'.'),
    StepSymbol(b'g'),
    StepSymbol(b'x'),
    StepSymbol(b'X'),
    StepSymbol(b'r'),
    StepSymbol(b'^'),
    StepSymbol(b'v'),
    StepSymbol(b'1'),
    StepSymbol(b'2'),
    StepSymbol(b'3'),
    StepSymbol(b'4'),
    StepSymbol(b'5'),
    StepSymbol(b'6'),
    StepSymbol(b'7'),
    StepSymbol(b'-'),
];

impl StepSymbol {
    /// Silent rest step (`.`).
    pub const REST: Self = Self(b'.');
    /// Normal velocity hit (`x`).
    pub const HIT: Self = Self(b'x');
    /// Accented hit (`X`).
    pub const ACCENT: Self = Self(b'X');

    /// Returns whether raw step byte `c` triggers a hit (anything except rest `.` or tie `-`).
    #[inline]
    #[must_use]
    pub const fn byte_is_hit(c: u8) -> bool {
        c != b'-' && c != b'.'
    }

    /// Returns the 4-bit storage code (`0..15`) of this symbol.
    #[inline]
    #[must_use]
    pub const fn code(self) -> u32 {
        match self.0 {
            b'g' => 1,
            b'x' => 2,
            b'X' => 3,
            b'r' => 4,
            b'^' => 5,
            b'v' => 6,
            b'1' => 7,
            b'2' => 8,
            b'3' => 9,
            b'4' => 10,
            b'5' => 11,
            b'6' => 12,
            b'7' => 13,
            b'-' => 14,
            _ => 0,
        }
    }

    /// Decodes a 4-bit storage code (`0..15`) back to a [`StepSymbol`].
    #[inline]
    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        let idx = code as usize;
        if idx < ALL_STEP_SYMBOLS.len() {
            ALL_STEP_SYMBOLS[idx]
        } else {
            Self::REST
        }
    }

    /// Steps through [`ALL_STEP_SYMBOLS`] by `delta` detents, clamping at the ends.
    #[inline]
    #[must_use]
    pub fn turned(self, delta: i32) -> Self {
        Self::from_code(
            (self.code() as i32 + delta).clamp(0, ALL_STEP_SYMBOLS.len() as i32 - 1) as u32,
        )
    }

    /// Returns `true` when this symbol triggers a hit.
    #[inline]
    #[must_use]
    pub const fn is_hit(self) -> bool {
        Self::byte_is_hit(self.0)
    }

    /// Short human-readable label for UI display.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.0 {
            b'g' => "GHOST",
            b'x' => "HIT",
            b'X' => "ACCENT",
            b'r' => "ROLL",
            b'^' => "OCT UP",
            b'v' => "OCT DN",
            b'1' => "NEXT+1",
            b'2' => "NEXT+2",
            b'3' => "NEXT+3",
            b'4' => "NEXT+4",
            b'5' => "NEXT+5",
            b'6' => "NEXT+6",
            b'7' => "NEXT+7",
            b'-' => "TIE",
            _ => "REST",
        }
    }
}

/// Named built-in step pattern entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroovePattern {
    pub name: &'static str,
    pub steps: &'static str,
}

/// 49 factory groove, polymetric, and arpeggio patterns using [`StepSymbol`] notation.
pub const FACTORY_GROOVE_PATTERNS: [GroovePattern; 49] = [
    GroovePattern {
        name: "PULSE",
        steps: "X.x.X.x.X.x.X.x.",
    },
    GroovePattern {
        name: "DRIVE",
        steps: "XxgxXxgxXxgxXxgx",
    },
    GroovePattern {
        name: "OFFBEAT",
        steps: "..X...X...X...X.",
    },
    GroovePattern {
        name: "OFF+16",
        steps: "..Xx..Xx..Xx..Xx",
    },
    GroovePattern {
        name: "ROLLING",
        steps: ".xXx.xXx.xXx.xXx",
    },
    GroovePattern {
        name: "RUMBLE",
        steps: ".xxx.xxx.xxx.xxx",
    },
    GroovePattern {
        name: "PUMP",
        steps: "..X-..X-..X-..X-",
    },
    GroovePattern {
        name: "OCT HOUSE",
        steps: "..X^..X^..X^..X^",
    },
    GroovePattern {
        name: "CHICAGO",
        steps: "X..x..X.x..x.X..",
    },
    GroovePattern {
        name: "DEEP",
        steps: "X..X..X...X..x..",
    },
    GroovePattern {
        name: "STAB",
        steps: "...X..X.....X...",
    },
    GroovePattern {
        name: "GARAGE",
        steps: "X..x.x..X.x..x..",
    },
    GroovePattern {
        name: "2-STEP",
        steps: "X...x.x...X.x...",
    },
    GroovePattern {
        name: "SWUNG",
        steps: "Xg.xXg.xXg.xXg.x",
    },
    GroovePattern {
        name: "ACID",
        steps: "X.xX.x^.xx.X^.x.",
    },
    GroovePattern {
        name: "PEAK",
        steps: "XxxXxxXxXxxXxxXx",
    },
    GroovePattern {
        name: "BERLIN",
        steps: "x.xX.xx.x.xX.xx.",
    },
    GroovePattern {
        name: "DETROIT",
        steps: "X..X..X.X..X..X.",
    },
    GroovePattern {
        name: "MINIMAL",
        steps: "X.....x...x.....",
    },
    GroovePattern {
        name: "DUB",
        steps: "X--.......x-....",
    },
    GroovePattern {
        name: "TRESILLO",
        steps: "X..x..x.X..x..x.",
    },
    GroovePattern {
        name: "CLAVE",
        steps: "X..x..x...x.x...",
    },
    GroovePattern {
        name: "BOSSA",
        steps: "X..x..x...x..x..",
    },
    GroovePattern {
        name: "GALLOP",
        steps: "X.xxX.xxX.xxX.xx",
    },
    GroovePattern {
        name: "PUSH",
        steps: ".xX..xX..xX..xX.",
    },
    GroovePattern {
        name: "OCTAVES",
        steps: "X.^.x.^.X.^.x.^.",
    },
    GroovePattern {
        name: "DISCO",
        steps: "x^x^x^x^x^x^x^x^",
    },
    GroovePattern {
        name: "ARP UP",
        steps: "X.1.2.3.^.3.2.1.",
    },
    GroovePattern {
        name: "ALBERTI",
        steps: "X.2.1.2.X.2.1.2.",
    },
    GroovePattern {
        name: "LADDER",
        steps: "X1234567^7654321",
    },
    GroovePattern {
        name: "CASCADE",
        steps: "^.3.2.1.X.v.1.2.",
    },
    GroovePattern {
        name: "HOCKET",
        steps: "X.v.x.^.x.v.X.^.",
    },
    GroovePattern {
        name: "STUTTER",
        steps: "Xr..x...Xr..x.r.",
    },
    GroovePattern {
        name: "ROLL",
        steps: "x...x...x...rrrr",
    },
    GroovePattern {
        name: "SKITTER",
        steps: "X..xr.x.X.rr..x.",
    },
    GroovePattern {
        name: "GHOSTS",
        steps: "Xgg.xgg.Xgg.xg^.",
    },
    GroovePattern {
        name: "FUNK",
        steps: "X.gx.gX.gxX.g.x.",
    },
    GroovePattern {
        name: "BOUNCE",
        steps: "X.gxX.gxX.gx^.gx",
    },
    GroovePattern {
        name: "HALFTIME",
        steps: "X-------x---..x.",
    },
    GroovePattern {
        name: "SWAY",
        steps: "X--x--X-x--x--^-",
    },
    GroovePattern {
        name: "QUESTION",
        steps: "X.x.x.1.X.x.^-..",
    },
    GroovePattern {
        name: "SPARSE",
        steps: "X.......x.....^.",
    },
    GroovePattern {
        name: "EUCLID 7",
        steps: "X..x.x.x..x.x.x.",
    },
    GroovePattern {
        name: "EUCLID 9",
        steps: "X.xx.x.x.xx.x.x.",
    },
    GroovePattern {
        name: "3 OVER 4",
        steps: "X..x..x..x..x...",
    },
    GroovePattern {
        name: "FIVE",
        steps: "X.x.1",
    },
    GroovePattern {
        name: "SIX",
        steps: "X.^x.2",
    },
    GroovePattern {
        name: "SEVEN",
        steps: "X.x.xx^",
    },
    GroovePattern {
        name: "TWELVE",
        steps: "X..x.1X..x.2",
    },
];

/// Spun step pattern of `1..=MAX_STEPS` symbols ready for playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepPattern<const MAX_STEPS: usize = MAX_PATTERN_STEPS> {
    steps: [u8; MAX_STEPS],
    len: u8,
}

impl<const MAX_STEPS: usize> StepPattern<MAX_STEPS> {
    /// Constructs a pattern directly from raw step bytes and length.
    #[inline]
    #[must_use]
    pub const fn from_raw(steps: [u8; MAX_STEPS], len: u8) -> Self {
        Self { steps, len }
    }

    /// Builds a pattern from `src`, rotated right by `spin` steps.
    #[must_use]
    pub fn from_rotated_bytes(src: &[u8], spin: usize) -> Self {
        let n = src.len().clamp(1, MAX_STEPS);
        let rot = spin % n;
        let mut steps = [StepSymbol::REST.0; MAX_STEPS];
        for (i, dst) in steps.iter_mut().take(n).enumerate() {
            let from = (i + n - rot) % n;
            *dst = src[from];
        }
        Self {
            steps,
            len: n as u8,
        }
    }

    /// Builds a downbeat-aligned Euclidean pattern (`hits` pulses in `len` steps), rotated by `spin`.
    #[must_use]
    pub fn from_euclidean_rotated(hits: usize, len: usize, spin: usize) -> Self {
        let n = len.clamp(1, MAX_STEPS.min(EUCLID_SCRATCH_CAP));
        let rot = spin % n;
        let mut pat = [false; EUCLID_SCRATCH_CAP];
        generate_euclidean_rotated_into(hits.min(n), n, rot, &mut pat[..n]);
        let mut steps = [StepSymbol::REST.0; MAX_STEPS];
        for (i, dst) in steps.iter_mut().take(n).enumerate() {
            if pat[i] {
                let from = (i + n - rot) % n;
                *dst = if from == 0 {
                    StepSymbol::ACCENT.0
                } else {
                    StepSymbol::HIT.0
                };
            }
        }
        Self {
            steps,
            len: n as u8,
        }
    }

    /// Returns the active step bytes (`len` elements).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.steps[..usize::from(self.len).min(MAX_STEPS)]
    }

    /// Returns the full backing array (for packed storage / serialization).
    #[inline]
    #[must_use]
    pub const fn raw_steps(&self) -> &[u8; MAX_STEPS] {
        &self.steps
    }

    /// Returns the number of active steps in the pattern.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the pattern has zero length.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the [`StepSymbol`] at step `i` (or [`StepSymbol::REST`] out of bounds).
    #[inline]
    #[must_use]
    pub fn sym(&self, i: usize) -> StepSymbol {
        StepSymbol(
            self.as_bytes()
                .get(i)
                .copied()
                .unwrap_or(StepSymbol::REST.0),
        )
    }

    /// Overwrites step `i` in place if `i < self.len()`.
    #[inline]
    pub const fn set_sym(&mut self, i: usize, sym: StepSymbol) {
        if i < self.len() && i < MAX_STEPS {
            self.steps[i] = sym.0;
        }
    }
}

/// Ordered pool of deduplicated note groups (single notes or chords) for pattern arpeggiation.
///
/// Groups are stored contiguously in `notes` and sorted lexicographically low-to-high; `starts`
/// marks the first note index of each group (`bit i == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChordPool<const MAX_NOTES: usize = 24, const MAX_CHORD: usize = 6> {
    notes: [u8; MAX_NOTES],
    len: u8,
    starts: u32,
}

impl<const MAX_NOTES: usize, const MAX_CHORD: usize> Default for ChordPool<MAX_NOTES, MAX_CHORD> {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl<const MAX_NOTES: usize, const MAX_CHORD: usize> ChordPool<MAX_NOTES, MAX_CHORD> {
    /// Empty pool with zero notes and zero groups.
    pub const EMPTY: Self = Self {
        notes: [0; MAX_NOTES],
        len: 0,
        starts: 0,
    };

    /// Reconstructs a pool from raw lock-free snapshot parts.
    #[inline]
    #[must_use]
    pub const fn from_raw_parts(notes: [u8; MAX_NOTES], len: u8, starts: u32) -> Self {
        let clamped_len = if (len as usize) > MAX_NOTES {
            MAX_NOTES as u8
        } else {
            len
        };
        Self {
            notes,
            len: clamped_len,
            starts,
        }
    }

    /// Exposes the full fixed-size backing note array (for atomic snapshot publication).
    #[inline]
    #[must_use]
    pub const fn raw_notes(&self) -> &[u8; MAX_NOTES] {
        &self.notes
    }

    /// Exposes the group-start bitmask (for atomic snapshot publication).
    #[inline]
    #[must_use]
    pub const fn raw_starts(&self) -> u32 {
        self.starts
    }

    /// All notes across all groups, in order.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.notes[..usize::from(self.len).min(MAX_NOTES)]
    }

    /// Total number of notes stored across all groups.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when the pool has no notes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of distinct note/chord groups in the pool.
    #[inline]
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.starts.count_ones() as usize
    }

    /// Returns the notes belonging to group `k` (empty if `k >= self.groups()`).
    #[must_use]
    pub fn group(&self, k: usize) -> &[u8] {
        let n = usize::from(self.len).min(MAX_NOTES);
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let mut bits = self.starts & mask;
        for _ in 0..k {
            bits &= bits.wrapping_sub(1);
        }
        if bits == 0 {
            return &[];
        }
        let at = bits.trailing_zeros() as usize;
        let rest = bits & bits.wrapping_sub(1);
        let end = if rest == 0 {
            n
        } else {
            (rest.trailing_zeros() as usize).min(n)
        };
        &self.notes[at..end]
    }

    /// Inserts a single note as its own sorted 1-note group (deduplicated).
    pub fn add_note(&mut self, note: u8) {
        let n = usize::from(self.len);
        let at = self.notes[..n].iter().position(|&x| x >= note).unwrap_or(n);
        if (at < n && self.notes[at] == note) || n >= MAX_NOTES || n >= 32 {
            return;
        }
        self.notes.copy_within(at..n, at + 1);
        self.notes[at] = note;
        self.len += 1;
        let below = if at == 0 {
            0
        } else {
            self.starts & ((1u32 << at) - 1)
        };
        let above = if at >= 31 {
            0
        } else {
            (self.starts >> at) << (at + 1)
        };
        self.starts = below | above | (1u32 << at);
    }

    /// Inserts a chord (`notes`) as a sorted, deduplicated group.
    pub fn add_group(&mut self, notes: &[u8]) {
        let mut g = [0u8; MAX_CHORD];
        let k = notes.len().min(MAX_CHORD);
        g[..k].copy_from_slice(&notes[..k]);
        let g = &mut g[..k];
        // O(1)-stack insertion sort (avoids core::slice::sort stack overhead on Cortex-M)
        for i in 1..k {
            let mut j = i;
            while j > 0 && g[j - 1] > g[j] {
                g.swap(j - 1, j);
                j -= 1;
            }
        }
        let n = usize::from(self.len);
        if k == 0 || n + k > MAX_NOTES || n + k > 32 {
            return;
        }
        let mut at = n;
        for i in 0..self.groups() {
            let have = self.group(i);
            match have.cmp(g) {
                core::cmp::Ordering::Less => {}
                core::cmp::Ordering::Equal => return,
                core::cmp::Ordering::Greater => {
                    at = have.as_ptr() as usize - self.notes.as_ptr() as usize;
                    break;
                }
            }
        }
        self.notes.copy_within(at..n, at + k);
        self.notes[at..at + k].copy_from_slice(g);
        let below = if at == 0 {
            0
        } else {
            self.starts & ((1u32 << at) - 1)
        };
        let above = if at + k >= 32 {
            0
        } else {
            (self.starts >> at) << (at + k)
        };
        self.starts = below | above | (1u32 << at);
        self.len += k as u8;
    }
}

/// Traversal order for [`resolve_pattern_arp_chord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PatternArpOrder {
    #[default]
    Up,
    Down,
    UpDown,
}

/// Resolved chord struck by one pattern arpeggiator hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternArpChord<const MAX_CHORD: usize = 6> {
    notes: [u8; MAX_CHORD],
    len: u8,
}

impl<const MAX_CHORD: usize> Default for PatternArpChord<MAX_CHORD> {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl<const MAX_CHORD: usize> PatternArpChord<MAX_CHORD> {
    /// Empty chord with zero notes.
    pub const EMPTY: Self = Self {
        notes: [0; MAX_CHORD],
        len: 0,
    };

    /// Returns the resolved MIDI notes, low to high.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.notes[..usize::from(self.len).min(MAX_CHORD)]
    }

    /// Returns the lowest note in the chord, if non-empty.
    #[inline]
    #[must_use]
    pub fn root(&self) -> Option<u8> {
        self.as_slice().first().copied()
    }
}

/// Query parameters for [`resolve_pattern_arp_chord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternArpQuery {
    pub order: PatternArpOrder,
    /// Number of octaves spanned (`1..=4`).
    pub octave_span: u32,
    /// When `false` (e.g., drums), disables octave expansion and semitone shifts.
    pub transpose_octaves: bool,
    /// Plain-hit counter position.
    pub pos: u32,
    /// Relative group offset (`0` for plain hit, `1..=7` for `1`..`7` symbols).
    pub plus_groups: u32,
    /// Semitone shift (`+12` for `^`, `-12` for `v`, `0` otherwise).
    pub semitone_shift: i32,
}

/// Resolves which chord group to strike at `query.pos`, applying traversal order, octave span,
/// relative group offset, and semitone shift.
#[must_use]
pub fn resolve_pattern_arp_chord<const MAX_NOTES: usize, const MAX_CHORD: usize>(
    pool: &ChordPool<MAX_NOTES, MAX_CHORD>,
    query: PatternArpQuery,
) -> PatternArpChord<MAX_CHORD> {
    let len = pool.groups().max(1) as u32;
    let oct_span = query.octave_span.max(1);
    let span = if query.transpose_octaves {
        len * oct_span
    } else {
        len
    };
    let i = match query.order {
        PatternArpOrder::Down => span - 1 - query.pos % span,
        PatternArpOrder::UpDown => {
            let period = (2 * span).saturating_sub(2).max(1);
            let q = query.pos % period;
            if q < span { q } else { period - q }
        }
        PatternArpOrder::Up => query.pos % span,
    };
    let j = (i + query.plus_groups) % span;
    let semis = if query.transpose_octaves {
        OCTAVE_SEMITONES * (j / len) as i32 + query.semitone_shift
    } else {
        0
    };
    let mut chord = PatternArpChord::<MAX_CHORD>::EMPTY;
    for &base in pool.group((j % len) as usize) {
        let note = (i32::from(base) + semis).clamp(0, MAX_MIDI_NOTE) as u8;
        let cur_len = usize::from(chord.len);
        if cur_len < MAX_CHORD && chord.as_slice().last() != Some(&note) {
            chord.notes[cur_len] = note;
            chord.len += 1;
        }
    }
    chord
}

// ── Classic Zero-Alloc Note Step Arpeggiator ───────────────────────────────────

/// Traversal mode for [`StepArp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepArpMode {
    #[default]
    Up,
    Down,
    UpDown,
    AsPlayed,
    Random,
}

/// Per-tick note transitions emitted by [`StepArp::tick`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepArpOutput {
    /// Note that ended (gate expired or replaced by next step).
    pub note_off: Option<u8>,
    /// Newly triggered note for this step.
    pub note_on: Option<u8>,
}

/// Block-rate timing and mode configuration for [`StepArp::tick`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepArpTickConfig {
    pub mode: StepArpMode,
    /// Octave span (`1..=4`).
    pub octaves: u8,
    /// Step period in samples.
    pub step_samples: f32,
    /// Gate fraction (`0.05..=1.0`) of `step_samples`.
    pub gate_frac: f32,
}

/// Zero-allocation held/latched note step arpeggiator (`no_std`, `O(1)` stack).
#[derive(Debug, Clone, Copy)]
pub struct StepArp<const MAX_HELD: usize = 16> {
    phys: [u8; MAX_HELD],
    phys_len: usize,
    latch: [u8; MAX_HELD],
    latch_len: usize,
    running: bool,
    pos: u32,
    sounding: Option<u8>,
    next_samples: f32,
    gate_left_samples: f32,
    rng: u32,
}

impl<const MAX_HELD: usize> Default for StepArp<MAX_HELD> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_HELD: usize> StepArp<MAX_HELD> {
    /// Creates an idle step arpeggiator with empty held and latched note pools.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phys: [0; MAX_HELD],
            phys_len: 0,
            latch: [0; MAX_HELD],
            latch_len: 0,
            running: false,
            pos: 0,
            sounding: None,
            next_samples: 0.0,
            gate_left_samples: 0.0,
            rng: DEFAULT_STEP_ARP_SEED,
        }
    }

    /// Resets held keys, latched keys, step position, and active note.
    pub const fn reset(&mut self) {
        self.phys_len = 0;
        self.latch_len = 0;
        self.running = false;
        self.pos = 0;
        self.sounding = None;
        self.next_samples = 0.0;
        self.gate_left_samples = 0.0;
    }

    /// Stops playback and returns any currently sounding note that needs a `NoteOff`.
    #[inline]
    pub const fn stop(&mut self) -> Option<u8> {
        self.running = false;
        self.gate_left_samples = 0.0;
        self.sounding.take()
    }

    /// Starts the arpeggiator if not already running, scheduling the first hit after
    /// `initial_delay_samples` (e.g., `0.0` immediately or next transport grid offset).
    #[inline]
    pub const fn start_if_stopped(&mut self, initial_delay_samples: f32) {
        if !self.running {
            self.running = true;
            self.pos = 0;
            self.next_samples = initial_delay_samples;
        }
    }

    /// Returns `true` while the step clock is running.
    #[inline]
    #[must_use]
    pub const fn is_running(&self) -> bool {
        self.running
    }

    /// Returns the currently latched (or held) note slice in press order.
    #[inline]
    #[must_use]
    pub fn latch_slice(&self) -> &[u8] {
        &self.latch[..self.latch_len]
    }

    /// Returns `true` if no notes are in the latched/active pool.
    #[inline]
    #[must_use]
    pub const fn is_latch_empty(&self) -> bool {
        self.latch_len == 0
    }

    /// Returns `true` if no physical keys are currently held down.
    #[inline]
    #[must_use]
    pub const fn is_phys_empty(&self) -> bool {
        self.phys_len == 0
    }

    /// Returns the currently sounding arpeggiated note, if any.
    #[inline]
    #[must_use]
    pub const fn sounding_note(&self) -> Option<u8> {
        self.sounding
    }

    fn set_add(buf: &mut [u8; MAX_HELD], len: &mut usize, note: u8) {
        for &x in &buf[..*len] {
            if x == note {
                return;
            }
        }
        if *len < MAX_HELD {
            buf[*len] = note;
            *len += 1;
        }
    }

    fn set_del(buf: &mut [u8; MAX_HELD], len: &mut usize, note: u8) {
        let cur = *len;
        for i in 0..cur {
            if buf[i] == note {
                for j in i..cur - 1 {
                    buf[j] = buf[j + 1];
                }
                *len = cur - 1;
                return;
            }
        }
    }

    /// Records a key-down event.
    ///
    /// When `hold` is enabled and no physical keys were held, any previously latched notes are
    /// cleared (invoking `on_replaced` for each cleared note) so the new chord replaces the old one.
    pub fn key_down_with_replace(&mut self, note: u8, hold: bool, mut on_replaced: impl FnMut(u8)) {
        let first = self.phys_len == 0;
        Self::set_add(&mut self.phys, &mut self.phys_len, note);
        if hold {
            if first {
                for &old in &self.latch[..self.latch_len] {
                    on_replaced(old);
                }
                self.latch_len = 0;
            }
            Self::set_add(&mut self.latch, &mut self.latch_len, note);
        } else {
            self.latch[..self.phys_len].copy_from_slice(&self.phys[..self.phys_len]);
            self.latch_len = self.phys_len;
        }
    }

    /// Records a key-down event without replacement notification.
    #[inline]
    pub fn key_down(&mut self, note: u8, hold: bool) {
        self.key_down_with_replace(note, hold, |_| {});
    }

    /// Records a key-up event.
    ///
    /// When `hold` is `false`, removes `note` from the latched pool and stops the arpeggiator if
    /// the pool becomes empty, returning any sounding note to release.
    pub fn key_up(&mut self, note: u8, hold: bool) -> Option<u8> {
        Self::set_del(&mut self.phys, &mut self.phys_len, note);
        if hold {
            return None;
        }
        self.latch[..self.phys_len].copy_from_slice(&self.phys[..self.phys_len]);
        self.latch_len = self.phys_len;
        if self.latch_len == 0 {
            self.stop()
        } else {
            None
        }
    }

    /// Releases latched notes not physically held down when HOLD turns off.
    ///
    /// Invokes `on_removed` for each released note and stops if the pool becomes empty.
    pub fn release_unheld_latch(&mut self, mut on_removed: impl FnMut(u8)) -> Option<u8> {
        let mut i = 0;
        while i < self.latch_len {
            let n = self.latch[i];
            let held = self.phys[..self.phys_len].contains(&n);
            if held {
                i += 1;
            } else {
                Self::set_del(&mut self.latch, &mut self.latch_len, n);
                on_removed(n);
            }
        }
        if self.latch_len == 0 {
            self.stop()
        } else {
            None
        }
    }

    const fn next_rng(&mut self) -> u32 {
        let mut x = if self.rng == 0 {
            DEFAULT_STEP_ARP_SEED
        } else {
            self.rng
        };
        x ^= x << XORSHIFT_A;
        x ^= x >> XORSHIFT_B;
        x ^= x << XORSHIFT_C;
        self.rng = x;
        x
    }

    fn pick_note(&mut self, mode: StepArpMode, octaves: u8) -> Option<u8> {
        let bn = self.latch_len;
        let octs = usize::from(octaves.max(1));
        if bn == 0 {
            return None;
        }
        let mut base = [0u8; MAX_HELD];
        base[..bn].copy_from_slice(&self.latch[..bn]);
        if mode != StepArpMode::AsPlayed {
            for i in 1..bn {
                let mut j = i;
                while j > 0 && base[j - 1] > base[j] {
                    base.swap(j - 1, j);
                    j -= 1;
                }
            }
        }
        let total = bn * octs;
        let total_u32 = total as u32;
        let idx = match mode {
            StepArpMode::Down => (total_u32 - 1 - (self.pos % total_u32)) as usize,
            StepArpMode::UpDown => {
                let period = if total_u32 > 1 { 2 * total_u32 - 2 } else { 1 };
                let k = self.pos % period;
                if k < total_u32 {
                    k as usize
                } else {
                    (period - k) as usize
                }
            }
            StepArpMode::Random => (self.next_rng() % total_u32) as usize,
            StepArpMode::Up | StepArpMode::AsPlayed => (self.pos % total_u32) as usize,
        };
        self.pos = self.pos.wrapping_add(1);
        let note = i32::from(base[idx % bn]) + OCTAVE_SEMITONES * (idx / bn) as i32;
        Some(note.clamp(0, MAX_MIDI_NOTE) as u8)
    }

    /// Advances the step and gate timers by `sub_frames` samples and returns any note-off / note-on.
    #[must_use]
    pub fn tick(&mut self, sub_frames: f32, cfg: StepArpTickConfig) -> StepArpOutput {
        let mut out = StepArpOutput::default();
        if !self.running {
            return out;
        }
        if self.latch_len == 0 {
            out.note_off = self.stop();
            return out;
        }
        if self.gate_left_samples > 0.0 {
            self.gate_left_samples -= sub_frames;
            if self.gate_left_samples <= 0.0
                && let Some(prev) = self.sounding.take()
            {
                out.note_off = Some(prev);
            }
        }
        self.next_samples -= sub_frames;
        if self.next_samples <= 0.0 {
            if let Some(prev) = self.sounding.take() {
                out.note_off = Some(prev);
            }
            let step = cfg.step_samples.max(1.0);
            if let Some(note) = self.pick_note(cfg.mode, cfg.octaves) {
                self.sounding = Some(note);
                out.note_on = Some(note);
                self.gate_left_samples = step * cfg.gate_frac.clamp(0.01, 1.0);
            }
            self.next_samples += step;
            if self.next_samples < 0.0 {
                self.next_samples = step;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chord_pool_and_pattern_arp_resolution() {
        let mut pool = ChordPool::<24, 6>::EMPTY;
        pool.add_group(&[64, 60, 67]);
        pool.add_group(&[65, 69, 72]);
        pool.add_group(&[57, 60, 64]);
        // Duplicate group ignored
        pool.add_group(&[60, 64, 67]);
        assert_eq!(pool.groups(), 3);
        assert_eq!(pool.group(0), &[57, 60, 64]);
        assert_eq!(pool.group(1), &[60, 64, 67]);
        assert_eq!(pool.group(2), &[65, 69, 72]);

        let chord_up = resolve_pattern_arp_chord(
            &pool,
            PatternArpQuery {
                order: PatternArpOrder::UpDown,
                octave_span: 2,
                transpose_octaves: true,
                pos: 3,
                plus_groups: 0,
                semitone_shift: 12,
            },
        );
        assert_eq!(chord_up.as_slice(), &[81, 84, 88]);
    }

    #[test]
    fn test_step_pattern_euclidean_and_spin() {
        let pat = StepPattern::<16>::from_euclidean_rotated(5, 16, 2);
        assert_eq!(pat.len(), 16);
        let hits = pat
            .as_bytes()
            .iter()
            .filter(|&&b| StepSymbol::byte_is_hit(b))
            .count();
        assert_eq!(hits, 5);
        assert_eq!(pat.sym(2), StepSymbol::ACCENT);
    }

    #[test]
    fn test_step_arp_up_down_and_as_played() {
        let mut arp = StepArp::<16>::new();
        arp.key_down(64, false);
        arp.key_down(60, false);
        arp.key_down(67, false);
        arp.start_if_stopped(0.0);

        let cfg = StepArpTickConfig {
            mode: StepArpMode::UpDown,
            octaves: 1,
            step_samples: 16.0,
            gate_frac: 0.5,
        };
        let mut seq = [0u8; 6];
        for slot in &mut seq {
            let out = arp.tick(16.0, cfg);
            *slot = out.note_on.expect("note on");
        }
        assert_eq!(seq, [60, 64, 67, 64, 60, 64]);

        // AsPlayed keeps insertion order (64, 60, 67)
        arp.stop();
        arp.start_if_stopped(0.0);
        let cfg_order = StepArpTickConfig {
            mode: StepArpMode::AsPlayed,
            ..cfg
        };
        let mut seq_ord = [0u8; 3];
        for slot in &mut seq_ord {
            *slot = arp.tick(16.0, cfg_order).note_on.expect("note on");
        }
        assert_eq!(seq_ord, [64, 60, 67]);
    }
}
