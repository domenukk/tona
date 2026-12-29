//! Single-pass lightweight parser for `// @mix <track> ...` comment metadata (`M39.5`, `M40.2`).
//!
//! Extracts per-track polarity inversion (`invert_phase=true`) and pre-fader send flags
//! (`pre_fader:<bus>=true`) directly from `.tona` comment lines without lexing or AST parsing.

extern crate alloc;

use alloc::{collections::BTreeMap, format, string::String, vec::Vec};

/// Canonical comment prefix for per-track mixer metadata lines.
pub const MIX_META_PREFIX: &str = "// @mix ";

/// Lightweight per-track flags parsed directly from `// @mix <track> ...` comment lines
/// without lexing or AST parsing the full `.tona` document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackMixMetaFlags {
    /// Whether track polarity (`Ø`) is inverted (`invert_phase=true`).
    pub phase_inverted: bool,
    /// Return bus identifiers whose send taps pre-fader (`pre_fader:<bus>=true`).
    pub pre_fader_sends: Vec<String>,
}

impl TrackMixMetaFlags {
    /// Returns `true` when `bus` is marked pre-fader on this track (ASCII case-insensitive).
    #[must_use]
    pub fn has_pre_fader_send(&self, bus: &str) -> bool {
        let clean = bus.trim();
        !clean.is_empty()
            && self
                .pre_fader_sends
                .iter()
                .any(|b| b.eq_ignore_ascii_case(clean))
    }
}

/// Single-pass lookup table of all `// @mix <track> ...` directives in a `.tona` source file,
/// normalized to lowercase track keys on both insertion and lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MixMetaTable {
    by_track_lower: BTreeMap<String, TrackMixMetaFlags>,
}

impl MixMetaTable {
    /// Returns `true` when no `// @mix` directives were found in the source.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_track_lower.is_empty()
    }

    /// Returns the parsed flags for `track_id` (trimmed, ASCII case-insensitive).
    #[must_use]
    pub fn get(&self, track_id: &str) -> Option<&TrackMixMetaFlags> {
        let clean = track_id.trim();
        if clean.is_empty() || self.by_track_lower.is_empty() {
            return None;
        }
        let key = clean.to_ascii_lowercase();
        self.by_track_lower.get(&key)
    }

    /// Returns `true` when `track_id` has `invert_phase=true` set in `// @mix` metadata.
    #[must_use]
    pub fn is_phase_inverted(&self, track_id: &str) -> bool {
        self.get(track_id).is_some_and(|f| f.phase_inverted)
    }

    /// Returns `true` when `bus` is configured pre-fader for `track_id`.
    #[must_use]
    pub fn has_pre_fader_send(&self, track_id: &str, bus: &str) -> bool {
        self.get(track_id)
            .is_some_and(|f| f.has_pre_fader_send(bus))
    }

    /// Returns the list of pre-fader send bus identifiers for `track_id` (empty slice if absent).
    #[must_use]
    pub fn pre_fader_sends(&self, track_id: &str) -> &[String] {
        self.get(track_id)
            .map_or(&[], |f| f.pre_fader_sends.as_slice())
    }
}

fn apply_mix_meta_tokens<'a>(parts: impl Iterator<Item = &'a str>, flags: &mut TrackMixMetaFlags) {
    for token in parts {
        if let Some(flag) = token.strip_prefix("invert_phase=") {
            flags.phase_inverted = flag.eq_ignore_ascii_case("true") || flag == "1";
        } else if let Some(bus_and_flag) = token.strip_prefix("pre_fader:")
            && let Some((bus, flag)) = bus_and_flag.split_once('=')
        {
            let is_pre = flag.eq_ignore_ascii_case("true") || flag == "1";
            if is_pre
                && !flags
                    .pre_fader_sends
                    .iter()
                    .any(|b| b.eq_ignore_ascii_case(bus))
            {
                flags.pre_fader_sends.push(String::from(bus));
            }
        }
    }
}

/// Parses every `// @mix <track> ...` comment line in `source` in a single linear pass
/// with zero lexing or AST parsing (instant empty fast-path when no `// @mix ` lines exist).
#[must_use]
pub fn extract_all_mix_meta_flags(source: &str) -> MixMetaTable {
    if !source.contains(MIX_META_PREFIX) {
        return MixMetaTable::default();
    }
    let mut table = MixMetaTable::default();
    for line in source.lines() {
        let Some(rest) = line.trim().strip_prefix(MIX_META_PREFIX) else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(row_track) = parts.next() else {
            continue;
        };
        let entry = table
            .by_track_lower
            .entry(row_track.to_ascii_lowercase())
            .or_default();
        apply_mix_meta_tokens(parts, entry);
    }
    table
}

/// Extracts `// @mix <track> ...` polarity and pre-fader send flags for `track_id` in one
/// lightweight comment scan without AST parsing.
#[must_use]
pub fn extract_track_mix_meta_flags(source: &str, track_id: &str) -> TrackMixMetaFlags {
    let clean = track_id.trim();
    let mut flags = TrackMixMetaFlags::default();
    if clean.is_empty() || !source.contains(MIX_META_PREFIX) {
        return flags;
    }
    for line in source.lines() {
        let Some(rest) = line.trim().strip_prefix(MIX_META_PREFIX) else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(row_track) = parts.next() else {
            continue;
        };
        if !row_track.eq_ignore_ascii_case(clean) {
            continue;
        }
        apply_mix_meta_tokens(parts, &mut flags);
    }
    flags
}

/// Replaces, inserts, or removes the canonical `// @mix <track> ...` comment line for `track_id`.
#[must_use]
pub(crate) fn upsert_mix_meta_line(
    source: &str,
    track_id: &str,
    flags: &TrackMixMetaFlags,
) -> String {
    let clean = track_id.trim();
    let mut tokens = Vec::new();
    if flags.phase_inverted {
        tokens.push(String::from("invert_phase=true"));
    }
    for bus in &flags.pre_fader_sends {
        tokens.push(format!("pre_fader:{bus}=true"));
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(MIX_META_PREFIX)
            && rest
                .split_whitespace()
                .next()
                .is_some_and(|t| t.eq_ignore_ascii_case(clean))
        {
            if !tokens.is_empty() && !replaced {
                out_lines.push(format!("{MIX_META_PREFIX}{clean} {}", tokens.join(" ")));
                replaced = true;
            }
            continue;
        }
        out_lines.push(String::from(line));
    }
    if !tokens.is_empty() && !replaced {
        out_lines.push(format!("{MIX_META_PREFIX}{clean} {}", tokens.join(" ")));
    }
    let mut joined = out_lines.join("\n");
    if !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lens::mix::{
        extract_track_mix_extensions, set_track_phase_invert_in_source,
        set_track_send_pre_fader_in_source,
    };

    #[test]
    fn empty_fast_path_and_case_insensitive_lookup_match_full_extractor() {
        let plain = "bpm: 128\nkick = Drum(#kick)\n";
        let empty = extract_all_mix_meta_flags(plain);
        assert!(empty.is_empty());
        assert!(!empty.is_phase_inverted("kick"));
        assert!(!empty.has_pre_fader_send("kick", "send_1"));

        let src = "\
bpm: 128
lead = PolySynth(cutoff: 1.5khz)
bass = SubBass()
// @mix Lead invert_phase=true pre_fader:send_1=true pre_fader:SEND_1=1 pre_fader:send_2=false
// @mix bass invert_phase=1 pre_fader:send_2=true
";
        let table = extract_all_mix_meta_flags(src);
        assert!(!table.is_empty());
        assert!(table.is_phase_inverted("lead"));
        assert!(table.is_phase_inverted("  LEAD "));
        assert!(table.has_pre_fader_send("lead", "send_1"));
        assert!(table.has_pre_fader_send("LEAD", "SEND_1"));
        assert!(!table.has_pre_fader_send("lead", "send_2"));
        assert_eq!(table.pre_fader_sends("lead").len(), 1);

        for track in ["lead", "bass", "unknown"] {
            let full = extract_track_mix_extensions(src, track);
            let fast = extract_track_mix_meta_flags(src, track);
            assert_eq!(fast.phase_inverted, full.phase_inverted);
            assert_eq!(fast.pre_fader_sends, full.pre_fader_sends);
            assert_eq!(table.is_phase_inverted(track), full.phase_inverted);
            assert_eq!(
                table.pre_fader_sends(track),
                full.pre_fader_sends.as_slice()
            );
        }
    }

    #[test]
    fn phase_invert_and_pre_fader_round_trip_without_ast_parse() {
        let base = "bpm: 120\nlead = PolySynth()\n";
        let with_inv = set_track_phase_invert_in_source(base, "lead", true).expect("set invert");
        let with_pre =
            set_track_send_pre_fader_in_source(&with_inv, "lead", "send_1", true).expect("set pre");
        let table = extract_all_mix_meta_flags(&with_pre);
        assert!(table.is_phase_inverted("lead"));
        assert!(table.has_pre_fader_send("lead", "send_1"));

        let cleared_inv =
            set_track_phase_invert_in_source(&with_pre, "lead", false).expect("clear invert");
        let cleared_all = set_track_send_pre_fader_in_source(&cleared_inv, "lead", "send_1", false)
            .expect("clear pre");
        assert!(extract_all_mix_meta_flags(&cleared_all).is_empty());
    }
}
