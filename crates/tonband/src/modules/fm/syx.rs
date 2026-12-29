//! Standard 6-operator FM 32-voice `SysEx` bulk dump codec (`.syx`, 4,104 bytes).
//!
//! `no_std`, zero-allocation parser, validator, and encoder for classic 32-voice packed
//! 6-operator FM `SysEx` bulk dumps:
//! `F0 43 0n 09 20 00` + `32 * 128` packed voice bytes + 7-bit two's-complement checksum + `F7`.

/// Number of operators per voice in a 6-operator FM bulk dump.
pub const SIX_OP_COUNT: usize = 6;
/// Number of voices packed into a single 32-voice `SysEx` bulk dump.
pub const SIX_OP_BANK_VOICES: usize = 32;
/// Exact byte length of a standard 32-voice bulk dump (6 header + 4,096 payload + checksum + EOX).
pub const SIX_OP_SYX_LEN: usize = 4_104;
/// Byte length of the `SysEx` bulk dump header.
pub const SIX_OP_HEADER_LEN: usize = 6;
/// Byte length of one packed voice record inside the bulk dump.
pub const SIX_OP_VOICE_LEN: usize = 128;
/// Byte length of one packed operator inside a voice record.
pub const SIX_OP_OP_LEN: usize = 17;
/// Length in ASCII bytes of the voice name field.
pub const SIX_OP_NAME_LEN: usize = 10;

/// Canonical 6-byte bulk-dump header (MIDI channel 0; low nibble of byte 2 is device channel `0..=15`).
pub const SIX_OP_HEADER: [u8; SIX_OP_HEADER_LEN] = [0xF0, 0x43, 0x00, 0x09, 0x20, 0x00];
const SYSEX_EOX: u8 = 0xF7;
const CHANNEL_HI_MASK: u8 = 0xF0;
const PAYLOAD_BYTES: usize = SIX_OP_BANK_VOICES * SIX_OP_VOICE_LEN;
const MAX_PARAM_99: u8 = 99;
const MAX_DETUNE_RAW: u8 = 14;
const DETUNE_OFFSET: i8 = 7;
const MAX_TRANSPOSE_RAW: u8 = 48;
const TRANSPOSE_OFFSET: i8 = 24;
const MAX_LFO_WAVE: u8 = 5;
const MAX_ALGORITHM_INDEX: u8 = 31;
const MAX_FEEDBACK: u8 = 7;
const MAX_KEY_VEL_SENS: u8 = 7;
const MAX_RATE_SCALING: u8 = 7;
const MAX_AMP_MOD_SENS: u8 = 3;
const MAX_COARSE: u8 = 31;
const MAX_CURVE: u8 = 3;
const MAX_PMS: u8 = 7;
const ASCII_PRINTABLE_MIN: u8 = 32;
const ASCII_PRINTABLE_MAX: u8 = 126;

/// Packed parameters of one operator in a 6-operator FM voice (indexed OP1 = `0` .. OP6 = `5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SixOpOperator {
    /// Envelope generator rates `R1..R4` (`0..=99`).
    pub eg_rates: [u8; 4],
    /// Envelope generator levels `L1..L4` (`0..=99`).
    pub eg_levels: [u8; 4],
    /// Keyboard level scaling break point (`0..=99`, where `39` = C3).
    pub break_point: u8,
    /// Left keyboard scaling depth (`0..=99`).
    pub left_depth: u8,
    /// Right keyboard scaling depth (`0..=99`).
    pub right_depth: u8,
    /// Left keyboard scaling curve (`0..=3`: `-LIN`, `-EXP`, `+EXP`, `+LIN`).
    pub left_curve: u8,
    /// Right keyboard scaling curve (`0..=3`: `-LIN`, `-EXP`, `+EXP`, `+LIN`).
    pub right_curve: u8,
    /// Keyboard rate scaling (`0..=7`).
    pub rate_scaling: u8,
    /// Fine oscillator detune (`-7..=+7`).
    pub detune: i8,
    /// Amplitude modulation sensitivity (`0..=3`).
    pub amp_mod_sens: u8,
    /// Key velocity sensitivity (`0..=7`).
    pub key_vel_sens: u8,
    /// Operator output level (`0..=99`).
    pub output_level: u8,
    /// Oscillator frequency mode (`false` = ratio, `true` = fixed Hz).
    pub fixed_mode: bool,
    /// Coarse frequency (`0..=31`).
    pub coarse: u8,
    /// Fine frequency (`0..=99`).
    pub fine: u8,
}

impl Default for SixOpOperator {
    fn default() -> Self {
        Self {
            eg_rates: [MAX_PARAM_99; 4],
            eg_levels: [MAX_PARAM_99, MAX_PARAM_99, MAX_PARAM_99, 0],
            break_point: 39,
            left_depth: 0,
            right_depth: 0,
            left_curve: 0,
            right_curve: 0,
            rate_scaling: 0,
            detune: 0,
            amp_mod_sens: 0,
            key_vel_sens: 0,
            output_level: 0,
            fixed_mode: false,
            coarse: 1,
            fine: 0,
        }
    }
}

/// Complete strongly-typed representation of one 6-operator FM voice from a `.syx` bulk dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SixOpVoice {
    /// Operators ordered OP1 (`[0]`) through OP6 (`[5]`).
    pub ops: [SixOpOperator; SIX_OP_COUNT],
    /// Pitch envelope rates `PR1..PR4` (`0..=99`).
    pub pitch_eg_rates: [u8; 4],
    /// Pitch envelope levels `PL1..PL4` (`0..=99`, center = `50`).
    pub pitch_eg_levels: [u8; 4],
    /// Algorithm index (`0..=31`, representing algorithms `1..=32`).
    pub algorithm: u8,
    /// Self-feedback level (`0..=7`).
    pub feedback: u8,
    /// Oscillator phase key sync (`true` = reset phase on note-on).
    pub osc_key_sync: bool,
    /// LFO speed (`0..=99`).
    pub lfo_speed: u8,
    /// LFO delay (`0..=99`).
    pub lfo_delay: u8,
    /// LFO pitch modulation depth (`0..=99`).
    pub lfo_pitch_mod_depth: u8,
    /// LFO amplitude modulation depth (`0..=99`).
    pub lfo_amp_mod_depth: u8,
    /// LFO key sync.
    pub lfo_sync: bool,
    /// LFO waveform (`0..=5`: `Tri`, `SawDn`, `SawUp`, `Square`, `Sine`, `S&H`).
    pub lfo_wave: u8,
    /// Pitch modulation sensitivity (`0..=7`).
    pub pitch_mod_sens: u8,
    /// Keyboard transpose in semitones (`-24..=+24`).
    pub transpose: i8,
    /// 10-character printable ASCII voice name (space-padded).
    pub name: [u8; SIX_OP_NAME_LEN],
}

impl Default for SixOpVoice {
    fn default() -> Self {
        let mut ops = [SixOpOperator::default(); SIX_OP_COUNT];
        ops[0].output_level = MAX_PARAM_99;
        Self {
            ops,
            pitch_eg_rates: [MAX_PARAM_99; 4],
            pitch_eg_levels: [50; 4],
            algorithm: 0,
            feedback: 0,
            osc_key_sync: true,
            lfo_speed: 35,
            lfo_delay: 0,
            lfo_pitch_mod_depth: 0,
            lfo_amp_mod_depth: 0,
            lfo_sync: true,
            lfo_wave: 0,
            pitch_mod_sens: 3,
            transpose: 0,
            name: *b"INIT VOICE",
        }
    }
}

impl SixOpVoice {
    /// Returns the trimmed printable ASCII name slice.
    #[must_use]
    pub fn name_str(&self) -> &str {
        let len = self
            .name
            .iter()
            .rposition(|&c| c != b' ')
            .map_or(0, |i| i + 1);
        core::str::from_utf8(&self.name[..len]).unwrap_or("?")
    }
}

/// Computes the 7-bit two's-complement checksum over the 4,096-byte bulk-dump payload.
#[must_use]
pub fn bulk_dump_checksum(payload: &[u8]) -> u8 {
    let sum = payload.iter().fold(0_u32, |acc, &b| acc + u32::from(b));
    ((128 - (sum & 0x7F)) & 0x7F) as u8
}

/// Returns `true` when `byte` is valid at header offset `offset` (`0..SIX_OP_HEADER_LEN`).
#[must_use]
pub const fn header_byte_valid(offset: usize, byte: u8) -> bool {
    match offset {
        0 => byte == SIX_OP_HEADER[0],
        1 => byte == SIX_OP_HEADER[1],
        2 => (byte & CHANNEL_HI_MASK) == SIX_OP_HEADER[2],
        3 => byte == SIX_OP_HEADER[3],
        4 => byte == SIX_OP_HEADER[4],
        5 => byte == SIX_OP_HEADER[5],
        _ => true,
    }
}

/// Validates length, `SysEx` header, trailing `0xF7`, and 7-bit checksum of a 32-voice bulk dump.
#[must_use]
pub fn validate_bulk_dump(bytes: &[u8]) -> bool {
    bytes.len() >= SIX_OP_SYX_LEN
        && (0..SIX_OP_HEADER_LEN).all(|i| header_byte_valid(i, bytes[i]))
        && bytes[SIX_OP_SYX_LEN - 1] == SYSEX_EOX
        && bulk_dump_checksum(&bytes[SIX_OP_HEADER_LEN..SIX_OP_HEADER_LEN + PAYLOAD_BYTES])
            == bytes[SIX_OP_SYX_LEN - 2]
}

/// Parses voice `index` (`0..32`) from a validated 32-voice bulk dump.
#[must_use]
pub fn parse_bulk_voice(bytes: &[u8], index: usize) -> Option<SixOpVoice> {
    if !validate_bulk_dump(bytes) || index >= SIX_OP_BANK_VOICES {
        return None;
    }
    let start = SIX_OP_HEADER_LEN + index * SIX_OP_VOICE_LEN;
    let d = &bytes[start..start + SIX_OP_VOICE_LEN];
    let mut ops = [SixOpOperator::default(); SIX_OP_COUNT];
    // Bulk dumps pack OP6 first (`n = 0`) down to OP1 (`n = 5`).
    for n in 0..SIX_OP_COUNT {
        let o = &d[n * SIX_OP_OP_LEN..(n + 1) * SIX_OP_OP_LEN];
        let op_idx = SIX_OP_COUNT - 1 - n;
        ops[op_idx] = SixOpOperator {
            eg_rates: [
                o[0].min(MAX_PARAM_99),
                o[1].min(MAX_PARAM_99),
                o[2].min(MAX_PARAM_99),
                o[3].min(MAX_PARAM_99),
            ],
            eg_levels: [
                o[4].min(MAX_PARAM_99),
                o[5].min(MAX_PARAM_99),
                o[6].min(MAX_PARAM_99),
                o[7].min(MAX_PARAM_99),
            ],
            break_point: o[8].min(MAX_PARAM_99),
            left_depth: o[9].min(MAX_PARAM_99),
            right_depth: o[10].min(MAX_PARAM_99),
            left_curve: o[11] & MAX_CURVE,
            right_curve: (o[11] >> 2) & MAX_CURVE,
            rate_scaling: o[12] & MAX_RATE_SCALING,
            detune: (o[12] >> 3).min(MAX_DETUNE_RAW) as i8 - DETUNE_OFFSET,
            amp_mod_sens: o[13] & MAX_AMP_MOD_SENS,
            key_vel_sens: (o[13] >> 2) & MAX_KEY_VEL_SENS,
            output_level: o[14].min(MAX_PARAM_99),
            fixed_mode: (o[15] & 1) != 0,
            coarse: (o[15] >> 1) & MAX_COARSE,
            fine: o[16].min(MAX_PARAM_99),
        };
    }
    let mut name = [b' '; SIX_OP_NAME_LEN];
    for (dst, &ch) in name.iter_mut().zip(&d[118..128]) {
        *dst = if (ASCII_PRINTABLE_MIN..=ASCII_PRINTABLE_MAX).contains(&ch) {
            ch
        } else {
            b'?'
        };
    }
    Some(SixOpVoice {
        ops,
        pitch_eg_rates: [
            d[102].min(MAX_PARAM_99),
            d[103].min(MAX_PARAM_99),
            d[104].min(MAX_PARAM_99),
            d[105].min(MAX_PARAM_99),
        ],
        pitch_eg_levels: [
            d[106].min(MAX_PARAM_99),
            d[107].min(MAX_PARAM_99),
            d[108].min(MAX_PARAM_99),
            d[109].min(MAX_PARAM_99),
        ],
        algorithm: d[110] & MAX_ALGORITHM_INDEX,
        feedback: d[111] & MAX_FEEDBACK,
        osc_key_sync: ((d[111] >> 3) & 1) != 0,
        lfo_speed: d[112].min(MAX_PARAM_99),
        lfo_delay: d[113].min(MAX_PARAM_99),
        lfo_pitch_mod_depth: d[114].min(MAX_PARAM_99),
        lfo_amp_mod_depth: d[115].min(MAX_PARAM_99),
        lfo_sync: (d[116] & 1) != 0,
        lfo_wave: ((d[116] >> 1) & 7).min(MAX_LFO_WAVE),
        pitch_mod_sens: (d[116] >> 4) & MAX_PMS,
        transpose: d[117].min(MAX_TRANSPOSE_RAW) as i8 - TRANSPOSE_OFFSET,
        name,
    })
}

/// Encodes a single [`SixOpVoice`] into a 128-byte packed bulk-dump voice record.
pub fn encode_bulk_voice(voice: &SixOpVoice, out: &mut [u8; SIX_OP_VOICE_LEN]) {
    for n in 0..SIX_OP_COUNT {
        let op = &voice.ops[SIX_OP_COUNT - 1 - n];
        let o = &mut out[n * SIX_OP_OP_LEN..(n + 1) * SIX_OP_OP_LEN];
        for s in 0..4 {
            o[s] = op.eg_rates[s].min(MAX_PARAM_99);
            o[4 + s] = op.eg_levels[s].min(MAX_PARAM_99);
        }
        o[8] = op.break_point.min(MAX_PARAM_99);
        o[9] = op.left_depth.min(MAX_PARAM_99);
        o[10] = op.right_depth.min(MAX_PARAM_99);
        o[11] = (op.left_curve & MAX_CURVE) | ((op.right_curve & MAX_CURVE) << 2);
        let detune_raw = (op.detune.clamp(-DETUNE_OFFSET, DETUNE_OFFSET) + DETUNE_OFFSET) as u8;
        o[12] = (op.rate_scaling & MAX_RATE_SCALING) | ((detune_raw & 0x0F) << 3);
        o[13] = (op.amp_mod_sens & MAX_AMP_MOD_SENS) | ((op.key_vel_sens & MAX_KEY_VEL_SENS) << 2);
        o[14] = op.output_level.min(MAX_PARAM_99);
        o[15] = u8::from(op.fixed_mode) | ((op.coarse & MAX_COARSE) << 1);
        o[16] = op.fine.min(MAX_PARAM_99);
    }
    for s in 0..4 {
        out[102 + s] = voice.pitch_eg_rates[s].min(MAX_PARAM_99);
        out[106 + s] = voice.pitch_eg_levels[s].min(MAX_PARAM_99);
    }
    out[110] = voice.algorithm & MAX_ALGORITHM_INDEX;
    out[111] = (voice.feedback & MAX_FEEDBACK) | (u8::from(voice.osc_key_sync) << 3);
    out[112] = voice.lfo_speed.min(MAX_PARAM_99);
    out[113] = voice.lfo_delay.min(MAX_PARAM_99);
    out[114] = voice.lfo_pitch_mod_depth.min(MAX_PARAM_99);
    out[115] = voice.lfo_amp_mod_depth.min(MAX_PARAM_99);
    out[116] = u8::from(voice.lfo_sync)
        | (voice.lfo_wave.min(MAX_LFO_WAVE) << 1)
        | ((voice.pitch_mod_sens & MAX_PMS) << 4);
    out[117] =
        (voice.transpose.clamp(-TRANSPOSE_OFFSET, TRANSPOSE_OFFSET) + TRANSPOSE_OFFSET) as u8;
    for (dst, &ch) in out[118..128].iter_mut().zip(&voice.name) {
        *dst = if (ASCII_PRINTABLE_MIN..=ASCII_PRINTABLE_MAX).contains(&ch) {
            ch
        } else {
            b' '
        };
    }
}

/// Encodes up to 32 voices into a complete 4,104-byte `.syx` bulk dump with valid header,
/// checksum, and trailing `0xF7`. Slots beyond `voices.len()` are filled with [`SixOpVoice::default`].
pub fn encode_bulk_dump(voices: &[SixOpVoice], out: &mut [u8; SIX_OP_SYX_LEN]) {
    out[..SIX_OP_HEADER_LEN].copy_from_slice(&SIX_OP_HEADER);
    let default_voice = SixOpVoice::default();
    let payload = &mut out[SIX_OP_HEADER_LEN..SIX_OP_HEADER_LEN + PAYLOAD_BYTES];
    for (i, record) in payload
        .as_chunks_mut::<SIX_OP_VOICE_LEN>()
        .0
        .iter_mut()
        .enumerate()
    {
        let voice = voices.get(i).unwrap_or(&default_voice);
        encode_bulk_voice(voice, record);
    }
    out[SIX_OP_SYX_LEN - 2] =
        bulk_dump_checksum(&out[SIX_OP_HEADER_LEN..SIX_OP_HEADER_LEN + PAYLOAD_BYTES]);
    out[SIX_OP_SYX_LEN - 1] = SYSEX_EOX;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_dump_roundtrip_preserves_every_field() {
        let mut custom = SixOpVoice::default();
        custom.algorithm = 17;
        custom.feedback = 6;
        custom.osc_key_sync = false;
        custom.lfo_speed = 42;
        custom.lfo_delay = 19;
        custom.lfo_pitch_mod_depth = 12;
        custom.lfo_amp_mod_depth = 33;
        custom.lfo_sync = false;
        custom.lfo_wave = 4;
        custom.pitch_mod_sens = 5;
        custom.transpose = -12;
        custom.pitch_eg_rates = [90, 80, 70, 60];
        custom.pitch_eg_levels = [50, 62, 48, 50];
        custom.name = *b"GLASS BELL";
        custom.ops[2] = SixOpOperator {
            eg_rates: [95, 45, 22, 60],
            eg_levels: [99, 75, 40, 0],
            break_point: 52,
            left_depth: 18,
            right_depth: 44,
            left_curve: 2,
            right_curve: 1,
            rate_scaling: 4,
            detune: -5,
            amp_mod_sens: 3,
            key_vel_sens: 6,
            output_level: 88,
            fixed_mode: true,
            coarse: 14,
            fine: 73,
        };

        let mut buf = [0_u8; SIX_OP_SYX_LEN];
        encode_bulk_dump(&[custom], &mut buf);
        assert!(validate_bulk_dump(&buf));
        let parsed = parse_bulk_voice(&buf, 0).expect("valid voice 0");
        assert_eq!(parsed, custom);
        assert_eq!(parsed.name_str(), "GLASS BELL");

        // Corrupt checksum -> rejected
        buf[SIX_OP_SYX_LEN - 2] ^= 1;
        assert!(!validate_bulk_dump(&buf));
        assert!(parse_bulk_voice(&buf, 0).is_none());
    }
}
