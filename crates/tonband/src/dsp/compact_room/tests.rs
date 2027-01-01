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

/// The steady block path (each line sample read once, the upper of one interpolation pair
/// carried as the next pair's lower) gives, bit for bit, what one sample at a time does,
/// the delay lines included.
#[test]
fn test_compact_ping_pong_delay_blocks_are_bit_exact_with_single_samples() {
    const N: usize = 512;
    const BLOCK: usize = 96;
    for delay_samples in [37.25_f32, 200.5_f32, 411.0_f32] {
        let params = CompactPingPongParams {
            delay_samples,
            feedback: 0.93,
            damping: 0.2,
            ping_pong: 0.6,
            glide_coeff: 0.0005,
        };
        let (mut lines_blk, mut lines_ref) = (
            CompactDelayLines::<N>::new_zeroed_box(),
            CompactDelayLines::<N>::new_zeroed_box(),
        );
        let mut dly_blk = CompactPingPongDelay::<N>::new(delay_samples);
        let mut dly_ref = CompactPingPongDelay::<N>::new(delay_samples);
        let mut rng = 0x2545_f491_u32;
        for blk in 0..24 {
            let (mut l_blk, mut r_blk) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            for (l, r) in l_blk.iter_mut().zip(r_blk.iter_mut()) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                // loud enough to drive the feedback into the 16-bit saturation
                *l = (rng as i32) as f32 * (1.5 / 2_147_483_648.0);
                *r = (rng.rotate_left(11) as i32) as f32 * (1.5 / 2_147_483_648.0);
            }
            let (mut l_ref, mut r_ref) = (l_blk, r_blk);
            dly_blk.process_send_in_place(&mut lines_blk, &mut l_blk, &mut r_blk, params);
            for i in 0..BLOCK {
                dly_ref.process_send_in_place(
                    &mut lines_ref,
                    &mut l_ref[i..=i],
                    &mut r_ref[i..=i],
                    params,
                );
            }
            for i in 0..BLOCK {
                assert_eq!(l_blk[i].to_bits(), l_ref[i].to_bits(), "{delay_samples} {blk} {i}");
                assert_eq!(r_blk[i].to_bits(), r_ref[i].to_bits(), "{delay_samples} {blk} {i}");
            }
        }
        assert!(lines_blk.l[..] == lines_ref.l[..] && lines_blk.r[..] == lines_ref.r[..]);
    }
}

/// The `i32` then `i16` narrowing gives the saturating `as i16` cast's sample for every input,
/// NaN and infinities included ([`cubic_sat`] bounds the scaled value to `±32_767`).
#[test]
fn test_to_i16_sat_matches_the_saturating_cast() {
    let specials = [
        0.0_f32,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1.5,
        -1.5,
    ];
    let sweep = (-40_000..=40_000).map(|i| i as f32 * 1.0e-4);
    for x in specials.into_iter().chain(sweep) {
        let want = (cubic_sat(x) * I16_FULL_SCALE) as i16;
        assert_eq!(to_i16_sat(x), want, "{x}");
    }
}
