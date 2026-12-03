//! Exhaustive mathematical, functional, and cross-backend verification for Aether-256 v1.0.0.

use std::sync::Mutex;

use aether256::scalar;
use aether256::siv::{
    ctr_crypt_with_backend, resolve_backend, AetherSiv256, AetherSivStreamDecryptor,
    AetherSivStreamEncryptor, Backend, Error,
};
use aether256::state::{
    bytes_to_state, state_to_bytes, xor_state, DATA_ROUND_CONSTANTS, DEFAULT_ROUNDS,
    ROUND_CONSTANTS,
};
use aether256::wide::AetherWide256;

#[cfg(target_arch = "x86_64")]
use aether256::{simd_avx2, simd_avx512, simd_avx512_gfni};

/// Serializes tests that mutate the process-global thread pool (`set_max_threads`, `shutdown_pool`).
static POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn hex_to_32(s: &str) -> [u8; 32] {
    hex_to_bytes(s).try_into().unwrap()
}

#[test]
fn test_official_v10_block_vectors() {
    let zero = [0u8; 32];
    let mut pt_bit0 = [0u8; 32];
    pt_bit0[0] = 0x01;
    let mut key_bit0 = [0u8; 32];
    key_bit0[0] = 0x01;
    let mut twk_bit0 = [0u8; 32];
    twk_bit0[0] = 0x01;

    let mut inc_k = [0u8; 32];
    let mut inc_t = [0u8; 32];
    let mut inc_p = [0u8; 32];
    for i in 0..32 {
        inc_k[i] = i as u8;
        inc_t[i] = (32 + i) as u8;
        inc_p[i] = (64 + i) as u8;
    }

    let cases = [
        (
            "TV1",
            zero,
            zero,
            zero,
            hex_to_32("272432af5cbb3c348c9bd36f08aaf2351f7d73fc574d1c8ab69fe8ca8f2df508"),
        ),
        (
            "TV2",
            inc_k,
            inc_t,
            inc_p,
            hex_to_32("ddecbba941245a17fee743db6dc4c5a5c110c60819291c4c9c24eda7387374a4"),
        ),
        (
            "TV3",
            zero,
            zero,
            pt_bit0,
            hex_to_32("704da57ec2ea2211ee5d5bb83e2c9c7716a6658638a3a247c812c3c092f06b47"),
        ),
        (
            "TV4",
            key_bit0,
            zero,
            zero,
            hex_to_32("c9a406ec2969c2467a9f524546a3abeac7c90282a09837e7922b17cb403d3e45"),
        ),
        (
            "TV5",
            zero,
            twk_bit0,
            zero,
            hex_to_32("be7c1117871f5c5860eb3afe0bc7d0d0d1fa9630b25e3ce92632480d00e08c24"),
        ),
    ];

    for (name, k, t, p, expected) in cases {
        let ct = scalar::encrypt_block(&k, &t, &p);
        assert_eq!(ct, expected, "{name} scalar encrypt mismatch");
        let dec = scalar::decrypt_block(&k, &t, &ct);
        assert_eq!(dec, p, "{name} scalar decrypt mismatch");
    }
}

#[test]
fn test_official_v10_siv_vector_across_backends() {
    let mut k = [0u8; 32];
    let mut n = [0u8; 32];
    for i in 0..32 {
        k[i] = i as u8;
        n[i] = (0x80 + i) as u8;
    }
    let ad = b"Aether-256-v1.0.0-AD";
    let pt = b"Deterministic SIV payload for v1.0.0 reference verification.";
    let expected_ct = hex_to_bytes("41bcf79e186961fd9118a7a6141fec3dd3fa4bc120acb40f908ea4d8596d120db9ee1a3a62552e6fbe137335e9447ecf2c57bca41db9c6a43122d935");
    let expected_tag = hex_to_32("7c7c413b341b88d97f440d7c541d121e42c3e656d7f5de52a6849db6c569da19");

    let ctx = AetherSiv256::new(&k);
    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
        Backend::Auto,
    ] {
        let (ct, tag) = ctx.encrypt_with_backend(&n, ad, pt, backend).unwrap();
        assert_eq!(ct, expected_ct, "SIV-TV1 CT mismatch on {backend:?}");
        assert_eq!(tag, expected_tag, "SIV-TV1 TAG mismatch on {backend:?}");
        let dec = ctx
            .decrypt_with_backend(&n, ad, &ct, &tag, backend)
            .unwrap();
        assert_eq!(dec, pt, "SIV-TV1 PT round-trip failed on {backend:?}");
    }
}

#[test]
fn test_packing_and_key_tweak_invertibility() {
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    for _ in 0..200 {
        let mut blk = [0u8; 32];
        rng.fill_bytes(&mut blk);
        let st = bytes_to_state(&blk);
        assert_eq!(state_to_bytes(st), blk, "SWAR bit-packing round-trip failed");

        let tw_next = scalar::tweak_step(st);
        assert_eq!(scalar::inv_tweak_step(tw_next), st, "tweak_step inverse failed");

        let rks = scalar::expand_key(&blk);
        let tw_w = scalar::tweak_whiten(st, rks[DEFAULT_ROUNDS + 1], rks[DEFAULT_ROUNDS + 2]);
        assert_eq!(
            scalar::inv_tweak_whiten(tw_w, rks[DEFAULT_ROUNDS + 1], rks[DEFAULT_ROUNDS + 2]),
            st,
            "tweak_whiten inverse failed"
        );
        let mut cur = xor_state(rks[36], DATA_ROUND_CONSTANTS[36]);
        for r in (1..=36).rev() {
            cur = scalar::inv_key_step(cur, ROUND_CONSTANTS[3 + r], r);
            assert_eq!(
                cur,
                xor_state(rks[r - 1], DATA_ROUND_CONSTANTS[r - 1]),
                "inv_key_step failed at round {r}"
            );
        }
        for w in (0..4).rev() {
            cur = scalar::inv_key_step(cur, ROUND_CONSTANTS[w], w + 1);
        }
        assert_eq!(cur, st, "whitening rewind failed");
    }
}

#[test]
fn test_simd_primitives_and_1000_blocks_parity() {
    let mut rng = XorShift64(0x0BAD_F00D_9988_7766);

    #[cfg(target_arch = "x86_64")]
    {
        let has_avx2 = resolve_backend(Backend::Avx2).is_avx2();
        let has_avx512 = resolve_backend(Backend::Avx512).is_avx512();
        let has_avx512_gfni = resolve_backend(Backend::Avx512Gfni).is_avx512_gfni();

        for _ in 0..64 {
            let mut raw = [0u8; 32];
            rng.fill_bytes(&mut raw);
            let st = bytes_to_state(&raw);
            let sc_sub = scalar::sub_nibbles(st);
            let sc_sy = scalar::shift_y(st);
            let sc_sz = scalar::shift_z(st);
            let sc_mx = scalar::mix_x(st);
            let sc_tw = scalar::tweak_step(st);

            if has_avx2 {
                unsafe {
                    let (a_sub, a_sy, a_sz, a_mx) = simd_avx2::verify_avx2_round_primitives_once(st);
                    assert_eq!(a_sub, sc_sub, "AVX2 sub_nibbles mismatch");
                    assert_eq!(a_sy, sc_sy, "AVX2 shift_y mismatch");
                    assert_eq!(a_sz, sc_sz, "AVX2 shift_z mismatch");
                    assert_eq!(a_mx, sc_mx, "AVX2 mix_x mismatch");
                }
            }
            if has_avx512 {
                unsafe {
                    let (z_sub, z_sy, z_sz, z_mx) =
                        simd_avx512::verify_avx512_round_primitives_once(st);
                    assert_eq!(z_sub, sc_sub, "AVX-512 sub_nibbles mismatch");
                    assert_eq!(z_sy, sc_sy, "AVX-512 shift_y mismatch");
                    assert_eq!(z_sz, sc_sz, "AVX-512 shift_z mismatch");
                    assert_eq!(z_mx, sc_mx, "AVX-512 mix_x mismatch");
                }
            }
            if has_avx512_gfni {
                unsafe {
                    let (g_sub, g_sy, g_sz, g_mx, g_tw) =
                        simd_avx512_gfni::verify_avx512_gfni_round_primitives_once(st);
                    assert_eq!(g_sub, sc_sub, "AVX-512+GFNI sub_nibbles mismatch");
                    assert_eq!(g_sy, sc_sy, "AVX-512+GFNI shift_y mismatch");
                    assert_eq!(g_sz, sc_sz, "AVX-512+GFNI shift_z mismatch");
                    assert_eq!(g_mx, sc_mx, "AVX-512+GFNI mix_x mismatch");
                    assert_eq!(g_tw, sc_tw, "AVX-512+GFNI tweak_step mismatch");
                }
            }
        }

        // 1,000 random 32-byte blocks compared across Scalar, 4x AVX2, and 8x AVX-512
        let mut key = [0u8; 32];
        rng.fill_bytes(&mut key);
        let rks = scalar::expand_key(&key);

        for batch in 0..125 {
            let mut tweaks = [[0u8; 32]; 8];
            let mut pts = [[0u8; 32]; 8];
            for i in 0..8 {
                rng.fill_bytes(&mut tweaks[i]);
                rng.fill_bytes(&mut pts[i]);
            }
            let mut sc_cts = [[0u8; 32]; 8];
            for i in 0..8 {
                sc_cts[i] = scalar::encrypt_block_with_rks(&rks, &tweaks[i], &pts[i]);
                assert_eq!(
                    scalar::decrypt_block_with_rks(&rks, &tweaks[i], &sc_cts[i]),
                    pts[i]
                );
            }

            if has_avx2 {
                let lo = unsafe {
                    simd_avx2::encrypt_4x_avx2(
                        &rks,
                        (&tweaks[0..4]).try_into().unwrap(),
                        (&pts[0..4]).try_into().unwrap(),
                    )
                };
                let hi = unsafe {
                    simd_avx2::encrypt_4x_avx2(
                        &rks,
                        (&tweaks[4..8]).try_into().unwrap(),
                        (&pts[4..8]).try_into().unwrap(),
                    )
                };
                assert_eq!(&lo[..], &sc_cts[0..4], "AVX2 lo batch {batch} mismatch");
                assert_eq!(&hi[..], &sc_cts[4..8], "AVX2 hi batch {batch} mismatch");
                let dec_lo = unsafe {
                    simd_avx2::decrypt_4x_avx2(
                        &rks,
                        (&tweaks[0..4]).try_into().unwrap(),
                        &lo,
                    )
                };
                let dec_hi = unsafe {
                    simd_avx2::decrypt_4x_avx2(
                        &rks,
                        (&tweaks[4..8]).try_into().unwrap(),
                        &hi,
                    )
                };
                assert_eq!(&dec_lo[..], &pts[0..4], "AVX2 decrypt lo batch {batch} mismatch");
                assert_eq!(&dec_hi[..], &pts[4..8], "AVX2 decrypt hi batch {batch} mismatch");
            }

            if has_avx512 {
                let z = unsafe { simd_avx512::encrypt_8x_avx512(&rks, &tweaks, &pts) };
                assert_eq!(z, sc_cts, "AVX-512 batch {batch} mismatch");
                let zd = unsafe { simd_avx512::decrypt_8x_avx512(&rks, &tweaks, &z) };
                assert_eq!(zd, pts, "AVX-512 decrypt batch {batch} mismatch");
            }
            if has_avx512_gfni {
                let g = unsafe { simd_avx512_gfni::encrypt_8x_avx512_gfni(&rks, &tweaks, &pts) };
                assert_eq!(g, sc_cts, "AVX-512+GFNI batch {batch} mismatch");
                let gd = unsafe { simd_avx512_gfni::decrypt_8x_avx512_gfni(&rks, &tweaks, &g) };
                assert_eq!(gd, pts, "AVX-512+GFNI decrypt batch {batch} mismatch");
            }
        }

        if has_avx512_gfni {
            for batch in 0..10 {
                let mut tweaks16 = [[0u8; 32]; 16];
                let mut pts16 = [[0u8; 32]; 16];
                for i in 0..16 {
                    rng.fill_bytes(&mut tweaks16[i]);
                    rng.fill_bytes(&mut pts16[i]);
                }
                let mut sc16 = [[0u8; 32]; 16];
                for i in 0..16 {
                    sc16[i] = scalar::encrypt_block_with_rks(&rks, &tweaks16[i], &pts16[i]);
                }
                let g16 =
                    unsafe { simd_avx512_gfni::encrypt_16x_avx512_gfni(&rks, &tweaks16, &pts16) };
                assert_eq!(g16, sc16, "AVX-512+GFNI 16x batch {batch} mismatch");
                let gd16 =
                    unsafe { simd_avx512_gfni::decrypt_16x_avx512_gfni(&rks, &tweaks16, &g16) };
                assert_eq!(gd16, pts16, "AVX-512+GFNI 16x decrypt batch {batch} mismatch");
            }
        }

        // CTR cross-check over non-aligned multi-block payload
        let mut ctr_tag = [0u8; 32];
        let mut payload = vec![0u8; 1009];
        rng.fill_bytes(&mut ctr_tag);
        rng.fill_bytes(&mut payload);
        let c_sc = ctr_crypt_with_backend(&rks, &ctr_tag, &payload, Backend::Scalar);
        let c_a2 = ctr_crypt_with_backend(&rks, &ctr_tag, &payload, Backend::Avx2);
        let c_a5 = ctr_crypt_with_backend(&rks, &ctr_tag, &payload, Backend::Avx512);
        let c_gf = ctr_crypt_with_backend(&rks, &ctr_tag, &payload, Backend::Avx512Gfni);
        assert_eq!(c_sc, c_a2);
        assert_eq!(c_sc, c_a5);
        assert_eq!(c_sc, c_gf);
    }
}

#[test]
fn test_siv_boundary_sweep_and_tamper_resistance() {
    let mut rng = XorShift64(0x1122_3344_5566_7788);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let ctx = AetherSiv256::new(&key);

    let lengths = [
        0usize, 1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 192, 255, 256, 511, 512, 513, 1024, 2048,
        4096,
    ];

    for &pt_len in &lengths {
        let mut pt = vec![0u8; pt_len];
        let mut ad = vec![0u8; (pt_len % 97) + 1];
        let mut nonce = vec![0u8; (pt_len % 32) + 1];
        rng.fill_bytes(&mut pt);
        rng.fill_bytes(&mut ad);
        rng.fill_bytes(&mut nonce);

        let (ct_sc, tag_sc) = ctx
            .encrypt_with_backend(&nonce, &ad, &pt, Backend::Scalar)
            .unwrap();
        for backend in [
            Backend::Avx2,
            Backend::Avx512,
            Backend::Avx512Gfni,
            Backend::Auto,
        ] {
            let (ct, tag) = ctx.encrypt_with_backend(&nonce, &ad, &pt, backend).unwrap();
            assert_eq!(ct, ct_sc, "CT mismatch at len={pt_len} on {backend:?}");
            assert_eq!(tag, tag_sc, "TAG mismatch at len={pt_len} on {backend:?}");
            let dec = ctx
                .decrypt_with_backend(&nonce, &ad, &ct, &tag, backend)
                .unwrap();
            assert_eq!(dec, pt);
        }

        // Tamper checks
        let mut bad_tag = tag_sc;
        bad_tag[0] ^= 0x01;
        assert_eq!(
            ctx.decrypt(&nonce, &ad, &ct_sc, &bad_tag),
            Err(Error::AuthFailed)
        );
        let mut bad_ad = ad.clone();
        bad_ad[0] ^= 0x80;
        assert_eq!(
            ctx.decrypt(&nonce, &bad_ad, &ct_sc, &tag_sc),
            Err(Error::AuthFailed)
        );
        let mut bad_nonce = nonce.clone();
        bad_nonce[0] ^= 0x04;
        assert_eq!(
            ctx.decrypt(&bad_nonce, &ad, &ct_sc, &tag_sc),
            Err(Error::AuthFailed)
        );
        if !ct_sc.is_empty() {
            let mut bad_ct = ct_sc.clone();
            bad_ct[ct_sc.len() - 1] ^= 0x01;
            assert_eq!(
                ctx.decrypt(&nonce, &ad, &bad_ct, &tag_sc),
                Err(Error::AuthFailed)
            );
        }
    }

    // AD/PT boundary separation and nonce-length guard
    let n = [0x55u8; 32];
    let (ct_a, tag_a) = ctx.encrypt(&n, b"ab", b"cd").unwrap();
    let (ct_b, tag_b) = ctx.encrypt(&n, b"a", b"bcd").unwrap();
    assert_ne!(tag_a, tag_b);
    assert_ne!(ct_a, ct_b);
    assert_eq!(ctx.encrypt(&[0u8; 33], b"", b""), Err(Error::NonceTooLong));
}

#[test]
fn test_backend_resolution_no_silent_fallback() {
    assert!(resolve_backend(Backend::Scalar).is_scalar());

    #[cfg(target_arch = "x86_64")]
    {
        let cpu_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let cpu_avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl");
        let cpu_avx512_gfni = cpu_avx512
            && cpu_avx2
            && std::arch::is_x86_feature_detected!("gfni")
            && std::arch::is_x86_feature_detected!("avx512vbmi2");
        assert_eq!(resolve_backend(Backend::Avx2).is_avx2(), cpu_avx2);
        assert_eq!(resolve_backend(Backend::Avx512).is_avx512(), cpu_avx512);
        assert_eq!(
            resolve_backend(Backend::Avx512Gfni).is_avx512_gfni(),
            cpu_avx512_gfni
        );
    }
}

#[test]
fn test_siv_stream_vectors_and_security_properties() {
    let mut key = [0u8; 32];
    let mut base_nonce = [0u8; 16];
    for (i, b) in key.iter_mut().enumerate() {
        *b = i as u8;
    }
    for (i, b) in base_nonce.iter_mut().enumerate() {
        *b = (0x80 + i) as u8;
    }
    let stream_ad = b"Aether-Stream-v1.0.0";
    let chunks: [&[u8]; 3] = [
        b"Chunk-0: ",
        b"Aether-SIV-256 streaming payload. ",
        b"Final.",
    ];
    let exp_cts = [
        hex_to_bytes("cdc1eb46a6dcfc7e1c"),
        hex_to_bytes("d447e248bec715f35c2b7b973b204651895256591ec1d396621048f7de5597fe2cfa"),
        hex_to_bytes("91e96e1302af"),
    ];
    let exp_tags = [
        hex_to_32("36e04f5b7fcbdb3672fd74b01674fdc4a71db56b8bfd275439fa864e0c2cc142"),
        hex_to_32("2cc66fe93507ccdfdb72d6dd21a7eca7b82f66f3d50e2946aa8886c3dca25825"),
        hex_to_32("2309903e1648075166204308a5adff98181194c3ff47bd4afee607769763a953"),
    ];

    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
        Backend::Auto,
    ] {
        let mut enc = AetherSivStreamEncryptor::new(&key, &base_nonce, stream_ad).unwrap();
        let mut dec = AetherSivStreamDecryptor::new(&key, &base_nonce, stream_ad).unwrap();
        for i in 0..3 {
            let is_final = i == 2;
            let (ct, tag) = enc
                .encrypt_chunk_with_backend(chunks[i], is_final, backend)
                .unwrap();
            assert_eq!(ct, exp_cts[i], "SIV-STREAM-TV1 C{i} mismatch on {backend:?}");
            assert_eq!(tag, exp_tags[i], "SIV-STREAM-TV1 T{i} mismatch on {backend:?}");
            let pt = dec
                .decrypt_chunk_with_backend(&ct, &tag, is_final, backend)
                .unwrap();
            assert_eq!(&pt[..], chunks[i]);
        }
        assert!(enc.is_finished() && dec.is_finished());
        assert_eq!(enc.encrypt_chunk(b"x", true), Err(Error::StreamFinished));
        assert_eq!(
            dec.decrypt_chunk(b"", &[0u8; 32], true),
            Err(Error::StreamFinished)
        );
    }

    // Reorder, truncation, and splice rejection
    let mut dec_bad = AetherSivStreamDecryptor::new(&key, &base_nonce, stream_ad).unwrap();
    assert_eq!(
        dec_bad.decrypt_chunk(&exp_cts[1], &exp_tags[1], false),
        Err(Error::AuthFailed)
    );
    assert_eq!(
        dec_bad.decrypt_chunk(&exp_cts[0], &exp_tags[0], true),
        Err(Error::AuthFailed)
    );
    assert_eq!(
        dec_bad.decrypt_chunk(&exp_cts[0], &exp_tags[0], false).unwrap(),
        chunks[0]
    );
    assert_eq!(
        dec_bad.decrypt_chunk(&exp_cts[0], &exp_tags[0], false),
        Err(Error::AuthFailed)
    );
    assert_eq!(
        AetherSivStreamEncryptor::new(&key, &[0u8; 17], b"").err(),
        Some(Error::NonceTooLong)
    );
}

#[test]
fn test_wide_vectors_boundaries_and_full_sector_avalanche() {
    let mut key = [0u8; 32];
    let mut tweak = [0u8; 32];
    let mut wide_pt = [0u8; 65];
    for i in 0..32 {
        key[i] = i as u8;
        tweak[i] = (0xA0 + i) as u8;
    }
    for (i, b) in wide_pt.iter_mut().enumerate() {
        *b = i as u8;
    }
    let expected_wide_ct = hex_to_bytes("9c7000be029be016d618d5879988d6b0efd19cbd78fac2639f3d18d3fe06098e260c12314bb305d7fa9d346f42489d86050b0219c9f9cf17aaa33a0424719453ed");

    let wide = AetherWide256::new(&key);
    for backend in [
        Backend::Scalar,
        Backend::Avx2,
        Backend::Avx512,
        Backend::Avx512Gfni,
        Backend::Auto,
    ] {
        let ct = wide.encrypt_with_backend(&tweak, &wide_pt, backend).unwrap();
        assert_eq!(ct, expected_wide_ct, "WIDE-TV1 mismatch on {backend:?}");
        let dec = wide.decrypt_with_backend(&tweak, &ct, backend).unwrap();
        assert_eq!(&dec[..], &wide_pt[..]);
    }

    assert_eq!(wide.encrypt(&tweak, &[0u8; 31]), Err(Error::InputTooShort));
    assert_eq!(wide.encrypt(&[0u8; 33], &[0u8; 32]), Err(Error::TweakTooLong));

    // Boundary sweep across backends
    let mut rng = XorShift64(0x7788_99AA_BBCC_DDEE);
    for &len in &[32usize, 33, 63, 64, 65, 128, 512, 1024, 4096] {
        let mut buf = vec![0u8; len];
        let mut tw = vec![0u8; len % 33];
        rng.fill_bytes(&mut buf);
        rng.fill_bytes(&mut tw);
        let ct_sc = wide.encrypt_with_backend(&tw, &buf, Backend::Scalar).unwrap();
        for backend in [Backend::Avx2, Backend::Avx512, Backend::Avx512Gfni] {
            let ct = wide.encrypt_with_backend(&tw, &buf, backend).unwrap();
            assert_eq!(ct, ct_sc, "Wide CT mismatch at len={len} on {backend:?}");
            assert_eq!(wide.decrypt_with_backend(&tw, &ct, backend).unwrap(), buf);
        }
    }

    // 4 KiB full-sector 1-bit avalanche check (first byte of U, last byte of V, and tweak)
    let mut sec = vec![0u8; 4096];
    rng.fill_bytes(&mut sec);
    let sec_ct = wide.encrypt(&tweak, &sec).unwrap();
    let total_bits = (4096 * 8) as f64;
    let hd = |a: &[u8], b: &[u8]| -> usize {
        a.iter().zip(b.iter()).map(|(x, y)| (x ^ y).count_ones() as usize).sum()
    };

    let mut ct_u = sec_ct.clone();
    ct_u[0] ^= 0x01;
    let mut ct_v = sec_ct.clone();
    ct_v[4095] ^= 0x80;
    let mut tw_f = tweak;
    tw_f[0] ^= 0x01;

    for (lbl, dec) in [
        ("U[0]", wide.decrypt(&tweak, &ct_u).unwrap()),
        ("V[-1]", wide.decrypt(&tweak, &ct_v).unwrap()),
        ("Tweak[0]", wide.decrypt(&tw_f, &sec_ct).unwrap()),
    ] {
        let frac = (hd(&sec, &dec) as f64) / total_bits;
        assert!(
            (0.45..=0.55).contains(&frac),
            "Wide 4 KiB avalanche out of range on {lbl}: {frac:.4}"
        );
    }
}

#[test]
fn test_multithreaded_parity_and_wide_sector_batches() {
    let _pool_guard = POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use aether256::parallel::{active_threads, set_max_threads};

    let mut rng = XorShift64(0xABCD_EF01_2345_6789);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let rks = scalar::expand_key(&key);
    let siv = AetherSiv256::new(&key);
    let wide = AetherWide256::new(&key);
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut tag_v);
    let mut nonce = [0u8; 24];
    rng.fill_bytes(&mut nonce);
    let ad = b"multithreaded-parity-ad-v0.8";

    // 1. Unaligned and large CTR + SIV-256 parity: 1 thread vs 4 threads vs auto threads
    let lengths = [32767usize, 32768, 32769, 65536, 65537, 131073, 300000];
    for &len in &lengths {
        let mut msg = vec![0u8; len];
        rng.fill_bytes(&mut msg);

        set_max_threads(1);
        assert_eq!(active_threads(), 1);
        let ctr_1t = ctr_crypt_with_backend(&rks, &tag_v, &msg, Backend::Auto);
        let (siv_ct_1t, siv_tag_1t) = siv.encrypt(&nonce, ad, &msg).unwrap();

        for &cap in &[4usize, 0usize] {
            set_max_threads(cap);
            for backend in [
                Backend::Scalar,
                Backend::Avx2,
                Backend::Avx512,
                Backend::Avx512Gfni,
            ] {
                let ctr_mt = ctr_crypt_with_backend(&rks, &tag_v, &msg, backend);
                assert_eq!(ctr_mt, ctr_1t, "CTR MT mismatch at len={len}, cap={cap}, {backend:?}");
                let (ct_mt, tag_mt) = siv
                    .encrypt_with_backend(&nonce, ad, &msg, backend)
                    .unwrap();
                assert_eq!(tag_mt, siv_tag_1t, "SIV tag MT mismatch at len={len}, cap={cap}, {backend:?}");
                assert_eq!(ct_mt, siv_ct_1t, "SIV CT MT mismatch at len={len}, cap={cap}, {backend:?}");
                let dec_mt = siv
                    .decrypt_with_backend(&nonce, ad, &ct_mt, &tag_mt, backend)
                    .unwrap();
                assert_eq!(dec_mt, msg);
            }
        }
    }

    // 2. Large single Wide-256 buffer + multi-sector batches (4096 B x 64 and 512 B x 17)
    let mut big_wide = vec![0u8; 131073];
    rng.fill_bytes(&mut big_wide);
    let mut tw_big = [0u8; 32];
    rng.fill_bytes(&mut tw_big);
    set_max_threads(1);
    let big_ct_1t = wide.encrypt(&tw_big, &big_wide).unwrap();
    set_max_threads(0);
    let big_ct_mt = wide.encrypt(&tw_big, &big_wide).unwrap();
    assert_eq!(big_ct_mt, big_ct_1t);
    assert_eq!(wide.decrypt(&tw_big, &big_ct_mt).unwrap(), big_wide);

    for &(n_sec, sec_size) in &[(64usize, 4096usize), (17usize, 512usize)] {
        let mut tweaks = vec![[0u8; 32]; n_sec];
        for t in tweaks.iter_mut() {
            rng.fill_bytes(t);
        }
        let mut orig = vec![0u8; n_sec * sec_size];
        rng.fill_bytes(&mut orig);

        // Reference single-sector outputs
        set_max_threads(1);
        let mut expected = Vec::with_capacity(orig.len());
        for i in 0..n_sec {
            let ct_i = wide
                .encrypt_with_backend(
                    &tweaks[i],
                    &orig[i * sec_size..(i + 1) * sec_size],
                    Backend::Scalar,
                )
                .unwrap();
            expected.extend_from_slice(&ct_i);
        }

        for &cap in &[1usize, 4usize, 0usize] {
            set_max_threads(cap);
            for backend in [
                Backend::Scalar,
                Backend::Avx2,
                Backend::Avx512,
                Backend::Avx512Gfni,
            ] {
                let mut buf = orig.clone();
                wide.encrypt_sectors_with_backend(&tweaks, &mut buf, sec_size, backend)
                    .unwrap();
                assert_eq!(buf, expected, "Wide batch encrypt mismatch ({n_sec}x{sec_size}, cap={cap}, {backend:?})");
                wide.decrypt_sectors_with_backend(&tweaks, &mut buf, sec_size, backend)
                    .unwrap();
                assert_eq!(buf, orig, "Wide batch decrypt mismatch ({n_sec}x{sec_size}, cap={cap}, {backend:?})");
            }
        }
    }

    // 3. Concurrent external callers invoking SIV-256 simultaneously (zero deadlock, exact parity)
    set_max_threads(0);
    let mut shared_pt = vec![0u8; 128 * 1024];
    rng.fill_bytes(&mut shared_pt);
    let (ref_ct, ref_tag) = siv.encrypt(&nonce, ad, &shared_pt).unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            let siv_ref = &siv;
            let pt_ref = &shared_pt;
            let ref_ct_ref = &ref_ct;
            s.spawn(move || {
                for _ in 0..4 {
                    let (ct, tag) = siv_ref.encrypt(&nonce, ad, pt_ref).unwrap();
                    assert_eq!(tag, ref_tag);
                    assert_eq!(&ct, ref_ct_ref);
                }
            });
        }
    });

    set_max_threads(0);
}

#[test]
fn test_zero_copy_leaf_ad_pt_boundaries() {
    let _pool_guard = POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use aether256::parallel::set_max_threads;

    let mut rng = XorShift64(0x9876_5432_10FE_DCBA);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let siv = AetherSiv256::new(&key);
    let mut nonce = [0u8; 16];
    rng.fill_bytes(&mut nonce);

    let pairs = [
        (0usize, 0usize),
        (0, 63),
        (0, 64),
        (0, 65),
        (63, 0),
        (64, 0),
        (65, 0),
        (63, 1),
        (63, 2),
        (64, 64),
        (65, 63),
        (127, 129),
        (128, 128),
        (191, 4097),
        (513, 65537),
    ];

    for &(ad_len, pt_len) in &pairs {
        let mut ad = vec![0u8; ad_len];
        let mut pt = vec![0u8; pt_len];
        rng.fill_bytes(&mut ad);
        rng.fill_bytes(&mut pt);

        set_max_threads(1);
        let (ct_ref, tag_ref) = siv
            .encrypt_with_backend(&nonce, &ad, &pt, Backend::Scalar)
            .unwrap();

        for &cap in &[1usize, 0usize] {
            set_max_threads(cap);
            for backend in [
                Backend::Scalar,
                Backend::Avx2,
                Backend::Avx512,
                Backend::Avx512Gfni,
            ] {
                let (ct, tag) = siv
                    .encrypt_with_backend(&nonce, &ad, &pt, backend)
                    .unwrap();
                assert_eq!(tag, tag_ref, "Tag mismatch at ad={ad_len}, pt={pt_len}, cap={cap}, {backend:?}");
                assert_eq!(ct, ct_ref, "CT mismatch at ad={ad_len}, pt={pt_len}, cap={cap}, {backend:?}");
                let dec = siv
                    .decrypt_with_backend(&nonce, &ad, &ct, &tag, backend)
                    .unwrap();
                assert_eq!(dec, pt);
            }
        }
    }
    set_max_threads(0);
}

#[test]
fn test_hardening_stream_finish_and_pool_shutdown() {
    let _pool_guard = POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use aether256::parallel::{set_max_threads, shutdown_pool};
    use aether256::siv::{ctr_crypt_in_place_from_block_with_backend, ctr_crypt_in_place_with_backend};

    let key = [0x33u8; 32];
    let base_nonce = [0x99u8; 16];
    let ad = b"hardening-stream-ad";

    // 1. Streaming finish() truncation guard (P1)
    let mut enc = AetherSivStreamEncryptor::new(&key, &base_nonce, ad).unwrap();
    let mut dec = AetherSivStreamDecryptor::new(&key, &base_nonce, ad).unwrap();
    assert_eq!(enc.finish(), Err(Error::StreamNotFinished));
    assert_eq!(dec.finish(), Err(Error::StreamNotFinished));

    let (c0, t0) = enc.encrypt_chunk(b"first-chunk", false).unwrap();
    assert_eq!(enc.finish(), Err(Error::StreamNotFinished));
    assert_eq!(dec.decrypt_chunk(&c0, &t0, false).unwrap(), b"first-chunk");
    assert_eq!(dec.finish(), Err(Error::StreamNotFinished));

    let (c1, t1) = enc.encrypt_chunk(b"last-chunk", true).unwrap();
    assert_eq!(enc.finish(), Ok(()));
    assert_eq!(dec.decrypt_chunk(&c1, &t1, true).unwrap(), b"last-chunk");
    assert_eq!(dec.finish(), Ok(()));

    // 2. CTR arbitrary block-offset resumption parity (supports P0 GPU fallback)
    let rks = scalar::expand_key(&key);
    let tag_v = [0x5Au8; 32];
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let mut orig = vec![0u8; 96 * 1024 + 19];
    rng.fill_bytes(&mut orig);

    let mut full = orig.clone();
    ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut full, Backend::Auto);

    let mut split = orig.clone();
    let split_off = 32 * 1024; // 1024 blocks
    ctr_crypt_in_place_from_block_with_backend(&rks, &tag_v, 0, &mut split[..split_off], Backend::Auto);
    ctr_crypt_in_place_from_block_with_backend(
        &rks,
        &tag_v,
        (split_off / 32) as u64,
        &mut split[split_off..],
        Backend::Auto,
    );
    assert_eq!(split, full, "Split CTR block-offset resumption mismatch");

    // 3. Controlled worker pool shutdown + lazy re-initialization (P1)
    set_max_threads(0);
    let siv = AetherSiv256::new(&key);
    let (ct_before, tag_before) = siv.encrypt(&base_nonce, ad, &orig).unwrap();
    shutdown_pool();
    shutdown_pool(); // idempotent
    let (ct_after, tag_after) = siv.encrypt(&base_nonce, ad, &orig).unwrap();
    assert_eq!(tag_after, tag_before);
    assert_eq!(ct_after, ct_before);
    assert_eq!(siv.decrypt(&base_nonce, ad, &ct_after, &tag_after).unwrap(), orig);
    shutdown_pool();
}
