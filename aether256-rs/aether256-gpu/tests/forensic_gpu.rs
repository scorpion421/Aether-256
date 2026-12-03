//! Forensic GPU adversarial fault-injection, WGSL odd-tree boundary, and hybrid threshold suite
//! for `aether256-gpu` v0.9.3 (Pillar 6).

use aether256::scalar;
use aether256::siv::{
    ctr_crypt_in_place_from_block_with_backend, ctr_crypt_in_place_with_backend, AetherSiv256,
    Backend, Error,
};
use aether256_gpu::{
    ctr_crypt_with_resumable_fallback, AetherGpuContext, AetherHybridEngine, GpuError,
};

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
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

#[test]
fn test_forensic_gpu_partial_ctr_fault_matrix() {
    let mut rng = XorShift64(0x6900_FA01_7000_0001);
    let mut key = [0u8; 32];
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tag_v);
    let rks = scalar::expand_key(&key);

    let chunk_size = 1024usize;
    for &tail in &[0usize, 1, 15, 31] {
        let len = 5 * chunk_size + tail;
        let mut pt = vec![0u8; len];
        rng.fill_bytes(&mut pt);
        let mut expected = pt.clone();
        ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut expected, Backend::Auto);

        for fail_at in 0..=5usize {
            let mut actual = pt.clone();
            let mut seen = 0usize;
            ctr_crypt_with_resumable_fallback(&rks, &tag_v, &mut actual, chunk_size, |base, ch| {
                let idx = seen;
                seen += 1;
                if idx < fail_at {
                    ctr_crypt_in_place_from_block_with_backend(
                        &rks,
                        &tag_v,
                        base,
                        ch,
                        Backend::Auto,
                    );
                    Ok(())
                } else {
                    Err(GpuError::BufferMapFailed)
                }
            });
            assert_eq!(
                actual, expected,
                "Partial CTR fault injection mismatch at fail_at={fail_at}, tail={tail}"
            );
            // Verify zero chunk was double-XORed back to plaintext
            for c in 0..5 {
                assert_ne!(
                    &actual[c * chunk_size..(c + 1) * chunk_size],
                    &pt[c * chunk_size..(c + 1) * chunk_size]
                );
            }
        }
    }
}

#[test]
fn test_forensic_gpu_live_hybrid_fault_injection() {
    let mut engine = AetherHybridEngine::new();
    let Some(info) = engine.adapter_info() else {
        eprintln!("[AETHER_GPU_SKIP] no compatible GPU adapter");
        return;
    };
    eprintln!(
        "[AETHER_GPU_LIVE] adapter={} ({})",
        info.name, info.backend
    );

    let chunk_size = 1024usize;
    engine.set_gpu_threshold_bytes(chunk_size);

    let mut rng = XorShift64(0x6900_FA01_711E_0004);
    let mut key = [0u8; 32];
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tag_v);
    let rks = scalar::expand_key(&key);

    for &tail in &[0usize, 1, 17, 31] {
        let len = 4 * chunk_size + tail;
        let mut pt = vec![0u8; len];
        rng.fill_bytes(&mut pt);
        let mut expected = pt.clone();
        ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut expected, Backend::Auto);

        for fail_at in 0..=4usize {
            let mut actual = pt.clone();
            engine.ctr_crypt_in_place_with_injected_chunk_fault(
                &key,
                &tag_v,
                &mut actual,
                chunk_size,
                fail_at,
            );
            assert_eq!(
                actual, expected,
                "Live hybrid GPU fault-injection mismatch at fail_at={fail_at}, tail={tail}"
            );
            for c in 0..4 {
                assert_ne!(
                    &actual[c * chunk_size..(c + 1) * chunk_size],
                    &pt[c * chunk_size..(c + 1) * chunk_size]
                );
            }
        }
    }
}

#[test]
fn test_forensic_gpu_odd_tree_and_wgsl_boundaries() {
    let gpu = match AetherGpuContext::try_new() {
        Ok(g) => {
            let info = g.adapter_info();
            eprintln!(
                "[AETHER_GPU_LIVE] adapter={} ({})",
                info.name, info.backend
            );
            g
        }
        Err(GpuError::NoAdapter) => {
            eprintln!("[AETHER_GPU_SKIP] no compatible GPU adapter");
            return;
        }
        Err(e) => panic!("Unexpected GPU init error: {e}"),
    };

    let mut rng = XorShift64(0x6900_72EE_0DD0_0002);
    let mut key = [0u8; 32];
    let mut nonce = [0u8; 24];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut nonce);
    let cpu = AetherSiv256::new(&key);

    // Odd leaf counts (1025, 1027, 2049, 4097) + unaligned AD lengths (1, 3, 63, 65)
    let cases = [
        (1usize, 1usize),
        (3, 5),
        (61, 3),
        (63, 63),
        (64, 64),
        (65, 65),
        (0, 65_536),  // n_leaves = 1025 (first odd GPU tree reduction level!)
        (1, 65_663),  // n_leaves = 1027
        (3, 131_069), // n_leaves = 2049
        (63, 262_081), // n_leaves = 4097
        (65, 131_073),
    ];

    for &(ad_len, pt_len) in &cases {
        let mut ad = vec![0u8; ad_len];
        let mut pt = vec![0u8; pt_len];
        rng.fill_bytes(&mut ad);
        rng.fill_bytes(&mut pt);

        let (ct_cpu, tag_cpu) = cpu.encrypt(&nonce, &ad, &pt).unwrap();
        let (ct_gpu, tag_gpu) = gpu.siv_encrypt(&key, &nonce, &ad, &pt).unwrap();
        assert_eq!(tag_gpu, tag_cpu, "GPU tag mismatch at ad={ad_len}, pt={pt_len}");
        assert_eq!(ct_gpu, ct_cpu, "GPU CT mismatch at ad={ad_len}, pt={pt_len}");

        let dec = gpu.siv_decrypt(&key, &nonce, &ad, &ct_gpu, &tag_gpu).unwrap();
        assert_eq!(dec, pt);

        // Tamper tag bits 0, 127, 255 -> MUST fail with AuthFailed
        for &bit in &[0usize, 127, 255] {
            let mut bad_tag = tag_gpu;
            bad_tag[bit / 8] ^= 1u8 << (bit % 8);
            assert!(matches!(
                gpu.siv_decrypt(&key, &nonce, &ad, &ct_gpu, &bad_tag),
                Err(GpuError::Crypto(Error::AuthFailed))
            ));
        }
    }
}

#[test]
fn test_forensic_gpu_hybrid_threshold_boundaries() {
    let mut engine = AetherHybridEngine::new();
    let threshold = 128 * 1024;
    engine.set_gpu_threshold_bytes(threshold);

    let mut rng = XorShift64(0x6900_4B1D_0000_0003);
    let mut key = [0u8; 32];
    let mut nonce = [0u8; 16];
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut nonce);
    rng.fill_bytes(&mut tag_v);
    let rks = scalar::expand_key(&key);
    let cpu = AetherSiv256::new(&key);
    let ad = b"hybrid-boundary-ad";

    for &len in &[threshold - 1, threshold, threshold + 1, threshold + 31] {
        let mut pt = vec![0u8; len];
        rng.fill_bytes(&mut pt);

        // CTR boundary parity
        let mut ctr_ref = pt.clone();
        let mut ctr_hyb = pt.clone();
        ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut ctr_ref, Backend::Auto);
        engine.ctr_crypt_in_place(&key, &tag_v, &mut ctr_hyb);
        assert_eq!(ctr_hyb, ctr_ref, "Hybrid CTR mismatch at len={len}");

        // SIV boundary parity
        let (ct_ref, tag_ref) = cpu.encrypt(&nonce, ad, &pt).unwrap();
        let (ct_hyb, tag_hyb) = engine.siv_encrypt(&key, &nonce, ad, &pt).unwrap();
        assert_eq!(tag_hyb, tag_ref);
        assert_eq!(ct_hyb, ct_ref);
        assert_eq!(engine.siv_decrypt(&key, &nonce, ad, &ct_hyb, &tag_hyb).unwrap(), pt);
    }
}

#[test]
fn test_forensic_gpu_multi_api_parity() {
    let key: [u8; 32] = core::array::from_fn(|i| i as u8);
    let nonce: [u8; 32] = core::array::from_fn(|i| 0x80 + i as u8);
    let ad = b"Aether-256-v0.5-AD";
    let pt = b"Deterministic SIV payload for v0.5 reference verification.";
    let cpu = AetherSiv256::new(&key);
    let (tv_ct, tv_tag) = cpu.encrypt(&nonce, ad, pt).unwrap();

    let mut rng = XorShift64(0x6900_A910_D120_0005);
    let mut big_pt = vec![0u8; 65_536 + 13];
    let mut big_ad = vec![0u8; 63];
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut big_pt);
    rng.fill_bytes(&mut big_ad);
    rng.fill_bytes(&mut tag_v);
    let rks = scalar::expand_key(&key);
    let mut big_ctr_ref = big_pt.clone();
    ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut big_ctr_ref, Backend::Auto);
    let (big_ct_ref, big_tag_ref) = cpu.encrypt(&nonce, &big_ad, &big_pt).unwrap();

    let mut tested_apis = 0usize;
    for api in ["vulkan", "dx12", "metal"] {
        match AetherGpuContext::try_new_for_backend(api) {
            Ok(gpu) => {
                tested_apis += 1;
                let info = gpu.adapter_info();
                eprintln!(
                    "[AETHER_GPU_LIVE] api={api} adapter={} ({})",
                    info.name, info.backend
                );
                let (ct, tag) = gpu.siv_encrypt(&key, &nonce, ad, pt).unwrap();
                assert_eq!(ct, tv_ct, "SIV-TV1 CT mismatch on {api}");
                assert_eq!(tag, tv_tag, "SIV-TV1 TAG mismatch on {api}");
                assert_eq!(gpu.siv_decrypt(&key, &nonce, ad, &ct, &tag).unwrap(), pt);

                let mut big_ctr = big_pt.clone();
                gpu.ctr_crypt_in_place(&key, &tag_v, &mut big_ctr).unwrap();
                assert_eq!(big_ctr, big_ctr_ref, "64KiB+13 CTR mismatch on {api}");

                let (bct, btag) = gpu.siv_encrypt(&key, &nonce, &big_ad, &big_pt).unwrap();
                assert_eq!(btag, big_tag_ref, "64KiB+13 SIV tag mismatch on {api}");
                assert_eq!(bct, big_ct_ref, "64KiB+13 SIV CT mismatch on {api}");
                assert_eq!(
                    gpu.siv_decrypt(&key, &nonce, &big_ad, &bct, &btag).unwrap(),
                    big_pt
                );
            }
            Err(GpuError::NoAdapter) => {}
            Err(e) => panic!("GPU init failed on {api}: {e}"),
        }
    }
    if tested_apis == 0 {
        eprintln!("[AETHER_GPU_SKIP] no compatible GPU adapter");
    }
}
