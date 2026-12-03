use aether256::siv::{ctr_crypt_in_place_with_backend, AetherSiv256, Backend, Error};
use aether256::scalar;
use aether256_gpu::{
    ctr_crypt_with_resumable_fallback, AetherGpuContext, AetherHybridEngine, GpuError,
};

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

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
fn test_hybrid_engine_always_works_and_matches_cpu() {
    let mut engine = AetherHybridEngine::new();
    let key = [0x42u8; 32];
    let nonce = [0x11u8; 16];
    let ad = b"hybrid-header";
    let pt = vec![0x7Au8; 8192 + 7];

    // Below threshold -> CPU path
    let (ct_cpu_route, tag_cpu_route) = engine.siv_encrypt(&key, &nonce, ad, &pt).unwrap();
    let cpu = AetherSiv256::new(&key);
    let (ct_ref, tag_ref) = cpu.encrypt(&nonce, ad, &pt).unwrap();
    assert_eq!(ct_cpu_route, ct_ref);
    assert_eq!(tag_cpu_route, tag_ref);

    // Lower threshold to force GPU path when a GPU is available
    engine.set_gpu_threshold_bytes(64);
    let (ct_low, tag_low) = engine.siv_encrypt(&key, &nonce, ad, &pt).unwrap();
    assert_eq!(ct_low, ct_ref);
    assert_eq!(tag_low, tag_ref);
    let dec = engine.siv_decrypt(&key, &nonce, ad, &ct_low, &tag_low).unwrap();
    assert_eq!(dec, pt);
}

#[test]
fn test_gpu_ctr_and_siv_bit_exact_parity() {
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
        Err(e) => panic!("Unexpected GPU init failure: {e}"),
    };

    // 1. Official Aether-256 v1.0.0 SIV-TV1 vector exact on GPU
    let key: [u8; 32] = core::array::from_fn(|i| i as u8);
    let nonce: [u8; 32] = core::array::from_fn(|i| 0x80 + i as u8);
    let ad = b"Aether-256-v1.0.0-AD";
    let pt = b"Deterministic SIV payload for v1.0.0 reference verification.";
    let expected_ct = decode_hex(
        "41bcf79e186961fd9118a7a6141fec3dd3fa4bc120acb40f908ea4d8596d120db9ee1a3a62552e6fbe137335e9447ecf2c57bca41db9c6a43122d935",
    );
    let expected_tag = decode_hex("7c7c413b341b88d97f440d7c541d121e42c3e656d7f5de52a6849db6c569da19");
    let (g_ct, g_tag) = gpu.siv_encrypt(&key, &nonce, ad, pt).unwrap();
    assert_eq!(g_ct, expected_ct, "GPU SIV-TV1 CT mismatch");
    assert_eq!(g_tag.as_slice(), expected_tag.as_slice(), "GPU SIV-TV1 TAG mismatch");
    let g_pt = gpu.siv_decrypt(&key, &nonce, ad, &g_ct, &g_tag).unwrap();
    assert_eq!(g_pt.as_slice(), pt);

    // 2. Tamper rejection on GPU
    let mut bad_tag = g_tag;
    bad_tag[0] ^= 0x01;
    assert!(matches!(
        gpu.siv_decrypt(&key, &nonce, ad, &g_ct, &bad_tag),
        Err(GpuError::Crypto(Error::AuthFailed))
    ));

    // 3. Sweep tricky (ad_len, pt_len) boundaries including multi-level GPU TDM tree (> 1024 leaves)
    let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);
    let cpu = AetherSiv256::new(&key);
    let rks = scalar::expand_key(&key);
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut tag_v);

    let cases = [
        (0usize, 0usize),
        (0, 31),
        (0, 64),
        (17, 65),
        (63, 129),
        (128, 4097),
        (25, 262_145),
        (0, 4 * 1024 * 1024 + 13),
    ];

    for &(ad_len, pt_len) in &cases {
        let mut ad_buf = vec![0u8; ad_len];
        let mut pt_buf = vec![0u8; pt_len];
        rng.fill_bytes(&mut ad_buf);
        rng.fill_bytes(&mut pt_buf);

        // CTR parity
        let mut ctr_cpu = pt_buf.clone();
        let mut ctr_gpu = pt_buf.clone();
        ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut ctr_cpu, Backend::Auto);
        gpu.ctr_crypt_in_place(&key, &tag_v, &mut ctr_gpu).unwrap();
        assert_eq!(ctr_gpu, ctr_cpu, "GPU CTR mismatch at pt_len={pt_len}");

        // Full SIV encrypt + decrypt parity
        let (ct_ref, tag_ref) = cpu.encrypt(&nonce, &ad_buf, &pt_buf).unwrap();
        let (ct_gpu, tag_gpu) = gpu.siv_encrypt(&key, &nonce, &ad_buf, &pt_buf).unwrap();
        assert_eq!(tag_gpu, tag_ref, "GPU SIV tag mismatch at ad={ad_len}, pt={pt_len}");
        assert_eq!(ct_gpu, ct_ref, "GPU SIV CT mismatch at ad={ad_len}, pt={pt_len}");

        let pt_dec = gpu
            .siv_decrypt(&key, &nonce, &ad_buf, &ct_gpu, &tag_gpu)
            .unwrap();
        assert_eq!(pt_dec, pt_buf, "GPU SIV decrypt mismatch at ad={ad_len}, pt={pt_len}");
    }
}

#[test]
fn test_p0_partial_ctr_fallback_never_double_xors() {
    use aether256::siv::ctr_crypt_in_place_from_block_with_backend;

    let mut rng = XorShift64(0xDEAD_BEEF_9001_CAFE);
    let mut key = [0u8; 32];
    let mut tag_v = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tag_v);
    let rks = scalar::expand_key(&key);

    // 4 chunks of 4096 B + 17 trailing bytes; chunks 0 and 1 succeed on "GPU", chunk 2 fails.
    let mut pt = vec![0u8; 4 * 4096 + 17];
    rng.fill_bytes(&mut pt);

    let mut expected = pt.clone();
    ctr_crypt_in_place_with_backend(&rks, &tag_v, &mut expected, Backend::Auto);

    let mut actual = pt.clone();
    let mut chunk_idx = 0usize;
    ctr_crypt_with_resumable_fallback(&rks, &tag_v, &mut actual, 4096, |base_blk, chunk| {
        let cur = chunk_idx;
        chunk_idx += 1;
        if cur < 2 {
            // Simulate GPU encrypting chunks 0 and 1 in place
            ctr_crypt_in_place_from_block_with_backend(&rks, &tag_v, base_blk, chunk, Backend::Auto);
            Ok(())
        } else {
            // Simulate GPU readback failure on chunk 2 without modifying chunk 2
            Err(GpuError::BufferMapFailed)
        }
    });

    assert_eq!(
        actual, expected,
        "P0 regression: partial GPU CTR fallback corrupted or double-XORed earlier chunks"
    );
    // Double-check no plaintext prefix leaked back into chunks 0..2
    assert_ne!(&actual[..4096], &pt[..4096]);
    assert_ne!(&actual[4096..8192], &pt[4096..8192]);
}
