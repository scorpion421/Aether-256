//! Forensic Wycheproof-style adversarial protocol, memory-safety, zeroization, and concurrency
//! chaos suite for Aether-256 v0.9.3 (Pillars 4 & 5).

use aether256::parallel::{set_max_threads, shutdown_pool};
use aether256::scalar;
use aether256::siv::{
    AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor, Backend, Error,
};
use aether256::state::{ct_eq, zeroize_bytes};
use aether256::wide::AetherWide256;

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

fn hamming_bits(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x ^ y).count_ones() as usize)
        .sum()
}

fn derive_dom_key_raw(key: &[u8; 32], dom_id: u16) -> [u8; 32] {
    let master = scalar::expand_key(key);
    let mut tw = [0u8; 32];
    tw[0..2].copy_from_slice(&dom_id.to_le_bytes());
    let mut dc = [0u8; 32];
    dc[0..2].copy_from_slice(&(0xA500u16 | dom_id).to_le_bytes());
    scalar::tdm_compress_1x(&master, &tw, &dc)
}

#[test]
fn test_forensic_domain_separation_and_cross_mode_isolation() {
    let mut rng = XorShift64(0xF0FE_51C0_0001_0001);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);

    // 1. All 12 domain-separated subkeys (dom_id 1..=12) pairwise distinct with ~128-bit distance
    let dom_keys: Vec<[u8; 32]> = (1u16..=12).map(|d| derive_dom_key_raw(&key, d)).collect();
    for i in 0..dom_keys.len() {
        for j in (i + 1)..dom_keys.len() {
            assert_ne!(dom_keys[i], dom_keys[j], "Domain collision between {} and {}", i + 1, j + 1);
            let hd = hamming_bits(&dom_keys[i], &dom_keys[j]);
            assert!(
                (88..=168).contains(&hd),
                "Weak domain separation between dom {} and {}: hd={hd}",
                i + 1,
                j + 1
            );
        }
    }

    // 2. Cross-mode isolation: one-shot SIV vs streaming SIV with identical crafted 32-byte chunk_nonce
    let siv = AetherSiv256::new(&key);
    let base_nonce = [0x42u8; 16];
    let ad = b"cross-mode-isolation-ad";
    let pt = b"secret payload that must never cross modes";

    let mut crafted_chunk_nonce = [0u8; 32];
    crafted_chunk_nonce[0..16].copy_from_slice(&base_nonce);
    crafted_chunk_nonce[16..24].copy_from_slice(&0u64.to_le_bytes());
    crafted_chunk_nonce[24..28].copy_from_slice(&16u32.to_le_bytes());
    crafted_chunk_nonce[28..32].copy_from_slice(&1u32.to_le_bytes());

    let (oneshot_ct, oneshot_tag) = siv.encrypt(&crafted_chunk_nonce, ad, pt).unwrap();
    let mut sdec = AetherSivStreamDecryptor::new(&key, &base_nonce, ad).unwrap();
    assert_eq!(
        sdec.decrypt_chunk(&oneshot_ct, &oneshot_tag, true),
        Err(Error::AuthFailed),
        "One-shot SIV ciphertext must NEVER validate under streaming SIV"
    );

    let mut senc = AetherSivStreamEncryptor::new(&key, &base_nonce, ad).unwrap();
    let (stream_ct, stream_tag) = senc.encrypt_chunk(pt, true).unwrap();
    assert_eq!(
        siv.decrypt(&crafted_chunk_nonce, ad, &stream_ct, &stream_tag),
        Err(Error::AuthFailed),
        "Streaming SIV ciphertext must NEVER validate under one-shot SIV"
    );

    // 3. Canonical framing & 0x80 padding boundary injection resistance
    let framing_pairs: &[(&[u8], &[u8])] = &[
        (b"ab", b"cd"),
        (b"a", b"bcd"),
        (b"", b"abcd"),
        (b"abcd", b""),
    ];
    let mut tags = Vec::new();
    for &(a, p) in framing_pairs {
        let (_, t) = siv.encrypt(&base_nonce, a, p).unwrap();
        assert!(!tags.contains(&t), "AD||PT framing collision");
        tags.push(t);
    }

    let mut ad_pad_a = vec![b'X'; 63];
    ad_pad_a.push(0x80);
    let (_, t_pad_a) = siv.encrypt(&base_nonce, &ad_pad_a, b"").unwrap();
    let (_, t_pad_b) = siv.encrypt(&base_nonce, &[b'X'; 63], &[0x80]).unwrap();
    let (_, t_pad_c) = siv.encrypt(&base_nonce, &[b'X'; 63], b"").unwrap();
    assert_ne!(t_pad_a, t_pad_b);
    assert_ne!(t_pad_a, t_pad_c);
    assert_ne!(t_pad_b, t_pad_c);

    // 4. Nonce-length separation in SIV and tweak-length separation in Wide-256
    let nonce_lens = [0usize, 1, 15, 16, 31, 32];
    let mut ntags = Vec::new();
    for &nlen in &nonce_lens {
        let n = vec![0u8; nlen];
        let (_, t) = siv.encrypt(&n, ad, pt).unwrap();
        assert!(!ntags.contains(&t), "Nonce-length ambiguity collision at len={nlen}");
        ntags.push(t);
    }

    let wide = AetherWide256::new(&key);
    let wide_pt = vec![0x77u8; 64];
    let mut wcts = Vec::new();
    for &tlen in &[0usize, 1, 16, 31, 32] {
        let tw = vec![0u8; tlen];
        let ct = wide.encrypt(&tw, &wide_pt).unwrap();
        assert!(!wcts.contains(&ct), "Wide tweak-length ambiguity collision at len={tlen}");
        wcts.push(ct);
    }

    // 5. Empirical key-commitment check (CMT-4 design target): 64 distinct/1-bit-flipped keys fail
    let (valid_ct, valid_tag) = siv.encrypt(&base_nonce, ad, pt).unwrap();
    for bit in 0..64 {
        let mut alt_key = key;
        alt_key[bit / 8] ^= 1u8 << (bit % 8);
        let alt_siv = AetherSiv256::new(&alt_key);
        assert_eq!(
            alt_siv.decrypt(&base_nonce, ad, &valid_ct, &valid_tag),
            Err(Error::AuthFailed),
            "Key commitment failure at flipped key bit {bit}"
        );
    }
}

#[test]
fn test_forensic_streaming_wycheproof_matrix() {
    let key = [0x2Au8; 32];
    let base_nonce = [0x19u8; 16];
    let stream_ad = b"wycheproof-stream-ad";

    // Reject oversized base_nonce (17..=64)
    for len in [17usize, 24, 32, 64] {
        let bad = vec![0u8; len];
        assert!(AetherSivStreamEncryptor::new(&key, &bad, stream_ad).is_err());
        assert!(AetherSivStreamDecryptor::new(&key, &bad, stream_ad).is_err());
    }

    // Empty stream finish() fails with StreamNotFinished
    let enc_empty = AetherSivStreamEncryptor::new(&key, &base_nonce, stream_ad).unwrap();
    let dec_empty = AetherSivStreamDecryptor::new(&key, &base_nonce, stream_ad).unwrap();
    assert_eq!(enc_empty.finish(), Err(Error::StreamNotFinished));
    assert_eq!(dec_empty.finish(), Err(Error::StreamNotFinished));

    // Single empty final chunk succeeds
    let mut enc1 = AetherSivStreamEncryptor::new(&key, &base_nonce, stream_ad).unwrap();
    let mut dec1 = AetherSivStreamDecryptor::new(&key, &base_nonce, stream_ad).unwrap();
    let (c, t) = enc1.encrypt_chunk(b"", true).unwrap();
    assert!(c.is_empty());
    assert_eq!(enc1.finish(), Ok(()));
    assert_eq!(dec1.decrypt_chunk(&c, &t, true).unwrap(), b"");
    assert_eq!(dec1.finish(), Ok(()));

    // Multi-chunk adversarial matrix
    let chunks: &[&[u8]] = &[
        b"alpha-chunk-000",
        b"beta-chunk-11111111111111111111111111111",
        b"gamma-chunk-2222222222",
        b"delta-final-333",
    ];
    let mut enc = AetherSivStreamEncryptor::new(&key, &base_nonce, stream_ad).unwrap();
    let mut sealed = Vec::new();
    for (i, &ch) in chunks.iter().enumerate() {
        let is_fin = i == chunks.len() - 1;
        sealed.push((enc.encrypt_chunk(ch, is_fin).unwrap(), is_fin));
    }
    assert_eq!(enc.finish(), Ok(()));
    assert_eq!(enc.encrypt_chunk(b"after", true), Err(Error::StreamFinished));

    // State preservation after failed decrypt + tamper at first/mid/last byte of CT & TAG + wrong is_final
    let mut dec = AetherSivStreamDecryptor::new(&key, &base_nonce, stream_ad).unwrap();
    for (i, ((ct, tag), is_fin)) in sealed.iter().enumerate() {
        // Flip is_final
        assert_eq!(dec.decrypt_chunk(ct, tag, !is_fin), Err(Error::AuthFailed));
        // Tamper CT at first, mid, last byte
        for &pos in &[0usize, ct.len() / 2, ct.len() - 1] {
            let mut bad_ct = ct.clone();
            bad_ct[pos] ^= 0x01;
            assert_eq!(dec.decrypt_chunk(&bad_ct, tag, *is_fin), Err(Error::AuthFailed));
        }
        // Tamper TAG at first, mid, last byte
        for &pos in &[0usize, 15, 31] {
            let mut bad_tag = *tag;
            bad_tag[pos] ^= 0x80;
            assert_eq!(dec.decrypt_chunk(ct, &bad_tag, *is_fin), Err(Error::AuthFailed));
        }
        // Wrong chunk index (reorder / drop / duplicate)
        if i + 1 < sealed.len() {
            let ((next_ct, next_tag), next_fin) = &sealed[i + 1];
            assert_eq!(dec.decrypt_chunk(next_ct, next_tag, *next_fin), Err(Error::AuthFailed));
        }
        if i > 0 {
            let ((prev_ct, prev_tag), prev_fin) = &sealed[i - 1];
            assert_eq!(dec.decrypt_chunk(prev_ct, prev_tag, *prev_fin), Err(Error::AuthFailed));
        }
        // Genuine chunk MUST STILL SUCCEED (proves failed attempts never mutated state!)
        let pt = dec.decrypt_chunk(ct, tag, *is_fin).unwrap();
        assert_eq!(pt.as_slice(), chunks[i]);
        if !is_fin {
            assert_eq!(dec.finish(), Err(Error::StreamNotFinished));
        }
    }
    assert_eq!(dec.finish(), Ok(()));
    assert_eq!(dec.decrypt_chunk(b"", &[0u8; 32], true), Err(Error::StreamFinished));

    // base_nonce length ambiguity check (0, 1, 15, 16 zero bytes must all yield distinct tags)
    let mut bn_tags = Vec::new();
    for &bn_len in &[0usize, 1, 15, 16] {
        let bn = vec![0u8; bn_len];
        let mut e = AetherSivStreamEncryptor::new(&key, &bn, stream_ad).unwrap();
        let (_, t) = e.encrypt_chunk(b"same-payload", true).unwrap();
        assert!(!bn_tags.contains(&t), "Stream base_nonce length collision at {bn_len}");
        bn_tags.push(t);
    }
}

#[test]
fn test_forensic_wide256_adversarial_matrix() {
    let mut rng = XorShift64(0x5749_4445_2560_0001);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let wide = AetherWide256::new(&key);
    let tweak = [0x3Cu8; 32];

    // Lengths 0..31 MUST return InputTooShort
    for len in 0..32 {
        let buf = vec![0xAAu8; len];
        assert_eq!(wide.encrypt(&tweak, &buf), Err(Error::InputTooShort));
        assert_eq!(wide.decrypt(&tweak, &buf), Err(Error::InputTooShort));
    }
    // Tweak lengths > 32 MUST return TweakTooLong
    for tlen in [33usize, 48, 64] {
        let bad_tw = vec![0u8; tlen];
        assert_eq!(wide.encrypt(&bad_tw, &[0u8; 32]), Err(Error::TweakTooLong));
        assert_eq!(wide.decrypt(&bad_tw, &[0u8; 32]), Err(Error::TweakTooLong));
    }

    // Sweep tricky sizes across in_place, out_of_place, and all 4 SIMD backends
    let lengths = [
        32usize, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 511, 512, 513, 1024, 4096,
        65_537,
    ];
    for &len in &lengths {
        let mut pt = vec![0u8; len];
        let mut tw = vec![0u8; len % 33];
        rng.fill_bytes(&mut pt);
        rng.fill_bytes(&mut tw);

        let ct_ref = wide.encrypt_with_backend(&tw, &pt, Backend::Scalar).unwrap();
        for backend in [Backend::Avx2, Backend::Avx512, Backend::Avx512Gfni] {
            let ct = wide.encrypt_with_backend(&tw, &pt, backend).unwrap();
            assert_eq!(ct, ct_ref, "Wide CT mismatch at len={len} on {backend:?}");
            let mut in_place = pt.clone();
            wide.encrypt_in_place_with_backend(&tw, &mut in_place, backend)
                .unwrap();
            assert_eq!(in_place, ct_ref);
            wide.decrypt_in_place_with_backend(&tw, &mut in_place, backend)
                .unwrap();
            assert_eq!(in_place, pt);
        }
    }

    // Batch sector layout abuse & strict sector isolation across 17 sectors
    let mut dummy = vec![0u8; 64];
    for bad_sec in [0usize, 1, 31] {
        assert_eq!(
            wide.encrypt_sectors(&[[0u8; 32]; 2], &mut dummy, bad_sec),
            Err(Error::InputTooShort)
        );
    }
    assert_eq!(
        wide.encrypt_sectors(&[[0u8; 32]; 2], &mut [0u8; 63], 32),
        Err(Error::InvalidLayout)
    );
    assert_eq!(wide.encrypt_sectors(&[], &mut [], 512), Ok(()));

    let n_sec = 17usize;
    let sec_sz = 512usize;
    let mut tweaks = vec![[0u8; 32]; n_sec];
    for t in tweaks.iter_mut() {
        rng.fill_bytes(t);
    }
    let mut base_sectors = vec![0u8; n_sec * sec_sz];
    rng.fill_bytes(&mut base_sectors);
    let mut enc_base = base_sectors.clone();
    wide.encrypt_sectors(&tweaks, &mut enc_base, sec_sz).unwrap();

    // Flip 1 bit in sector 8 plaintext -> ONLY sector 8 changes in ciphertext; all other 16 identical!
    let mut mod_sectors = base_sectors.clone();
    mod_sectors[8 * sec_sz + 123] ^= 0x01;
    wide.encrypt_sectors(&tweaks, &mut mod_sectors, sec_sz).unwrap();
    for i in 0..n_sec {
        let a = &enc_base[i * sec_sz..(i + 1) * sec_sz];
        let b = &mod_sectors[i * sec_sz..(i + 1) * sec_sz];
        if i == 8 {
            assert_ne!(a, b);
            let frac = (hamming_bits(a, b) as f64) / ((sec_sz * 8) as f64);
            assert!((0.40..=0.60).contains(&frac), "Weak sector diffusion: {frac:.4}");
        } else {
            assert_eq!(a, b, "Sector bleed detected into sector {i}");
        }
    }
}

#[test]
fn test_forensic_zeroization_unaligned_and_ct_eq() {
    // Test word-sized zeroize_bytes on EVERY unaligned (offset 0..16, len 0..129) slice with guard bytes
    for offset in 0..16usize {
        for len in 0..=129usize {
            let total = offset + len + 16;
            let mut backing = vec![0x5Au8; total];
            for b in &mut backing[offset..offset + len] {
                *b = 0xA5;
            }
            zeroize_bytes(&mut backing[offset..offset + len]);
            assert!(
                backing[..offset].iter().all(|&b| b == 0x5A),
                "Guard prefix corrupted at offset={offset}, len={len}"
            );
            assert!(
                backing[offset..offset + len].iter().all(|&b| b == 0x00),
                "Zeroize missed byte at offset={offset}, len={len}"
            );
            assert!(
                backing[offset + len..].iter().all(|&b| b == 0x5A),
                "Guard suffix corrupted at offset={offset}, len={len}"
            );
        }
    }

    // Exhaustive single-bit ct_eq verification
    for len in 0..=64usize {
        let a = vec![0x3Du8; len];
        let mut b = a.clone();
        assert!(ct_eq(&a, &b));
        for bit in 0..(len * 8) {
            b[bit / 8] ^= 1u8 << (bit % 8);
            assert!(!ct_eq(&a, &b), "ct_eq missed 1-bit diff at len={len}, bit={bit}");
            b[bit / 8] ^= 1u8 << (bit % 8);
        }
        if len > 0 {
            assert!(!ct_eq(&a, &b[..len - 1]));
        }
    }
}

#[test]
fn test_forensic_worker_pool_chaos_storm() {
    let key = [0x7Eu8; 32];
    let nonce = [0x44u8; 24];
    let ad = b"chaos-storm-ad";
    let siv = AetherSiv256::new(&key);
    let wide = AetherWide256::new(&key);

    let mut rng = XorShift64(0xC4A0_5704_0000_0001);
    let mut pt = vec![0u8; 96 * 1024 + 7];
    rng.fill_bytes(&mut pt);
    set_max_threads(1);
    let (ref_ct, ref_tag) = siv.encrypt(&nonce, ad, &pt).unwrap();

    let n_sec = 16usize;
    let sec_sz = 4096usize;
    let mut tweaks = vec![[0u8; 32]; n_sec];
    for t in tweaks.iter_mut() {
        rng.fill_bytes(t);
    }
    let mut sec_orig = vec![0u8; n_sec * sec_sz];
    rng.fill_bytes(&mut sec_orig);
    let mut ref_sec_ct = sec_orig.clone();
    wide.encrypt_sectors(&tweaks, &mut ref_sec_ct, sec_sz).unwrap();

    set_max_threads(0);

    // 16 concurrent threads: 12 crypto workers + 2 thread-cap mutators + 2 pool-shutdown hammerers
    std::thread::scope(|s| {
        for tid in 0..12usize {
            let siv_r = &siv;
            let wide_r = &wide;
            let pt_r = &pt;
            let ref_ct_r = &ref_ct;
            let tweaks_r = &tweaks;
            let sec_orig_r = &sec_orig;
            let ref_sec_ct_r = &ref_sec_ct;
            s.spawn(move || {
                for iter in 0..24usize {
                    if (tid + iter) % 2 == 0 {
                        let (ct, tag) = siv_r.encrypt(&nonce, ad, pt_r).unwrap();
                        assert_eq!(tag, ref_tag);
                        assert_eq!(&ct, ref_ct_r);
                    } else {
                        let mut buf = sec_orig_r.clone();
                        wide_r.encrypt_sectors(tweaks_r, &mut buf, sec_sz).unwrap();
                        assert_eq!(&buf, ref_sec_ct_r);
                        wide_r.decrypt_sectors(tweaks_r, &mut buf, sec_sz).unwrap();
                        assert_eq!(&buf, sec_orig_r);
                    }
                }
            });
        }
        for _ in 0..2 {
            s.spawn(|| {
                for i in 0..120usize {
                    let cap = [0usize, 1, 2, 4, 8, 16][i % 6];
                    set_max_threads(cap);
                    std::thread::yield_now();
                }
            });
        }
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..40 {
                    shutdown_pool();
                    std::thread::yield_now();
                }
            });
        }
    });

    set_max_threads(0);
    // Final sanity check after chaos storm
    let (post_ct, post_tag) = siv.encrypt(&nonce, ad, &pt).unwrap();
    assert_eq!(post_tag, ref_tag);
    assert_eq!(post_ct, ref_ct);
}
