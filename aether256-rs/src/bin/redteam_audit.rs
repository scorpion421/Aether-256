//! Red-team offensive cryptanalysis and mode-breaking simulation harness for Aether-256 v0.5.
//!
//! Runs high-speed native simulations directly against the frozen Aether-256 v0.5 specification,
//! Aether-SIV-256 (one-shot + streaming), and Aether-Wide-256:
//!   1. Self-check: variable-round engine matches `scalar::encrypt_block` / `decrypt_block` at R=36.
//!   2. Real Boomerang quartet distinguisher (65,536 quartets/round across R=2..10, 36).
//!   3. Real chosen-plaintext differential last-round key-recovery attack (R=2..6, 20 keys each).
//!   4. Active TK2 (dK + dT) Round-0 and Round-1 lane-cancellation attack (R=2..10, 36).
//!   5. Higher-order integral / square distinguishers (orders d=4, 8, 12, 16 full column; R=1..8).
//!   6. Offensive Aether-Wide-256 STPRP chosen-ciphertext, tweak-ambiguity, and splice attacks.
//!   7. Offensive Aether-SIV-256 & streaming TDM-tree, nonce-misuse, and key-commitment attacks.

use std::collections::HashSet;

use aether256::scalar::{
    self, inv_shift_r, inv_tweak_step, mask_inj, mix_x, shift_r, sub_nibbles, tweak_step,
};
use aether256::siv::{AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor, Error};
use aether256::state::{bytes_to_state, state_to_bytes, xor_state, State, DEFAULT_ROUNDS, ROUND_CONSTANTS};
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

fn expand_key_r(key: &[u8; 32], rounds: usize) -> Vec<State> {
    assert!(rounds <= DEFAULT_ROUNDS);
    let mut rks = vec![[0u64; 4]; rounds + 1];
    let mut s = bytes_to_state(key);
    for (w, rc) in ROUND_CONSTANTS.iter().take(4).enumerate() {
        s = xor_state(mix_x(shift_r(sub_nibbles(s), w + 1)), *rc);
    }
    rks[0] = s;
    for (r, slot) in rks.iter_mut().enumerate().skip(1) {
        s = xor_state(mix_x(shift_r(sub_nibbles(s), r)), ROUND_CONSTANTS[3 + r]);
        *slot = s;
    }
    rks
}

fn encrypt_block_r(rks: &[State], tweak: &[u8; 32], pt: &[u8; 32], rounds: usize) -> [u8; 32] {
    let mut s = bytes_to_state(pt);
    let mut t = bytes_to_state(tweak);
    for (r, rk) in rks.iter().take(rounds).enumerate() {
        s = xor_state(s, xor_state(*rk, mask_inj(t)));
        s = sub_nibbles(s);
        s = shift_r(s, r);
        if r < rounds - 1 {
            s = mix_x(s);
        }
        t = tweak_step(t);
    }
    s = xor_state(s, xor_state(rks[rounds], mask_inj(t)));
    state_to_bytes(s)
}

fn decrypt_block_r(rks: &[State], tweak: &[u8; 32], ct: &[u8; 32], rounds: usize) -> [u8; 32] {
    let mut ts = vec![[0u64; 4]; rounds + 1];
    let mut t = bytes_to_state(tweak);
    ts[0] = t;
    for slot in ts.iter_mut().skip(1) {
        t = tweak_step(t);
        *slot = t;
    }
    let mut s = bytes_to_state(ct);
    s = xor_state(s, xor_state(rks[rounds], mask_inj(ts[rounds])));
    for r in (0..rounds).rev() {
        if r < rounds - 1 {
            s = mix_x(s);
        }
        s = inv_shift_r(s, r);
        s = sub_nibbles(s);
        s = xor_state(s, xor_state(rks[r], mask_inj(ts[r])));
    }
    state_to_bytes(s)
}

fn sbox_nibble(x: u8) -> u8 {
    let mut b = [0u8; 32];
    b[0] = x & 0x0F;
    let out = state_to_bytes(sub_nibbles(bytes_to_state(&b)));
    out[0] & 0x0F
}

fn build_sbox_and_ddt() -> ([u8; 16], [[u8; 16]; 16]) {
    let mut sbox = [0u8; 16];
    for (i, slot) in sbox.iter_mut().enumerate() {
        *slot = sbox_nibble(i as u8);
    }
    let mut ddt = [[0u8; 16]; 16];
    for dx in 0..16usize {
        for x in 0..16usize {
            let dy = (sbox[x] ^ sbox[x ^ dx]) as usize;
            ddt[dx][dy] += 1;
        }
    }
    (sbox, ddt)
}

fn verify_variable_round_engine() {
    let mut rng = XorShift64(0xAED7_EA11_0000_0001);
    for _ in 0..100 {
        let mut key = [0u8; 32];
        let mut tw = [0u8; 32];
        let mut pt = [0u8; 32];
        rng.fill_bytes(&mut key);
        rng.fill_bytes(&mut tw);
        rng.fill_bytes(&mut pt);
        let rks = expand_key_r(&key, DEFAULT_ROUNDS);
        let ct = encrypt_block_r(&rks, &tw, &pt, DEFAULT_ROUNDS);
        assert_eq!(ct, scalar::encrypt_block(&key, &tw, &pt));
        let dec = decrypt_block_r(&rks, &tw, &ct, DEFAULT_ROUNDS);
        assert_eq!(dec, pt);
        assert_eq!(dec, scalar::decrypt_block(&key, &tw, &ct));
    }
    println!("[Self-Check] Variable-round engine matches frozen Aether-256 v0.5 at R=36 (100/100) | PASS");
}

fn sim1_boomerang_quartet_attack() -> bool {
    println!("\n[Sim 1] Real Boomerang Quartet Distinguisher (65,536 quartets/round, DDT-optimal diffs)");
    let (_, ddt) = build_sbox_and_ddt();
    // Pick highest-probability non-zero DDT pair (alpha, beta) for nibble 0
    let mut best_alpha = 1u8;
    let mut best_beta = 1u8;
    'outer: for (a, row) in ddt.iter().enumerate().skip(1) {
        for (b, &cnt) in row.iter().enumerate().skip(1) {
            if cnt == 4 {
                best_alpha = a as u8;
                best_beta = b as u8;
                break 'outer;
            }
        }
    }

    let n_quartets = 65_536usize;
    let mut rng = XorShift64(0xB00E_4A66_0001_0001);
    let mut key = [0u8; 32];
    let mut tw = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tw);
    let rks_full = expand_key_r(&key, DEFAULT_ROUNDS);

    let mut r2_detected = false;
    let mut high_round_clean = true;

    for &rounds in &[2usize, 3, 4, 5, 6, 8, 10, 36] {
        let rks = &rks_full[..=rounds];
        let mut full_returns = 0usize;
        let mut nib0_returns = 0usize;
        let mut bit_hits = [0usize; 256];

        for _ in 0..n_quartets {
            let mut p1 = [0u8; 32];
            rng.fill_bytes(&mut p1);
            let mut p2 = p1;
            p2[0] ^= best_alpha;

            let c1 = encrypt_block_r(rks, &tw, &p1, rounds);
            let c2 = encrypt_block_r(rks, &tw, &p2, rounds);

            let mut c3 = c1;
            let mut c4 = c2;
            c3[0] ^= best_beta;
            c4[0] ^= best_beta;

            let p3 = decrypt_block_r(rks, &tw, &c3, rounds);
            let p4 = decrypt_block_r(rks, &tw, &c4, rounds);

            let mut diff = [0u8; 32];
            for (i, d) in diff.iter_mut().enumerate() {
                *d = p3[i] ^ p4[i];
            }
            if diff[0] == best_alpha && diff[1..].iter().all(|&b| b == 0) {
                full_returns += 1;
            }
            if (diff[0] & 0x0F) == best_alpha {
                nib0_returns += 1;
            }
            for (bit, slot) in bit_hits.iter_mut().enumerate() {
                if ((diff[bit / 8] >> (bit % 8)) & 1) != 0 {
                    *slot += 1;
                }
            }
        }

        let nib0_rate = nib0_returns as f64 / n_quartets as f64;
        let mut max_z = 0.0f64;
        for &c in &bit_hits {
            let p = c as f64 / n_quartets as f64;
            let z = (p - 0.5).abs() * 2.0 * (n_quartets as f64).sqrt();
            if z > max_z {
                max_z = z;
            }
        }
        if rounds == 2 && max_z > 10.0 {
            r2_detected = true;
        }
        if rounds >= 8 && (max_z >= 5.5 || full_returns > 0) {
            high_round_clean = false;
        }
        println!(
            "  Boomerang R={rounds:2}: full_ret={full_returns:5}, nib0_rate={nib0_rate:.4} (rand=0.0625), max|z|={max_z:6.2}"
        );
    }

    let ok = r2_detected && high_round_clean;
    println!(
        "  Boomerang summary: R=2 signal verified={r2_detected}, R>=8..36 indistinguishable={high_round_clean} | {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn sim2_differential_key_recovery_attack() -> bool {
    println!("\n[Sim 2] Real Chosen-Plaintext Differential Last-Round Key-Recovery Attack (R=2..6, 20 keys x 4,096 pairs)");
    let (sbox, ddt) = build_sbox_and_ddt();
    let delta_in = 1usize;
    let n_keys = 20usize;
    let n_pairs = 4_096usize;
    let mut rng = XorShift64(0xD1FF_7E41_0002_0001);

    let mut r2_full_recovery = false;
    let mut r5_collapsed = true;

    for &rounds in &[2usize, 3, 4, 5, 6] {
        let mut top1_hits = 0usize;
        let mut rank_sum = 0usize;
        let mut true_zero_dx = 0usize;

        for _ in 0..n_keys {
            let mut key = [0u8; 32];
            rng.fill_bytes(&mut key);
            let tw = [0u8; 32];
            let rks = expand_key_r(&key, rounds);
            let rk_last_bytes = state_to_bytes(rks[rounds]);
            let true_subkey = (rk_last_bytes[0] & 0x0F) as usize;

            let mut scores = [0.0f64; 16];
            for _ in 0..n_pairs {
                let mut p1 = [0u8; 32];
                rng.fill_bytes(&mut p1);
                let mut p2 = p1;
                p2[0] ^= delta_in as u8;

                let c1 = encrypt_block_r(&rks, &tw, &p1, rounds);
                let c2 = encrypt_block_r(&rks, &tw, &p2, rounds);
                let cn1 = c1[0] & 0x0F;
                let cn2 = c2[0] & 0x0F;

                for (k_cand, sc) in scores.iter_mut().enumerate() {
                    let u1 = sbox[(cn1 ^ (k_cand as u8)) as usize];
                    let u2 = sbox[(cn2 ^ (k_cand as u8)) as usize];
                    let dx = (u1 ^ u2) as usize;
                    if k_cand == true_subkey && dx == 0 {
                        true_zero_dx += 1;
                    }
                    let cnt = ddt[delta_in][dx] as f64;
                    *sc += (cnt + 1e-6).ln();
                }
            }

            let true_score = scores[true_subkey];
            let rank = 1 + scores.iter().filter(|&&s| s > true_score).count();
            if rank == 1 {
                top1_hits += 1;
            }
            rank_sum += rank;
        }

        let avg_rank = rank_sum as f64 / n_keys as f64;
        if rounds == 2 && top1_hits == n_keys {
            r2_full_recovery = true;
        }
        if rounds >= 5 && top1_hits > 6 {
            r5_collapsed = false;
        }
        println!(
            "  Key-Recovery R={rounds}: true_subkey_rank1={top1_hits:2}/{n_keys}, mean_rank={avg_rank:4.2}/16 (random=8.50), true_zero_dx={true_zero_dx}/{}",
            n_keys * n_pairs
        );
    }

    let ok = r2_full_recovery && r5_collapsed;
    println!(
        "  Key-Recovery summary: R=2 real break confirmed={r2_full_recovery}, R>=5 collapsed to random={r5_collapsed} | {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn sim3_tk2_cancellation_attack() -> bool {
    println!("\n[Sim 3] Active TK2 (dK + dT) Lane 0+1 Cancellation Attack (16,384 trials/round, R=2..10, 36)");
    let n_trials = 16_384usize;
    let mut rng = XorShift64(0x7C20_CA4C_0003_0001);

    let mut key1 = [0u8; 32];
    rng.fill_bytes(&mut key1);
    let mut key2 = key1;
    key2[0] ^= 0x01; // 1-bit master key difference

    let rks1 = expand_key_r(&key1, DEFAULT_ROUNDS);
    let rks2 = expand_key_r(&key2, DEFAULT_ROUNDS);

    // Craft adversarial tweak differences:
    // Mode A: cancel dRK[0] exactly in injected lanes x in {0, 1}
    let drk0 = xor_state(rks1[0], rks2[0]);
    let dt_mode_a = state_to_bytes(mask_inj(drk0));

    // Mode B: cancel dRK[1] exactly in injected lanes x in {0, 1} after 1 tweak_step
    let drk1 = xor_state(rks1[1], rks2[1]);
    let dt_mode_b = state_to_bytes(inv_tweak_step(mask_inj(drk1)));

    let mut all_ok = true;
    for (label, dt) in [("R0-cancel", dt_mode_a), ("R1-cancel", dt_mode_b)] {
        for &rounds in &[2usize, 3, 4, 5, 6, 8, 10, 36] {
            let mut bit_flips = [0usize; 256];
            let mut total_hd = 0usize;

            for _ in 0..n_trials {
                let mut tw1 = [0u8; 32];
                let mut pt = [0u8; 32];
                rng.fill_bytes(&mut tw1);
                rng.fill_bytes(&mut pt);
                let mut tw2 = tw1;
                for (b, d) in tw2.iter_mut().zip(dt.iter()) {
                    *b ^= *d;
                }
                let c1 = encrypt_block_r(&rks1[..=rounds], &tw1, &pt, rounds);
                let c2 = encrypt_block_r(&rks2[..=rounds], &tw2, &pt, rounds);
                for (byte_i, (&a, &b)) in c1.iter().zip(c2.iter()).enumerate() {
                    let x = a ^ b;
                    total_hd += x.count_ones() as usize;
                    for bit in 0..8 {
                        if ((x >> bit) & 1) != 0 {
                            bit_flips[byte_i * 8 + bit] += 1;
                        }
                    }
                }
            }

            let mean_frac = total_hd as f64 / (n_trials * 256) as f64;
            let mut max_z = 0.0f64;
            for &c in &bit_flips {
                let p = c as f64 / n_trials as f64;
                let z = (p - 0.5).abs() * 2.0 * (n_trials as f64).sqrt();
                if z > max_z {
                    max_z = z;
                }
            }
            if rounds >= 8 && max_z >= 5.5 {
                all_ok = false;
            }
            println!("  TK2 {label} R={rounds:2}: mean_hd={mean_frac:.5}, max|z|={max_z:6.2}");
        }
    }
    println!(
        "  TK2 cancellation summary: R>=8..36 indistinguishable={all_ok} | {}",
        if all_ok { "PASS" } else { "FAIL" }
    );
    all_ok
}

fn sim4_higher_order_integral_attack() -> bool {
    println!("\n[Sim 4] Higher-Order Integral / Square Attack (orders d=4, 8, 12, 16 full 4-nibble column; R=1..8)");
    let mut rng = XorShift64(0x147E_64A1_0004_0001);
    let mut key = [0u8; 32];
    let mut tw = [0u8; 32];
    let mut base_pt = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tw);
    rng.fill_bytes(&mut base_pt);
    let rks_full = expand_key_r(&key, 8);

    // Active nibble coordinates in column (y=0, z=0):
    // idx(x, 0, 0) = 16*x -> nibbles 0, 16, 32, 48 -> low nibbles of bytes 0, 8, 16, 24!
    let col_bytes = [0usize, 8, 16, 24];
    let mut r8_all_broken = true;

    for &(order, n_active_nibbles) in &[(4usize, 1usize), (8, 2), (12, 3), (16, 4)] {
        let count = 1usize << order;
        let mut counts_per_r = Vec::new();
        for rounds in 1..=8usize {
            let rks = &rks_full[..=rounds];
            let mut xor_acc = [0u8; 32];
            for v in 0..count {
                let mut pt = base_pt;
                for (k, &byte_idx) in col_bytes.iter().take(n_active_nibbles).enumerate() {
                    let nib = ((v >> (4 * k)) & 0x0F) as u8;
                    pt[byte_idx] = (pt[byte_idx] & 0xF0) | nib;
                }
                let ct = encrypt_block_r(rks, &tw, &pt, rounds);
                for (acc, &c) in xor_acc.iter_mut().zip(ct.iter()) {
                    *acc ^= c;
                }
            }
            let zero_nibs: usize = xor_acc
                .iter()
                .map(|&b| usize::from((b & 0x0F) == 0) + usize::from((b >> 4) == 0))
                .sum();
            counts_per_r.push((rounds, zero_nibs));
            if rounds == 8 && zero_nibs >= 16 {
                r8_all_broken = false;
            }
        }
        println!("  Integral order d={order:2} ({count:5} PTs, {n_active_nibbles} col nibs): zero-sum nibs R1..R8 = {counts_per_r:?}");
    }
    println!(
        "  Higher-order integral summary: all orders d<=16 vanish by R<=8 (margin >=28 rounds to R=36) | {}",
        if r8_all_broken { "PASS" } else { "FAIL" }
    );
    r8_all_broken
}

fn sim5_wide256_stprp_cca_attacks() -> bool {
    println!("\n[Sim 5] Offensive Aether-Wide-256 STPRP Chosen-Ciphertext, Tweak-Ambiguity & Splice Attacks");
    let mut rng = XorShift64(0x571D_EC0A_0005_0001);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let wide = AetherWide256::new(&key);

    // 5a: Adaptive CCA head/tail differential distinguisher (16,384 queries on 512 B sectors)
    let n_q = 16_384usize;
    let mut head_flip_on_tail_chg = [0usize; 256];
    let mut tail0_flip_on_head_chg = [0usize; 256];
    let mut dec_tail0_flip_on_ct_head_chg = [0usize; 256];
    let mut cross_pass_matches = 0usize;

    let mut tw = [0u8; 32];
    rng.fill_bytes(&mut tw);

    for _ in 0..n_q {
        let mut pt = [0u8; 512];
        rng.fill_bytes(&mut pt);
        let ct = wide.encrypt(&tw, &pt).unwrap();

        // Flip 1 bit in tail -> check head diffusion
        let mut pt_t = pt;
        pt_t[511] ^= 0x01;
        let ct_t = wide.encrypt(&tw, &pt_t).unwrap();
        for bit in 0..256 {
            if (((ct[bit / 8] ^ ct_t[bit / 8]) >> (bit % 8)) & 1) != 0 {
                head_flip_on_tail_chg[bit] += 1;
            }
        }

        // Flip 1 bit in head -> check tail[0..32] diffusion
        let mut pt_h = pt;
        pt_h[0] ^= 0x01;
        let ct_h = wide.encrypt(&tw, &pt_h).unwrap();
        for bit in 0..256 {
            if (((ct[32 + bit / 8] ^ ct_h[32 + bit / 8]) >> (bit % 8)) & 1) != 0 {
                tail0_flip_on_head_chg[bit] += 1;
            }
        }

        // CCA decrypt: flip 1 bit in ciphertext head -> check decrypted tail[0..32] diffusion
        let mut ct_bad = ct.clone();
        ct_bad[0] ^= 0x01;
        let dec_bad = wide.decrypt(&tw, &ct_bad).unwrap();
        for bit in 0..256 {
            if (((pt[32 + bit / 8] ^ dec_bad[32 + bit / 8]) >> (bit % 8)) & 1) != 0 {
                dec_tail0_flip_on_ct_head_chg[bit] += 1;
            }
        }

        // Cross-pass XOR correlation between (M0 ^ C0) bit 0 and (M*[0] ^ C*[0]) bit 0
        let b0 = (pt[0] ^ ct[0]) & 1;
        let b1 = (pt[32] ^ ct[32]) & 1;
        if b0 == b1 {
            cross_pass_matches += 1;
        }
    }

    let max_z_of = |counts: &[usize; 256]| -> f64 {
        counts
            .iter()
            .map(|&c| ((c as f64 / n_q as f64) - 0.5).abs() * 2.0 * (n_q as f64).sqrt())
            .fold(0.0f64, f64::max)
    };
    let z_tail_to_head = max_z_of(&head_flip_on_tail_chg);
    let z_head_to_tail = max_z_of(&tail0_flip_on_head_chg);
    let z_cca_head_to_tail = max_z_of(&dec_tail0_flip_on_ct_head_chg);
    let z_cross_pass =
        ((cross_pass_matches as f64 / n_q as f64) - 0.5).abs() * 2.0 * (n_q as f64).sqrt();

    // 5b: Tweak-length / zero-padding ambiguity probe (including len=32 empty tail!)
    let mut tweak_collisions = 0usize;
    let mut min_tweak_hd = 1.0f64;
    for &msg_len in &[32usize, 33, 64, 512] {
        let mut msg = vec![0u8; msg_len];
        rng.fill_bytes(&mut msg);
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        let mut prev_ct: Option<Vec<u8>> = None;
        for tlen in 0..=32usize {
            let zero_tw = vec![0u8; tlen];
            let ct = wide.encrypt(&zero_tw, &msg).unwrap();
            if !seen.insert(ct.clone()) {
                tweak_collisions += 1;
            }
            if let Some(prev) = &prev_ct {
                let hd: usize = prev
                    .iter()
                    .zip(ct.iter())
                    .map(|(a, b)| (a ^ b).count_ones() as usize)
                    .sum();
                let frac = hd as f64 / (msg_len * 8) as f64;
                if frac < min_tweak_hd {
                    min_tweak_hd = frac;
                }
            }
            prev_ct = Some(ct);
        }
    }

    // 5c: Block-swap and sector-splice attack across 1,024 4 KiB sectors
    let mut preserved_blocks = 0usize;
    for _ in 0..1024usize {
        let mut sec_a = vec![0u8; 4096];
        let mut sec_b = vec![0u8; 4096];
        rng.fill_bytes(&mut sec_a);
        rng.fill_bytes(&mut sec_b);
        let ct_a = wide.encrypt(&tw, &sec_a).unwrap();
        let ct_b = wide.encrypt(&tw, &sec_b).unwrap();

        // Splice second half of ct_b onto ct_a
        let mut spliced = ct_a.clone();
        spliced[2048..].copy_from_slice(&ct_b[2048..]);
        let dec = wide.decrypt(&tw, &spliced).unwrap();
        for blk in 0..128usize {
            let off = blk * 32;
            if dec[off..off + 32] == sec_a[off..off + 32]
                || dec[off..off + 32] == sec_b[off..off + 32]
            {
                preserved_blocks += 1;
            }
        }
    }

    let ok = z_tail_to_head < 5.5
        && z_head_to_tail < 5.5
        && z_cca_head_to_tail < 5.5
        && z_cross_pass < 5.0
        && tweak_collisions == 0
        && min_tweak_hd > 0.30
        && preserved_blocks == 0;

    println!(
        "  Wide-256 CCA z-scores: tail->head={z_tail_to_head:.2}, head->tail={z_head_to_tail:.2}, CCA_dec={z_cca_head_to_tail:.2}, cross_pass={z_cross_pass:.2}"
    );
    println!(
        "  Wide-256 tweak ambiguity (len=32..512, tlen=0..32): collisions={tweak_collisions}, min_hd={min_tweak_hd:.4}"
    );
    println!(
        "  Wide-256 splice/swap forgery (1,024 x 4 KiB sectors): preserved_32B_blocks={preserved_blocks} | {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn sim6_siv_and_streaming_mode_attacks() -> bool {
    println!("\n[Sim 6] Offensive Aether-SIV-256 & Streaming Tree-Malleability, Nonce-Misuse & Key-Commitment Attacks");
    let mut rng = XorShift64(0x51F0_A77A_0006_0001);
    let mut key = [0u8; 32];
    let mut fixed_nonce = [0u8; 16];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut fixed_nonce);
    let siv = AetherSiv256::new(&key);

    // 6a: TDM tree structural malleability, 0x80 padding boundary shifts & internal node substitution
    let mut tree_tags: HashSet<[u8; 32]> = HashSet::new();
    let mut seen_inputs: HashSet<(Vec<u8>, Vec<u8>)> = HashSet::new();
    let mut tree_collisions = 0usize;
    let mut base_payload = vec![0x41u8; 576];
    rng.fill_bytes(&mut base_payload);
    // Test leaf-boundary splits across n_leaves = 1..9 and 0x80 injection (deduplicated inputs)
    for total in [0usize, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 320, 512, 575] {
        for split in [0usize, total / 2, total] {
            let ad = &base_payload[..split];
            let pt = &base_payload[split..total];
            if seen_inputs.insert((ad.to_vec(), pt.to_vec())) {
                let (_, tag) = siv.encrypt(&fixed_nonce, ad, pt).unwrap();
                if !tree_tags.insert(tag) {
                    tree_collisions += 1;
                }
            }
            // Append literal 0x80 byte to PT and ensure distinct tag
            let mut pt_pad = pt.to_vec();
            pt_pad.push(0x80);
            if seen_inputs.insert((ad.to_vec(), pt_pad.clone())) {
                let (_, tag2) = siv.encrypt(&fixed_nonce, ad, &pt_pad).unwrap();
                if !tree_tags.insert(tag2) {
                    tree_collisions += 1;
                }
            }
        }
    }
    // Internal TDM leaf/node substitution attack: compute real leaf digest and try reusing it as payload
    let master_rks = scalar::expand_key(&key);
    let mut dom_tw = [0u8; 32];
    let mut dom_dc = [0u8; 32];
    dom_tw[0..2].copy_from_slice(&1u16.to_le_bytes());
    dom_dc[0..2].copy_from_slice(&0xA501u16.to_le_bytes());
    let leaf_raw = scalar::tdm_compress_1x(&master_rks, &dom_tw, &dom_dc);
    let leaf_rks = scalar::expand_key(&leaf_raw);
    let blk0: [u8; 32] = base_payload[0..32].try_into().unwrap();
    let blk1: [u8; 32] = base_payload[32..64].try_into().unwrap();
    let leaf0 = scalar::tdm_compress_1x(&leaf_rks, &blk0, &blk1);
    let mut forged_two_leaf = Vec::with_capacity(64);
    forged_two_leaf.extend_from_slice(&leaf0);
    forged_two_leaf.extend_from_slice(&leaf0);
    for (ad_f, pt_f) in [
        (&[][..], &leaf0[..]),
        (&leaf0[..], &[][..]),
        (&[][..], &forged_two_leaf[..]),
        (&leaf0[..], &leaf0[..]),
    ] {
        if seen_inputs.insert((ad_f.to_vec(), pt_f.to_vec())) {
            let (_, tag_f) = siv.encrypt(&fixed_nonce, ad_f, pt_f).unwrap();
            if !tree_tags.insert(tag_f) {
                tree_collisions += 1;
            }
        }
    }

    // 6b: Massive Nonce-Misuse Attack (16,384 distinct 128B messages under identical nonce & AD)
    let n_misuse = 16_384usize;
    let fixed_ad = b"fixed-nonce-misuse-ad";
    let mut misuse_tags: HashSet<[u8; 32]> = HashSet::new();
    let mut misuse_collisions = 0usize;
    let mut prev_ct: Option<Vec<u8>> = None;
    let mut xor_hd_sum = 0usize;
    let mut xor_pairs = 0usize;
    let mut base_msg = [0u8; 128];
    rng.fill_bytes(&mut base_msg);

    for i in 0..n_misuse {
        let mut msg = base_msg;
        // Toggle bits so adjacent messages differ by minimal Hamming distance
        let g = (i ^ (i >> 1)) as u64; // Gray code: adjacent messages differ by EXACTLY 1 bit!
        msg[0..8].copy_from_slice(&g.to_le_bytes());
        let (ct, tag) = siv.encrypt(&fixed_nonce, fixed_ad, &msg).unwrap();
        if !misuse_tags.insert(tag) {
            misuse_collisions += 1;
        }
        if let Some(prev) = &prev_ct {
            let hd: usize = prev
                .iter()
                .zip(ct.iter())
                .map(|(a, b)| (a ^ b).count_ones() as usize)
                .sum();
            xor_hd_sum += hd;
            xor_pairs += 1;
        }
        prev_ct = Some(ct);
    }
    let misuse_xor_frac = xor_hd_sum as f64 / (xor_pairs * 128 * 8) as f64;

    // 6c: Multi-Key Commitment (CMT-4 / Invisible Salamanders) empirical probe: 16,384 alt keys
    let (valid_ct, valid_tag) = siv.encrypt(&fixed_nonce, fixed_ad, &base_msg).unwrap();
    let mut false_accepts = 0usize;
    for i in 0..16_384usize {
        let mut alt_key = key;
        if i < 256 {
            alt_key[i / 8] ^= 1u8 << (i % 8);
        } else {
            rng.fill_bytes(&mut alt_key);
            if alt_key == key {
                alt_key[0] ^= 0xFF;
            }
        }
        let alt_siv = AetherSiv256::new(&alt_key);
        if alt_siv
            .decrypt(&fixed_nonce, fixed_ad, &valid_ct, &valid_tag)
            .is_ok()
        {
            false_accepts += 1;
        }
    }

    // 6d: Streaming AEAD prefix-reuse divergence + stream_ad == prev_tag confusion attack
    let mut stream_ok = true;
    let mut e1 = AetherSivStreamEncryptor::new(&key, &fixed_nonce, b"stream-ad").unwrap();
    let mut e2 = AetherSivStreamEncryptor::new(&key, &fixed_nonce, b"stream-ad").unwrap();
    let (c0_a, t0_a) = e1.encrypt_chunk(b"shared-prefix-chunk-0", false).unwrap();
    let (c0_b, t0_b) = e2.encrypt_chunk(b"shared-prefix-chunk-0", false).unwrap();
    assert_eq!((c0_a, t0_a), (c0_b, t0_b)); // Expected deterministic MRAE prefix equality
    let _ = e1.encrypt_chunk(b"diverge-A", false).unwrap();
    let _ = e2.encrypt_chunk(b"diverge-B", false).unwrap();
    let shared_chunk2 = [0x5Au8; 256];
    let (c2_a, t2_a) = e1.encrypt_chunk(&shared_chunk2, true).unwrap();
    let (c2_b, t2_b) = e2.encrypt_chunk(&shared_chunk2, true).unwrap();
    let hd_c2: usize = c2_a
        .iter()
        .zip(c2_b.iter())
        .map(|(a, b)| (a ^ b).count_ones() as usize)
        .sum();
    let c2_frac = hd_c2 as f64 / (256.0 * 8.0);
    if t2_a == t2_b || !(0.42..=0.58).contains(&c2_frac) {
        stream_ok = false;
    }

    // Try passing t0_a as stream_ad on a fresh stream decryptor to forge chunk 1 as chunk 0
    let mut stream_confusion_accepts = 0usize;
    for _ in 0..1024usize {
        let mut bn = [0u8; 16];
        rng.fill_bytes(&mut bn);
        let mut se = AetherSivStreamEncryptor::new(&key, &bn, b"ad0").unwrap();
        let (_, t0) = se.encrypt_chunk(b"first", false).unwrap();
        let (c1, t1) = se.encrypt_chunk(b"second", true).unwrap();

        let mut sd = AetherSivStreamDecryptor::new(&key, &bn, &t0).unwrap();
        if sd.decrypt_chunk(&c1, &t1, true) != Err(Error::AuthFailed) {
            stream_confusion_accepts += 1;
        }
    }
    if stream_confusion_accepts != 0 {
        stream_ok = false;
    }

    let ok = tree_collisions == 0
        && misuse_collisions == 0
        && (0.495..=0.505).contains(&misuse_xor_frac)
        && false_accepts == 0
        && stream_ok;

    println!(
        "  SIV tree malleability/padding splits: collisions={tree_collisions}"
    );
    println!(
        "  SIV nonce-misuse (16,384 Gray-code 1-bit pairs): tag_collisions={misuse_collisions}, ct_xor_hd={misuse_xor_frac:.5}"
    );
    println!(
        "  SIV key-commitment (16,384 alt keys): false_accepts={false_accepts}"
    );
    println!(
        "  Streaming prefix-divergence c2_hd={c2_frac:.4}, stream_ad==prev_tag confusion accepts={stream_confusion_accepts} | {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn main() {
    println!("=== Aether-256 v0.5 Red-Team Offensive Cryptanalysis & Mode-Breaking Suite (Rust) ===");
    verify_variable_round_engine();

    let mut all_ok = true;
    all_ok &= sim1_boomerang_quartet_attack();
    all_ok &= sim2_differential_key_recovery_attack();
    all_ok &= sim3_tk2_cancellation_attack();
    all_ok &= sim4_higher_order_integral_attack();
    all_ok &= sim5_wide256_stprp_cca_attacks();
    all_ok &= sim6_siv_and_streaming_mode_attacks();

    println!();
    if all_ok {
        println!("REDTEAM_AUDIT_RUST: ALL SIMULATIONS PASSED.");
    } else {
        println!("REDTEAM_AUDIT_RUST: ANOMALY OR BREAK DETECTED.");
        std::process::exit(1);
    }
}
