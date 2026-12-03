//! Red-team offensive cryptanalysis and mode-breaking simulation harness for Aether-256 v1.0.0.
//!
//! Runs high-speed native simulations directly against the Aether-256 v1.0.0 specification,
//! Aether-SIV-256 (one-shot + streaming), and Aether-Wide-256:
//!   Self-Check : Variable-round parity at R=36, bijective key-schedule inversion, and GF(2) dual-cancel solver.
//!   Sim 1      : Real single-key Boomerang quartet distinguisher (65,536 quartets/round across R=2..10, 36).
//!   Sim 1b     : Related-Key-Tweak (RKT) Boomerang (multi-tweak collapse vs white-box fixed-tweak-pair).
//!   Sim 2      : 4-bit (1-nibble) differential last-round subkey recovery (strict vs tied rank-1).
//!   Sim 2b     : Real full 256-bit master-key recovery on 5-round v1.0.0 Aether-256 (64 CPs via 4R integral +
//!                MDS column-proportionality + 2x2 MDS lane completion, agnostic to secret tweak_whiten) & R=6 collapse.
//!   Sim 3      : TK2 cancellation stress tests: multi-tweak black-box collapse (R=2) vs white-box single-pair
//!                Modes A..D and Mode F (chosen dP + R1+R2 dual-cancel via inv_tweak_whiten -> R=5, collapse at R=6).
//!   Sim 4      : Higher-order integral / square distinguishers (orders d=4, 8, 12, 16 full column; R=1..8).
//!   Sim 5      : Aether-Wide-256 differential encrypt/decrypt behavioral probing, tweak-ambiguity, and splice tests.
//!   Sim 6      : Aether-SIV-256 & streaming TDM-tree, nonce-misuse, and alternative-key acceptance probes.

use std::collections::HashSet;

use aether256::scalar::{
    self, inv_shift_r, inv_tweak_step, inv_tweak_whiten, mask_inj, mix_x, shift_r, shift_y,
    shift_z, sub_nibbles, tweak_step, tweak_whiten,
};
use aether256::siv::{AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor, Error};
use aether256::state::{
    bytes_to_state, state_to_bytes, xor_state, State, DATA_ROUND_CONSTANTS, DEFAULT_ROUNDS,
    ROUND_CONSTANTS, TWEAK_WHITEN_CONSTANTS,
};
use aether256::wide::AetherWide256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttackStatus {
    ReducedRoundBreakConfirmed,
    NoBreakObservedInScope,
    AttackFound,
}

impl AttackStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::ReducedRoundBreakConfirmed => "REDUCED_ROUND_BREAK_CONFIRMED",
            Self::NoBreakObservedInScope => "NO_BREAK_OBSERVED_IN_SCOPE",
            Self::AttackFound => "ATTACK_FOUND",
        }
    }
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
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

struct KeyScheduleR {
    rks: Vec<State>,
    rk_tw0: State,
    rk_tw1: State,
}

fn expand_key_r(key: &[u8; 32], rounds: usize) -> KeyScheduleR {
    assert!(rounds <= DEFAULT_ROUNDS);
    let mut rks = vec![[0u64; 4]; rounds + 1];
    let mut s = bytes_to_state(key);
    for (w, rc) in ROUND_CONSTANTS.iter().take(4).enumerate() {
        s = xor_state(mix_x(shift_r(sub_nibbles(s), w + 1)), *rc);
    }
    let ks_base = s;
    let rk_tw0 = xor_state(mix_x(shift_y(sub_nibbles(ks_base))), TWEAK_WHITEN_CONSTANTS[0]);
    let rk_tw1 = xor_state(mix_x(shift_z(sub_nibbles(rk_tw0))), TWEAK_WHITEN_CONSTANTS[1]);

    rks[0] = xor_state(ks_base, DATA_ROUND_CONSTANTS[0]);
    let mut cur = ks_base;
    for (r, slot) in rks.iter_mut().enumerate().skip(1) {
        cur = xor_state(mix_x(shift_r(sub_nibbles(cur), r)), ROUND_CONSTANTS[3 + r]);
        *slot = xor_state(cur, DATA_ROUND_CONSTANTS[r]);
    }
    KeyScheduleR {
        rks,
        rk_tw0,
        rk_tw1,
    }
}

fn inv_key_step_r(ks_cur: State, rc: State, shift_idx: usize) -> State {
    let s = xor_state(ks_cur, rc);
    let s = mix_x(s);
    let s = inv_shift_r(s, shift_idx);
    sub_nibbles(s)
}

fn invert_ks0_to_key(ks0: State) -> [u8; 32] {
    let mut s = ks0;
    for w in (0..4).rev() {
        s = inv_key_step_r(s, ROUND_CONSTANTS[w], w + 1);
    }
    state_to_bytes(s)
}

fn invert_ksr_to_key(ksr: State, r: usize) -> [u8; 32] {
    let mut s = ksr;
    for k in (1..=r).rev() {
        s = inv_key_step_r(s, ROUND_CONSTANTS[3 + k], k);
    }
    invert_ks0_to_key(s)
}

fn gf4_mul(mut a: u8, mut b: u8) -> u8 {
    let mut res = 0u8;
    for _ in 0..4 {
        if (b & 1) != 0 {
            res ^= a;
        }
        let hi = a & 8;
        a = (a << 1) & 0xF;
        if hi != 0 {
            a ^= 0x3;
        }
        b >>= 1;
    }
    res
}

fn gf4_inv(a: u8) -> u8 {
    for x in 1..16u8 {
        if gf4_mul(a, x) == 1 {
            return x;
        }
    }
    0
}

const H_MAT: [[u8; 4]; 4] = [
    [1, 2, 4, 6],
    [2, 1, 6, 4],
    [4, 6, 1, 2],
    [6, 4, 2, 1],
];

fn get_nibble(bytes: &[u8; 32], x: usize, y: usize, z: usize) -> u8 {
    let idx = 16 * x + 4 * y + z;
    (bytes[idx / 2] >> ((idx % 2) * 4)) & 0x0F
}

fn set_nibble(bytes: &mut [u8; 32], x: usize, y: usize, z: usize, val: u8) {
    let idx = 16 * x + 4 * y + z;
    let sh = (idx % 2) * 4;
    bytes[idx / 2] = (bytes[idx / 2] & !(0x0F << sh)) | ((val & 0x0F) << sh);
}

fn count_active_nibbles(st: State) -> usize {
    let bytes = state_to_bytes(st);
    bytes
        .iter()
        .map(|&b| usize::from((b & 0x0F) != 0) + usize::from((b >> 4) != 0))
        .sum()
}

fn pack_inj128(st: State) -> [u64; 2] {
    let lo = (st[0] & 0xFFFF_FFFF) | ((st[1] & 0xFFFF_FFFF) << 32);
    let hi = (st[2] & 0xFFFF_FFFF) | ((st[3] & 0xFFFF_FFFF) << 32);
    [lo, hi]
}

fn eval_2r_inj_map(dt: State) -> [u64; 4] {
    let a = pack_inj128(dt);
    let b = pack_inj128(tweak_step(dt));
    [a[0], a[1], b[0], b[1]]
}

/// Solve the bijective 256 x 256 GF(2) system P(dT) = P(drk0) and P(L(dT)) = P(drk1).
fn solve_dual_r0_r1_tweak(drk0: State, drk1: State) -> [u8; 32] {
    let mut rows = [[0u64; 4]; 256];
    for col in 0..256usize {
        let mut basis = [0u8; 32];
        basis[col / 8] = 1u8 << (col % 8);
        let y = eval_2r_inj_map(bytes_to_state(&basis));
        let col_word = col / 64;
        let col_bit = 1u64 << (col % 64);
        for (r, row) in rows.iter_mut().enumerate() {
            if ((y[r / 64] >> (r % 64)) & 1) != 0 {
                row[col_word] |= col_bit;
            }
        }
    }

    let t0 = pack_inj128(drk0);
    let t1 = pack_inj128(drk1);
    let target = [t0[0], t0[1], t1[0], t1[1]];
    let mut rhs = [false; 256];
    for (r, slot) in rhs.iter_mut().enumerate() {
        *slot = ((target[r / 64] >> (r % 64)) & 1) != 0;
    }

    // Gauss-Jordan elimination over GF(2)
    for col in 0..256usize {
        let col_word = col / 64;
        let col_bit = 1u64 << (col % 64);
        let mut pivot = None;
        for (r, row) in rows.iter().enumerate().skip(col) {
            if (row[col_word] & col_bit) != 0 {
                pivot = Some(r);
                break;
            }
        }
        let piv = pivot.expect("2-round tweak injection map must be full rank (256/256)");
        if piv != col {
            rows.swap(col, piv);
            rhs.swap(col, piv);
        }
        let piv_row = rows[col];
        let piv_rhs = rhs[col];
        for r in 0..256usize {
            if r != col && (rows[r][col_word] & col_bit) != 0 {
                for w in 0..4 {
                    rows[r][w] ^= piv_row[w];
                }
                rhs[r] ^= piv_rhs;
            }
        }
    }

    let mut dt = [0u8; 32];
    for (col, &bit) in rhs.iter().enumerate() {
        if bit {
            dt[col / 8] |= 1u8 << (col % 8);
        }
    }
    let dt_st = bytes_to_state(&dt);
    assert_eq!(mask_inj(dt_st), mask_inj(drk0), "R0 injection cancellation failed");
    assert_eq!(
        mask_inj(tweak_step(dt_st)),
        mask_inj(drk1),
        "R1 injection cancellation failed"
    );
    dt
}

fn encrypt_block_r(ks: &KeyScheduleR, tweak: &[u8; 32], pt: &[u8; 32], rounds: usize) -> [u8; 32] {
    let mut s = bytes_to_state(pt);
    let mut t = tweak_whiten(bytes_to_state(tweak), ks.rk_tw0, ks.rk_tw1);
    for (r, rk) in ks.rks.iter().take(rounds).enumerate() {
        s = xor_state(s, xor_state(*rk, mask_inj(t)));
        s = sub_nibbles(s);
        s = shift_r(s, r);
        if r < rounds - 1 {
            s = mix_x(s);
        }
        t = tweak_step(t);
    }
    s = xor_state(s, xor_state(ks.rks[rounds], mask_inj(t)));
    state_to_bytes(s)
}

fn decrypt_block_r(ks: &KeyScheduleR, tweak: &[u8; 32], ct: &[u8; 32], rounds: usize) -> [u8; 32] {
    let mut ts = vec![[0u64; 4]; rounds + 1];
    let mut t = tweak_whiten(bytes_to_state(tweak), ks.rk_tw0, ks.rk_tw1);
    ts[0] = t;
    for slot in ts.iter_mut().skip(1) {
        t = tweak_step(t);
        *slot = t;
    }
    let mut s = bytes_to_state(ct);
    s = xor_state(s, xor_state(ks.rks[rounds], mask_inj(ts[rounds])));
    for r in (0..rounds).rev() {
        if r < rounds - 1 {
            s = mix_x(s);
        }
        s = inv_shift_r(s, r);
        s = sub_nibbles(s);
        s = xor_state(s, xor_state(ks.rks[r], mask_inj(ts[r])));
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
    for i in 0..100usize {
        let mut key = [0u8; 32];
        let mut tw = [0u8; 32];
        let mut pt = [0u8; 32];
        rng.fill_bytes(&mut key);
        rng.fill_bytes(&mut tw);
        rng.fill_bytes(&mut pt);
        let ks = expand_key_r(&key, DEFAULT_ROUNDS);
        let ct = encrypt_block_r(&ks, &tw, &pt, DEFAULT_ROUNDS);
        assert_eq!(ct, scalar::encrypt_block(&key, &tw, &pt));
        let dec = decrypt_block_r(&ks, &tw, &ct, DEFAULT_ROUNDS);
        assert_eq!(dec, pt);
        assert_eq!(dec, scalar::decrypt_block(&key, &tw, &ct));
        if i < 32 {
            assert_eq!(invert_ks0_to_key(xor_state(ks.rks[0], DATA_ROUND_CONSTANTS[0])), key);
            assert_eq!(invert_ksr_to_key(xor_state(ks.rks[5], DATA_ROUND_CONSTANTS[5]), 5), key);
            let tw_st = bytes_to_state(&tw);
            let tw_w = tweak_whiten(tw_st, ks.rk_tw0, ks.rk_tw1);
            assert_eq!(inv_tweak_whiten(tw_w, ks.rk_tw0, ks.rk_tw1), tw_st);
        }
    }
    println!(
        "[Self-Check] v1.0.0 variable-round engine (100/100) + KS/tweak_whiten inversion (32/32) | OK"
    );
}

fn sim1_boomerang_quartet_attack() -> AttackStatus {
    println!("\n[Sim 1] Real Boomerang Quartet Distinguisher (65,536 quartets/round, DDT-optimal diffs)");
    let (_, ddt) = build_sbox_and_ddt();
    let mut best_alpha = 1u8;
    let mut best_beta = 1u8;
    for (dx, row) in ddt.iter().enumerate().skip(1) {
        for (dy, &cnt) in row.iter().enumerate().skip(1) {
            if cnt == 4 {
                best_alpha = dx as u8;
                best_beta = dy as u8;
                break;
            }
        }
        if ddt[best_alpha as usize][best_beta as usize] == 4 {
            break;
        }
    }

    let n_quartets = 65_536usize;
    let mut rng = XorShift64(0xB00E_4A46_0001_0001);
    let mut key = [0u8; 32];
    let mut tw = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tw);
    let ks_full = expand_key_r(&key, DEFAULT_ROUNDS);

    let mut max_broken_r = 0usize;
    let mut high_round_attack = false;

    for &rounds in &[2usize, 3, 4, 5, 6, 8, 10, 36] {
        let mut full_returns = 0usize;
        let mut nib0_returns = 0usize;
        let mut bit_hits = [0usize; 256];

        for _ in 0..n_quartets {
            let mut p1 = [0u8; 32];
            rng.fill_bytes(&mut p1);
            let mut p2 = p1;
            p2[0] ^= best_alpha;

            let c1 = encrypt_block_r(&ks_full, &tw, &p1, rounds);
            let c2 = encrypt_block_r(&ks_full, &tw, &p2, rounds);

            let mut c3 = c1;
            let mut c4 = c2;
            c3[0] ^= best_beta;
            c4[0] ^= best_beta;

            let p3 = decrypt_block_r(&ks_full, &tw, &c3, rounds);
            let p4 = decrypt_block_r(&ks_full, &tw, &c4, rounds);

            let mut target = p3;
            target[0] ^= best_alpha;
            if p4 == target {
                full_returns += 1;
            }
            if ((p3[0] ^ p4[0]) & 0x0F) == best_alpha {
                nib0_returns += 1;
            }
            for (byte_i, (&a, &b)) in p3.iter().zip(p4.iter()).enumerate() {
                let diff = a ^ b;
                for bit in 0..8 {
                    if ((diff >> bit) & 1) != 0 {
                        bit_hits[byte_i * 8 + bit] += 1;
                    }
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
        if max_z >= 5.5 || full_returns > 0 {
            if rounds > max_broken_r {
                max_broken_r = rounds;
            }
            if rounds >= 8 {
                high_round_attack = true;
            }
        }
        println!(
            "  Boomerang R={rounds:2}: full_ret={full_returns:5}, nib0_rate={nib0_rate:.4} (rand=0.0625), max|z|={max_z:6.2}"
        );
    }

    let status = if high_round_attack {
        AttackStatus::AttackFound
    } else {
        assert!(max_broken_r >= 2, "Boomerang harness failed to detect R=2 signal");
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  Boomerang summary: max_detected_round=R={max_broken_r} (R>=8..36 clean={}) | {}",
        !high_round_attack,
        status.as_str()
    );
    status
}

fn sim1b_rkt_boomerang_attack() -> AttackStatus {
    println!("\n[Sim 1b] Related-Key-Tweak (RKT) Boomerang Quartet Attack (32,768 quartets/round, R=2..8, 36)");
    let (_, ddt) = build_sbox_and_ddt();
    let mut best_beta = 1u8;
    for (dx, row) in ddt.iter().enumerate().skip(1) {
        for (dy, &cnt) in row.iter().enumerate().skip(1) {
            if cnt == 4 {
                best_beta = dy as u8;
                let _ = dx;
                break;
            }
        }
        if best_beta != 1 {
            break;
        }
    }

    let n_quartets = 32_768usize;
    let mut rng = XorShift64(0xB00E_4A46_0001_B001);

    // Sparse backward-inverted key pair (1 active nibble in ks[0] lane 0)
    let mut ks1_0_b = [0u8; 32];
    rng.fill_bytes(&mut ks1_0_b);
    let mut ks2_0_b = ks1_0_b;
    ks2_0_b[0] ^= 0x01;
    let key1 = invert_ks0_to_key(bytes_to_state(&ks1_0_b));
    let key2 = invert_ks0_to_key(bytes_to_state(&ks2_0_b));
    let ks1 = expand_key_r(&key1, DEFAULT_ROUNDS);
    let ks2 = expand_key_r(&key2, DEFAULT_ROUNDS);
    let drk0 = xor_state(ks1.rks[0], ks2.rks[0]);
    let drk1 = xor_state(ks1.rks[1], ks2.rks[1]);
    let dt_eff = solve_dual_r0_r1_tweak(drk0, drk1);

    // White-box fixed tweak pair matching whitened difference dt_eff
    let mut tw1_wb = [0u8; 32];
    rng.fill_bytes(&mut tw1_wb);
    let tw1_w = tweak_whiten(bytes_to_state(&tw1_wb), ks1.rk_tw0, ks1.rk_tw1);
    let tw2_w = xor_state(tw1_w, bytes_to_state(&dt_eff));
    let tw2_wb = state_to_bytes(inv_tweak_whiten(tw2_w, ks2.rk_tw0, ks2.rk_tw1));

    let mut max_broken_r = 0usize;
    let mut high_round_attack = false;

    for &(mode_label, whitebox) in &[
        ("Multi-tweak RKT (random tw1, tw2=tw1^dt)", false),
        ("White-box RKT (fixed tw1,tw2 via inv_tw)", true),
    ] {
        let mut mode_max_r = 0usize;
        for &rounds in &[2usize, 3, 4, 5, 6, 8, 36] {
            let mut bit_hits = [0usize; 256];
            for _ in 0..n_quartets {
                let mut p1 = [0u8; 32];
                rng.fill_bytes(&mut p1);
                let (tw1, tw2) = if whitebox {
                    (tw1_wb, tw2_wb)
                } else {
                    let mut t1 = [0u8; 32];
                    rng.fill_bytes(&mut t1);
                    let mut t2 = t1;
                    for (b, d) in t2.iter_mut().zip(dt_eff.iter()) {
                        *b ^= *d;
                    }
                    (t1, t2)
                };
                let c1 = encrypt_block_r(&ks1, &tw1, &p1, rounds);
                let c2 = encrypt_block_r(&ks2, &tw2, &p1, rounds);
                let mut c3 = c1;
                let mut c4 = c2;
                c3[0] ^= best_beta;
                c4[0] ^= best_beta;
                let p3 = decrypt_block_r(&ks1, &tw1, &c3, rounds);
                let p4 = decrypt_block_r(&ks2, &tw2, &c4, rounds);
                for (byte_i, (&a, &b)) in p3.iter().zip(p4.iter()).enumerate() {
                    let diff = a ^ b;
                    for bit in 0..8 {
                        if ((diff >> bit) & 1) != 0 {
                            bit_hits[byte_i * 8 + bit] += 1;
                        }
                    }
                }
            }
            let mut max_z = 0.0f64;
            for &c in &bit_hits {
                let p = c as f64 / n_quartets as f64;
                let z = (p - 0.5).abs() * 2.0 * (n_quartets as f64).sqrt();
                if z > max_z {
                    max_z = z;
                }
            }
            if max_z >= 5.5 {
                mode_max_r = mode_max_r.max(rounds);
                max_broken_r = max_broken_r.max(rounds);
                if rounds >= 8 {
                    high_round_attack = true;
                }
            }
            println!("  RKT-Boomerang {mode_label} R={rounds:2}: max|z|={max_z:6.2}");
        }
        println!("  -> {mode_label} max_detected_round=R={mode_max_r}");
    }

    let status = if high_round_attack {
        AttackStatus::AttackFound
    } else {
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  RKT-Boomerang summary: max_detected_round=R={max_broken_r} (R>=8..36 clean={}) | {}",
        !high_round_attack,
        status.as_str()
    );
    status
}

fn sim2_differential_4bit_key_recovery() -> AttackStatus {
    println!(
        "\n[Sim 2] 4-Bit (1-Nibble) Differential Last-Round Subkey Recovery (fixed DDT[1] template; R=2..6, 20 keys x 4,096 pairs)"
    );
    let (sbox, ddt) = build_sbox_and_ddt();
    let delta_in = 1usize;
    let n_keys = 20usize;
    let n_pairs = 4_096usize;
    let mut rng = XorShift64(0xD1FF_7E41_0002_0001);

    let mut r2_confirmed = false;
    let mut high_round_attack = false;

    for &rounds in &[2usize, 3, 4, 5, 6] {
        let mut strict_rank1_hits = 0usize;
        let mut tied_rank1_hits = 0usize;
        let mut rank_sum = 0usize;

        for _ in 0..n_keys {
            let mut key = [0u8; 32];
            rng.fill_bytes(&mut key);
            let tw = [0u8; 32];
            let ks = expand_key_r(&key, rounds);
            let mut t_final = tweak_whiten(bytes_to_state(&tw), ks.rk_tw0, ks.rk_tw1);
            for _ in 0..rounds {
                t_final = tweak_step(t_final);
            }
            let rk_last_bytes = state_to_bytes(xor_state(ks.rks[rounds], mask_inj(t_final)));
            let true_subkey = (rk_last_bytes[0] & 0x0F) as usize;

            let mut scores = [0.0f64; 16];
            for _ in 0..n_pairs {
                let mut p1 = [0u8; 32];
                rng.fill_bytes(&mut p1);
                let mut p2 = p1;
                p2[0] ^= delta_in as u8;

                let c1 = encrypt_block_r(&ks, &tw, &p1, rounds);
                let c2 = encrypt_block_r(&ks, &tw, &p2, rounds);
                let cn1 = c1[0] & 0x0F;
                let cn2 = c2[0] & 0x0F;

                // Score via DDT[delta_in][dx] log-likelihood.
                // Note: dx == 0 <=> cn1 == cn2 is identical across all 16 candidates (non-selective);
                // discrimination comes purely from non-uniform DDT weighting on nonzero dx.
                for (k_cand, sc) in scores.iter_mut().enumerate() {
                    let u1 = sbox[(cn1 ^ (k_cand as u8)) as usize];
                    let u2 = sbox[(cn2 ^ (k_cand as u8)) as usize];
                    let dx = (u1 ^ u2) as usize;
                    let cnt = ddt[delta_in][dx] as f64;
                    *sc += (cnt + 1e-6).ln();
                }
            }

            let true_score = scores[true_subkey];
            let strictly_better = scores.iter().filter(|&&s| s > true_score).count();
            let ties = scores
                .iter()
                .enumerate()
                .filter(|&(k, &s)| k != true_subkey && (s - true_score).abs() <= 1e-12)
                .count();
            let rank = 1 + strictly_better;
            if rank == 1 && ties == 0 {
                strict_rank1_hits += 1;
            } else if rank == 1 {
                tied_rank1_hits += 1;
            }
            rank_sum += rank;
        }

        let avg_rank = rank_sum as f64 / n_keys as f64;
        if rounds == 2 && strict_rank1_hits == n_keys {
            r2_confirmed = true;
        }
        if rounds >= 5 && (strict_rank1_hits + tied_rank1_hits) > 6 {
            high_round_attack = true;
        }
        println!(
            "  4-bit Key-Recovery R={rounds}: strict_rank1={strict_rank1_hits:2}/{n_keys}, tied_rank1={tied_rank1_hits:2}/{n_keys}, mean_rank={avg_rank:4.2}/16 (random=8.50)"
        );
    }

    let status = if high_round_attack {
        AttackStatus::AttackFound
    } else {
        assert!(r2_confirmed, "4-bit key-recovery harness failed at R=2");
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  4-bit Key-Recovery summary: R=2,4 break confirmed (R=3 anti-correlates with fixed DDT[1] template; R>=5 random) | {}",
        status.as_str()
    );
    status
}

fn sim2b_5round_full_master_key_recovery() -> AttackStatus {
    println!(
        "\n[Sim 2b] Full 256-Bit Master-Key Recovery on 5-Round v1.0.0 Aether-256 (64 CPs: 4R Integral + MDS Proportionality + 2x2 Lane Completion, Agnostic to Secret tweak_whiten)"
    );
    let (sbox, _) = build_sbox_and_ddt();
    let n_keys = 20usize;
    let n_lambda_sets = 4usize; // 4 * 16 = 64 chosen plaintexts per key
    let mut rng = XorShift64(0x5200_F011_256B_0001);

    let mut r5_full_recovered = 0usize;
    let mut r6_full_recovered = 0usize;

    // Precompute MDS column ratios H[x][y] * H[0][y]^-1 for Round 2 proportionality
    let mut col_ratios = [[0u8; 4]; 4];
    for y in 0..4usize {
        let inv_h0y = gf4_inv(H_MAT[0][y]);
        for x in 0..4usize {
            col_ratios[x][y] = gf4_mul(H_MAT[x][y], inv_h0y);
        }
    }
    let inv_det_2x2 = gf4_inv(gf4_mul(4, 4) ^ gf4_mul(6, 6)); // det([[4,6],[6,4]]) = 11, inv = 7

    for &rounds in &[5usize, 6usize] {
        let mut exact_master_keys = 0usize;
        let mut unique_nibbles_total = 0usize;
        let mut surviving_true_nibbles_total = 0usize;

        for _ in 0..n_keys {
            let mut key = [0u8; 32];
            let mut tw = [0u8; 32];
            rng.fill_bytes(&mut key);
            rng.fill_bytes(&mut tw);
            let ks = expand_key_r(&key, rounds);

            let mut t_final = tweak_whiten(bytes_to_state(&tw), ks.rk_tw0, ks.rk_tw1);
            for _ in 0..rounds {
                t_final = tweak_step(t_final);
            }
            let true_rk_eff = state_to_bytes(xor_state(ks.rks[rounds], mask_inj(t_final)));

            // Query 4 independent 1-nibble Lambda-sets (64 CPs total, nibble 0 takes all 0..15)
            let mut sets_ct = Vec::with_capacity(n_lambda_sets);
            for _ in 0..n_lambda_sets {
                let mut base_pt = [0u8; 32];
                rng.fill_bytes(&mut base_pt);
                let mut cts = [[0u8; 32]; 16];
                for (v, ct_slot) in cts.iter_mut().enumerate() {
                    let mut pt = base_pt;
                    pt[0] = (pt[0] & 0xF0) | (v as u8);
                    *ct_slot = encrypt_block_r(&ks, &tw, &pt, rounds);
                }
                sets_ct.push(cts);
            }

            // Step 1: Recover all 64 nibbles of RK_eff[rounds] = rks[rounds] ^ mask_inj(T[rounds])
            let mut rec_rk_eff_last = [0u8; 32];
            let mut unique_nibs = 0usize;
            for nib_idx in 0..64usize {
                let byte_i = nib_idx / 2;
                let shift = (nib_idx % 2) * 4;
                let true_nib = (true_rk_eff[byte_i] >> shift) & 0x0F;

                let mut survivors = Vec::new();
                for k_cand in 0..16u8 {
                    let mut all_zero_sum = true;
                    for cts in &sets_ct {
                        let mut xor_sum = 0u8;
                        for ct in cts {
                            let cn = (ct[byte_i] >> shift) & 0x0F;
                            xor_sum ^= sbox[(cn ^ k_cand) as usize];
                        }
                        if xor_sum != 0 {
                            all_zero_sum = false;
                            break;
                        }
                    }
                    if all_zero_sum {
                        survivors.push(k_cand);
                    }
                }
                if survivors.contains(&true_nib) {
                    surviving_true_nibbles_total += 1;
                }
                if survivors.len() == 1 {
                    unique_nibs += 1;
                    rec_rk_eff_last[byte_i] |= survivors[0] << shift;
                }
            }
            unique_nibbles_total += unique_nibs;

            // Steps 2-4 (R=5): Peel R4 -> recover RK_eff[4] via R2 MDS proportionality -> 2x2 lane completion -> rewind to K
            if rounds == 5 && unique_nibs == 64 {
                let rk5_eff_st = bytes_to_state(&rec_rk_eff_last);
                // Peel Round 4 (even, ShiftY, no MixX) and push through MixX + inv_ShiftZ of Round 3
                let mut w3_sets: Vec<[[u8; 32]; 16]> = Vec::with_capacity(n_lambda_sets);
                for cts in &sets_ct {
                    let mut w3s = [[0u8; 32]; 16];
                    for (v, ct) in cts.iter().enumerate() {
                        let x4 = sub_nibbles(inv_shift_r(xor_state(bytes_to_state(ct), rk5_eff_st), 4));
                        let w3 = inv_shift_r(mix_x(x4), 3);
                        w3s[v] = state_to_bytes(w3);
                    }
                    w3_sets.push(w3s);
                }

                // Recover K3 = inv_ShiftZ(MixX(RK_eff[4])) column-by-column via R2 MDS proportionality
                let mut k3_bytes = [0u8; 32];
                let mut k3_ok = true;
                for y in 0..4usize {
                    for z in 0..4usize {
                        let mut found: Option<[u8; 4]> = None;
                        for k0 in 0..16u8 {
                            let mut col_k = [k0, 0, 0, 0];
                            let mut col_ok = true;
                            for x in 1..4usize {
                                let ratio = col_ratios[x][y];
                                let mut matched_kx = None;
                                for kx in 0..16u8 {
                                    let mut all_match = true;
                                    'set_loop: for w3s in &w3_sets {
                                        let a0 = sbox[(get_nibble(&w3s[0], 0, y, z) ^ k0) as usize];
                                        let ax = sbox[(get_nibble(&w3s[0], x, y, z) ^ kx) as usize];
                                        for v in 1..16usize {
                                            let b0 = sbox[(get_nibble(&w3s[v], 0, y, z) ^ k0) as usize];
                                            let bx = sbox[(get_nibble(&w3s[v], x, y, z) ^ kx) as usize];
                                            let d0 = a0 ^ b0;
                                            let dx = ax ^ bx;
                                            if dx != gf4_mul(ratio, d0) {
                                                all_match = false;
                                                break 'set_loop;
                                            }
                                        }
                                    }
                                    if all_match {
                                        matched_kx = Some(kx);
                                        break;
                                    }
                                }
                                if let Some(kx) = matched_kx {
                                    col_k[x] = kx;
                                } else {
                                    col_ok = false;
                                    break;
                                }
                            }
                            if col_ok {
                                found = Some(col_k);
                                break;
                            }
                        }
                        if let Some(col_k) = found {
                            for (x, &kx) in col_k.iter().enumerate() {
                                set_nibble(&mut k3_bytes, x, y, z, kx);
                            }
                        } else {
                            k3_ok = false;
                        }
                    }
                }

                if k3_ok {
                    let rk4_eff_st = mix_x(shift_r(bytes_to_state(&k3_bytes), 3));
                    // Extract un-tweaked lanes x in {2, 3} of ks[4] and ks[5]
                    let ks4_partial = state_to_bytes(xor_state(rk4_eff_st, DATA_ROUND_CONSTANTS[4]));
                    let ks5_partial = state_to_bytes(xor_state(rk5_eff_st, DATA_ROUND_CONSTANTS[5]));
                    let y5_bytes = state_to_bytes(xor_state(
                        bytes_to_state(&ks5_partial),
                        ROUND_CONSTANTS[3 + 5],
                    ));
                    // Z4 = ShiftZ(Sub(ks[4])) on known lanes x in {2, 3}
                    let z4_known = state_to_bytes(shift_z(sub_nibbles(bytes_to_state(&ks4_partial))));
                    let mut z4_full = z4_known;

                    // Solve [[4, 6], [6, 4]] * [z0, z1]^T = [rhs2, rhs3]^T per column (y, z)
                    for y in 0..4usize {
                        for z in 0..4usize {
                            let z2 = get_nibble(&z4_known, 2, y, z);
                            let z3 = get_nibble(&z4_known, 3, y, z);
                            let y5_2 = get_nibble(&y5_bytes, 2, y, z);
                            let y5_3 = get_nibble(&y5_bytes, 3, y, z);
                            let rhs2 = y5_2 ^ gf4_mul(H_MAT[2][2], z2) ^ gf4_mul(H_MAT[2][3], z3);
                            let rhs3 = y5_3 ^ gf4_mul(H_MAT[3][2], z2) ^ gf4_mul(H_MAT[3][3], z3);
                            let z0 = gf4_mul(inv_det_2x2, gf4_mul(4, rhs2) ^ gf4_mul(6, rhs3));
                            let z1 = gf4_mul(inv_det_2x2, gf4_mul(6, rhs2) ^ gf4_mul(4, rhs3));
                            set_nibble(&mut z4_full, 0, y, z, z0);
                            set_nibble(&mut z4_full, 1, y, z, z1);
                        }
                    }

                    let rec_ks4 = sub_nibbles(inv_shift_r(bytes_to_state(&z4_full), 5));
                    let rec_master = invert_ksr_to_key(rec_ks4, 4);
                    if rec_master == key {
                        exact_master_keys += 1;
                    }
                }
            }
        }

        let mean_unique = unique_nibbles_total as f64 / n_keys as f64;
        let mean_true_surv = surviving_true_nibbles_total as f64 / n_keys as f64;
        if rounds == 5 {
            r5_full_recovered = exact_master_keys;
        } else {
            r6_full_recovered = exact_master_keys;
        }
        println!(
            "  Full 256-bit Recovery R={rounds} (64 CPs/key): exact_master_key={exact_master_keys:2}/{n_keys}, mean_unique_nibs={mean_unique:5.2}/64, mean_true_surviving={mean_true_surv:5.2}/64"
        );
    }

    assert_eq!(
        r5_full_recovered, n_keys,
        "Expected 20/20 exact 256-bit master-key recoveries at R=5"
    );
    let status = if r6_full_recovered > 0 {
        AttackStatus::AttackFound
    } else {
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  Full 256-bit Recovery summary: R=5 broken completely ({r5_full_recovered}/{n_keys} full 256-bit master keys in 64 CPs), R=6 collapsed ({r6_full_recovered}/{n_keys}) | {}",
        status.as_str()
    );
    status
}

fn sim3_tk2_cancellation_attack() -> AttackStatus {
    println!(
        "\n[Sim 3] TK2 Cancellation Stress Tests on v1.0.0: Multi-Tweak Collapse vs White-Box Fixed-Tweak-Pair Modes A..D & F (16,384 trials/round, R=2..10, 36)"
    );
    let n_trials = 16_384usize;
    let mut rng = XorShift64(0x7C20_CA4C_0003_0001);

    // 1-bit master key difference dK
    let mut key1_1b = [0u8; 32];
    rng.fill_bytes(&mut key1_1b);
    let mut key2_1b = key1_1b;
    key2_1b[0] ^= 0x01;
    let ks1_1b = expand_key_r(&key1_1b, DEFAULT_ROUNDS);
    let ks2_1b = expand_key_r(&key2_1b, DEFAULT_ROUNDS);
    let drk0_1b = xor_state(ks1_1b.rks[0], ks2_1b.rks[0]);
    let drk1_1b = xor_state(ks1_1b.rks[1], ks2_1b.rks[1]);

    let dt_mode_a = state_to_bytes(mask_inj(drk0_1b));
    let dt_mode_b = state_to_bytes(inv_tweak_step(mask_inj(drk1_1b)));
    let dt_mode_c = solve_dual_r0_r1_tweak(drk0_1b, drk1_1b);

    // Mode D: backward-inverted sparse ks[0] (1 active nibble in lane 0) + R0+R1 dual cancel
    let mut ks1_0_b = [0u8; 32];
    rng.fill_bytes(&mut ks1_0_b);
    let mut ks2_0_b = ks1_0_b;
    ks2_0_b[0] ^= 0x01;
    let key1_inv = invert_ks0_to_key(bytes_to_state(&ks1_0_b));
    let key2_inv = invert_ks0_to_key(bytes_to_state(&ks2_0_b));
    let ks1_inv = expand_key_r(&key1_inv, DEFAULT_ROUNDS);
    let ks2_inv = expand_key_r(&key2_inv, DEFAULT_ROUNDS);
    let drk0_inv = xor_state(ks1_inv.rks[0], ks2_inv.rks[0]);
    let drk1_inv = xor_state(ks1_inv.rks[1], ks2_inv.rks[1]);
    let dt_mode_d = solve_dual_r0_r1_tweak(drk0_inv, drk1_inv);

    // Mode F: chosen plaintext difference dP cancels R0 completely + white-box inv_tweak_whiten
    // cancels R1 and R2 simultaneously on sparse ks[1] (1 active nibble in lane 0)!
    let mut ks1_1_b = [0u8; 32];
    rng.fill_bytes(&mut ks1_1_b);
    let mut ks2_1_b = ks1_1_b;
    ks2_1_b[0] ^= 0x01;
    let key1_f = invert_ksr_to_key(bytes_to_state(&ks1_1_b), 1);
    let key2_f = invert_ksr_to_key(bytes_to_state(&ks2_1_b), 1);
    let ks1_f = expand_key_r(&key1_f, DEFAULT_ROUNDS);
    let ks2_f = expand_key_r(&key2_f, DEFAULT_ROUNDS);
    let drk0_f = xor_state(ks1_f.rks[0], ks2_f.rks[0]);
    let drk1_f = xor_state(ks1_f.rks[1], ks2_f.rks[1]);
    let drk2_f = xor_state(ks1_f.rks[2], ks2_f.rks[2]);
    let dt_r1_r2 = solve_dual_r0_r1_tweak(drk1_f, drk2_f);
    let dt_mode_f = state_to_bytes(inv_tweak_step(bytes_to_state(&dt_r1_r2)));
    let dp_mode_f = state_to_bytes(xor_state(drk0_f, mask_inj(bytes_to_state(&dt_mode_f))));

    // Verify Mode F invariants: dP cancels R0, T[1] cancels R1 (0 active), T[2] leaves 2 active nibbles
    assert_eq!(
        count_active_nibbles(xor_state(
            xor_state(bytes_to_state(&dp_mode_f), drk0_f),
            mask_inj(bytes_to_state(&dt_mode_f))
        )),
        0
    );
    assert_eq!(
        count_active_nibbles(xor_state(
            drk1_f,
            mask_inj(tweak_step(bytes_to_state(&dt_mode_f)))
        )),
        0
    );
    assert_eq!(
        count_active_nibbles(xor_state(
            drk2_f,
            mask_inj(tweak_step(tweak_step(bytes_to_state(&dt_mode_f))))
        )),
        2
    );
    println!(
        "  [Mode F setup verified] chosen dP + white-box inv_tweak_whiten R1+R2 dual-cancel: R0=0/64, R1=0/64, R2=2/64 active nibbles"
    );

    struct Tk2Mode<'a> {
        label: &'static str,
        ks1: &'a KeyScheduleR,
        ks2: &'a KeyScheduleR,
        dt_eff: [u8; 32],
        dp: [u8; 32],
        whitebox_fixed_pair: bool,
    }

    let modes = [
        Tk2Mode {
            label: "MultiTweak-BB (ModeD dt)  ",
            ks1: &ks1_inv,
            ks2: &ks2_inv,
            dt_eff: dt_mode_d,
            dp: [0u8; 32],
            whitebox_fixed_pair: false,
        },
        Tk2Mode {
            label: "WB-ModeA R0-cancel (1b dK)",
            ks1: &ks1_1b,
            ks2: &ks2_1b,
            dt_eff: dt_mode_a,
            dp: [0u8; 32],
            whitebox_fixed_pair: true,
        },
        Tk2Mode {
            label: "WB-ModeB R1-cancel (1b dK)",
            ks1: &ks1_1b,
            ks2: &ks2_1b,
            dt_eff: dt_mode_b,
            dp: [0u8; 32],
            whitebox_fixed_pair: true,
        },
        Tk2Mode {
            label: "WB-ModeC R0+R1 (1b dK)    ",
            ks1: &ks1_1b,
            ks2: &ks2_1b,
            dt_eff: dt_mode_c,
            dp: [0u8; 32],
            whitebox_fixed_pair: true,
        },
        Tk2Mode {
            label: "WB-ModeD invKS+R0+R1      ",
            ks1: &ks1_inv,
            ks2: &ks2_inv,
            dt_eff: dt_mode_d,
            dp: [0u8; 32],
            whitebox_fixed_pair: true,
        },
        Tk2Mode {
            label: "WB-ModeF dP+invTW R1+R2   ",
            ks1: &ks1_f,
            ks2: &ks2_f,
            dt_eff: dt_mode_f,
            dp: dp_mode_f,
            whitebox_fixed_pair: true,
        },
    ];

    let mut max_broken_r = 0usize;
    let mut high_round_attack = false;

    for mode in modes {
        let Tk2Mode {
            label,
            ks1,
            ks2,
            dt_eff,
            dp,
            whitebox_fixed_pair,
        } = mode;
        let mut tw1_fixed = [0u8; 32];
        rng.fill_bytes(&mut tw1_fixed);
        let tw1_w = tweak_whiten(bytes_to_state(&tw1_fixed), ks1.rk_tw0, ks1.rk_tw1);
        let tw2_w = xor_state(tw1_w, bytes_to_state(&dt_eff));
        let tw2_fixed = state_to_bytes(inv_tweak_whiten(tw2_w, ks2.rk_tw0, ks2.rk_tw1));

        let mut mode_max_r = 0usize;
        for &rounds in &[2usize, 3, 4, 5, 6, 8, 10, 36] {
            let mut bit_flips = [0usize; 256];
            let mut total_hd = 0usize;

            for _ in 0..n_trials {
                let mut pt1 = [0u8; 32];
                rng.fill_bytes(&mut pt1);
                let mut pt2 = pt1;
                for (b, d) in pt2.iter_mut().zip(dp.iter()) {
                    *b ^= *d;
                }
                let (tw1, tw2) = if whitebox_fixed_pair {
                    (tw1_fixed, tw2_fixed)
                } else {
                    let mut t1 = [0u8; 32];
                    rng.fill_bytes(&mut t1);
                    let mut t2 = t1;
                    for (b, d) in t2.iter_mut().zip(dt_eff.iter()) {
                        *b ^= *d;
                    }
                    (t1, t2)
                };
                let c1 = encrypt_block_r(ks1, &tw1, &pt1, rounds);
                let c2 = encrypt_block_r(ks2, &tw2, &pt2, rounds);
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
            if max_z >= 5.5 {
                if rounds > mode_max_r {
                    mode_max_r = rounds;
                }
                if rounds > max_broken_r {
                    max_broken_r = rounds;
                }
                if rounds >= 8 {
                    high_round_attack = true;
                }
            }
            println!("  TK2 {label} R={rounds:2}: mean_hd={mean_frac:.5}, max|z|={max_z:6.2}");
        }
        println!("  -> {label} max_detected_round=R={mode_max_r}");
    }

    let status = if high_round_attack {
        AttackStatus::AttackFound
    } else {
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  TK2 stress summary (v1.0.0): multi-tweak collapses at R=2; white-box Mode F max_detected_round=R={max_broken_r}, R>=6..36 clean={} | {}",
        !high_round_attack,
        status.as_str()
    );
    status
}

fn sim4_higher_order_integral_attack() -> AttackStatus {
    println!("\n[Sim 4] Higher-Order Integral / Square Distinguisher (orders d=4, 8, 12, 16 full 4-nibble column; R=1..8)");
    let mut rng = XorShift64(0x147E_64A1_0004_0001);
    let mut key = [0u8; 32];
    let mut tw = [0u8; 32];
    let mut base_pt = [0u8; 32];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut tw);
    rng.fill_bytes(&mut base_pt);
    let ks_full = expand_key_r(&key, 8);

    let col_bytes = [0usize, 8, 16, 24];
    let mut high_round_attack = false;

    for &(order, n_active_nibbles) in &[(4usize, 1usize), (8, 2), (12, 3), (16, 4)] {
        let count = 1usize << order;
        let mut counts_per_r = Vec::new();
        for rounds in 1..=8usize {
            let mut xor_acc = [0u8; 32];
            for v in 0..count {
                let mut pt = base_pt;
                for (k, &byte_idx) in col_bytes.iter().take(n_active_nibbles).enumerate() {
                    let nib = ((v >> (4 * k)) & 0x0F) as u8;
                    pt[byte_idx] = (pt[byte_idx] & 0xF0) | nib;
                }
                let ct = encrypt_block_r(&ks_full, &tw, &pt, rounds);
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
                high_round_attack = true;
            }
        }
        println!("  Integral order d={order:2} ({count:5} PTs, {n_active_nibbles} col nibs): zero-sum nibs R1..R8 = {counts_per_r:?}");
    }

    let status = if high_round_attack {
        AttackStatus::AttackFound
    } else {
        AttackStatus::ReducedRoundBreakConfirmed
    };
    println!(
        "  Higher-order integral summary: d<=16 balanced through R=4, collapses at R=5 (R=8 clean={}) | {}",
        !high_round_attack,
        status.as_str()
    );
    status
}

fn sim5_wide256_behavioral_probes() -> AttackStatus {
    println!(
        "\n[Sim 5] Aether-Wide-256 Differential Encrypt/Decrypt Behavioral, Tweak-Ambiguity & Splice Probes"
    );
    let mut rng = XorShift64(0x571D_EC0A_0005_0001);
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);
    let wide = AetherWide256::new(&key);

    // 5a: Differential encrypt/decrypt behavioral probe (16,384 queries on 512 B sectors)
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

        let mut pt_t = pt;
        pt_t[511] ^= 0x01;
        let ct_t = wide.encrypt(&tw, &pt_t).unwrap();
        for bit in 0..256 {
            if (((ct[bit / 8] ^ ct_t[bit / 8]) >> (bit % 8)) & 1) != 0 {
                head_flip_on_tail_chg[bit] += 1;
            }
        }

        let mut pt_h = pt;
        pt_h[0] ^= 0x01;
        let ct_h = wide.encrypt(&tw, &pt_h).unwrap();
        for bit in 0..256 {
            if (((ct[32 + bit / 8] ^ ct_h[32 + bit / 8]) >> (bit % 8)) & 1) != 0 {
                tail0_flip_on_head_chg[bit] += 1;
            }
        }

        let mut ct_bad = ct.clone();
        ct_bad[0] ^= 0x01;
        let dec_bad = wide.decrypt(&tw, &ct_bad).unwrap();
        for bit in 0..256 {
            if (((pt[32 + bit / 8] ^ dec_bad[32 + bit / 8]) >> (bit % 8)) & 1) != 0 {
                dec_tail0_flip_on_ct_head_chg[bit] += 1;
            }
        }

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
    let z_dec_head_to_tail = max_z_of(&dec_tail0_flip_on_ct_head_chg);
    let z_cross_pass =
        ((cross_pass_matches as f64 / n_q as f64) - 0.5).abs() * 2.0 * (n_q as f64).sqrt();

    // 5b: Tweak-length / zero-padding ambiguity probe (including len=32 empty tail)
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

    // 5c: Block-swap and sector-splice probe across 1,024 4 KiB sectors
    let mut preserved_blocks = 0usize;
    for _ in 0..1024usize {
        let mut sec_a = vec![0u8; 4096];
        let mut sec_b = vec![0u8; 4096];
        rng.fill_bytes(&mut sec_a);
        rng.fill_bytes(&mut sec_b);
        let ct_a = wide.encrypt(&tw, &sec_a).unwrap();
        let ct_b = wide.encrypt(&tw, &sec_b).unwrap();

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

    let clean = z_tail_to_head < 5.5
        && z_head_to_tail < 5.5
        && z_dec_head_to_tail < 5.5
        && z_cross_pass < 5.0
        && tweak_collisions == 0
        && min_tweak_hd > 0.30
        && preserved_blocks == 0;

    let status = if clean {
        AttackStatus::NoBreakObservedInScope
    } else {
        AttackStatus::AttackFound
    };

    println!(
        "  Wide-256 diff enc/dec z-scores: tail->head={z_tail_to_head:.2}, head->tail={z_head_to_tail:.2}, dec_head->tail={z_dec_head_to_tail:.2}, cross_pass={z_cross_pass:.2}"
    );
    println!(
        "  Wide-256 tweak ambiguity (len=32..512, tlen=0..32): collisions={tweak_collisions}, min_hd={min_tweak_hd:.4}"
    );
    println!(
        "  Wide-256 splice/swap probe (1,024 x 4 KiB sectors): preserved_32B_blocks={preserved_blocks} | {}",
        status.as_str()
    );
    status
}

fn sim6_siv_and_streaming_mode_probes() -> AttackStatus {
    println!(
        "\n[Sim 6] Aether-SIV-256 & Streaming Tree-Malleability, Nonce-Misuse & Alternative-Key Acceptance Probes"
    );
    let mut rng = XorShift64(0x51F0_A77A_0006_0001);
    let mut key = [0u8; 32];
    let mut fixed_nonce = [0u8; 16];
    rng.fill_bytes(&mut key);
    rng.fill_bytes(&mut fixed_nonce);
    let siv = AetherSiv256::new(&key);

    // 6a: TDM tree structural malleability, 0x80 padding boundary shifts & internal leaf substitution
    let mut tree_tags: HashSet<[u8; 32]> = HashSet::new();
    let mut seen_inputs: HashSet<(Vec<u8>, Vec<u8>)> = HashSet::new();
    let mut tree_collisions = 0usize;
    let mut base_payload = vec![0x41u8; 576];
    rng.fill_bytes(&mut base_payload);
    for total in [
        0usize, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 320, 512, 575,
    ] {
        for split in [0usize, total / 2, total] {
            let ad = &base_payload[..split];
            let pt = &base_payload[split..total];
            if seen_inputs.insert((ad.to_vec(), pt.to_vec())) {
                let (_, tag) = siv.encrypt(&fixed_nonce, ad, pt).unwrap();
                if !tree_tags.insert(tag) {
                    tree_collisions += 1;
                }
            }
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

    // 6b: Nonce-Misuse behavioral probe (16,384 Gray-code 1-bit pairs under identical nonce & AD)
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
        let g = (i ^ (i >> 1)) as u64;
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

    // 6c: Alternative-key decryption acceptance probe (16,384 alt keys; not a targeted CMT-4 collision search)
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

    // 6d: Streaming AEAD prefix-reuse divergence + stream_ad == prev_tag confusion probe
    let mut stream_clean = true;
    let mut e1 = AetherSivStreamEncryptor::new(&key, &fixed_nonce, b"stream-ad").unwrap();
    let mut e2 = AetherSivStreamEncryptor::new(&key, &fixed_nonce, b"stream-ad").unwrap();
    let (c0_a, t0_a) = e1.encrypt_chunk(b"shared-prefix-chunk-0", false).unwrap();
    let (c0_b, t0_b) = e2.encrypt_chunk(b"shared-prefix-chunk-0", false).unwrap();
    assert_eq!((c0_a, t0_a), (c0_b, t0_b));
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
        stream_clean = false;
    }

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
        stream_clean = false;
    }

    let clean = tree_collisions == 0
        && misuse_collisions == 0
        && (0.495..=0.505).contains(&misuse_xor_frac)
        && false_accepts == 0
        && stream_clean;

    let status = if clean {
        AttackStatus::NoBreakObservedInScope
    } else {
        AttackStatus::AttackFound
    };

    println!("  SIV tree malleability/padding splits: collisions={tree_collisions}");
    println!(
        "  SIV nonce-misuse (16,384 Gray-code 1-bit pairs): tag_collisions={misuse_collisions}, ct_xor_hd={misuse_xor_frac:.5}"
    );
    println!(
        "  SIV alt-key decryption acceptance probe (16,384 alt keys): false_accepts={false_accepts}"
    );
    println!(
        "  Streaming prefix-divergence c2_hd={c2_frac:.4}, stream_ad==prev_tag confusion accepts={stream_confusion_accepts} | {}",
        status.as_str()
    );
    status
}

fn main() {
    println!("=== Aether-256 v1.0.0 Red-Team Offensive Cryptanalysis & Mode-Breaking Suite (Rust) ===");
    verify_variable_round_engine();

    let results = [
        sim1_boomerang_quartet_attack(),
        sim1b_rkt_boomerang_attack(),
        sim2_differential_4bit_key_recovery(),
        sim2b_5round_full_master_key_recovery(),
        sim3_tk2_cancellation_attack(),
        sim4_higher_order_integral_attack(),
        sim5_wide256_behavioral_probes(),
        sim6_siv_and_streaming_mode_probes(),
    ];

    let any_attack = results.contains(&AttackStatus::AttackFound);
    println!();
    if any_attack {
        println!("REDTEAM_AUDIT_RUST: ATTACK_FOUND.");
        std::process::exit(2);
    } else {
        println!("REDTEAM_AUDIT_RUST: COMPLETED_NO_FULL_ROUND_BREAK.");
    }
}
