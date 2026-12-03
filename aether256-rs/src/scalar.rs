//! Portable constant-time u64 bitslice reference kernel for Aether-256 v1.0.0.

use crate::state::{
    bytes_to_state, state_to_bytes, xor_state, zeroize_state, zeroize_states, RoundKeys, State,
    DATA_ROUND_CONSTANTS, DEFAULT_ROUNDS, INJ_MASK, KEY_SCHEDULE_WORDS, LANE_MASKS,
    ROUND_CONSTANTS, TWEAK_WHITEN_CONSTANTS,
};

/// Apply involutory S-box `S_nb2` (6 AND, depth 2) across all 64 packed nibbles.
#[inline(always)]
pub fn sub_nibbles(state: State) -> State {
    let [x3, x2, x1, x0] = state;
    let x1n = !x1;
    let p0 = x0 & x3;
    let p1 = x1n & x2;
    let u = x0 ^ x1n;
    let v = x2 ^ x3;
    let q0 = p1 & x0;
    let q1 = p0 & x1n;
    let q2 = (p1 ^ x0) & v;
    let q3 = (p0 ^ u) & v;
    let y0 = u ^ p1 ^ q1;
    let y1_raw = x1n ^ p0 ^ q0;
    let y2 = y0 ^ x3 ^ p0 ^ q2;
    let y3 = y1_raw ^ x2 ^ q3;
    let y1 = !y1_raw;
    [y3, y2, y1, y0]
}

#[inline(always)]
const fn shift_y_word(w: u64) -> u64 {
    let l0 = w & 0xFFFF;
    let l1 = ((w >> 16) as u16).rotate_left(4) as u64;
    let l2 = ((w >> 32) as u16).rotate_left(8) as u64;
    let l3 = ((w >> 48) as u16).rotate_left(12) as u64;
    l0 | (l1 << 16) | (l2 << 32) | (l3 << 48)
}

#[inline(always)]
const fn inv_shift_y_word(w: u64) -> u64 {
    let l0 = w & 0xFFFF;
    let l1 = ((w >> 16) as u16).rotate_right(4) as u64;
    let l2 = ((w >> 32) as u16).rotate_right(8) as u64;
    let l3 = ((w >> 48) as u16).rotate_right(12) as u64;
    l0 | (l1 << 16) | (l2 << 32) | (l3 << 48)
}

#[inline(always)]
const fn shift_z_word(w: u64) -> u64 {
    let l0 = w & 0x0000_0000_0000_FFFF;
    let l1 = ((w << 1) & 0x0000_0000_EEEE_0000) | ((w >> 3) & 0x0000_0000_1111_0000);
    let l2 = ((w << 2) & 0x0000_CCCC_0000_0000) | ((w >> 2) & 0x0000_3333_0000_0000);
    let l3 = ((w << 3) & 0x8888_0000_0000_0000) | ((w >> 1) & 0x7777_0000_0000_0000);
    l0 | l1 | l2 | l3
}

#[inline(always)]
const fn inv_shift_z_word(w: u64) -> u64 {
    let l0 = w & 0x0000_0000_0000_FFFF;
    let l1 = ((w << 3) & 0x0000_0000_8888_0000) | ((w >> 1) & 0x0000_0000_7777_0000);
    let l2 = ((w << 2) & 0x0000_CCCC_0000_0000) | ((w >> 2) & 0x0000_3333_0000_0000);
    let l3 = ((w << 1) & 0xEEEE_0000_0000_0000) | ((w >> 3) & 0x1111_0000_0000_0000);
    l0 | l1 | l2 | l3
}

/// Apply ShiftY permutation to all four bit-planes.
#[inline(always)]
pub const fn shift_y(s: State) -> State {
    [
        shift_y_word(s[0]),
        shift_y_word(s[1]),
        shift_y_word(s[2]),
        shift_y_word(s[3]),
    ]
}

/// Apply inverse ShiftY permutation to all four bit-planes.
#[inline(always)]
pub const fn inv_shift_y(s: State) -> State {
    [
        inv_shift_y_word(s[0]),
        inv_shift_y_word(s[1]),
        inv_shift_y_word(s[2]),
        inv_shift_y_word(s[3]),
    ]
}

/// Apply ShiftZ permutation to all four bit-planes.
#[inline(always)]
pub const fn shift_z(s: State) -> State {
    [
        shift_z_word(s[0]),
        shift_z_word(s[1]),
        shift_z_word(s[2]),
        shift_z_word(s[3]),
    ]
}

/// Apply inverse ShiftZ permutation to all four bit-planes.
#[inline(always)]
pub const fn inv_shift_z(s: State) -> State {
    [
        inv_shift_z_word(s[0]),
        inv_shift_z_word(s[1]),
        inv_shift_z_word(s[2]),
        inv_shift_z_word(s[3]),
    ]
}

/// Apply round-parity-selected Shift permutation (`ShiftY` for even `r`, `ShiftZ` for odd `r`).
#[inline(always)]
pub const fn shift_r(s: State, r: usize) -> State {
    if (r & 1) == 0 {
        shift_y(s)
    } else {
        shift_z(s)
    }
}

/// Apply inverse round-parity-selected Shift permutation.
#[inline(always)]
pub const fn inv_shift_r(s: State, r: usize) -> State {
    if (r & 1) == 0 {
        inv_shift_y(s)
    } else {
        inv_shift_z(s)
    }
}

/// Multiply all 64 nibbles by alpha in GF(2)[alpha]/(alpha^4 + alpha + 1).
#[inline(always)]
pub const fn mul_alpha(s: State) -> State {
    let [r3, r2, r1, r0] = s;
    [r2, r1, r0 ^ r3, r3]
}

/// Divide all 64 nibbles by alpha (multiply by alpha^-1 = alpha^14) in GF(2)[alpha]/(alpha^4 + alpha + 1).
#[inline(always)]
pub const fn div_alpha(s: State) -> State {
    let [r3, r2, r1, r0] = s;
    [r0, r3, r2, r1 ^ r0]
}

#[inline(always)]
const fn swap16(w: u64) -> u64 {
    ((w & 0x0000_FFFF_0000_FFFF) << 16) | ((w >> 16) & 0x0000_FFFF_0000_FFFF)
}

#[inline(always)]
const fn rot32(w: u64) -> u64 {
    w.rotate_left(32)
}

/// Involutory 4x4 MDS matrix `H = had(1, alpha, alpha^2, alpha+alpha^2)` along the x-axis.
#[inline(always)]
pub const fn mix_x(s: State) -> State {
    let a = mul_alpha(s);
    let b = mul_alpha(a);
    let c = xor_state(a, b);
    [
        s[0] ^ swap16(a[0]) ^ rot32(b[0]) ^ swap16(rot32(c[0])),
        s[1] ^ swap16(a[1]) ^ rot32(b[1]) ^ swap16(rot32(c[1])),
        s[2] ^ swap16(a[2]) ^ rot32(b[2]) ^ swap16(rot32(c[2])),
        s[3] ^ swap16(a[3]) ^ rot32(b[3]) ^ swap16(rot32(c[3])),
    ]
}

/// Expand a 256-bit key into 39 256-bit states (`rks[0..=36]` effective data round keys
/// pre-XORed with `DATA_ROUND_CONSTANTS`, plus `rks[37..=38]` dedicated tweak-whitening keys).
pub fn expand_key(key: &[u8; 32]) -> RoundKeys {
    let mut rks = [[0u64; 4]; KEY_SCHEDULE_WORDS];
    let mut s = bytes_to_state(key);

    let mut w = 0usize;
    while w < 4 {
        s = xor_state(mix_x(shift_r(sub_nibbles(s), w + 1)), ROUND_CONSTANTS[w]);
        w += 1;
    }
    let mut ks_base = s;

    // Dedicated tweak-whitening subkey branch (ShiftY -> ShiftZ, independent of data rounds)
    let mut rk_tw0 = xor_state(
        mix_x(shift_y(sub_nibbles(ks_base))),
        TWEAK_WHITEN_CONSTANTS[0],
    );
    let mut rk_tw1 = xor_state(
        mix_x(shift_z(sub_nibbles(rk_tw0))),
        TWEAK_WHITEN_CONSTANTS[1],
    );
    rks[DEFAULT_ROUNDS + 1] = rk_tw0;
    rks[DEFAULT_ROUNDS + 2] = rk_tw1;

    // Effective data round keys: KS[r] XOR DATA_ROUND_CONSTANTS[r]
    rks[0] = xor_state(ks_base, DATA_ROUND_CONSTANTS[0]);
    let mut cur = ks_base;
    let mut r = 1usize;
    while r <= DEFAULT_ROUNDS {
        cur = xor_state(
            mix_x(shift_r(sub_nibbles(cur), r)),
            ROUND_CONSTANTS[3 + r],
        );
        rks[r] = xor_state(cur, DATA_ROUND_CONSTANTS[r]);
        r += 1;
    }

    zeroize_state(&mut s);
    zeroize_state(&mut ks_base);
    zeroize_state(&mut cur);
    zeroize_state(&mut rk_tw0);
    zeroize_state(&mut rk_tw1);
    rks
}

/// Apply 2-round keyed nonlinear tweak whitening before Round 0.
#[inline(always)]
pub fn tweak_whiten(t_in: State, rk_tw0: State, rk_tw1: State) -> State {
    let t = mix_x(shift_y(sub_nibbles(xor_state(t_in, rk_tw0))));
    mix_x(shift_z(sub_nibbles(xor_state(t, rk_tw1))))
}

/// Invert 2-round keyed nonlinear tweak whitening (used for white-box cryptanalysis and self-tests).
#[inline]
pub fn inv_tweak_whiten(t0: State, rk_tw0: State, rk_tw1: State) -> State {
    let t = xor_state(sub_nibbles(inv_shift_z(mix_x(t0))), rk_tw1);
    xor_state(sub_nibbles(inv_shift_y(mix_x(t))), rk_tw0)
}

/// Invert one bijective key-schedule round (supports on-the-fly backward decryption).
#[inline]
pub fn inv_key_step(ks_cur: State, rc: State, shift_idx: usize) -> State {
    let mut s = xor_state(ks_cur, rc);
    s = mix_x(s);
    s = inv_shift_r(s, shift_idx);
    sub_nibbles(s)
}

#[inline(always)]
const fn mul7_all_lanes64(w: u64) -> u64 {
    (w & 0x0101_0101_0101_0101)
        | ((w & 0x0808_0808_0808_0808) << 2)
        | ((w & 0x2020_2020_2020_2020) >> 2)
        | ((w & 0x0040_0040_0040_0040) << 4)
        | ((w & 0x0400_0400_0400_0400) >> 4)
        | ((w & 0x0202_0202_0202_0202) << 6)
        | ((w & 0x8080_8080_8080_8080) >> 6)
        | ((w & 0x0010_0010_0010_0010) << 8)
        | ((w & 0x1000_1000_1000_1000) >> 8)
        | ((w & 0x0004_0004_0004_0004) << 12)
        | ((w & 0x4000_4000_4000_4000) >> 12)
}

/// Branchless 64-bit nibble permutation `P_T` (single 64-cycle).
#[inline(always)]
pub const fn permute_word(w: u64) -> u64 {
    let m = mul7_all_lanes64(w);
    let l0 = ((m as u16).rotate_left(1)) as u64;
    let l1 = (((m >> 16) as u16).rotate_left(2)) as u64;
    let l2 = (((m >> 32) as u16).rotate_left(3)) as u64;
    let l3 = (((m >> 48) as u16).rotate_left(5)) as u64;
    l3 | (l2 << 16) | (l0 << 32) | (l1 << 48)
}

/// Exact branchless inverse of `permute_word`.
#[inline(always)]
pub const fn inv_permute_word(w: u64) -> u64 {
    let l0 = (((w >> 32) as u16).rotate_right(1)) as u64;
    let l1 = (((w >> 48) as u16).rotate_right(2)) as u64;
    let l2 = (((w >> 16) as u16).rotate_right(3)) as u64;
    let l3 = ((w as u16).rotate_right(5)) as u64;
    mul7_all_lanes64(l0 | (l1 << 16) | (l2 << 32) | (l3 << 48))
}

#[inline(always)]
const fn tweak_mul(s: State) -> State {
    let m1 = mul_alpha(s);
    let m2 = mul_alpha(m1);
    let m3 = mul_alpha(m2);
    let m5 = mul_alpha(mul_alpha(m3));
    [
        (m1[0] & LANE_MASKS[0])
            | (m2[0] & LANE_MASKS[1])
            | (m3[0] & LANE_MASKS[2])
            | (m5[0] & LANE_MASKS[3]),
        (m1[1] & LANE_MASKS[0])
            | (m2[1] & LANE_MASKS[1])
            | (m3[1] & LANE_MASKS[2])
            | (m5[1] & LANE_MASKS[3]),
        (m1[2] & LANE_MASKS[0])
            | (m2[2] & LANE_MASKS[1])
            | (m3[2] & LANE_MASKS[2])
            | (m5[2] & LANE_MASKS[3]),
        (m1[3] & LANE_MASKS[0])
            | (m2[3] & LANE_MASKS[1])
            | (m3[3] & LANE_MASKS[2])
            | (m5[3] & LANE_MASKS[3]),
    ]
}

#[inline(always)]
const fn inv_tweak_mul(s: State) -> State {
    let d1 = div_alpha(s);
    let d2 = div_alpha(d1);
    let d3 = div_alpha(d2);
    let d5 = div_alpha(div_alpha(d3));
    [
        (d1[0] & LANE_MASKS[0])
            | (d2[0] & LANE_MASKS[1])
            | (d3[0] & LANE_MASKS[2])
            | (d5[0] & LANE_MASKS[3]),
        (d1[1] & LANE_MASKS[0])
            | (d2[1] & LANE_MASKS[1])
            | (d3[1] & LANE_MASKS[2])
            | (d5[1] & LANE_MASKS[3]),
        (d1[2] & LANE_MASKS[0])
            | (d2[2] & LANE_MASKS[1])
            | (d3[2] & LANE_MASKS[2])
            | (d5[2] & LANE_MASKS[3]),
        (d1[3] & LANE_MASKS[0])
            | (d2[3] & LANE_MASKS[1])
            | (d3[3] & LANE_MASKS[2])
            | (d5[3] & LANE_MASKS[3]),
    ]
}

/// Advance 256-bit tweak state by one v1.0.0 round using primitive cross-plane tap `mat=(1,3,8,5)`
/// at nibble 60 (exact maximal period `2^256 - 1` over GF(2), non-GF(16)-linear).
#[inline(always)]
pub const fn tweak_step(t: State) -> State {
    let p = [
        permute_word(t[0]),
        permute_word(t[1]),
        permute_word(t[2]),
        permute_word(t[3]),
    ];
    let m = tweak_mul(p);
    let b0 = (m[0] >> 60) & 1;
    let b1 = (m[1] >> 60) & 1;
    let b2 = (m[2] >> 60) & 1;
    let b3 = (m[3] >> 60) & 1;
    [
        m[0] ^ b0,
        m[1] ^ b0 ^ b1,
        m[2] ^ b3,
        m[3] ^ b0 ^ b2,
    ]
}

/// Invert one round of `tweak_step` (v1.0.0 self-inverse cross-plane tap + 5-XOR `div_alpha`).
#[inline(always)]
pub const fn inv_tweak_step(t: State) -> State {
    let b0 = (t[0] >> 60) & 1;
    let b1 = (t[1] >> 60) & 1;
    let b2 = (t[2] >> 60) & 1;
    let b3 = (t[3] >> 60) & 1;
    let untap = [
        t[0] ^ b0,
        t[1] ^ b0 ^ b1,
        t[2] ^ b3,
        t[3] ^ b0 ^ b2,
    ];
    let u = inv_tweak_mul(untap);
    [
        inv_permute_word(u[0]),
        inv_permute_word(u[1]),
        inv_permute_word(u[2]),
        inv_permute_word(u[3]),
    ]
}

/// Mask a state to lanes x in {0, 1}.
#[inline(always)]
pub const fn mask_inj(s: State) -> State {
    [
        s[0] & INJ_MASK,
        s[1] & INJ_MASK,
        s[2] & INJ_MASK,
        s[3] & INJ_MASK,
    ]
}

/// Encrypt one bitslice state on the fly using pre-expanded round keys and initial tweak state.
#[inline]
pub fn encrypt_state_with_rks(rks: &RoundKeys, t_in: State, mut s: State) -> State {
    let mut t = tweak_whiten(t_in, rks[DEFAULT_ROUNDS + 1], rks[DEFAULT_ROUNDS + 2]);
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        s = xor_state(s, xor_state(rks[r_even], mask_inj(t)));
        s = mix_x(shift_y(sub_nibbles(s)));
        t = tweak_step(t);

        let r_odd = r_even + 1;
        s = xor_state(s, xor_state(rks[r_odd], mask_inj(t)));
        s = mix_x(shift_z(sub_nibbles(s)));
        t = tweak_step(t);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    s = xor_state(s, xor_state(rks[34], mask_inj(t)));
    s = mix_x(shift_y(sub_nibbles(s)));
    t = tweak_step(t);

    // Round 35 (odd, final round omits MixX)
    s = xor_state(s, xor_state(rks[35], mask_inj(t)));
    s = shift_z(sub_nibbles(s));
    t = tweak_step(t);

    let out = xor_state(s, xor_state(rks[DEFAULT_ROUNDS], mask_inj(t)));
    zeroize_state(&mut t);
    out
}

/// Encrypt one 32-byte block with pre-expanded round keys.
#[inline]
pub fn encrypt_block_with_rks(
    rks: &RoundKeys,
    tweak: &[u8; 32],
    pt: &[u8; 32],
) -> [u8; 32] {
    let mut out = encrypt_state_with_rks(rks, bytes_to_state(tweak), bytes_to_state(pt));
    let bytes = state_to_bytes(out);
    zeroize_state(&mut out);
    bytes
}

/// Decrypt one 32-byte block with pre-expanded round keys.
pub fn decrypt_block_with_rks(
    rks: &RoundKeys,
    tweak: &[u8; 32],
    ct: &[u8; 32],
) -> [u8; 32] {
    let mut ts = [[0u64; 4]; DEFAULT_ROUNDS + 1];
    let mut t = tweak_whiten(
        bytes_to_state(tweak),
        rks[DEFAULT_ROUNDS + 1],
        rks[DEFAULT_ROUNDS + 2],
    );
    ts[0] = t;
    let mut i = 0usize;
    while i < DEFAULT_ROUNDS {
        t = tweak_step(t);
        ts[i + 1] = t;
        i += 1;
    }

    let mut s = bytes_to_state(ct);
    s = xor_state(s, xor_state(rks[DEFAULT_ROUNDS], mask_inj(ts[DEFAULT_ROUNDS])));

    let mut r = DEFAULT_ROUNDS;
    while r > 0 {
        r -= 1;
        if r < DEFAULT_ROUNDS - 1 {
            s = mix_x(s);
        }
        s = inv_shift_r(s, r);
        s = sub_nibbles(s);
        s = xor_state(s, xor_state(rks[r], mask_inj(ts[r])));
    }

    let res = state_to_bytes(s);
    zeroize_states(&mut ts);
    zeroize_state(&mut t);
    zeroize_state(&mut s);
    res
}

/// One-shot 32-byte block encryption under 256-bit key and 256-bit tweak.
pub fn encrypt_block(key: &[u8; 32], tweak: &[u8; 32], pt: &[u8; 32]) -> [u8; 32] {
    let mut rks = expand_key(key);
    let out = encrypt_block_with_rks(&rks, tweak, pt);
    zeroize_states(&mut rks);
    out
}

/// One-shot 32-byte block decryption under 256-bit key and 256-bit tweak.
pub fn decrypt_block(key: &[u8; 32], tweak: &[u8; 32], ct: &[u8; 32]) -> [u8; 32] {
    let mut rks = expand_key(key);
    let out = decrypt_block_with_rks(&rks, tweak, ct);
    zeroize_states(&mut rks);
    out
}

/// Tweakable Davies-Meyer compression: `E_K^L(R) XOR R`.
#[inline]
pub fn tdm_compress_1x(
    rks: &RoundKeys,
    left: &[u8; 32],
    right: &[u8; 32],
) -> [u8; 32] {
    let mut out = encrypt_block_with_rks(rks, left, right);
    let mut i = 0usize;
    while i < 32 {
        out[i] ^= right[i];
        i += 1;
    }
    out
}
