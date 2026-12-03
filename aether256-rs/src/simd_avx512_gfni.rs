//! Horizontal 8x/16x AVX-512 + GFNI + VBMI2 bitslice kernel for Aether-256 v1.0.0.
//!
//! Uses `vgf2p8affineqb` (`_mm512_gf2p8affine_epi64_epi8`) with merge-masking for `ShiftZ` /
//! `InvShiftZ` (3 ops per plane) and `permute_word`, `vpshldw` (`_mm512_mask_shldi_epi16` from
//! `avx512vbmi2`) for single-instruction 16-bit rotations in `ShiftY` / `InvShiftY` (3 ops per
//! plane) and `permute_word` (9 ops per plane), masked 32-bit tweak injection, pure AVX-512
//! vectorized pack/unpack, and 2-way interleaved 16-block encrypt/decrypt/CTR/TDM pipelines.
//!
//! 100% bit-identical to the Aether-256 v1.0.0 specification and strictly constant-time
//! (zero data-dependent branches or memory accesses).

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

use crate::state::{pack_plane16, RoundKeys, State, DEFAULT_ROUNDS};

/// Four bit-planes, each holding 8 independent 64-bit block lanes `[b0..b7]`.
pub type State8x = [__m512i; 4];

// Verified GFNI 8x8 bit-matrices (Intel/AMD SDM order: byte (7 - out_bit) holds mask of in_bits).
// Because 7 * (src + 8) == (7 * src) + 8 (mod 16), the 16x16 mul7 permutation decomposes into
// identical diagonal blocks (M_MUL7_SAME) and identical off-diagonal blocks (M_MUL7_CROSS).
const M_MUL7_SAME: u64 = 0x0180_0020_0008_0002;
const M_MUL7_CROSS: u64 = 0x0000_4000_1000_0400;

// 4-bit nibble rotate-left by 1, 2, 3 on both nibbles of every byte for ShiftZ.
const M_ROT4_1: u64 = 0x0801_0204_8010_2040;
const M_ROT4_2: u64 = 0x0408_0102_4080_1020;
const M_ROT4_3: u64 = 0x0204_0801_2040_8010;

/// Hoisted ZMM constants kept live across the 36-round kernel (10 ZMMs + 8 state/tweak = 18/32 ZMMs).
struct GfniConsts {
    one: __m512i,
    shuf_swap16: __m512i,
    shuf_swap16_rot32: __m512i,
    shuf_lanes: __m512i,
    swap_u16: __m512i,
    m_mul7_same: __m512i,
    m_mul7_cross: __m512i,
    m_rot4_1: __m512i,
    m_rot4_2: __m512i,
    m_rot4_3: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn dup128_avx512(tbl: [u8; 16]) -> __m512i {
    let v128 = _mm_loadu_si128(tbl.as_ptr() as *const __m128i);
    _mm512_broadcast_i32x4(v128)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn load_gfni_consts() -> GfniConsts {
    GfniConsts {
        one: _mm512_set1_epi64(1),
        shuf_swap16: dup128_avx512([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]),
        shuf_swap16_rot32: dup128_avx512([6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9]),
        shuf_lanes: dup128_avx512([6, 7, 4, 5, 0, 1, 2, 3, 14, 15, 12, 13, 8, 9, 10, 11]),
        swap_u16: dup128_avx512([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]),
        m_mul7_same: _mm512_set1_epi64(M_MUL7_SAME as i64),
        m_mul7_cross: _mm512_set1_epi64(M_MUL7_CROSS as i64),
        m_rot4_1: _mm512_set1_epi64(M_ROT4_1 as i64),
        m_rot4_2: _mm512_set1_epi64(M_ROT4_2 as i64),
        m_rot4_3: _mm512_set1_epi64(M_ROT4_3 as i64),
    }
}

/// Apply involutory S-box `S_nb2` across 8 blocks (512 parallel S-boxes in 13 instructions).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
pub(crate) unsafe fn sub_nibbles_8x_gfni(s: State8x) -> State8x {
    let [x3, x2, x1, x0] = s;
    let p0 = _mm512_and_si512(x0, x3);
    let p1 = _mm512_andnot_si512(x1, x2);
    let u = _mm512_ternarylogic_epi64(x0, x1, x1, 0xC3);
    let v = _mm512_xor_si512(x2, x3);

    let q0 = _mm512_and_si512(p1, x0);
    let q1 = _mm512_andnot_si512(x1, p0);
    let q2 = _mm512_ternarylogic_epi64(p1, x0, v, 0x28);
    let q3 = _mm512_ternarylogic_epi64(p0, u, v, 0x28);

    let y0 = _mm512_ternarylogic_epi64(u, p1, q1, 0x96);
    let y1 = _mm512_ternarylogic_epi64(x1, p0, q0, 0x96);
    let t2 = _mm512_ternarylogic_epi64(y0, x3, p0, 0x96);
    let y2 = _mm512_xor_si512(t2, q2);
    let y3 = _mm512_ternarylogic_epi64(y1, x2, q3, 0x69);

    [y3, y2, y1, y0]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn blend4_u16_8x(l0: __m512i, l1: __m512i, l2: __m512i, l3: __m512i) -> __m512i {
    let lo = _mm512_mask_blend_epi16(0x2222_2222, l0, l1);
    let hi = _mm512_mask_blend_epi16(0x8888_8888, l2, l3);
    _mm512_mask_blend_epi16(0xCCCC_CCCC, lo, hi)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn shift_y_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 3-op ShiftY using VBMI2 vpshldw + merge-masked byte-swap:
    // u16 lane 0: identity, lane 1: rotl16(4), lane 2: rotl16(8), lane 3: rotl16(12).
    let out = _mm512_mask_shldi_epi16::<4>(w, 0x2222_2222, w, w);
    let out = _mm512_mask_shuffle_epi8(out, 0x3030_3030_3030_3030, w, c.swap_u16);
    _mm512_mask_shldi_epi16::<12>(out, 0x8888_8888, w, w)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn shift_y_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        shift_y_word_8x_gfni(s[0], c),
        shift_y_word_8x_gfni(s[1], c),
        shift_y_word_8x_gfni(s[2], c),
        shift_y_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn inv_shift_y_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 3-op InvShiftY: lane 0 identity, lane 1 rotl16(12), lane 2 rotl16(8), lane 3 rotl16(4).
    let out = _mm512_mask_shldi_epi16::<12>(w, 0x2222_2222, w, w);
    let out = _mm512_mask_shuffle_epi8(out, 0x3030_3030_3030_3030, w, c.swap_u16);
    _mm512_mask_shldi_epi16::<4>(out, 0x8888_8888, w, w)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn inv_shift_y_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        inv_shift_y_word_8x_gfni(s[0], c),
        inv_shift_y_word_8x_gfni(s[1], c),
        inv_shift_y_word_8x_gfni(s[2], c),
        inv_shift_y_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn shift_z_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 3-op ShiftZ using merge-masked vgf2p8affineqb across u16 lanes 1, 2, 3.
    let out = _mm512_mask_gf2p8affine_epi64_epi8::<0>(w, 0x0C0C_0C0C_0C0C_0C0C, w, c.m_rot4_1);
    let out = _mm512_mask_gf2p8affine_epi64_epi8::<0>(out, 0x3030_3030_3030_3030, w, c.m_rot4_2);
    _mm512_mask_gf2p8affine_epi64_epi8::<0>(out, 0xC0C0_C0C0_C0C0_C0C0, w, c.m_rot4_3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn shift_z_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        shift_z_word_8x_gfni(s[0], c),
        shift_z_word_8x_gfni(s[1], c),
        shift_z_word_8x_gfni(s[2], c),
        shift_z_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn inv_shift_z_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 3-op InvShiftZ: reuses GfniConsts swapping rotl4(3) on lane 1 and rotl4(1) on lane 3.
    let out = _mm512_mask_gf2p8affine_epi64_epi8::<0>(w, 0x0C0C_0C0C_0C0C_0C0C, w, c.m_rot4_3);
    let out = _mm512_mask_gf2p8affine_epi64_epi8::<0>(out, 0x3030_3030_3030_3030, w, c.m_rot4_2);
    _mm512_mask_gf2p8affine_epi64_epi8::<0>(out, 0xC0C0_C0C0_C0C0_C0C0, w, c.m_rot4_1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn inv_shift_z_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        inv_shift_z_word_8x_gfni(s[0], c),
        inv_shift_z_word_8x_gfni(s[1], c),
        inv_shift_z_word_8x_gfni(s[2], c),
        inv_shift_z_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn xor_state_8x(a: State8x, b: State8x) -> State8x {
    [
        _mm512_xor_si512(a[0], b[0]),
        _mm512_xor_si512(a[1], b[1]),
        _mm512_xor_si512(a[2], b[2]),
        _mm512_xor_si512(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn mul_alpha_8x(s: State8x) -> State8x {
    [s[1], s[2], _mm512_xor_si512(s[3], s[0]), s[0]]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn mix_x_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    let a = mul_alpha_8x(s);
    let b = mul_alpha_8x(a);
    let ab = xor_state_8x(a, b);

    let mut out = [_mm512_setzero_si512(); 4];
    let mut k = 0usize;
    while k < 4 {
        let t_a = _mm512_shuffle_epi8(a[k], c.shuf_swap16);
        let t_b = _mm512_shuffle_epi32(b[k], 0xB1);
        let t_c = _mm512_shuffle_epi8(ab[k], c.shuf_swap16_rot32);
        let sa_b = _mm512_ternarylogic_epi64(s[k], t_a, t_b, 0x96);
        out[k] = _mm512_xor_si512(sa_b, t_c);
        k += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn permute_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 4-op GFNI mul7 + 4-op merge-masked VBMI2 vpshldw + 1-op lane shuffle = 9 ops total.
    let w_sw = _mm512_shuffle_epi8(w, c.swap_u16);
    let m = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8::<0>(w, c.m_mul7_same),
        _mm512_gf2p8affine_epi64_epi8::<0>(w_sw, c.m_mul7_cross),
    );
    let rot_lanes = _mm512_shldi_epi16::<1>(m, m);
    let rot_lanes = _mm512_mask_shldi_epi16::<2>(rot_lanes, 0x2222_2222, m, m);
    let rot_lanes = _mm512_mask_shldi_epi16::<3>(rot_lanes, 0x4444_4444, m, m);
    let rot_lanes = _mm512_mask_shldi_epi16::<5>(rot_lanes, 0x8888_8888, m, m);
    _mm512_shuffle_epi8(rot_lanes, c.shuf_lanes)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn tweak_step_8x_gfni(t: State8x, c: &GfniConsts) -> State8x {
    let p = [
        permute_word_8x_gfni(t[0], c),
        permute_word_8x_gfni(t[1], c),
        permute_word_8x_gfni(t[2], c),
        permute_word_8x_gfni(t[3], c),
    ];
    let m1 = mul_alpha_8x(p);
    let m2 = mul_alpha_8x(m1);
    let m3 = mul_alpha_8x(m2);
    let m5 = mul_alpha_8x(mul_alpha_8x(m3));

    let mut mk = [_mm512_setzero_si512(); 4];
    let mut k = 0usize;
    while k < 4 {
        mk[k] = blend4_u16_8x(m1[k], m2[k], m3[k], m5[k]);
        k += 1;
    }
    let b0 = _mm512_and_si512(_mm512_srli_epi64(mk[0], 60), c.one);
    let b1 = _mm512_and_si512(_mm512_srli_epi64(mk[1], 60), c.one);
    let b2 = _mm512_and_si512(_mm512_srli_epi64(mk[2], 60), c.one);
    let b3 = _mm512_and_si512(_mm512_srli_epi64(mk[3], 60), c.one);
    [
        _mm512_xor_si512(mk[0], b0),
        _mm512_ternarylogic_epi64(mk[1], b0, b1, 0x96),
        _mm512_xor_si512(mk[2], b3),
        _mm512_ternarylogic_epi64(mk[3], b0, b2, 0x96),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn tweak_whiten_8x_gfni(t_in: State8x, rks: &RoundKeys, c: &GfniConsts) -> State8x {
    let rk0 = broadcast_state_8x(rks[DEFAULT_ROUNDS + 1]);
    let rk1 = broadcast_state_8x(rks[DEFAULT_ROUNDS + 2]);
    let t = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(xor_state_8x(t_in, rk0)), c), c);
    mix_x_8x_gfni(shift_z_8x_gfni(sub_nibbles_8x_gfni(xor_state_8x(t, rk1)), c), c)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn bytes_to_state_local(b: &[u8; 32]) -> State {
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);

    let mut out = [0u64; 4];
    let mut p = 0u32;
    while p < 4 {
        out[3 - (p as usize)] = pack_plane16(w0, p)
            | (pack_plane16(w1, p) << 16)
            | (pack_plane16(w2, p) << 32)
            | (pack_plane16(w3, p) << 48);
        p += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn broadcast_state_8x(st: State) -> State8x {
    [
        _mm512_set1_epi64(st[0] as i64),
        _mm512_set1_epi64(st[1] as i64),
        _mm512_set1_epi64(st[2] as i64),
        _mm512_set1_epi64(st[3] as i64),
    ]
}

/// Bitwise multiplex `(a & mask) | (b & !mask)` via single-instruction `vpternlogq(0xE4)`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn bit_mux(a: __m512i, b: __m512i, mask: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64(a, b, mask, 0xE4)
}

/// Pure AVX-512 vectorized pack of 4 ZMMs `[blk0|blk1, blk2|blk3, blk4|blk5, blk6|blk7]`
/// into bitslice `State8x = [r3, r2, r1, r0]`. Zero scalar loops and zero stack buffers.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn pack_zmms_to_8x(z: [__m512i; 4]) -> State8x {
    let e02 = _mm512_shuffle_i64x2::<0x44>(z[0], z[1]);
    let o13 = _mm512_shuffle_i64x2::<0xEE>(z[0], z[1]);
    let e46 = _mm512_shuffle_i64x2::<0x44>(z[2], z[3]);
    let o57 = _mm512_shuffle_i64x2::<0xEE>(z[2], z[3]);

    let idx_lo16 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
    let idx_hi16 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

    let e_lo = _mm512_permutex2var_epi64(e02, idx_lo16, e46);
    let e_hi = _mm512_permutex2var_epi64(e02, idx_hi16, e46);
    let o_lo = _mm512_permutex2var_epi64(o13, idx_lo16, o57);
    let o_hi = _mm512_permutex2var_epi64(o13, idx_hi16, o57);

    let shuf_deint = dup128_avx512([0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]);
    let d_elo = _mm512_shuffle_epi8(e_lo, shuf_deint);
    let d_ehi = _mm512_shuffle_epi8(e_hi, shuf_deint);
    let d_olo = _mm512_shuffle_epi8(o_lo, shuf_deint);
    let d_ohi = _mm512_shuffle_epi8(o_hi, shuf_deint);

    let e01 = _mm512_unpacklo_epi32(d_elo, d_ehi);
    let e23 = _mm512_unpackhi_epi32(d_elo, d_ehi);
    let o01 = _mm512_unpacklo_epi32(d_olo, d_ohi);
    let o23 = _mm512_unpackhi_epi32(d_olo, d_ohi);

    let out0 = _mm512_unpacklo_epi64(e01, o01);
    let out1 = _mm512_unpackhi_epi64(e01, o01);
    let out2 = _mm512_unpacklo_epi64(e23, o23);
    let out3 = _mm512_unpackhi_epi64(e23, o23);

    let m0f = _mm512_set1_epi8(0x0F);
    let n00 = bit_mux(out0, _mm512_slli_epi64(out2, 4), m0f);
    let n10 = bit_mux(_mm512_srli_epi64(out0, 4), out2, m0f);
    let n01 = bit_mux(out1, _mm512_slli_epi64(out3, 4), m0f);
    let n11 = bit_mux(_mm512_srli_epi64(out1, 4), out3, m0f);

    let m33 = _mm512_set1_epi8(0x33);
    let a0 = bit_mux(n00, _mm512_slli_epi64(n01, 2), m33);
    let b0 = bit_mux(_mm512_srli_epi64(n00, 2), n01, m33);
    let a1 = bit_mux(n10, _mm512_slli_epi64(n11, 2), m33);
    let b1 = bit_mux(_mm512_srli_epi64(n10, 2), n11, m33);

    let m55 = _mm512_set1_epi8(0x55);
    let r0 = bit_mux(a0, _mm512_slli_epi64(a1, 1), m55);
    let r1 = bit_mux(_mm512_srli_epi64(a0, 1), a1, m55);
    let r2 = bit_mux(b0, _mm512_slli_epi64(b1, 1), m55);
    let r3 = bit_mux(_mm512_srli_epi64(b0, 1), b1, m55);

    [r3, r2, r1, r0]
}

/// Pure AVX-512 vectorized unpack of bitslice `State8x = [r3, r2, r1, r0]`
/// into 4 ZMMs `[blk0|blk1, blk2|blk3, blk4|blk5, blk6|blk7]`. Zero scalar loops or stack spills.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn unpack_8x_to_zmms(s: State8x) -> [__m512i; 4] {
    let [r3, r2, r1, r0] = s;

    let m55 = _mm512_set1_epi8(0x55);
    let a0 = bit_mux(r0, _mm512_slli_epi64(r1, 1), m55);
    let a1 = bit_mux(_mm512_srli_epi64(r0, 1), r1, m55);
    let b0 = bit_mux(r2, _mm512_slli_epi64(r3, 1), m55);
    let b1 = bit_mux(_mm512_srli_epi64(r2, 1), r3, m55);

    let m33 = _mm512_set1_epi8(0x33);
    let n00 = bit_mux(a0, _mm512_slli_epi64(b0, 2), m33);
    let n01 = bit_mux(_mm512_srli_epi64(a0, 2), b0, m33);
    let n10 = bit_mux(a1, _mm512_slli_epi64(b1, 2), m33);
    let n11 = bit_mux(_mm512_srli_epi64(a1, 2), b1, m33);

    let m0f = _mm512_set1_epi8(0x0F);
    let out0 = bit_mux(n00, _mm512_slli_epi64(n10, 4), m0f);
    let out2 = bit_mux(_mm512_srli_epi64(n00, 4), n10, m0f);
    let out1 = bit_mux(n01, _mm512_slli_epi64(n11, 4), m0f);
    let out3 = bit_mux(_mm512_srli_epi64(n01, 4), n11, m0f);

    let t01_e = _mm512_unpacklo_epi8(out0, out1);
    let t23_e = _mm512_unpacklo_epi8(out2, out3);
    let e_lo = _mm512_unpacklo_epi16(t01_e, t23_e);
    let e_hi = _mm512_unpackhi_epi16(t01_e, t23_e);

    let t01_o = _mm512_unpackhi_epi8(out0, out1);
    let t23_o = _mm512_unpackhi_epi8(out2, out3);
    let o_lo = _mm512_unpacklo_epi16(t01_o, t23_o);
    let o_hi = _mm512_unpackhi_epi16(t01_o, t23_o);

    let idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    let idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);

    let e02 = _mm512_permutex2var_epi64(e_lo, idx_lo, e_hi);
    let o13 = _mm512_permutex2var_epi64(o_lo, idx_lo, o_hi);
    let e46 = _mm512_permutex2var_epi64(e_lo, idx_hi, e_hi);
    let o57 = _mm512_permutex2var_epi64(o_lo, idx_hi, o_hi);

    [
        _mm512_shuffle_i64x2::<0x44>(e02, o13),
        _mm512_shuffle_i64x2::<0xEE>(e02, o13),
        _mm512_shuffle_i64x2::<0x44>(e46, o57),
        _mm512_shuffle_i64x2::<0xEE>(e46, o57),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn transpose_8x_load(blocks: &[[u8; 32]; 8]) -> State8x {
    let ptr = blocks.as_ptr() as *const __m512i;
    let z = [
        _mm512_loadu_si512(ptr),
        _mm512_loadu_si512(ptr.add(1)),
        _mm512_loadu_si512(ptr.add(2)),
        _mm512_loadu_si512(ptr.add(3)),
    ];
    pack_zmms_to_8x(z)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn transpose_8x_store(s: State8x) -> [[u8; 32]; 8] {
    let z = unpack_8x_to_zmms(s);
    let mut out = [[0u8; 32]; 8];
    let ptr = out.as_mut_ptr() as *mut __m512i;
    _mm512_storeu_si512(ptr, z[0]);
    _mm512_storeu_si512(ptr.add(1), z[1]);
    _mm512_storeu_si512(ptr.add(2), z[2]);
    _mm512_storeu_si512(ptr.add(3), z[3]);
    out
}

/// Pure AVX-512 bitslice packing of 8 consecutive 64-bit CTR counters `[start..start+8)`
/// into lane 0 (`u16` bits `0..15`) of `State8x = [r3, r2, r1, r0]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn pack_ctr_8x(start_idx: u64) -> State8x {
    let v = _mm512_add_epi64(
        _mm512_set1_epi64(start_idx as i64),
        _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0),
    );
    let m11 = _mm512_set1_epi64(0x1111_1111_1111_1111u64 as i64);
    let m03 = _mm512_set1_epi64(0x0303_0303_0303_0303u64 as i64);
    let m0f = _mm512_set1_epi64(0x000F_000F_000F_000Fu64 as i64);
    let mff = _mm512_set1_epi64(0x0000_00FF_0000_00FFu64 as i64);
    let mffff = _mm512_set1_epi64(0x0000_0000_0000_FFFFu64 as i64);

    let mut out = [_mm512_setzero_si512(); 4];
    let mut p = 0usize;
    while p < 4 {
        let shifted = match p {
            0 => v,
            1 => _mm512_srli_epi64(v, 1),
            2 => _mm512_srli_epi64(v, 2),
            _ => _mm512_srli_epi64(v, 3),
        };
        let mut t = _mm512_and_si512(shifted, m11);
        t = _mm512_ternarylogic_epi64(t, _mm512_srli_epi64(t, 3), m03, 0xA8);
        t = _mm512_ternarylogic_epi64(t, _mm512_srli_epi64(t, 6), m0f, 0xA8);
        t = _mm512_ternarylogic_epi64(t, _mm512_srli_epi64(t, 12), mff, 0xA8);
        out[3 - p] = _mm512_ternarylogic_epi64(t, _mm512_srli_epi64(t, 24), mffff, 0xA8);
        p += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn zeroize_state8x(s: &mut State8x) {
    for v in s.iter_mut() {
        write_volatile(v as *mut __m512i, _mm512_setzero_si512());
    }
    compiler_fence(Ordering::SeqCst);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn zeroize_zmm4(z: &mut [__m512i; 4]) {
    for v in z.iter_mut() {
        write_volatile(v as *mut __m512i, _mm512_setzero_si512());
    }
    compiler_fence(Ordering::SeqCst);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn add_rk_tweak_8x(s: &mut State8x, rk: State8x, t: State8x) {
    let mut p = 0usize;
    while p < 4 {
        let sr = _mm512_xor_si512(s[p], rk[p]);
        // INJ_MASK = 0x0000_0000_FFFF_FFFF -> even u32 lanes (0x5555).
        s[p] = _mm512_mask_xor_epi32(sr, 0x5555, sr, t[p]);
        p += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
unsafe fn encrypt_state_8x_gfni_with_consts(
    rks: &RoundKeys,
    t_in: State8x,
    mut s: State8x,
    c: &GfniConsts,
) -> State8x {
    let mut t = tweak_whiten_8x_gfni(t_in, rks, c);
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[r_even]), t);
        s = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s), c), c);
        t = tweak_step_8x_gfni(t, c);

        let r_odd = r_even + 1;
        add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[r_odd]), t);
        s = mix_x_8x_gfni(shift_z_8x_gfni(sub_nibbles_8x_gfni(s), c), c);
        t = tweak_step_8x_gfni(t, c);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[34]), t);
    s = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s), c), c);
    t = tweak_step_8x_gfni(t, c);

    // Round 35 (odd, final round omits MixX)
    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[35]), t);
    s = shift_z_8x_gfni(sub_nibbles_8x_gfni(s), c);
    t = tweak_step_8x_gfni(t, c);

    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[DEFAULT_ROUNDS]), t);
    zeroize_state8x(&mut t);
    s
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
unsafe fn encrypt_state_16x_gfni_with_consts(
    rks: &RoundKeys,
    t0_in: State8x,
    mut s0: State8x,
    t1_in: State8x,
    mut s1: State8x,
    c: &GfniConsts,
) -> (State8x, State8x) {
    let mut t0 = tweak_whiten_8x_gfni(t0_in, rks, c);
    let mut t1 = tweak_whiten_8x_gfni(t1_in, rks, c);
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        let rk_even = broadcast_state_8x(rks[r_even]);
        add_rk_tweak_8x(&mut s0, rk_even, t0);
        add_rk_tweak_8x(&mut s1, rk_even, t1);
        s0 = sub_nibbles_8x_gfni(s0);
        s1 = sub_nibbles_8x_gfni(s1);
        s0 = shift_y_8x_gfni(s0, c);
        s1 = shift_y_8x_gfni(s1, c);
        s0 = mix_x_8x_gfni(s0, c);
        s1 = mix_x_8x_gfni(s1, c);
        t0 = tweak_step_8x_gfni(t0, c);
        t1 = tweak_step_8x_gfni(t1, c);

        let r_odd = r_even + 1;
        let rk_odd = broadcast_state_8x(rks[r_odd]);
        add_rk_tweak_8x(&mut s0, rk_odd, t0);
        add_rk_tweak_8x(&mut s1, rk_odd, t1);
        s0 = sub_nibbles_8x_gfni(s0);
        s1 = sub_nibbles_8x_gfni(s1);
        s0 = shift_z_8x_gfni(s0, c);
        s1 = shift_z_8x_gfni(s1, c);
        s0 = mix_x_8x_gfni(s0, c);
        s1 = mix_x_8x_gfni(s1, c);
        t0 = tweak_step_8x_gfni(t0, c);
        t1 = tweak_step_8x_gfni(t1, c);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    let rk34 = broadcast_state_8x(rks[34]);
    add_rk_tweak_8x(&mut s0, rk34, t0);
    add_rk_tweak_8x(&mut s1, rk34, t1);
    s0 = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s0), c), c);
    s1 = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s1), c), c);
    t0 = tweak_step_8x_gfni(t0, c);
    t1 = tweak_step_8x_gfni(t1, c);

    // Round 35 (odd, final round omits MixX)
    let rk35 = broadcast_state_8x(rks[35]);
    add_rk_tweak_8x(&mut s0, rk35, t0);
    add_rk_tweak_8x(&mut s1, rk35, t1);
    s0 = shift_z_8x_gfni(sub_nibbles_8x_gfni(s0), c);
    s1 = shift_z_8x_gfni(sub_nibbles_8x_gfni(s1), c);
    t0 = tweak_step_8x_gfni(t0, c);
    t1 = tweak_step_8x_gfni(t1, c);

    let rk_last = broadcast_state_8x(rks[DEFAULT_ROUNDS]);
    add_rk_tweak_8x(&mut s0, rk_last, t0);
    add_rk_tweak_8x(&mut s1, rk_last, t1);
    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    (s0, s1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
unsafe fn decrypt_state_8x_gfni_with_consts(
    rks: &RoundKeys,
    t_in: State8x,
    mut s: State8x,
    c: &GfniConsts,
) -> State8x {
    let mut ts = [[_mm512_setzero_si512(); 4]; DEFAULT_ROUNDS + 1];
    let mut t = tweak_whiten_8x_gfni(t_in, rks, c);
    ts[0] = t;
    let mut i = 0usize;
    while i < DEFAULT_ROUNDS {
        t = tweak_step_8x_gfni(t, c);
        ts[i + 1] = t;
        i += 1;
    }

    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[DEFAULT_ROUNDS]), ts[DEFAULT_ROUNDS]);

    // Round 35 (odd, omits MixX)
    s = sub_nibbles_8x_gfni(inv_shift_z_8x_gfni(s, c));
    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[35]), ts[35]);

    // Round 34 (even, with MixX)
    s = sub_nibbles_8x_gfni(inv_shift_y_8x_gfni(mix_x_8x_gfni(s, c), c));
    add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[34]), ts[34]);

    let mut pair = 17usize;
    while pair > 0 {
        pair -= 1;
        let r_odd = pair * 2 + 1;
        s = sub_nibbles_8x_gfni(inv_shift_z_8x_gfni(mix_x_8x_gfni(s, c), c));
        add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[r_odd]), ts[r_odd]);

        let r_even = pair * 2;
        s = sub_nibbles_8x_gfni(inv_shift_y_8x_gfni(mix_x_8x_gfni(s, c), c));
        add_rk_tweak_8x(&mut s, broadcast_state_8x(rks[r_even]), ts[r_even]);
    }

    let mut z = 0usize;
    while z <= DEFAULT_ROUNDS {
        zeroize_state8x(&mut ts[z]);
        z += 1;
    }
    zeroize_state8x(&mut t);
    s
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
unsafe fn decrypt_state_16x_gfni_with_consts(
    rks: &RoundKeys,
    t0_in: State8x,
    mut s0: State8x,
    t1_in: State8x,
    mut s1: State8x,
    c: &GfniConsts,
) -> (State8x, State8x) {
    let mut ts0 = [[_mm512_setzero_si512(); 4]; DEFAULT_ROUNDS + 1];
    let mut ts1 = [[_mm512_setzero_si512(); 4]; DEFAULT_ROUNDS + 1];
    let mut t0 = tweak_whiten_8x_gfni(t0_in, rks, c);
    let mut t1 = tweak_whiten_8x_gfni(t1_in, rks, c);
    ts0[0] = t0;
    ts1[0] = t1;
    let mut i = 0usize;
    while i < DEFAULT_ROUNDS {
        t0 = tweak_step_8x_gfni(t0, c);
        t1 = tweak_step_8x_gfni(t1, c);
        ts0[i + 1] = t0;
        ts1[i + 1] = t1;
        i += 1;
    }

    let rk_last = broadcast_state_8x(rks[DEFAULT_ROUNDS]);
    add_rk_tweak_8x(&mut s0, rk_last, ts0[DEFAULT_ROUNDS]);
    add_rk_tweak_8x(&mut s1, rk_last, ts1[DEFAULT_ROUNDS]);

    // Round 35 (odd, omits MixX)
    s0 = sub_nibbles_8x_gfni(inv_shift_z_8x_gfni(s0, c));
    s1 = sub_nibbles_8x_gfni(inv_shift_z_8x_gfni(s1, c));
    let rk35 = broadcast_state_8x(rks[35]);
    add_rk_tweak_8x(&mut s0, rk35, ts0[35]);
    add_rk_tweak_8x(&mut s1, rk35, ts1[35]);

    // Round 34 (even, with MixX)
    s0 = sub_nibbles_8x_gfni(inv_shift_y_8x_gfni(mix_x_8x_gfni(s0, c), c));
    s1 = sub_nibbles_8x_gfni(inv_shift_y_8x_gfni(mix_x_8x_gfni(s1, c), c));
    let rk34 = broadcast_state_8x(rks[34]);
    add_rk_tweak_8x(&mut s0, rk34, ts0[34]);
    add_rk_tweak_8x(&mut s1, rk34, ts1[34]);

    let mut pair = 17usize;
    while pair > 0 {
        pair -= 1;
        let r_odd = pair * 2 + 1;
        s0 = mix_x_8x_gfni(s0, c);
        s1 = mix_x_8x_gfni(s1, c);
        s0 = inv_shift_z_8x_gfni(s0, c);
        s1 = inv_shift_z_8x_gfni(s1, c);
        s0 = sub_nibbles_8x_gfni(s0);
        s1 = sub_nibbles_8x_gfni(s1);
        let rk_odd = broadcast_state_8x(rks[r_odd]);
        add_rk_tweak_8x(&mut s0, rk_odd, ts0[r_odd]);
        add_rk_tweak_8x(&mut s1, rk_odd, ts1[r_odd]);

        let r_even = pair * 2;
        s0 = mix_x_8x_gfni(s0, c);
        s1 = mix_x_8x_gfni(s1, c);
        s0 = inv_shift_y_8x_gfni(s0, c);
        s1 = inv_shift_y_8x_gfni(s1, c);
        s0 = sub_nibbles_8x_gfni(s0);
        s1 = sub_nibbles_8x_gfni(s1);
        let rk_even = broadcast_state_8x(rks[r_even]);
        add_rk_tweak_8x(&mut s0, rk_even, ts0[r_even]);
        add_rk_tweak_8x(&mut s1, rk_even, ts1[r_even]);
    }

    let mut z = 0usize;
    while z <= DEFAULT_ROUNDS {
        zeroize_state8x(&mut ts0[z]);
        zeroize_state8x(&mut ts1[z]);
        z += 1;
    }
    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    (s0, s1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn encrypt_state_8x_gfni(
    rks: &RoundKeys,
    t: State8x,
    s: State8x,
) -> State8x {
    let c = load_gfni_consts();
    encrypt_state_8x_gfni_with_consts(rks, t, s, &c)
}

/// Encrypt 8 independent 32-byte blocks in parallel using AVX-512 + GFNI + VBMI2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn encrypt_8x_avx512_gfni(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 8],
    pts: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut t = transpose_8x_load(tweaks);
    let mut s = transpose_8x_load(pts);
    s = encrypt_state_8x_gfni(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Decrypt 8 independent 32-byte blocks in parallel using AVX-512 + GFNI + VBMI2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn decrypt_8x_avx512_gfni(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 8],
    cts: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let c = load_gfni_consts();
    let mut t = transpose_8x_load(tweaks);
    let mut s = transpose_8x_load(cts);
    s = decrypt_state_8x_gfni_with_consts(rks, t, s, &c);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Encrypt 16 independent 32-byte blocks in parallel using 2-way interleaved
/// AVX-512 + GFNI + VBMI2 pipelines.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn encrypt_16x_avx512_gfni(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 16],
    pts: &[[u8; 32]; 16],
) -> [[u8; 32]; 16] {
    let tw_ptr = tweaks.as_ptr() as *const __m512i;
    let pt_ptr = pts.as_ptr() as *const __m512i;
    let mut t0 = pack_zmms_to_8x([
        _mm512_loadu_si512(tw_ptr),
        _mm512_loadu_si512(tw_ptr.add(1)),
        _mm512_loadu_si512(tw_ptr.add(2)),
        _mm512_loadu_si512(tw_ptr.add(3)),
    ]);
    let mut t1 = pack_zmms_to_8x([
        _mm512_loadu_si512(tw_ptr.add(4)),
        _mm512_loadu_si512(tw_ptr.add(5)),
        _mm512_loadu_si512(tw_ptr.add(6)),
        _mm512_loadu_si512(tw_ptr.add(7)),
    ]);
    let mut s0 = pack_zmms_to_8x([
        _mm512_loadu_si512(pt_ptr),
        _mm512_loadu_si512(pt_ptr.add(1)),
        _mm512_loadu_si512(pt_ptr.add(2)),
        _mm512_loadu_si512(pt_ptr.add(3)),
    ]);
    let mut s1 = pack_zmms_to_8x([
        _mm512_loadu_si512(pt_ptr.add(4)),
        _mm512_loadu_si512(pt_ptr.add(5)),
        _mm512_loadu_si512(pt_ptr.add(6)),
        _mm512_loadu_si512(pt_ptr.add(7)),
    ]);
    let c = load_gfni_consts();
    (s0, s1) = encrypt_state_16x_gfni_with_consts(rks, t0, s0, t1, s1, &c);

    let mut z0 = unpack_8x_to_zmms(s0);
    let mut z1 = unpack_8x_to_zmms(s1);
    let mut out = [[0u8; 32]; 16];
    let dst = out.as_mut_ptr() as *mut __m512i;
    _mm512_storeu_si512(dst, z0[0]);
    _mm512_storeu_si512(dst.add(1), z0[1]);
    _mm512_storeu_si512(dst.add(2), z0[2]);
    _mm512_storeu_si512(dst.add(3), z0[3]);
    _mm512_storeu_si512(dst.add(4), z1[0]);
    _mm512_storeu_si512(dst.add(5), z1[1]);
    _mm512_storeu_si512(dst.add(6), z1[2]);
    _mm512_storeu_si512(dst.add(7), z1[3]);

    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    zeroize_state8x(&mut s0);
    zeroize_state8x(&mut s1);
    zeroize_zmm4(&mut z0);
    zeroize_zmm4(&mut z1);
    out
}

/// Decrypt 16 independent 32-byte blocks in parallel using 2-way interleaved
/// AVX-512 + GFNI + VBMI2 pipelines.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn decrypt_16x_avx512_gfni(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 16],
    cts: &[[u8; 32]; 16],
) -> [[u8; 32]; 16] {
    let tw_ptr = tweaks.as_ptr() as *const __m512i;
    let ct_ptr = cts.as_ptr() as *const __m512i;
    let mut t0 = pack_zmms_to_8x([
        _mm512_loadu_si512(tw_ptr),
        _mm512_loadu_si512(tw_ptr.add(1)),
        _mm512_loadu_si512(tw_ptr.add(2)),
        _mm512_loadu_si512(tw_ptr.add(3)),
    ]);
    let mut t1 = pack_zmms_to_8x([
        _mm512_loadu_si512(tw_ptr.add(4)),
        _mm512_loadu_si512(tw_ptr.add(5)),
        _mm512_loadu_si512(tw_ptr.add(6)),
        _mm512_loadu_si512(tw_ptr.add(7)),
    ]);
    let mut s0 = pack_zmms_to_8x([
        _mm512_loadu_si512(ct_ptr),
        _mm512_loadu_si512(ct_ptr.add(1)),
        _mm512_loadu_si512(ct_ptr.add(2)),
        _mm512_loadu_si512(ct_ptr.add(3)),
    ]);
    let mut s1 = pack_zmms_to_8x([
        _mm512_loadu_si512(ct_ptr.add(4)),
        _mm512_loadu_si512(ct_ptr.add(5)),
        _mm512_loadu_si512(ct_ptr.add(6)),
        _mm512_loadu_si512(ct_ptr.add(7)),
    ]);
    let c = load_gfni_consts();
    (s0, s1) = decrypt_state_16x_gfni_with_consts(rks, t0, s0, t1, s1, &c);

    let mut z0 = unpack_8x_to_zmms(s0);
    let mut z1 = unpack_8x_to_zmms(s1);
    let mut out = [[0u8; 32]; 16];
    let dst = out.as_mut_ptr() as *mut __m512i;
    _mm512_storeu_si512(dst, z0[0]);
    _mm512_storeu_si512(dst.add(1), z0[1]);
    _mm512_storeu_si512(dst.add(2), z0[2]);
    _mm512_storeu_si512(dst.add(3), z0[3]);
    _mm512_storeu_si512(dst.add(4), z1[0]);
    _mm512_storeu_si512(dst.add(5), z1[1]);
    _mm512_storeu_si512(dst.add(6), z1[2]);
    _mm512_storeu_si512(dst.add(7), z1[3]);

    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    zeroize_state8x(&mut s0);
    zeroize_state8x(&mut s1);
    zeroize_zmm4(&mut z0);
    zeroize_zmm4(&mut z1);
    out
}

/// Compute 8 parallel Tweakable Davies-Meyer compressions `E_K^{L_i}(R_i) XOR R_i`
/// using AVX-512 + GFNI + VBMI2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn tdm_compress_8x_avx512_gfni(
    rks: &RoundKeys,
    lefts: &[[u8; 32]; 8],
    rights: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut t = transpose_8x_load(lefts);
    let mut r_in = transpose_8x_load(rights);
    let mut s = encrypt_state_8x_gfni(rks, t, r_in);
    s = xor_state_8x(s, r_in);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut r_in);
    zeroize_state8x(&mut s);
    out
}

/// Zero-copy 8x/16x Tweakable Davies-Meyer compression over contiguous 64-byte `(L_i, R_i)` pairs.
///
/// De-interleaves `(L_i, R_i)` directly inside ZMM registers and writes compressed 32-byte
/// digests straight into `out` without intermediate stack arrays.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`, and `pairs_bytes.len() >= 512` and `out.len() >= 8`.
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline]
unsafe fn load_interleaved_8_pairs(p: *const __m512i) -> (State8x, State8x) {
    let p0 = _mm512_loadu_si512(p);
    let p1 = _mm512_loadu_si512(p.add(1));
    let p2 = _mm512_loadu_si512(p.add(2));
    let p3 = _mm512_loadu_si512(p.add(3));
    let p4 = _mm512_loadu_si512(p.add(4));
    let p5 = _mm512_loadu_si512(p.add(5));
    let p6 = _mm512_loadu_si512(p.add(6));
    let p7 = _mm512_loadu_si512(p.add(7));

    let l_zmms = [
        _mm512_shuffle_i64x2::<0x44>(p0, p1),
        _mm512_shuffle_i64x2::<0x44>(p2, p3),
        _mm512_shuffle_i64x2::<0x44>(p4, p5),
        _mm512_shuffle_i64x2::<0x44>(p6, p7),
    ];
    let r_zmms = [
        _mm512_shuffle_i64x2::<0xEE>(p0, p1),
        _mm512_shuffle_i64x2::<0xEE>(p2, p3),
        _mm512_shuffle_i64x2::<0xEE>(p4, p5),
        _mm512_shuffle_i64x2::<0xEE>(p6, p7),
    ];
    (pack_zmms_to_8x(l_zmms), pack_zmms_to_8x(r_zmms))
}

#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
pub(crate) unsafe fn tdm_compress_interleaved_bulk_avx512_gfni(
    rks: &RoundKeys,
    pairs_bytes: &[u8],
    out: &mut [[u8; 32]],
) -> usize {
    let c = load_gfni_consts();
    let max_groups = (pairs_bytes.len() / 512).min(out.len() / 8);
    let mut g = 0usize;
    let in_base = pairs_bytes.as_ptr();
    let out_base = out.as_mut_ptr() as *mut u8;

    let mut t0 = [_mm512_setzero_si512(); 4];
    let mut r0 = [_mm512_setzero_si512(); 4];
    let mut t1 = [_mm512_setzero_si512(); 4];
    let mut r1 = [_mm512_setzero_si512(); 4];
    let mut s0 = [_mm512_setzero_si512(); 4];
    let mut s1 = [_mm512_setzero_si512(); 4];
    let mut z0 = [_mm512_setzero_si512(); 4];
    let mut z1 = [_mm512_setzero_si512(); 4];

    while g + 2 <= max_groups {
        (t0, r0) = load_interleaved_8_pairs(in_base.add(g * 512) as *const __m512i);
        (t1, r1) = load_interleaved_8_pairs(in_base.add((g + 1) * 512) as *const __m512i);
        (s0, s1) = encrypt_state_16x_gfni_with_consts(rks, t0, r0, t1, r1, &c);
        z0 = unpack_8x_to_zmms(xor_state_8x(s0, r0));
        z1 = unpack_8x_to_zmms(xor_state_8x(s1, r1));

        let dst0 = out_base.add(g * 256) as *mut __m512i;
        _mm512_storeu_si512(dst0, z0[0]);
        _mm512_storeu_si512(dst0.add(1), z0[1]);
        _mm512_storeu_si512(dst0.add(2), z0[2]);
        _mm512_storeu_si512(dst0.add(3), z0[3]);

        let dst1 = out_base.add((g + 1) * 256) as *mut __m512i;
        _mm512_storeu_si512(dst1, z1[0]);
        _mm512_storeu_si512(dst1.add(1), z1[1]);
        _mm512_storeu_si512(dst1.add(2), z1[2]);
        _mm512_storeu_si512(dst1.add(3), z1[3]);

        g += 2;
    }

    if g < max_groups {
        (t0, r0) = load_interleaved_8_pairs(in_base.add(g * 512) as *const __m512i);
        s0 = encrypt_state_8x_gfni_with_consts(rks, t0, r0, &c);
        z0 = unpack_8x_to_zmms(xor_state_8x(s0, r0));

        let dst = out_base.add(g * 256) as *mut __m512i;
        _mm512_storeu_si512(dst, z0[0]);
        _mm512_storeu_si512(dst.add(1), z0[1]);
        _mm512_storeu_si512(dst.add(2), z0[2]);
        _mm512_storeu_si512(dst.add(3), z0[3]);
    }

    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut r0);
    zeroize_state8x(&mut t1);
    zeroize_state8x(&mut r1);
    zeroize_state8x(&mut s0);
    zeroize_state8x(&mut s1);
    zeroize_zmm4(&mut z0);
    zeroize_zmm4(&mut z1);
    max_groups * 8
}

/// Generate 8 parallel CTR keystream blocks `E_K^{tag ^ le256(start_idx + b)}(tag)`
/// using AVX-512 + GFNI + VBMI2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn ctr_keystream_8x_avx512_gfni(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    start_idx: u64,
) -> [[u8; 32]; 8] {
    let tag_st = bytes_to_state_local(tag_v);
    let mut s = broadcast_state_8x(tag_st);
    let cnt_planes = pack_ctr_8x(start_idx);
    let mut t = xor_state_8x(s, cnt_planes);
    s = encrypt_state_8x_gfni(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Fused in-place CTR XOR across all full 8-block (256-byte) chunks in `buf`.
///
/// Packs `tag_v` and hoists `GfniConsts` once per slice and XORs keystream ZMMs directly
/// into `buf` without intermediate keystream stack buffers. Returns blocks processed.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
pub(crate) unsafe fn ctr_crypt_bulk_in_place_avx512_gfni(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    base_blk_idx: u64,
    buf: &mut [u8],
) -> usize {
    let n_groups = buf.len() / 256;
    if n_groups == 0 {
        return 0;
    }
    let c = load_gfni_consts();
    let tag_st = bytes_to_state_local(tag_v);
    let mut tag_s8 = broadcast_state_8x(tag_st);
    let base_ptr = buf.as_mut_ptr();
    let mut g = 0usize;

    let mut t0 = [_mm512_setzero_si512(); 4];
    let mut t1 = [_mm512_setzero_si512(); 4];
    let mut ks0 = [_mm512_setzero_si512(); 4];
    let mut ks1 = [_mm512_setzero_si512(); 4];
    let mut z0 = [_mm512_setzero_si512(); 4];
    let mut z1 = [_mm512_setzero_si512(); 4];

    while g + 2 <= n_groups {
        let ctr0 = base_blk_idx.wrapping_add((g * 8) as u64);
        let ctr1 = ctr0.wrapping_add(8);
        t0 = xor_state_8x(tag_s8, pack_ctr_8x(ctr0));
        t1 = xor_state_8x(tag_s8, pack_ctr_8x(ctr1));
        (ks0, ks1) = encrypt_state_16x_gfni_with_consts(rks, t0, tag_s8, t1, tag_s8, &c);
        z0 = unpack_8x_to_zmms(ks0);
        z1 = unpack_8x_to_zmms(ks1);

        let p0 = base_ptr.add(g * 256) as *mut __m512i;
        _mm512_storeu_si512(p0, _mm512_xor_si512(_mm512_loadu_si512(p0), z0[0]));
        _mm512_storeu_si512(p0.add(1), _mm512_xor_si512(_mm512_loadu_si512(p0.add(1)), z0[1]));
        _mm512_storeu_si512(p0.add(2), _mm512_xor_si512(_mm512_loadu_si512(p0.add(2)), z0[2]));
        _mm512_storeu_si512(p0.add(3), _mm512_xor_si512(_mm512_loadu_si512(p0.add(3)), z0[3]));

        let p1 = base_ptr.add((g + 1) * 256) as *mut __m512i;
        _mm512_storeu_si512(p1, _mm512_xor_si512(_mm512_loadu_si512(p1), z1[0]));
        _mm512_storeu_si512(p1.add(1), _mm512_xor_si512(_mm512_loadu_si512(p1.add(1)), z1[1]));
        _mm512_storeu_si512(p1.add(2), _mm512_xor_si512(_mm512_loadu_si512(p1.add(2)), z1[2]));
        _mm512_storeu_si512(p1.add(3), _mm512_xor_si512(_mm512_loadu_si512(p1.add(3)), z1[3]));

        g += 2;
    }

    if g < n_groups {
        let ctr = base_blk_idx.wrapping_add((g * 8) as u64);
        let cnt_planes = pack_ctr_8x(ctr);
        t0 = xor_state_8x(tag_s8, cnt_planes);
        ks0 = encrypt_state_8x_gfni_with_consts(rks, t0, tag_s8, &c);
        z0 = unpack_8x_to_zmms(ks0);

        let p = base_ptr.add(g * 256) as *mut __m512i;
        let d0 = _mm512_xor_si512(_mm512_loadu_si512(p), z0[0]);
        let d1 = _mm512_xor_si512(_mm512_loadu_si512(p.add(1)), z0[1]);
        let d2 = _mm512_xor_si512(_mm512_loadu_si512(p.add(2)), z0[2]);
        let d3 = _mm512_xor_si512(_mm512_loadu_si512(p.add(3)), z0[3]);
        _mm512_storeu_si512(p, d0);
        _mm512_storeu_si512(p.add(1), d1);
        _mm512_storeu_si512(p.add(2), d2);
        _mm512_storeu_si512(p.add(3), d3);
    }

    zeroize_state8x(&mut tag_s8);
    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    zeroize_state8x(&mut ks0);
    zeroize_state8x(&mut ks1);
    zeroize_zmm4(&mut z0);
    zeroize_zmm4(&mut z1);
    n_groups * 8
}

/// Fused copy+XOR CTR across all full 8-block (256-byte) chunks from `src` into `dst`.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`, and `src.len() >= dst.len()`.
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
#[inline(never)]
pub(crate) unsafe fn ctr_crypt_bulk_copy_avx512_gfni(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    base_blk_idx: u64,
    src: &[u8],
    dst: &mut [u8],
) -> usize {
    let n_groups = dst.len().min(src.len()) / 256;
    if n_groups == 0 {
        return 0;
    }
    let c = load_gfni_consts();
    let tag_st = bytes_to_state_local(tag_v);
    let mut tag_s8 = broadcast_state_8x(tag_st);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut g = 0usize;

    let mut t0 = [_mm512_setzero_si512(); 4];
    let mut t1 = [_mm512_setzero_si512(); 4];
    let mut ks0 = [_mm512_setzero_si512(); 4];
    let mut ks1 = [_mm512_setzero_si512(); 4];
    let mut z0 = [_mm512_setzero_si512(); 4];
    let mut z1 = [_mm512_setzero_si512(); 4];

    while g + 2 <= n_groups {
        let ctr0 = base_blk_idx.wrapping_add((g * 8) as u64);
        let ctr1 = ctr0.wrapping_add(8);
        t0 = xor_state_8x(tag_s8, pack_ctr_8x(ctr0));
        t1 = xor_state_8x(tag_s8, pack_ctr_8x(ctr1));
        (ks0, ks1) = encrypt_state_16x_gfni_with_consts(rks, t0, tag_s8, t1, tag_s8, &c);
        z0 = unpack_8x_to_zmms(ks0);
        z1 = unpack_8x_to_zmms(ks1);

        let sp0 = src_ptr.add(g * 256) as *const __m512i;
        let dp0 = dst_ptr.add(g * 256) as *mut __m512i;
        _mm512_storeu_si512(dp0, _mm512_xor_si512(_mm512_loadu_si512(sp0), z0[0]));
        _mm512_storeu_si512(dp0.add(1), _mm512_xor_si512(_mm512_loadu_si512(sp0.add(1)), z0[1]));
        _mm512_storeu_si512(dp0.add(2), _mm512_xor_si512(_mm512_loadu_si512(sp0.add(2)), z0[2]));
        _mm512_storeu_si512(dp0.add(3), _mm512_xor_si512(_mm512_loadu_si512(sp0.add(3)), z0[3]));

        let sp1 = src_ptr.add((g + 1) * 256) as *const __m512i;
        let dp1 = dst_ptr.add((g + 1) * 256) as *mut __m512i;
        _mm512_storeu_si512(dp1, _mm512_xor_si512(_mm512_loadu_si512(sp1), z1[0]));
        _mm512_storeu_si512(dp1.add(1), _mm512_xor_si512(_mm512_loadu_si512(sp1.add(1)), z1[1]));
        _mm512_storeu_si512(dp1.add(2), _mm512_xor_si512(_mm512_loadu_si512(sp1.add(2)), z1[2]));
        _mm512_storeu_si512(dp1.add(3), _mm512_xor_si512(_mm512_loadu_si512(sp1.add(3)), z1[3]));

        g += 2;
    }

    if g < n_groups {
        let ctr = base_blk_idx.wrapping_add((g * 8) as u64);
        let cnt_planes = pack_ctr_8x(ctr);
        t0 = xor_state_8x(tag_s8, cnt_planes);
        ks0 = encrypt_state_8x_gfni_with_consts(rks, t0, tag_s8, &c);
        z0 = unpack_8x_to_zmms(ks0);

        let sp = src_ptr.add(g * 256) as *const __m512i;
        let dp = dst_ptr.add(g * 256) as *mut __m512i;
        let d0 = _mm512_xor_si512(_mm512_loadu_si512(sp), z0[0]);
        let d1 = _mm512_xor_si512(_mm512_loadu_si512(sp.add(1)), z0[1]);
        let d2 = _mm512_xor_si512(_mm512_loadu_si512(sp.add(2)), z0[2]);
        let d3 = _mm512_xor_si512(_mm512_loadu_si512(sp.add(3)), z0[3]);
        _mm512_storeu_si512(dp, d0);
        _mm512_storeu_si512(dp.add(1), d1);
        _mm512_storeu_si512(dp.add(2), d2);
        _mm512_storeu_si512(dp.add(3), d3);
    }

    zeroize_state8x(&mut tag_s8);
    zeroize_state8x(&mut t0);
    zeroize_state8x(&mut t1);
    zeroize_state8x(&mut ks0);
    zeroize_state8x(&mut ks1);
    zeroize_zmm4(&mut z0);
    zeroize_zmm4(&mut z1);
    n_groups * 8
}

/// Helper used by tests to verify AVX-512 + GFNI + VBMI2 round primitives against scalar.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, `gfni`,
/// and `avx512vbmi2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni,avx512vbmi2")]
pub unsafe fn verify_avx512_gfni_round_primitives_once(
    st: State,
) -> (State, State, State, State, State) {
    let c = load_gfni_consts();
    let s8 = broadcast_state_8x(st);
    let sub = transpose_8x_store(sub_nibbles_8x_gfni(s8))[0];
    let sy = transpose_8x_store(shift_y_8x_gfni(s8, &c))[0];
    let sz = transpose_8x_store(shift_z_8x_gfni(s8, &c))[0];
    let mx = transpose_8x_store(mix_x_8x_gfni(s8, &c))[0];
    let tw = transpose_8x_store(tweak_step_8x_gfni(s8, &c))[0];
    (
        bytes_to_state_local(&sub),
        bytes_to_state_local(&sy),
        bytes_to_state_local(&sz),
        bytes_to_state_local(&mx),
        bytes_to_state_local(&tw),
    )
}
