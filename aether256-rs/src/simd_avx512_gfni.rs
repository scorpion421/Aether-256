//! Horizontal 8x AVX-512 + GFNI bitslice kernel for Aether-256 v0.5/v0.6.
//!
//! Uses `vgf2p8affineqb` (`_mm512_gf2p8affine_epi64_epi8`) to replace the 4-nibble LUT
//! expansion in `permute_word_8x` (4 ops instead of 22) and the 7-mask bit-shift network
//! in `shift_z_word_8x` (6 ops instead of 19), while hoisting all loop-invariant ZMM
//! constants outside the 36-round loop to eliminate register spills.
//!
//! 100% bit-identical to the frozen Aether-256 v0.5 specification (`TV1..TV5`, `SIV-TV1`)
//! and strictly constant-time (zero data-dependent branches or memory accesses).

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

use crate::state::{pack_plane16, unpack_plane16, State, DEFAULT_ROUNDS, INJ_MASK};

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

/// Hoisted ZMM constants kept live across the 36-round kernel (11 ZMMs + 8 state/tweak = 19/32 ZMMs).
struct GfniConsts {
    inj_mask: __m512i,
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn dup128_avx512(tbl: [u8; 16]) -> __m512i {
    let v128 = _mm_loadu_si128(tbl.as_ptr() as *const __m128i);
    _mm512_broadcast_i32x4(v128)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn load_gfni_consts() -> GfniConsts {
    GfniConsts {
        inj_mask: _mm512_set1_epi64(INJ_MASK as i64),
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn rot16_word_8x<const L: u32, const R: u32>(w: __m512i) -> __m512i {
    _mm512_or_si512(_mm512_slli_epi16(w, L), _mm512_srli_epi16(w, R))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn blend4_u16_8x(l0: __m512i, l1: __m512i, l2: __m512i, l3: __m512i) -> __m512i {
    let lo = _mm512_mask_blend_epi16(0x2222_2222, l0, l1);
    let hi = _mm512_mask_blend_epi16(0x8888_8888, l2, l3);
    _mm512_mask_blend_epi16(0xCCCC_CCCC, lo, hi)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn shift_y_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    let r1 = rot16_word_8x::<4, 12>(w);
    let r2 = _mm512_shuffle_epi8(w, c.swap_u16);
    let r3 = rot16_word_8x::<12, 4>(w);
    blend4_u16_8x(w, r1, r2, r3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn shift_y_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        shift_y_word_8x_gfni(s[0], c),
        shift_y_word_8x_gfni(s[1], c),
        shift_y_word_8x_gfni(s[2], c),
        shift_y_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn shift_z_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    let r1 = _mm512_gf2p8affine_epi64_epi8::<0>(w, c.m_rot4_1);
    let r2 = _mm512_gf2p8affine_epi64_epi8::<0>(w, c.m_rot4_2);
    let r3 = _mm512_gf2p8affine_epi64_epi8::<0>(w, c.m_rot4_3);
    blend4_u16_8x(w, r1, r2, r3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn shift_z_8x_gfni(s: State8x, c: &GfniConsts) -> State8x {
    [
        shift_z_word_8x_gfni(s[0], c),
        shift_z_word_8x_gfni(s[1], c),
        shift_z_word_8x_gfni(s[2], c),
        shift_z_word_8x_gfni(s[3], c),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn xor_state_8x(a: State8x, b: State8x) -> State8x {
    [
        _mm512_xor_si512(a[0], b[0]),
        _mm512_xor_si512(a[1], b[1]),
        _mm512_xor_si512(a[2], b[2]),
        _mm512_xor_si512(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn mul_alpha_8x(s: State8x) -> State8x {
    [s[1], s[2], _mm512_xor_si512(s[3], s[0]), s[0]]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn permute_word_8x_gfni(w: __m512i, c: &GfniConsts) -> __m512i {
    // 4-instruction GFNI mul7: m = gfni(w, M_MUL7_SAME) ^ gfni(swap_u16(w), M_MUL7_CROSS)
    let w_sw = _mm512_shuffle_epi8(w, c.swap_u16);
    let m = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8::<0>(w, c.m_mul7_same),
        _mm512_gf2p8affine_epi64_epi8::<0>(w_sw, c.m_mul7_cross),
    );
    let r0 = rot16_word_8x::<1, 15>(m);
    let r1 = rot16_word_8x::<2, 14>(m);
    let r2 = rot16_word_8x::<3, 13>(m);
    let r3 = rot16_word_8x::<5, 11>(m);
    let rot_lanes = blend4_u16_8x(r0, r1, r2, r3);
    _mm512_shuffle_epi8(rot_lanes, c.shuf_lanes)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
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

    let mut out = [_mm512_setzero_si512(); 4];
    let mut k = 0usize;
    while k < 4 {
        let mk = blend4_u16_8x(m1[k], m2[k], m3[k], m5[k]);
        let tap = _mm512_and_si512(_mm512_srli_epi64(mk, 60), c.one);
        out[k] = _mm512_xor_si512(mk, tap);
        k += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn state_to_bytes_local(s: State) -> [u8; 32] {
    let [r3, r2, r1, r0] = s;
    let mut out = [0u8; 32];
    let mut lane = 0usize;
    while lane < 4 {
        let sh = lane * 16;
        let w = unpack_plane16(r0 >> sh)
            | (unpack_plane16(r1 >> sh) << 1)
            | (unpack_plane16(r2 >> sh) << 2)
            | (unpack_plane16(r3 >> sh) << 3);
        let bytes = w.to_le_bytes();
        let base = lane * 8;
        out[base..base + 8].copy_from_slice(&bytes);
        lane += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn broadcast_state_8x(st: State) -> State8x {
    [
        _mm512_set1_epi64(st[0] as i64),
        _mm512_set1_epi64(st[1] as i64),
        _mm512_set1_epi64(st[2] as i64),
        _mm512_set1_epi64(st[3] as i64),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn transpose_8x_load(blocks: &[[u8; 32]; 8]) -> State8x {
    let mut s = [[0u64; 4]; 8];
    let mut b = 0usize;
    while b < 8 {
        s[b] = bytes_to_state_local(&blocks[b]);
        b += 1;
    }
    let mut out = [_mm512_setzero_si512(); 4];
    let mut p = 0usize;
    while p < 4 {
        out[p] = _mm512_set_epi64(
            s[7][p] as i64,
            s[6][p] as i64,
            s[5][p] as i64,
            s[4][p] as i64,
            s[3][p] as i64,
            s[2][p] as i64,
            s[1][p] as i64,
            s[0][p] as i64,
        );
        p += 1;
    }
    for st in s.iter_mut() {
        for word in st.iter_mut() {
            write_volatile(word as *mut u64, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn transpose_8x_store(s: State8x) -> [[u8; 32]; 8] {
    let mut planes = [[0u64; 8]; 4];
    let mut p = 0usize;
    while p < 4 {
        _mm512_storeu_si512(planes[p].as_mut_ptr() as *mut __m512i, s[p]);
        p += 1;
    }
    let mut out = [[0u8; 32]; 8];
    let mut b = 0usize;
    while b < 8 {
        out[b] = state_to_bytes_local([planes[0][b], planes[1][b], planes[2][b], planes[3][b]]);
        b += 1;
    }
    for row in planes.iter_mut() {
        for word in row.iter_mut() {
            write_volatile(word as *mut u64, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn zeroize_state8x(s: &mut State8x) {
    for v in s.iter_mut() {
        write_volatile(v as *mut __m512i, _mm512_setzero_si512());
    }
    compiler_fence(Ordering::SeqCst);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
#[inline]
unsafe fn encrypt_state_8x_gfni(
    rks: &[State; DEFAULT_ROUNDS + 1],
    mut t: State8x,
    mut s: State8x,
) -> State8x {
    let c = load_gfni_consts();
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        let rk_even = broadcast_state_8x(rks[r_even]);
        let mut p = 0usize;
        while p < 4 {
            let tk_inj = _mm512_and_si512(t[p], c.inj_mask);
            s[p] = _mm512_ternarylogic_epi64(s[p], rk_even[p], tk_inj, 0x96);
            p += 1;
        }
        s = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s), &c), &c);
        t = tweak_step_8x_gfni(t, &c);

        let r_odd = r_even + 1;
        let rk_odd = broadcast_state_8x(rks[r_odd]);
        let mut p2 = 0usize;
        while p2 < 4 {
            let tk_inj = _mm512_and_si512(t[p2], c.inj_mask);
            s[p2] = _mm512_ternarylogic_epi64(s[p2], rk_odd[p2], tk_inj, 0x96);
            p2 += 1;
        }
        s = mix_x_8x_gfni(shift_z_8x_gfni(sub_nibbles_8x_gfni(s), &c), &c);
        t = tweak_step_8x_gfni(t, &c);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    let rk34 = broadcast_state_8x(rks[34]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm512_and_si512(t[p], c.inj_mask);
        s[p] = _mm512_ternarylogic_epi64(s[p], rk34[p], tk_inj, 0x96);
        p += 1;
    }
    s = mix_x_8x_gfni(shift_y_8x_gfni(sub_nibbles_8x_gfni(s), &c), &c);
    t = tweak_step_8x_gfni(t, &c);

    // Round 35 (odd, final round omits MixX)
    let rk35 = broadcast_state_8x(rks[35]);
    let mut p2 = 0usize;
    while p2 < 4 {
        let tk_inj = _mm512_and_si512(t[p2], c.inj_mask);
        s[p2] = _mm512_ternarylogic_epi64(s[p2], rk35[p2], tk_inj, 0x96);
        p2 += 1;
    }
    s = shift_z_8x_gfni(sub_nibbles_8x_gfni(s), &c);
    t = tweak_step_8x_gfni(t, &c);

    let rk_last = broadcast_state_8x(rks[DEFAULT_ROUNDS]);
    let mut p3 = 0usize;
    while p3 < 4 {
        let tk_inj = _mm512_and_si512(t[p3], c.inj_mask);
        s[p3] = _mm512_ternarylogic_epi64(s[p3], rk_last[p3], tk_inj, 0x96);
        p3 += 1;
    }
    zeroize_state8x(&mut t);
    s
}

/// Encrypt 8 independent 32-byte blocks in parallel using AVX-512 + GFNI.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, and `gfni`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub unsafe fn encrypt_8x_avx512_gfni(
    rks: &[State; DEFAULT_ROUNDS + 1],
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

/// Compute 8 parallel Tweakable Davies-Meyer compressions `E_K^{L_i}(R_i) XOR R_i` using AVX-512 + GFNI.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, and `gfni`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub unsafe fn tdm_compress_8x_avx512_gfni(
    rks: &[State; DEFAULT_ROUNDS + 1],
    lefts: &[[u8; 32]; 8],
    rights: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut out = encrypt_8x_avx512_gfni(rks, lefts, rights);
    let mut b = 0usize;
    while b < 8 {
        let mut i = 0usize;
        while i < 32 {
            out[b][i] ^= rights[b][i];
            i += 1;
        }
        b += 1;
    }
    out
}

/// Generate 8 parallel CTR keystream blocks `E_K^{tag ^ le256(start_idx + b)}(tag)` using AVX-512 + GFNI.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, and `gfni`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub unsafe fn ctr_keystream_8x_avx512_gfni(
    rks: &[State; DEFAULT_ROUNDS + 1],
    tag_v: &[u8; 32],
    start_idx: u64,
) -> [[u8; 32]; 8] {
    let tag_st = bytes_to_state_local(tag_v);
    let mut s = broadcast_state_8x(tag_st);
    let mut cnt_planes = [_mm512_setzero_si512(); 4];
    let mut p = 0u32;
    while p < 4 {
        cnt_planes[3 - (p as usize)] = _mm512_set_epi64(
            pack_plane16(start_idx + 7, p) as i64,
            pack_plane16(start_idx + 6, p) as i64,
            pack_plane16(start_idx + 5, p) as i64,
            pack_plane16(start_idx + 4, p) as i64,
            pack_plane16(start_idx + 3, p) as i64,
            pack_plane16(start_idx + 2, p) as i64,
            pack_plane16(start_idx + 1, p) as i64,
            pack_plane16(start_idx, p) as i64,
        );
        p += 1;
    }
    let mut t = xor_state_8x(s, cnt_planes);
    s = encrypt_state_8x_gfni(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Helper used by tests to verify AVX-512 + GFNI round primitives (including tweak_step) against scalar.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, `avx512vl`, and `gfni`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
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
