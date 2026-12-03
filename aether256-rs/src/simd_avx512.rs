//! Horizontal 8x AVX-512 bitslice kernel for Aether-256 v1.0.0 (processes 8 independent 256-bit blocks,
//! using a 13-instruction `vpternlogq` S-box over 512 parallel S-boxes).

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

use crate::state::{pack_plane16, unpack_plane16, RoundKeys, State, DEFAULT_ROUNDS, INJ_MASK};

/// Four bit-planes, each holding 8 independent 64-bit block lanes `[b0..b7]`.
pub type State8x = [__m512i; 4];

const fn build_mul7_lut(k: usize, high_byte: bool) -> [u8; 16] {
    let mut lut = [0u8; 16];
    let mut nib = 0usize;
    while nib < 16 {
        let mut res16: u16 = 0;
        let mut bit = 0usize;
        while bit < 4 {
            if ((nib >> bit) & 1) != 0 {
                let src = (k * 4) + bit;
                let dst = (7 * src) & 15;
                res16 |= 1u16 << dst;
            }
            bit += 1;
        }
        lut[nib] = if high_byte {
            ((res16 >> 8) & 0xFF) as u8
        } else {
            (res16 & 0xFF) as u8
        };
        nib += 1;
    }
    lut
}

const LUT_LO_0: [u8; 16] = build_mul7_lut(0, false);
const LUT_LO_1: [u8; 16] = build_mul7_lut(1, false);
const LUT_LO_2: [u8; 16] = build_mul7_lut(2, false);
const LUT_LO_3: [u8; 16] = build_mul7_lut(3, false);

const LUT_HI_0: [u8; 16] = build_mul7_lut(0, true);
const LUT_HI_1: [u8; 16] = build_mul7_lut(1, true);
const LUT_HI_2: [u8; 16] = build_mul7_lut(2, true);
const LUT_HI_3: [u8; 16] = build_mul7_lut(3, true);

#[inline(always)]
unsafe fn dup128_avx512(tbl: [u8; 16]) -> __m512i {
    let v128 = _mm_loadu_si128(tbl.as_ptr() as *const __m128i);
    _mm512_broadcast_i32x4(v128)
}

/// Apply involutory S-box `S_nb2` across 8 blocks (512 parallel S-boxes in 13 instructions).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn sub_nibbles_8x(s: State8x) -> State8x {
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn rot16_word_8x<const L: u32, const R: u32>(w: __m512i) -> __m512i {
    _mm512_or_si512(_mm512_slli_epi16(w, L), _mm512_srli_epi16(w, R))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn blend4_u16_8x(l0: __m512i, l1: __m512i, l2: __m512i, l3: __m512i) -> __m512i {
    let lo = _mm512_mask_blend_epi16(0x2222_2222, l0, l1);
    let hi = _mm512_mask_blend_epi16(0x8888_8888, l2, l3);
    _mm512_mask_blend_epi16(0xCCCC_CCCC, lo, hi)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn shift_y_word_8x(w: __m512i) -> __m512i {
    let r1 = rot16_word_8x::<4, 12>(w);
    let r2 = rot16_word_8x::<8, 8>(w);
    let r3 = rot16_word_8x::<12, 4>(w);
    blend4_u16_8x(w, r1, r2, r3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn shift_y_8x(s: State8x) -> State8x {
    [
        shift_y_word_8x(s[0]),
        shift_y_word_8x(s[1]),
        shift_y_word_8x(s[2]),
        shift_y_word_8x(s[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn inv_shift_y_word_8x(w: __m512i) -> __m512i {
    let r1 = rot16_word_8x::<12, 4>(w);
    let r2 = rot16_word_8x::<8, 8>(w);
    let r3 = rot16_word_8x::<4, 12>(w);
    blend4_u16_8x(w, r1, r2, r3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn inv_shift_y_8x(s: State8x) -> State8x {
    [
        inv_shift_y_word_8x(s[0]),
        inv_shift_y_word_8x(s[1]),
        inv_shift_y_word_8x(s[2]),
        inv_shift_y_word_8x(s[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn shift_z_word_8x(w: __m512i) -> __m512i {
    let m_l0 = _mm512_set1_epi64(0x0000_0000_0000_FFFFu64 as i64);
    let m_l1_a = _mm512_set1_epi64(0x0000_0000_EEEE_0000u64 as i64);
    let m_l1_b = _mm512_set1_epi64(0x0000_0000_1111_0000u64 as i64);
    let m_l2_a = _mm512_set1_epi64(0x0000_CCCC_0000_0000u64 as i64);
    let m_l2_b = _mm512_set1_epi64(0x0000_3333_0000_0000u64 as i64);
    let m_l3_a = _mm512_set1_epi64(0x8888_0000_0000_0000u64 as i64);
    let m_l3_b = _mm512_set1_epi64(0x7777_0000_0000_0000u64 as i64);

    let l0 = _mm512_and_si512(w, m_l0);
    let l1 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 1), m_l1_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 3), m_l1_b),
    );
    let l2 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 2), m_l2_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 2), m_l2_b),
    );
    let l3 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 3), m_l3_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 1), m_l3_b),
    );
    let l012 = _mm512_ternarylogic_epi64(l0, l1, l2, 0xFE);
    _mm512_or_si512(l012, l3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn shift_z_8x(s: State8x) -> State8x {
    [
        shift_z_word_8x(s[0]),
        shift_z_word_8x(s[1]),
        shift_z_word_8x(s[2]),
        shift_z_word_8x(s[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn inv_shift_z_word_8x(w: __m512i) -> __m512i {
    let m_l0 = _mm512_set1_epi64(0x0000_0000_0000_FFFFu64 as i64);
    let m_l1_a = _mm512_set1_epi64(0x0000_0000_8888_0000u64 as i64);
    let m_l1_b = _mm512_set1_epi64(0x0000_0000_7777_0000u64 as i64);
    let m_l2_a = _mm512_set1_epi64(0x0000_CCCC_0000_0000u64 as i64);
    let m_l2_b = _mm512_set1_epi64(0x0000_3333_0000_0000u64 as i64);
    let m_l3_a = _mm512_set1_epi64(0xEEEE_0000_0000_0000u64 as i64);
    let m_l3_b = _mm512_set1_epi64(0x1111_0000_0000_0000u64 as i64);

    let l0 = _mm512_and_si512(w, m_l0);
    let l1 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 3), m_l1_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 1), m_l1_b),
    );
    let l2 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 2), m_l2_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 2), m_l2_b),
    );
    let l3 = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi64(w, 1), m_l3_a),
        _mm512_and_si512(_mm512_srli_epi64(w, 3), m_l3_b),
    );
    let l012 = _mm512_ternarylogic_epi64(l0, l1, l2, 0xFE);
    _mm512_or_si512(l012, l3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn inv_shift_z_8x(s: State8x) -> State8x {
    [
        inv_shift_z_word_8x(s[0]),
        inv_shift_z_word_8x(s[1]),
        inv_shift_z_word_8x(s[2]),
        inv_shift_z_word_8x(s[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn xor_state_8x(a: State8x, b: State8x) -> State8x {
    [
        _mm512_xor_si512(a[0], b[0]),
        _mm512_xor_si512(a[1], b[1]),
        _mm512_xor_si512(a[2], b[2]),
        _mm512_xor_si512(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn mul_alpha_8x(s: State8x) -> State8x {
    [s[1], s[2], _mm512_xor_si512(s[3], s[0]), s[0]]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn mix_x_8x(s: State8x) -> State8x {
    let shuf_swap16 = dup128_avx512([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]);
    let shuf_swap16_rot32 = dup128_avx512([6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9]);

    let a = mul_alpha_8x(s);
    let b = mul_alpha_8x(a);
    let c = xor_state_8x(a, b);

    let mut out = [_mm512_setzero_si512(); 4];
    let mut k = 0usize;
    while k < 4 {
        let t_a = _mm512_shuffle_epi8(a[k], shuf_swap16);
        let t_b = _mm512_shuffle_epi32(b[k], 0xB1);
        let t_c = _mm512_shuffle_epi8(c[k], shuf_swap16_rot32);
        let sa_b = _mm512_ternarylogic_epi64(s[k], t_a, t_b, 0x96);
        out[k] = _mm512_xor_si512(sa_b, t_c);
        k += 1;
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn permute_word_8x(w: __m512i) -> __m512i {
    let nib_mask = _mm512_set1_epi16(0x000Fi16);
    let b0 = _mm512_and_si512(w, nib_mask);
    let b1 = _mm512_and_si512(_mm512_srli_epi16(w, 4), nib_mask);
    let b2 = _mm512_and_si512(_mm512_srli_epi16(w, 8), nib_mask);
    let b3 = _mm512_srli_epi16(w, 12);

    let lo0 = _mm512_shuffle_epi8(dup128_avx512(LUT_LO_0), b0);
    let lo1 = _mm512_shuffle_epi8(dup128_avx512(LUT_LO_1), b1);
    let lo2 = _mm512_shuffle_epi8(dup128_avx512(LUT_LO_2), b2);
    let lo3 = _mm512_shuffle_epi8(dup128_avx512(LUT_LO_3), b3);
    let lo = _mm512_xor_si512(_mm512_ternarylogic_epi64(lo0, lo1, lo2, 0x96), lo3);

    let hi0 = _mm512_shuffle_epi8(dup128_avx512(LUT_HI_0), b0);
    let hi1 = _mm512_shuffle_epi8(dup128_avx512(LUT_HI_1), b1);
    let hi2 = _mm512_shuffle_epi8(dup128_avx512(LUT_HI_2), b2);
    let hi3 = _mm512_shuffle_epi8(dup128_avx512(LUT_HI_3), b3);
    let hi = _mm512_slli_epi16(
        _mm512_xor_si512(_mm512_ternarylogic_epi64(hi0, hi1, hi2, 0x96), hi3),
        8,
    );

    let m = _mm512_xor_si512(lo, hi);
    let r0 = rot16_word_8x::<1, 15>(m);
    let r1 = rot16_word_8x::<2, 14>(m);
    let r2 = rot16_word_8x::<3, 13>(m);
    let r3 = rot16_word_8x::<5, 11>(m);
    let rot_lanes = blend4_u16_8x(r0, r1, r2, r3);

    let shuf_lanes = dup128_avx512([6, 7, 4, 5, 0, 1, 2, 3, 14, 15, 12, 13, 8, 9, 10, 11]);
    _mm512_shuffle_epi8(rot_lanes, shuf_lanes)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(crate) unsafe fn tweak_step_8x(t: State8x) -> State8x {
    let p = [
        permute_word_8x(t[0]),
        permute_word_8x(t[1]),
        permute_word_8x(t[2]),
        permute_word_8x(t[3]),
    ];
    let m1 = mul_alpha_8x(p);
    let m2 = mul_alpha_8x(m1);
    let m3 = mul_alpha_8x(m2);
    let m5 = mul_alpha_8x(mul_alpha_8x(m3));

    let one = _mm512_set1_epi64(1);
    let mut mk = [_mm512_setzero_si512(); 4];
    let mut k = 0usize;
    while k < 4 {
        mk[k] = blend4_u16_8x(m1[k], m2[k], m3[k], m5[k]);
        k += 1;
    }
    let b0 = _mm512_and_si512(_mm512_srli_epi64(mk[0], 60), one);
    let b1 = _mm512_and_si512(_mm512_srli_epi64(mk[1], 60), one);
    let b2 = _mm512_and_si512(_mm512_srli_epi64(mk[2], 60), one);
    let b3 = _mm512_and_si512(_mm512_srli_epi64(mk[3], 60), one);
    [
        _mm512_xor_si512(mk[0], b0),
        _mm512_ternarylogic_epi64(mk[1], b0, b1, 0x96),
        _mm512_xor_si512(mk[2], b3),
        _mm512_ternarylogic_epi64(mk[3], b0, b2, 0x96),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn tweak_whiten_8x(t_in: State8x, rks: &RoundKeys) -> State8x {
    let rk0 = broadcast_state_8x(rks[DEFAULT_ROUNDS + 1]);
    let rk1 = broadcast_state_8x(rks[DEFAULT_ROUNDS + 2]);
    let t = mix_x_8x(shift_y_8x(sub_nibbles_8x(xor_state_8x(t_in, rk0))));
    mix_x_8x(shift_z_8x(sub_nibbles_8x(xor_state_8x(t, rk1))))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn broadcast_state_8x(st: State) -> State8x {
    [
        _mm512_set1_epi64(st[0] as i64),
        _mm512_set1_epi64(st[1] as i64),
        _mm512_set1_epi64(st[2] as i64),
        _mm512_set1_epi64(st[3] as i64),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn zeroize_state8x(s: &mut State8x) {
    for v in s.iter_mut() {
        write_volatile(v as *mut __m512i, _mm512_setzero_si512());
    }
    compiler_fence(Ordering::SeqCst);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn encrypt_state_8x(
    rks: &RoundKeys,
    t_in: State8x,
    mut s: State8x,
) -> State8x {
    let mut t = tweak_whiten_8x(t_in, rks);
    let inj_mask = _mm512_set1_epi64(INJ_MASK as i64);
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        let rk_even = broadcast_state_8x(rks[r_even]);
        let mut p = 0usize;
        while p < 4 {
            let tk_inj = _mm512_and_si512(t[p], inj_mask);
            s[p] = _mm512_ternarylogic_epi64(s[p], rk_even[p], tk_inj, 0x96);
            p += 1;
        }
        s = mix_x_8x(shift_y_8x(sub_nibbles_8x(s)));
        t = tweak_step_8x(t);

        let r_odd = r_even + 1;
        let rk_odd = broadcast_state_8x(rks[r_odd]);
        let mut p2 = 0usize;
        while p2 < 4 {
            let tk_inj = _mm512_and_si512(t[p2], inj_mask);
            s[p2] = _mm512_ternarylogic_epi64(s[p2], rk_odd[p2], tk_inj, 0x96);
            p2 += 1;
        }
        s = mix_x_8x(shift_z_8x(sub_nibbles_8x(s)));
        t = tweak_step_8x(t);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    let rk34 = broadcast_state_8x(rks[34]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm512_and_si512(t[p], inj_mask);
        s[p] = _mm512_ternarylogic_epi64(s[p], rk34[p], tk_inj, 0x96);
        p += 1;
    }
    s = mix_x_8x(shift_y_8x(sub_nibbles_8x(s)));
    t = tweak_step_8x(t);

    // Round 35 (odd, final round omits MixX)
    let rk35 = broadcast_state_8x(rks[35]);
    let mut p2 = 0usize;
    while p2 < 4 {
        let tk_inj = _mm512_and_si512(t[p2], inj_mask);
        s[p2] = _mm512_ternarylogic_epi64(s[p2], rk35[p2], tk_inj, 0x96);
        p2 += 1;
    }
    s = shift_z_8x(sub_nibbles_8x(s));
    t = tweak_step_8x(t);

    let rk_last = broadcast_state_8x(rks[DEFAULT_ROUNDS]);
    let mut p3 = 0usize;
    while p3 < 4 {
        let tk_inj = _mm512_and_si512(t[p3], inj_mask);
        s[p3] = _mm512_ternarylogic_epi64(s[p3], rk_last[p3], tk_inj, 0x96);
        p3 += 1;
    }
    zeroize_state8x(&mut t);
    s
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn decrypt_state_8x(
    rks: &RoundKeys,
    t_in: State8x,
    mut s: State8x,
) -> State8x {
    let mut ts = [[_mm512_setzero_si512(); 4]; DEFAULT_ROUNDS + 1];
    let mut t = tweak_whiten_8x(t_in, rks);
    ts[0] = t;
    let mut i = 0usize;
    while i < DEFAULT_ROUNDS {
        t = tweak_step_8x(t);
        ts[i + 1] = t;
        i += 1;
    }

    let inj_mask = _mm512_set1_epi64(INJ_MASK as i64);
    let rk_last = broadcast_state_8x(rks[DEFAULT_ROUNDS]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm512_and_si512(ts[DEFAULT_ROUNDS][p], inj_mask);
        s[p] = _mm512_ternarylogic_epi64(s[p], rk_last[p], tk_inj, 0x96);
        p += 1;
    }

    // Round 35 (odd, omits MixX)
    s = sub_nibbles_8x(inv_shift_z_8x(s));
    let rk35 = broadcast_state_8x(rks[35]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm512_and_si512(ts[35][p], inj_mask);
        s[p] = _mm512_ternarylogic_epi64(s[p], rk35[p], tk_inj, 0x96);
        p += 1;
    }

    // Round 34 (even, with MixX)
    s = sub_nibbles_8x(inv_shift_y_8x(mix_x_8x(s)));
    let rk34 = broadcast_state_8x(rks[34]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm512_and_si512(ts[34][p], inj_mask);
        s[p] = _mm512_ternarylogic_epi64(s[p], rk34[p], tk_inj, 0x96);
        p += 1;
    }

    let mut pair = 17usize;
    while pair > 0 {
        pair -= 1;
        let r_odd = pair * 2 + 1;
        s = sub_nibbles_8x(inv_shift_z_8x(mix_x_8x(s)));
        let rk_odd = broadcast_state_8x(rks[r_odd]);
        let mut p1 = 0usize;
        while p1 < 4 {
            let tk_inj = _mm512_and_si512(ts[r_odd][p1], inj_mask);
            s[p1] = _mm512_ternarylogic_epi64(s[p1], rk_odd[p1], tk_inj, 0x96);
            p1 += 1;
        }

        let r_even = pair * 2;
        s = sub_nibbles_8x(inv_shift_y_8x(mix_x_8x(s)));
        let rk_even = broadcast_state_8x(rks[r_even]);
        let mut p2 = 0usize;
        while p2 < 4 {
            let tk_inj = _mm512_and_si512(ts[r_even][p2], inj_mask);
            s[p2] = _mm512_ternarylogic_epi64(s[p2], rk_even[p2], tk_inj, 0x96);
            p2 += 1;
        }
    }

    let mut z = 0usize;
    while z <= DEFAULT_ROUNDS {
        zeroize_state8x(&mut ts[z]);
        z += 1;
    }
    zeroize_state8x(&mut t);
    s
}

/// Encrypt 8 independent 32-byte blocks in parallel using AVX-512.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, and `avx512vl`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn encrypt_8x_avx512(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 8],
    pts: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut t = transpose_8x_load(tweaks);
    let mut s = transpose_8x_load(pts);
    s = encrypt_state_8x(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Decrypt 8 independent 32-byte blocks in parallel using AVX-512.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, and `avx512vl`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn decrypt_8x_avx512(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 8],
    cts: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut t = transpose_8x_load(tweaks);
    let mut s = transpose_8x_load(cts);
    s = decrypt_state_8x(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Compute 8 parallel Tweakable Davies-Meyer compressions `E_K^{L_i}(R_i) XOR R_i`.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, and `avx512vl`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn tdm_compress_8x_avx512(
    rks: &RoundKeys,
    lefts: &[[u8; 32]; 8],
    rights: &[[u8; 32]; 8],
) -> [[u8; 32]; 8] {
    let mut out = encrypt_8x_avx512(rks, lefts, rights);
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

/// Generate 8 parallel CTR keystream blocks `E_K^{tag ^ le256(start_idx + b)}(tag)`.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx512f`, `avx512bw`, and `avx512vl`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn ctr_keystream_8x_avx512(
    rks: &RoundKeys,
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
    s = encrypt_state_8x(rks, t, s);
    let out = transpose_8x_store(s);
    zeroize_state8x(&mut t);
    zeroize_state8x(&mut s);
    out
}

/// Helper used by tests to verify AVX-512 round primitives against scalar.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx512f`, `avx512bw`, and `avx512vl`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn verify_avx512_round_primitives_once(st: State) -> (State, State, State, State) {
    let s8 = broadcast_state_8x(st);
    let sub = transpose_8x_store(sub_nibbles_8x(s8))[0];
    let sy = transpose_8x_store(shift_y_8x(s8))[0];
    let sz = transpose_8x_store(shift_z_8x(s8))[0];
    let mx = transpose_8x_store(mix_x_8x(s8))[0];
    (
        bytes_to_state_local(&sub),
        bytes_to_state_local(&sy),
        bytes_to_state_local(&sz),
        bytes_to_state_local(&mx),
    )
}
