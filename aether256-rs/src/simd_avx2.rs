//! Horizontal 4x AVX2 bitslice kernel for Aether-256 v1.0.0 (processes 4 independent 256-bit blocks).

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

use crate::state::{
    pack_plane16, unpack_plane16, RoundKeys, State, DEFAULT_ROUNDS, INJ_MASK, ROUND_CONSTANTS,
};

/// Four bit-planes, each holding 4 independent 64-bit block lanes `[b0, b1, b2, b3]`.
pub type State4x = [__m256i; 4];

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
unsafe fn dup128_avx2(tbl: [u8; 16]) -> __m256i {
    let v128 = _mm_loadu_si128(tbl.as_ptr() as *const __m128i);
    _mm256_broadcastsi128_si256(v128)
}

/// Apply involutory S-box `S_nb2` across 4 blocks (256 S-boxes in parallel).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sub_nibbles_4x(s: State4x) -> State4x {
    let [x3, x2, x1, x0] = s;
    let ones = _mm256_set1_epi64x(-1i64);
    let x1n = _mm256_xor_si256(x1, ones);

    let p0 = _mm256_and_si256(x0, x3);
    let p1 = _mm256_andnot_si256(x1, x2);
    let u = _mm256_xor_si256(x0, x1n);
    let v = _mm256_xor_si256(x2, x3);

    let q0 = _mm256_and_si256(p1, x0);
    let q1 = _mm256_andnot_si256(x1, p0);
    let q2 = _mm256_and_si256(_mm256_xor_si256(p1, x0), v);
    let q3 = _mm256_and_si256(_mm256_xor_si256(p0, u), v);

    let y0 = _mm256_xor_si256(_mm256_xor_si256(u, p1), q1);
    let y1_raw = _mm256_xor_si256(_mm256_xor_si256(x1n, p0), q0);
    let y2 = _mm256_xor_si256(_mm256_xor_si256(y0, x3), _mm256_xor_si256(p0, q2));
    let y3 = _mm256_xor_si256(_mm256_xor_si256(y1_raw, x2), q3);
    let y1 = _mm256_xor_si256(y1_raw, ones);

    [y3, y2, y1, y0]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rot16_word_4x<const L: i32, const R: i32>(w: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_slli_epi16(w, L), _mm256_srli_epi16(w, R))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_y_word_4x(w: __m256i) -> __m256i {
    let r1 = rot16_word_4x::<4, 12>(w);
    let r2 = rot16_word_4x::<8, 8>(w);
    let r3 = rot16_word_4x::<12, 4>(w);
    let t = _mm256_blend_epi16(w, r1, 0x22);
    let u = _mm256_blend_epi16(r2, r3, 0x88);
    _mm256_blend_epi16(t, u, 0xCC)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn shift_y_4x(s: State4x) -> State4x {
    [
        shift_y_word_4x(s[0]),
        shift_y_word_4x(s[1]),
        shift_y_word_4x(s[2]),
        shift_y_word_4x(s[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn inv_shift_y_word_4x(w: __m256i) -> __m256i {
    let r1 = rot16_word_4x::<12, 4>(w);
    let r2 = rot16_word_4x::<8, 8>(w);
    let r3 = rot16_word_4x::<4, 12>(w);
    let t = _mm256_blend_epi16(w, r1, 0x22);
    let u = _mm256_blend_epi16(r2, r3, 0x88);
    _mm256_blend_epi16(t, u, 0xCC)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn inv_shift_y_4x(s: State4x) -> State4x {
    [
        inv_shift_y_word_4x(s[0]),
        inv_shift_y_word_4x(s[1]),
        inv_shift_y_word_4x(s[2]),
        inv_shift_y_word_4x(s[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_z_word_4x(w: __m256i) -> __m256i {
    let m_l0 = _mm256_set1_epi64x(0x0000_0000_0000_FFFFu64 as i64);
    let m_l1_a = _mm256_set1_epi64x(0x0000_0000_EEEE_0000u64 as i64);
    let m_l1_b = _mm256_set1_epi64x(0x0000_0000_1111_0000u64 as i64);
    let m_l2_a = _mm256_set1_epi64x(0x0000_CCCC_0000_0000u64 as i64);
    let m_l2_b = _mm256_set1_epi64x(0x0000_3333_0000_0000u64 as i64);
    let m_l3_a = _mm256_set1_epi64x(0x8888_0000_0000_0000u64 as i64);
    let m_l3_b = _mm256_set1_epi64x(0x7777_0000_0000_0000u64 as i64);

    let l0 = _mm256_and_si256(w, m_l0);
    let l1 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 1), m_l1_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 3), m_l1_b),
    );
    let l2 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 2), m_l2_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 2), m_l2_b),
    );
    let l3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 3), m_l3_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 1), m_l3_b),
    );
    _mm256_or_si256(_mm256_or_si256(l0, l1), _mm256_or_si256(l2, l3))
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn shift_z_4x(s: State4x) -> State4x {
    [
        shift_z_word_4x(s[0]),
        shift_z_word_4x(s[1]),
        shift_z_word_4x(s[2]),
        shift_z_word_4x(s[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn inv_shift_z_word_4x(w: __m256i) -> __m256i {
    let m_l0 = _mm256_set1_epi64x(0x0000_0000_0000_FFFFu64 as i64);
    let m_l1_a = _mm256_set1_epi64x(0x0000_0000_8888_0000u64 as i64);
    let m_l1_b = _mm256_set1_epi64x(0x0000_0000_7777_0000u64 as i64);
    let m_l2_a = _mm256_set1_epi64x(0x0000_CCCC_0000_0000u64 as i64);
    let m_l2_b = _mm256_set1_epi64x(0x0000_3333_0000_0000u64 as i64);
    let m_l3_a = _mm256_set1_epi64x(0xEEEE_0000_0000_0000u64 as i64);
    let m_l3_b = _mm256_set1_epi64x(0x1111_0000_0000_0000u64 as i64);

    let l0 = _mm256_and_si256(w, m_l0);
    let l1 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 3), m_l1_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 1), m_l1_b),
    );
    let l2 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 2), m_l2_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 2), m_l2_b),
    );
    let l3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi64(w, 1), m_l3_a),
        _mm256_and_si256(_mm256_srli_epi64(w, 3), m_l3_b),
    );
    _mm256_or_si256(_mm256_or_si256(l0, l1), _mm256_or_si256(l2, l3))
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn inv_shift_z_4x(s: State4x) -> State4x {
    [
        inv_shift_z_word_4x(s[0]),
        inv_shift_z_word_4x(s[1]),
        inv_shift_z_word_4x(s[2]),
        inv_shift_z_word_4x(s[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn xor_state_4x(a: State4x, b: State4x) -> State4x {
    [
        _mm256_xor_si256(a[0], b[0]),
        _mm256_xor_si256(a[1], b[1]),
        _mm256_xor_si256(a[2], b[2]),
        _mm256_xor_si256(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn mul_alpha_4x(s: State4x) -> State4x {
    [s[1], s[2], _mm256_xor_si256(s[3], s[0]), s[0]]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn mix_x_4x(s: State4x) -> State4x {
    let shuf_swap16 = dup128_avx2([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]);
    let shuf_swap16_rot32 = dup128_avx2([6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9]);

    let a = mul_alpha_4x(s);
    let b = mul_alpha_4x(a);
    let c = xor_state_4x(a, b);

    let mut out = [_mm256_setzero_si256(); 4];
    let mut k = 0usize;
    while k < 4 {
        let t_a = _mm256_shuffle_epi8(a[k], shuf_swap16);
        let t_b = _mm256_shuffle_epi32(b[k], 0xB1);
        let t_c = _mm256_shuffle_epi8(c[k], shuf_swap16_rot32);
        out[k] = _mm256_xor_si256(_mm256_xor_si256(s[k], t_a), _mm256_xor_si256(t_b, t_c));
        k += 1;
    }
    out
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn permute_word_4x(w: __m256i) -> __m256i {
    let nib_mask = _mm256_set1_epi16(0x000Fi16);
    let b0 = _mm256_and_si256(w, nib_mask);
    let b1 = _mm256_and_si256(_mm256_srli_epi16(w, 4), nib_mask);
    let b2 = _mm256_and_si256(_mm256_srli_epi16(w, 8), nib_mask);
    let b3 = _mm256_srli_epi16(w, 12);

    let lo0 = _mm256_shuffle_epi8(dup128_avx2(LUT_LO_0), b0);
    let lo1 = _mm256_shuffle_epi8(dup128_avx2(LUT_LO_1), b1);
    let lo2 = _mm256_shuffle_epi8(dup128_avx2(LUT_LO_2), b2);
    let lo3 = _mm256_shuffle_epi8(dup128_avx2(LUT_LO_3), b3);
    let lo = _mm256_xor_si256(_mm256_xor_si256(lo0, lo1), _mm256_xor_si256(lo2, lo3));

    let hi0 = _mm256_shuffle_epi8(dup128_avx2(LUT_HI_0), b0);
    let hi1 = _mm256_shuffle_epi8(dup128_avx2(LUT_HI_1), b1);
    let hi2 = _mm256_shuffle_epi8(dup128_avx2(LUT_HI_2), b2);
    let hi3 = _mm256_shuffle_epi8(dup128_avx2(LUT_HI_3), b3);
    let hi = _mm256_slli_epi16(
        _mm256_xor_si256(_mm256_xor_si256(hi0, hi1), _mm256_xor_si256(hi2, hi3)),
        8,
    );

    let m = _mm256_xor_si256(lo, hi);
    let r0 = rot16_word_4x::<1, 15>(m);
    let r1 = rot16_word_4x::<2, 14>(m);
    let r2 = rot16_word_4x::<3, 13>(m);
    let r3 = rot16_word_4x::<5, 11>(m);

    let t = _mm256_blend_epi16(r0, r1, 0x22);
    let u = _mm256_blend_epi16(r2, r3, 0x88);
    let rot_lanes = _mm256_blend_epi16(t, u, 0xCC);

    let shuf_lanes = dup128_avx2([6, 7, 4, 5, 0, 1, 2, 3, 14, 15, 12, 13, 8, 9, 10, 11]);
    _mm256_shuffle_epi8(rot_lanes, shuf_lanes)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn tweak_step_4x(t: State4x) -> State4x {
    let p = [
        permute_word_4x(t[0]),
        permute_word_4x(t[1]),
        permute_word_4x(t[2]),
        permute_word_4x(t[3]),
    ];
    let m1 = mul_alpha_4x(p);
    let m2 = mul_alpha_4x(m1);
    let m3 = mul_alpha_4x(m2);
    let m5 = mul_alpha_4x(mul_alpha_4x(m3));

    let one = _mm256_set1_epi64x(1);
    let mut mk = [_mm256_setzero_si256(); 4];
    let mut k = 0usize;
    while k < 4 {
        let t01 = _mm256_blend_epi16(m1[k], m2[k], 0x22);
        let t23 = _mm256_blend_epi16(m3[k], m5[k], 0x88);
        mk[k] = _mm256_blend_epi16(t01, t23, 0xCC);
        k += 1;
    }
    let b0 = _mm256_and_si256(_mm256_srli_epi64(mk[0], 60), one);
    let b1 = _mm256_and_si256(_mm256_srli_epi64(mk[1], 60), one);
    let b2 = _mm256_and_si256(_mm256_srli_epi64(mk[2], 60), one);
    let b3 = _mm256_and_si256(_mm256_srli_epi64(mk[3], 60), one);
    [
        _mm256_xor_si256(mk[0], b0),
        _mm256_xor_si256(mk[1], _mm256_xor_si256(b0, b1)),
        _mm256_xor_si256(mk[2], b3),
        _mm256_xor_si256(mk[3], _mm256_xor_si256(b0, b2)),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tweak_whiten_4x(t_in: State4x, rks: &RoundKeys) -> State4x {
    let rk0 = broadcast_state_4x(rks[DEFAULT_ROUNDS + 1]);
    let rk1 = broadcast_state_4x(rks[DEFAULT_ROUNDS + 2]);
    let t = mix_x_4x(shift_y_4x(sub_nibbles_4x(xor_state_4x(t_in, rk0))));
    mix_x_4x(shift_z_4x(sub_nibbles_4x(xor_state_4x(t, rk1))))
}

#[target_feature(enable = "avx2")]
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

#[target_feature(enable = "avx2")]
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn broadcast_state_4x(st: State) -> State4x {
    [
        _mm256_set1_epi64x(st[0] as i64),
        _mm256_set1_epi64x(st[1] as i64),
        _mm256_set1_epi64x(st[2] as i64),
        _mm256_set1_epi64x(st[3] as i64),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_4x_load(blocks: &[[u8; 32]; 4]) -> State4x {
    let s0 = bytes_to_state_local(&blocks[0]);
    let s1 = bytes_to_state_local(&blocks[1]);
    let s2 = bytes_to_state_local(&blocks[2]);
    let s3 = bytes_to_state_local(&blocks[3]);
    let mut out = [_mm256_setzero_si256(); 4];
    let mut p = 0usize;
    while p < 4 {
        out[p] = _mm256_set_epi64x(s3[p] as i64, s2[p] as i64, s1[p] as i64, s0[p] as i64);
        p += 1;
    }
    out
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_4x_store(s: State4x) -> [[u8; 32]; 4] {
    let mut planes = [[0u64; 4]; 4];
    let mut p = 0usize;
    while p < 4 {
        _mm256_storeu_si256(planes[p].as_mut_ptr() as *mut __m256i, s[p]);
        p += 1;
    }
    let mut out = [[0u8; 32]; 4];
    let mut b = 0usize;
    while b < 4 {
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zeroize_state4x(s: &mut State4x) {
    for v in s.iter_mut() {
        write_volatile(v as *mut __m256i, _mm256_setzero_si256());
    }
    compiler_fence(Ordering::SeqCst);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn encrypt_state_4x(
    rks: &RoundKeys,
    t_in: State4x,
    mut s: State4x,
) -> State4x {
    let mut t = tweak_whiten_4x(t_in, rks);
    let inj_mask = _mm256_set1_epi64x(INJ_MASK as i64);
    let mut pair = 0usize;
    while pair < 17 {
        let r_even = pair * 2;
        let rk_even = broadcast_state_4x(rks[r_even]);
        let mut p = 0usize;
        while p < 4 {
            let tk_inj = _mm256_and_si256(t[p], inj_mask);
            s[p] = _mm256_xor_si256(s[p], _mm256_xor_si256(rk_even[p], tk_inj));
            p += 1;
        }
        s = mix_x_4x(shift_y_4x(sub_nibbles_4x(s)));
        t = tweak_step_4x(t);

        let r_odd = r_even + 1;
        let rk_odd = broadcast_state_4x(rks[r_odd]);
        let mut p2 = 0usize;
        while p2 < 4 {
            let tk_inj = _mm256_and_si256(t[p2], inj_mask);
            s[p2] = _mm256_xor_si256(s[p2], _mm256_xor_si256(rk_odd[p2], tk_inj));
            p2 += 1;
        }
        s = mix_x_4x(shift_z_4x(sub_nibbles_4x(s)));
        t = tweak_step_4x(t);

        pair += 1;
    }

    // Round 34 (even, with MixX)
    let rk34 = broadcast_state_4x(rks[34]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm256_and_si256(t[p], inj_mask);
        s[p] = _mm256_xor_si256(s[p], _mm256_xor_si256(rk34[p], tk_inj));
        p += 1;
    }
    s = mix_x_4x(shift_y_4x(sub_nibbles_4x(s)));
    t = tweak_step_4x(t);

    // Round 35 (odd, final round omits MixX)
    let rk35 = broadcast_state_4x(rks[35]);
    let mut p2 = 0usize;
    while p2 < 4 {
        let tk_inj = _mm256_and_si256(t[p2], inj_mask);
        s[p2] = _mm256_xor_si256(s[p2], _mm256_xor_si256(rk35[p2], tk_inj));
        p2 += 1;
    }
    s = shift_z_4x(sub_nibbles_4x(s));
    t = tweak_step_4x(t);

    let rk_last = broadcast_state_4x(rks[DEFAULT_ROUNDS]);
    let mut p3 = 0usize;
    while p3 < 4 {
        let tk_inj = _mm256_and_si256(t[p3], inj_mask);
        s[p3] = _mm256_xor_si256(s[p3], _mm256_xor_si256(rk_last[p3], tk_inj));
        p3 += 1;
    }
    zeroize_state4x(&mut t);
    s
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decrypt_state_4x(
    rks: &RoundKeys,
    t_in: State4x,
    mut s: State4x,
) -> State4x {
    let mut ts = [[_mm256_setzero_si256(); 4]; DEFAULT_ROUNDS + 1];
    let mut t = tweak_whiten_4x(t_in, rks);
    ts[0] = t;
    let mut i = 0usize;
    while i < DEFAULT_ROUNDS {
        t = tweak_step_4x(t);
        ts[i + 1] = t;
        i += 1;
    }

    let inj_mask = _mm256_set1_epi64x(INJ_MASK as i64);
    let rk_last = broadcast_state_4x(rks[DEFAULT_ROUNDS]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm256_and_si256(ts[DEFAULT_ROUNDS][p], inj_mask);
        s[p] = _mm256_xor_si256(s[p], _mm256_xor_si256(rk_last[p], tk_inj));
        p += 1;
    }

    // Round 35 (odd, omits MixX)
    s = sub_nibbles_4x(inv_shift_z_4x(s));
    let rk35 = broadcast_state_4x(rks[35]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm256_and_si256(ts[35][p], inj_mask);
        s[p] = _mm256_xor_si256(s[p], _mm256_xor_si256(rk35[p], tk_inj));
        p += 1;
    }

    // Round 34 (even, with MixX)
    s = sub_nibbles_4x(inv_shift_y_4x(mix_x_4x(s)));
    let rk34 = broadcast_state_4x(rks[34]);
    let mut p = 0usize;
    while p < 4 {
        let tk_inj = _mm256_and_si256(ts[34][p], inj_mask);
        s[p] = _mm256_xor_si256(s[p], _mm256_xor_si256(rk34[p], tk_inj));
        p += 1;
    }

    let mut pair = 17usize;
    while pair > 0 {
        pair -= 1;
        let r_odd = pair * 2 + 1;
        s = sub_nibbles_4x(inv_shift_z_4x(mix_x_4x(s)));
        let rk_odd = broadcast_state_4x(rks[r_odd]);
        let mut p1 = 0usize;
        while p1 < 4 {
            let tk_inj = _mm256_and_si256(ts[r_odd][p1], inj_mask);
            s[p1] = _mm256_xor_si256(s[p1], _mm256_xor_si256(rk_odd[p1], tk_inj));
            p1 += 1;
        }

        let r_even = pair * 2;
        s = sub_nibbles_4x(inv_shift_y_4x(mix_x_4x(s)));
        let rk_even = broadcast_state_4x(rks[r_even]);
        let mut p2 = 0usize;
        while p2 < 4 {
            let tk_inj = _mm256_and_si256(ts[r_even][p2], inj_mask);
            s[p2] = _mm256_xor_si256(s[p2], _mm256_xor_si256(rk_even[p2], tk_inj));
            p2 += 1;
        }
    }

    let mut z = 0usize;
    while z <= DEFAULT_ROUNDS {
        zeroize_state4x(&mut ts[z]);
        z += 1;
    }
    zeroize_state4x(&mut t);
    s
}

/// Encrypt 4 independent 32-byte blocks in parallel using AVX2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn encrypt_4x_avx2(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 4],
    pts: &[[u8; 32]; 4],
) -> [[u8; 32]; 4] {
    let mut t = transpose_4x_load(tweaks);
    let mut s = transpose_4x_load(pts);
    s = encrypt_state_4x(rks, t, s);
    let out = transpose_4x_store(s);
    zeroize_state4x(&mut t);
    zeroize_state4x(&mut s);
    out
}

/// Decrypt 4 independent 32-byte blocks in parallel using AVX2.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn decrypt_4x_avx2(
    rks: &RoundKeys,
    tweaks: &[[u8; 32]; 4],
    cts: &[[u8; 32]; 4],
) -> [[u8; 32]; 4] {
    let mut t = transpose_4x_load(tweaks);
    let mut s = transpose_4x_load(cts);
    s = decrypt_state_4x(rks, t, s);
    let out = transpose_4x_store(s);
    zeroize_state4x(&mut t);
    zeroize_state4x(&mut s);
    out
}

/// Compute 4 parallel Tweakable Davies-Meyer compressions `E_K^{L_i}(R_i) XOR R_i`.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn tdm_compress_4x_avx2(
    rks: &RoundKeys,
    lefts: &[[u8; 32]; 4],
    rights: &[[u8; 32]; 4],
) -> [[u8; 32]; 4] {
    let mut out = encrypt_4x_avx2(rks, lefts, rights);
    let mut b = 0usize;
    while b < 4 {
        let mut i = 0usize;
        while i < 32 {
            out[b][i] ^= rights[b][i];
            i += 1;
        }
        b += 1;
    }
    out
}

/// Generate 4 parallel CTR keystream blocks `E_K^{tag ^ le256(start_idx + b)}(tag)`.
///
/// # Safety
/// Caller must guarantee the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn ctr_keystream_4x_avx2(
    rks: &RoundKeys,
    tag_v: &[u8; 32],
    start_idx: u64,
) -> [[u8; 32]; 4] {
    let tag_st = bytes_to_state_local(tag_v);
    let mut s = broadcast_state_4x(tag_st);
    let c0 = start_idx;
    let c1 = start_idx + 1;
    let c2 = start_idx + 2;
    let c3 = start_idx + 3;
    let mut cnt_planes = [_mm256_setzero_si256(); 4];
    let mut p = 0u32;
    while p < 4 {
        cnt_planes[3 - (p as usize)] = _mm256_set_epi64x(
            pack_plane16(c3, p) as i64,
            pack_plane16(c2, p) as i64,
            pack_plane16(c1, p) as i64,
            pack_plane16(c0, p) as i64,
        );
        p += 1;
    }
    let mut t = xor_state_4x(s, cnt_planes);
    s = encrypt_state_4x(rks, t, s);
    let out = transpose_4x_store(s);
    zeroize_state4x(&mut t);
    zeroize_state4x(&mut s);
    out
}

/// Helper used by tests to verify AVX2 round primitives against scalar.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn verify_avx2_round_primitives_once(st: State) -> (State, State, State, State) {
    let s4 = broadcast_state_4x(st);
    let sub = transpose_4x_store(sub_nibbles_4x(s4))[0];
    let sy = transpose_4x_store(shift_y_4x(s4))[0];
    let sz = transpose_4x_store(shift_z_4x(s4))[0];
    let mx = transpose_4x_store(mix_x_4x(s4))[0];
    let _ = ROUND_CONSTANTS[0];
    (
        bytes_to_state_local(&sub),
        bytes_to_state_local(&sy),
        bytes_to_state_local(&sz),
        bytes_to_state_local(&mx),
    )
}
