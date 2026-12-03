//! Aether-E v0.2 (Entangled 256-bit Tweakable Block Cipher) Rust reference & SIMD PoC.
//!
//! Zero external dependencies. Implements:
//! - Baustein B v0.2: Depth-2 non-separable entangled nonlinear layer with zero shift-0 terms
//! - Baustein A v0.2: Two-stage precomputable BaseKeySchedule + lightweight depth-1 K*T entanglement
//! - Constant-time scalar bitslice engine with volatile zeroization (Drop on BaseKeySchedule)
//! - 4-way AVX2 horizontal kernel (precomputed BK + depth-1 K*T + 256-bit state in lockstep)
//! - 8-way AVX-512F/BW/VL horizontal kernel using native `vprolq` and `vpternlogq`

use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

pub const DEFAULT_ROUNDS: usize = 24;
pub const KEY_PRE_WHITENING: usize = 2;
pub const TWEAK_PRE_WHITENING: usize = 3;
pub const TOTAL_BK_STEPS: usize = KEY_PRE_WHITENING + TWEAK_PRE_WHITENING + 1 + DEFAULT_ROUNDS; // 30
pub const TOTAL_TK_STEPS: usize = TWEAK_PRE_WHITENING + DEFAULT_ROUNDS; // 27

/// Bitslice 256-bit state: [p3, p2, p1, p0] (p3 = MSB, p0 = LSB).
pub type State = [u64; 4];

const MASK_X1_LO: u64 = 0x5555_5555_5555_5555;
const MASK_X1_HI: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const MASK_X2_LO: u64 = 0x3333_3333_3333_3333;
const MASK_X2_HI: u64 = 0xCCCC_CCCC_CCCC_CCCC;

const MASK_Y1_LO: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const MASK_Y1_HI: u64 = 0xF0F0_F0F0_F0F0_F0F0;
const MASK_Y2_LO: u64 = 0x00FF_00FF_00FF_00FF;
const MASK_Y2_HI: u64 = 0xFF00_FF00_FF00_FF00;

const MASK_Z1_LO: u64 = 0x0000_FFFF_0000_FFFF;
const MASK_Z1_HI: u64 = 0xFFFF_0000_FFFF_0000;

// ---------------------------------------------------------------------------
// Compile-time LFSR round constants (exact match to aether_e.py v0.2)
// ---------------------------------------------------------------------------

const fn lfsr16_step(x: u16) -> u16 {
    let lsb = x & 1;
    let shifted = x >> 1;
    if lsb != 0 {
        shifted ^ 0xB400
    } else {
        shifted
    }
}

const fn next_const_state(mut reg: u16) -> (State, u16) {
    let mut words = [0u64; 4];
    let mut wi = 0;
    while wi < 4 {
        let mut w = 0u64;
        let mut lane = 0;
        while lane < 4 {
            w |= (reg as u64) << (16 * lane);
            reg = lfsr16_step(reg);
            lane += 1;
        }
        words[wi] = w;
        wi += 1;
    }
    (words, reg)
}

pub struct Constants {
    pub iv_k: State,
    pub iv_t: State,
    pub rc_k: [State; TOTAL_BK_STEPS],
    pub rc_t: [State; TOTAL_TK_STEPS],
    pub rc_d: [State; DEFAULT_ROUNDS],
}

const fn build_constants() -> Constants {
    let reg = 0xACE1u16;
    let (iv_k, reg) = next_const_state(reg);
    let (iv_t, mut reg) = next_const_state(reg);
    let mut rc_k = [[0u64; 4]; TOTAL_BK_STEPS];
    let mut rc_t = [[0u64; 4]; TOTAL_TK_STEPS];
    let mut rc_d = [[0u64; 4]; DEFAULT_ROUNDS];
    let mut i = 0;
    while i < TOTAL_BK_STEPS {
        let (st, r2) = next_const_state(reg);
        rc_k[i] = st;
        reg = r2;
        i += 1;
    }
    i = 0;
    while i < TOTAL_TK_STEPS {
        let (st, r2) = next_const_state(reg);
        rc_t[i] = st;
        reg = r2;
        i += 1;
    }
    i = 0;
    while i < DEFAULT_ROUNDS {
        let (st, r2) = next_const_state(reg);
        rc_d[i] = st;
        reg = r2;
        i += 1;
    }
    Constants {
        iv_k,
        iv_t,
        rc_k,
        rc_t,
        rc_d,
    }
}

pub static CONSTS: Constants = build_constants();

// ---------------------------------------------------------------------------
// Zeroization & bit-packing
// ---------------------------------------------------------------------------

#[inline(never)]
pub fn zeroize_state(st: &mut State) {
    for w in st.iter_mut() {
        unsafe { write_volatile(w, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

#[inline(never)]
pub fn zeroize_states(states: &mut [State]) {
    for st in states.iter_mut() {
        zeroize_state(st);
    }
}

#[inline(never)]
fn zeroize_u64_slice(buf: &mut [u64]) {
    for w in buf.iter_mut() {
        unsafe { write_volatile(w, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Precomputed base key schedule (computed once per 256-bit master key; zeroized on Drop).
pub struct BaseKeySchedule {
    pub bk_pre: [State; TWEAK_PRE_WHITENING],
    pub bk: [State; DEFAULT_ROUNDS + 1],
}

impl Drop for BaseKeySchedule {
    fn drop(&mut self) {
        zeroize_states(&mut self.bk_pre);
        zeroize_states(&mut self.bk);
    }
}

#[inline]
pub fn bytes_to_state(b: &[u8; 32]) -> State {
    let (mut p0, mut p1, mut p2, mut p3) = (0u64, 0u64, 0u64, 0u64);
    for (byte_i, &val) in b.iter().enumerate() {
        let lo = (val & 0x0F) as u64;
        let hi = ((val >> 4) & 0x0F) as u64;
        let idx0 = 2 * byte_i;
        let idx1 = idx0 + 1;
        p0 |= ((lo & 1) << idx0) | ((hi & 1) << idx1);
        p1 |= (((lo >> 1) & 1) << idx0) | (((hi >> 1) & 1) << idx1);
        p2 |= (((lo >> 2) & 1) << idx0) | (((hi >> 2) & 1) << idx1);
        p3 |= (((lo >> 3) & 1) << idx0) | (((hi >> 3) & 1) << idx1);
    }
    [p3, p2, p1, p0]
}

#[inline]
pub fn state_to_bytes(s: State) -> [u8; 32] {
    let [p3, p2, p1, p0] = s;
    let mut out = [0u8; 32];
    for byte_i in 0..32 {
        let idx0 = 2 * byte_i;
        let idx1 = idx0 + 1;
        let lo = ((p0 >> idx0) & 1)
            | (((p1 >> idx0) & 1) << 1)
            | (((p2 >> idx0) & 1) << 2)
            | (((p3 >> idx0) & 1) << 3);
        let hi = ((p0 >> idx1) & 1)
            | (((p1 >> idx1) & 1) << 1)
            | (((p2 >> idx1) & 1) << 2)
            | (((p3 >> idx1) & 1) << 3);
        out[byte_i] = (lo | (hi << 4)) as u8;
    }
    out
}

// ---------------------------------------------------------------------------
// Scalar Aether-E v0.2 core
// ---------------------------------------------------------------------------

#[inline(always)]
fn xor_state(a: State, b: State) -> State {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline(always)]
fn rotl_state(s: State, n: u32) -> State {
    [
        s[0].rotate_left(n),
        s[1].rotate_left(n),
        s[2].rotate_left(n),
        s[3].rotate_left(n),
    ]
}

#[inline(always)]
fn rotr_state(s: State, n: u32) -> State {
    [
        s[0].rotate_right(n),
        s[1].rotate_right(n),
        s[2].rotate_right(n),
        s[3].rotate_right(n),
    ]
}

#[inline(always)]
fn mul2_state(s: State) -> State {
    [s[1], s[2], s[3] ^ s[0], s[0]]
}

#[inline(always)]
fn mul4_state(s: State) -> State {
    [s[2], s[3] ^ s[0], s[0] ^ s[1], s[1]]
}

#[inline(always)]
fn sw1_x(w: u64) -> u64 {
    ((w & MASK_X1_LO) << 1) | ((w & MASK_X1_HI) >> 1)
}
#[inline(always)]
fn sw2_x(w: u64) -> u64 {
    ((w & MASK_X2_LO) << 2) | ((w & MASK_X2_HI) >> 2)
}
#[inline(always)]
fn sw1_y(w: u64) -> u64 {
    ((w & MASK_Y1_LO) << 4) | ((w & MASK_Y1_HI) >> 4)
}
#[inline(always)]
fn sw2_y(w: u64) -> u64 {
    ((w & MASK_Y2_LO) << 8) | ((w & MASK_Y2_HI) >> 8)
}
#[inline(always)]
fn sw1_z(w: u64) -> u64 {
    ((w & MASK_Z1_LO) << 16) | ((w & MASK_Z1_HI) >> 16)
}
#[inline(always)]
fn sw2_z(w: u64) -> u64 {
    w.rotate_left(32)
}

#[inline(always)]
fn mix_x(s: State) -> State {
    let sw1 = [sw1_x(s[0]), sw1_x(s[1]), sw1_x(s[2]), sw1_x(s[3])];
    let sw2 = [sw2_x(s[0]), sw2_x(s[1]), sw2_x(s[2]), sw2_x(s[3])];
    let sw3 = [sw1_x(sw2[0]), sw1_x(sw2[1]), sw1_x(sw2[2]), sw1_x(sw2[3])];
    let m2 = mul2_state(xor_state(sw1, sw3));
    let m4 = mul4_state(xor_state(sw2, sw3));
    xor_state(xor_state(s, m2), m4)
}

#[inline(always)]
fn mix_y(s: State) -> State {
    let sw1 = [sw1_y(s[0]), sw1_y(s[1]), sw1_y(s[2]), sw1_y(s[3])];
    let sw2 = [sw2_y(s[0]), sw2_y(s[1]), sw2_y(s[2]), sw2_y(s[3])];
    let sw3 = [sw1_y(sw2[0]), sw1_y(sw2[1]), sw1_y(sw2[2]), sw1_y(sw2[3])];
    let m2 = mul2_state(xor_state(sw1, sw3));
    let m4 = mul4_state(xor_state(sw2, sw3));
    xor_state(xor_state(s, m2), m4)
}

#[inline(always)]
fn mix_z(s: State) -> State {
    let sw1 = [sw1_z(s[0]), sw1_z(s[1]), sw1_z(s[2]), sw1_z(s[3])];
    let sw2 = [sw2_z(s[0]), sw2_z(s[1]), sw2_z(s[2]), sw2_z(s[3])];
    let sw3 = [sw1_z(sw2[0]), sw1_z(sw2[1]), sw1_z(sw2[2]), sw1_z(sw2[3])];
    let m2 = mul2_state(xor_state(sw1, sw3));
    let m4 = mul4_state(xor_state(sw2, sw3));
    xor_state(xor_state(s, m2), m4)
}

#[inline(always)]
fn dual_mix_only(s: State, phase: usize) -> State {
    match phase % 3 {
        0 => mix_y(mix_x(s)),
        1 => mix_z(mix_y(s)),
        _ => mix_x(mix_z(s)),
    }
}

#[inline(always)]
fn stage1_nl(mut s: State) -> State {
    let [p3, p2, p1, p0] = s;
    s[1] = p2
        ^ (p0.rotate_left(11) & p1.rotate_left(7))
        ^ (p0.rotate_left(19) & p1.rotate_left(3));
    s[0] = p3
        ^ (p0.rotate_left(5) & p1.rotate_left(26))
        ^ (p0.rotate_left(29) & p1.rotate_left(44));
    s
}

#[inline(always)]
fn stage2_nl(mut s: State) -> State {
    let [p3, p2, p1, p0] = s;
    s[3] = p0
        ^ (p2.rotate_left(18) & p3.rotate_left(11))
        ^ (p2.rotate_left(23) & p3.rotate_left(1));
    s[2] = p1
        ^ (p2.rotate_left(13) & p3.rotate_left(35))
        ^ (p2.rotate_left(37) & p3.rotate_left(53));
    s
}

#[inline(always)]
fn base_key_step(bk: State, step: usize) -> State {
    xor_state(
        rotl_state(dual_mix_only(stage2_nl(stage1_nl(bk)), step % 3), 7),
        CONSTS.rc_k[step],
    )
}

/// Precompute base key schedule once per 256-bit master key.
pub fn expand_base_key(key: &[u8; 32]) -> BaseKeySchedule {
    let mut bk = xor_state(bytes_to_state(key), CONSTS.iv_k);
    for s in 0..KEY_PRE_WHITENING {
        bk = base_key_step(bk, s);
    }
    let mut bk_pre = [[0u64; 4]; TWEAK_PRE_WHITENING];
    for i in 0..TWEAK_PRE_WHITENING {
        bk = base_key_step(bk, KEY_PRE_WHITENING + i);
        bk_pre[i] = bk;
    }
    let mut bks = [[0u64; 4]; DEFAULT_ROUNDS + 1];
    bk = base_key_step(bk, KEY_PRE_WHITENING + TWEAK_PRE_WHITENING);
    bks[0] = bk;
    for r in 0..DEFAULT_ROUNDS {
        bk = base_key_step(bk, KEY_PRE_WHITENING + TWEAK_PRE_WHITENING + 1 + r);
        bks[r + 1] = bk;
    }
    zeroize_state(&mut bk);
    BaseKeySchedule { bk_pre, bk: bks }
}

#[inline(always)]
fn tweak_entangle_step(mut t: State, bk: State, step: usize) -> State {
    let [t3, t2, t1, t0] = t;
    let [k3, k2, k1, k0] = bk;
    if (step & 1) == 0 {
        let a0 = t0 ^ k0;
        let a1 = t1 ^ k1;
        t[1] = t2
            ^ (t0.rotate_left(11) & a1.rotate_left(7))
            ^ (a0.rotate_left(19) & k1.rotate_left(3));
        t[0] = t3
            ^ (k0.rotate_left(5) & a1.rotate_left(26))
            ^ (a0.rotate_left(29) & t1.rotate_left(44));
    } else {
        let b2 = t2 ^ k2;
        let b3 = t3 ^ k3;
        t[3] = t0
            ^ (t2.rotate_left(18) & b3.rotate_left(11))
            ^ (b2.rotate_left(23) & k3.rotate_left(1));
        t[2] = t1
            ^ (k2.rotate_left(13) & b3.rotate_left(35))
            ^ (b2.rotate_left(37) & t3.rotate_left(53));
    }
    xor_state(
        rotl_state(dual_mix_only(t, (step + 1) % 3), 11),
        CONSTS.rc_t[step],
    )
}

pub fn expand_round_keys(bks: &BaseKeySchedule, tweak: &[u8; 32]) -> [State; DEFAULT_ROUNDS + 1] {
    let mut t = xor_state(bytes_to_state(tweak), CONSTS.iv_t);
    for s in 0..TWEAK_PRE_WHITENING {
        t = tweak_entangle_step(t, bks.bk_pre[s], s);
    }
    let mut rks = [[0u64; 4]; DEFAULT_ROUNDS + 1];
    rks[0] = xor_state(bks.bk[0], t);
    for r in 0..DEFAULT_ROUNDS {
        t = tweak_entangle_step(t, bks.bk[r + 1], TWEAK_PRE_WHITENING + r);
        rks[r + 1] = xor_state(bks.bk[r + 1], t);
    }
    zeroize_state(&mut t);
    rks
}

pub fn encrypt_block_with_base_keys(
    bks: &BaseKeySchedule,
    tweak: &[u8; 32],
    pt: &[u8; 32],
) -> [u8; 32] {
    let mut t = xor_state(bytes_to_state(tweak), CONSTS.iv_t);
    for s in 0..TWEAK_PRE_WHITENING {
        t = tweak_entangle_step(t, bks.bk_pre[s], s);
    }
    let mut s = xor_state(bytes_to_state(pt), xor_state(bks.bk[0], t));
    for r in 0..DEFAULT_ROUNDS {
        s = xor_state(stage2_nl(stage1_nl(s)), CONSTS.rc_d[r]);
        s = rotl_state(dual_mix_only(s, r % 3), 7);
        t = tweak_entangle_step(t, bks.bk[r + 1], TWEAK_PRE_WHITENING + r);
        s = xor_state(s, xor_state(bks.bk[r + 1], t));
    }
    let out = state_to_bytes(s);
    zeroize_state(&mut t);
    zeroize_state(&mut s);
    out
}

pub fn decrypt_block_with_base_keys(
    bks: &BaseKeySchedule,
    tweak: &[u8; 32],
    ct: &[u8; 32],
) -> [u8; 32] {
    let mut rks = expand_round_keys(bks, tweak);
    let mut s = bytes_to_state(ct);
    for r in (0..DEFAULT_ROUNDS).rev() {
        s = xor_state(s, rks[r + 1]);
        s = dual_mix_only(rotr_state(s, 7), r % 3);
        s = stage1_nl(stage2_nl(xor_state(s, CONSTS.rc_d[r])));
    }
    s = xor_state(s, rks[0]);
    let out = state_to_bytes(s);
    zeroize_states(&mut rks);
    zeroize_state(&mut s);
    out
}

pub fn encrypt_block(key: &[u8; 32], tweak: &[u8; 32], pt: &[u8; 32]) -> [u8; 32] {
    let bks = expand_base_key(key);
    encrypt_block_with_base_keys(&bks, tweak, pt)
}

pub fn decrypt_block(key: &[u8; 32], tweak: &[u8; 32], ct: &[u8; 32]) -> [u8; 32] {
    let bks = expand_base_key(key);
    decrypt_block_with_base_keys(&bks, tweak, ct)
}

// ---------------------------------------------------------------------------
// 4-way AVX2 horizontal kernel (precomputed BK + lightweight depth-1 K*T)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    type V4 = [__m256i; 4];

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn rotl<const L: i32, const R: i32>(v: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi64::<L>(v), _mm256_srli_epi64::<R>(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_xor(a: V4, b: V4) -> V4 {
        [
            _mm256_xor_si256(a[0], b[0]),
            _mm256_xor_si256(a[1], b[1]),
            _mm256_xor_si256(a[2], b[2]),
            _mm256_xor_si256(a[3], b[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_bcast(s: State) -> V4 {
        [
            _mm256_set1_epi64x(s[0] as i64),
            _mm256_set1_epi64x(s[1] as i64),
            _mm256_set1_epi64x(s[2] as i64),
            _mm256_set1_epi64x(s[3] as i64),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_rotl<const L: i32, const R: i32>(s: V4) -> V4 {
        [rotl::<L, R>(s[0]), rotl::<L, R>(s[1]), rotl::<L, R>(s[2]), rotl::<L, R>(s[3])]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_mul2(s: V4) -> V4 {
        [s[1], s[2], _mm256_xor_si256(s[3], s[0]), s[0]]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_mul4(s: V4) -> V4 {
        [s[2], _mm256_xor_si256(s[3], s[0]), _mm256_xor_si256(s[0], s[1]), s[1]]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sw_pair<const S: i32>(v: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
        _mm256_or_si256(
            _mm256_slli_epi64::<S>(_mm256_and_si256(v, lo)),
            _mm256_srli_epi64::<S>(_mm256_and_si256(v, hi)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_mix_x(s: V4) -> V4 {
        let lo1 = _mm256_set1_epi64x(MASK_X1_LO as i64);
        let hi1 = _mm256_set1_epi64x(MASK_X1_HI as i64);
        let lo2 = _mm256_set1_epi64x(MASK_X2_LO as i64);
        let hi2 = _mm256_set1_epi64x(MASK_X2_HI as i64);
        let sw1 = [sw_pair::<1>(s[0], lo1, hi1), sw_pair::<1>(s[1], lo1, hi1), sw_pair::<1>(s[2], lo1, hi1), sw_pair::<1>(s[3], lo1, hi1)];
        let sw2 = [sw_pair::<2>(s[0], lo2, hi2), sw_pair::<2>(s[1], lo2, hi2), sw_pair::<2>(s[2], lo2, hi2), sw_pair::<2>(s[3], lo2, hi2)];
        let sw3 = [sw_pair::<1>(sw2[0], lo1, hi1), sw_pair::<1>(sw2[1], lo1, hi1), sw_pair::<1>(sw2[2], lo1, hi1), sw_pair::<1>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_mix_y(s: V4) -> V4 {
        let lo1 = _mm256_set1_epi64x(MASK_Y1_LO as i64);
        let hi1 = _mm256_set1_epi64x(MASK_Y1_HI as i64);
        let lo2 = _mm256_set1_epi64x(MASK_Y2_LO as i64);
        let hi2 = _mm256_set1_epi64x(MASK_Y2_HI as i64);
        let sw1 = [sw_pair::<4>(s[0], lo1, hi1), sw_pair::<4>(s[1], lo1, hi1), sw_pair::<4>(s[2], lo1, hi1), sw_pair::<4>(s[3], lo1, hi1)];
        let sw2 = [sw_pair::<8>(s[0], lo2, hi2), sw_pair::<8>(s[1], lo2, hi2), sw_pair::<8>(s[2], lo2, hi2), sw_pair::<8>(s[3], lo2, hi2)];
        let sw3 = [sw_pair::<4>(sw2[0], lo1, hi1), sw_pair::<4>(sw2[1], lo1, hi1), sw_pair::<4>(sw2[2], lo1, hi1), sw_pair::<4>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_mix_z(s: V4) -> V4 {
        let lo1 = _mm256_set1_epi64x(MASK_Z1_LO as i64);
        let hi1 = _mm256_set1_epi64x(MASK_Z1_HI as i64);
        let sw1 = [sw_pair::<16>(s[0], lo1, hi1), sw_pair::<16>(s[1], lo1, hi1), sw_pair::<16>(s[2], lo1, hi1), sw_pair::<16>(s[3], lo1, hi1)];
        let sw2 = [rotl::<32, 32>(s[0]), rotl::<32, 32>(s[1]), rotl::<32, 32>(s[2]), rotl::<32, 32>(s[3])];
        let sw3 = [sw_pair::<16>(sw2[0], lo1, hi1), sw_pair::<16>(sw2[1], lo1, hi1), sw_pair::<16>(sw2[2], lo1, hi1), sw_pair::<16>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_dual_mix(s: V4, phase: usize) -> V4 {
        match phase % 3 {
            0 => v_mix_y(v_mix_x(s)),
            1 => v_mix_z(v_mix_y(s)),
            _ => v_mix_x(v_mix_z(s)),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_entangle_nl(mut s: V4) -> V4 {
        let [p3, p2, p1, p0] = s;
        s[1] = _mm256_xor_si256(
            p2,
            _mm256_xor_si256(
                _mm256_and_si256(rotl::<11, 53>(p0), rotl::<7, 57>(p1)),
                _mm256_and_si256(rotl::<19, 45>(p0), rotl::<3, 61>(p1)),
            ),
        );
        s[0] = _mm256_xor_si256(
            p3,
            _mm256_xor_si256(
                _mm256_and_si256(rotl::<5, 59>(p0), rotl::<26, 38>(p1)),
                _mm256_and_si256(rotl::<29, 35>(p0), rotl::<44, 20>(p1)),
            ),
        );
        let [q3, q2, q1, q0] = s;
        s[3] = _mm256_xor_si256(
            q0,
            _mm256_xor_si256(
                _mm256_and_si256(rotl::<18, 46>(q2), rotl::<11, 53>(q3)),
                _mm256_and_si256(rotl::<23, 41>(q2), rotl::<1, 63>(q3)),
            ),
        );
        s[2] = _mm256_xor_si256(
            q1,
            _mm256_xor_si256(
                _mm256_and_si256(rotl::<13, 51>(q2), rotl::<35, 29>(q3)),
                _mm256_and_si256(rotl::<37, 27>(q2), rotl::<53, 11>(q3)),
            ),
        );
        s
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn v_tweak_step(mut t: V4, bk: V4, step: usize) -> V4 {
        if (step & 1) == 0 {
            let a0 = _mm256_xor_si256(t[3], bk[3]);
            let a1 = _mm256_xor_si256(t[2], bk[2]);
            t[1] = _mm256_xor_si256(
                t[1],
                _mm256_xor_si256(
                    _mm256_and_si256(rotl::<11, 53>(t[3]), rotl::<7, 57>(a1)),
                    _mm256_and_si256(rotl::<19, 45>(a0), rotl::<3, 61>(bk[2])),
                ),
            );
            t[0] = _mm256_xor_si256(
                t[0],
                _mm256_xor_si256(
                    _mm256_and_si256(rotl::<5, 59>(bk[3]), rotl::<26, 38>(a1)),
                    _mm256_and_si256(rotl::<29, 35>(a0), rotl::<44, 20>(t[2])),
                ),
            );
        } else {
            let b2 = _mm256_xor_si256(t[1], bk[1]);
            let b3 = _mm256_xor_si256(t[0], bk[0]);
            t[3] = _mm256_xor_si256(
                t[3],
                _mm256_xor_si256(
                    _mm256_and_si256(rotl::<18, 46>(t[1]), rotl::<11, 53>(b3)),
                    _mm256_and_si256(rotl::<23, 41>(b2), rotl::<1, 63>(bk[0])),
                ),
            );
            t[2] = _mm256_xor_si256(
                t[2],
                _mm256_xor_si256(
                    _mm256_and_si256(rotl::<13, 51>(bk[1]), rotl::<35, 29>(b3)),
                    _mm256_and_si256(rotl::<37, 27>(b2), rotl::<53, 11>(t[0])),
                ),
            );
        }
        v_xor(v_rotl::<11, 53>(v_dual_mix(t, (step + 1) % 3)), v_bcast(CONSTS.rc_t[step]))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn encrypt_4x_avx2(
        bks: &BaseKeySchedule,
        tweaks: &[[u8; 32]; 4],
        pts: &[[u8; 32]; 4],
    ) -> [[u8; 32]; 4] {
        let mut t_arr = [[0u64; 4]; 4];
        let mut p_arr = [[0u64; 4]; 4];
        for lane in 0..4 {
            let ts = xor_state(bytes_to_state(&tweaks[lane]), CONSTS.iv_t);
            let ps = bytes_to_state(&pts[lane]);
            for pl in 0..4 {
                t_arr[pl][lane] = ts[pl];
                p_arr[pl][lane] = ps[pl];
            }
        }
        let mut t: V4 = [
            _mm256_loadu_si256(t_arr[0].as_ptr() as *const __m256i),
            _mm256_loadu_si256(t_arr[1].as_ptr() as *const __m256i),
            _mm256_loadu_si256(t_arr[2].as_ptr() as *const __m256i),
            _mm256_loadu_si256(t_arr[3].as_ptr() as *const __m256i),
        ];
        let mut s: V4 = [
            _mm256_loadu_si256(p_arr[0].as_ptr() as *const __m256i),
            _mm256_loadu_si256(p_arr[1].as_ptr() as *const __m256i),
            _mm256_loadu_si256(p_arr[2].as_ptr() as *const __m256i),
            _mm256_loadu_si256(p_arr[3].as_ptr() as *const __m256i),
        ];

        for st in 0..TWEAK_PRE_WHITENING {
            t = v_tweak_step(t, v_bcast(bks.bk_pre[st]), st);
        }
        s = v_xor(s, v_xor(v_bcast(bks.bk[0]), t));

        for r in 0..DEFAULT_ROUNDS {
            s = v_xor(v_entangle_nl(s), v_bcast(CONSTS.rc_d[r]));
            s = v_rotl::<7, 57>(v_dual_mix(s, r % 3));
            let bk_v = v_bcast(bks.bk[r + 1]);
            t = v_tweak_step(t, bk_v, TWEAK_PRE_WHITENING + r);
            s = v_xor(s, v_xor(bk_v, t));
        }

        let mut out_planes = [[0u64; 4]; 4];
        for pl in 0..4 {
            _mm256_storeu_si256(out_planes[pl].as_mut_ptr() as *mut __m256i, s[pl]);
        }
        let mut out = [[0u8; 32]; 4];
        for lane in 0..4 {
            out[lane] = state_to_bytes([
                out_planes[0][lane],
                out_planes[1][lane],
                out_planes[2][lane],
                out_planes[3][lane],
            ]);
        }
        for pl in 0..4 {
            zeroize_u64_slice(&mut t_arr[pl]);
            zeroize_u64_slice(&mut p_arr[pl]);
            zeroize_u64_slice(&mut out_planes[pl]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 8-way AVX-512F/BW/VL horizontal kernel using native `vprolq` & `vpternlogq`
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use super::*;
    use core::arch::x86_64::*;

    type V8 = [__m512i; 4];

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_xor(a: V8, b: V8) -> V8 {
        [
            _mm512_xor_si512(a[0], b[0]),
            _mm512_xor_si512(a[1], b[1]),
            _mm512_xor_si512(a[2], b[2]),
            _mm512_xor_si512(a[3], b[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_bcast(s: State) -> V8 {
        [
            _mm512_set1_epi64(s[0] as i64),
            _mm512_set1_epi64(s[1] as i64),
            _mm512_set1_epi64(s[2] as i64),
            _mm512_set1_epi64(s[3] as i64),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_rotl<const L: i32>(s: V8) -> V8 {
        [
            _mm512_rol_epi64::<L>(s[0]),
            _mm512_rol_epi64::<L>(s[1]),
            _mm512_rol_epi64::<L>(s[2]),
            _mm512_rol_epi64::<L>(s[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_mul2(s: V8) -> V8 {
        [s[1], s[2], _mm512_xor_si512(s[3], s[0]), s[0]]
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_mul4(s: V8) -> V8 {
        [s[2], _mm512_xor_si512(s[3], s[0]), _mm512_xor_si512(s[0], s[1]), s[1]]
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn sw_pair<const S: u32>(v: __m512i, lo: __m512i, hi: __m512i) -> __m512i {
        _mm512_or_si512(
            _mm512_slli_epi64::<S>(_mm512_and_si512(v, lo)),
            _mm512_srli_epi64::<S>(_mm512_and_si512(v, hi)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_mix_x(s: V8) -> V8 {
        let lo1 = _mm512_set1_epi64(MASK_X1_LO as i64);
        let hi1 = _mm512_set1_epi64(MASK_X1_HI as i64);
        let lo2 = _mm512_set1_epi64(MASK_X2_LO as i64);
        let hi2 = _mm512_set1_epi64(MASK_X2_HI as i64);
        let sw1 = [sw_pair::<1>(s[0], lo1, hi1), sw_pair::<1>(s[1], lo1, hi1), sw_pair::<1>(s[2], lo1, hi1), sw_pair::<1>(s[3], lo1, hi1)];
        let sw2 = [sw_pair::<2>(s[0], lo2, hi2), sw_pair::<2>(s[1], lo2, hi2), sw_pair::<2>(s[2], lo2, hi2), sw_pair::<2>(s[3], lo2, hi2)];
        let sw3 = [sw_pair::<1>(sw2[0], lo1, hi1), sw_pair::<1>(sw2[1], lo1, hi1), sw_pair::<1>(sw2[2], lo1, hi1), sw_pair::<1>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_mix_y(s: V8) -> V8 {
        let lo1 = _mm512_set1_epi64(MASK_Y1_LO as i64);
        let hi1 = _mm512_set1_epi64(MASK_Y1_HI as i64);
        let lo2 = _mm512_set1_epi64(MASK_Y2_LO as i64);
        let hi2 = _mm512_set1_epi64(MASK_Y2_HI as i64);
        let sw1 = [sw_pair::<4>(s[0], lo1, hi1), sw_pair::<4>(s[1], lo1, hi1), sw_pair::<4>(s[2], lo1, hi1), sw_pair::<4>(s[3], lo1, hi1)];
        let sw2 = [sw_pair::<8>(s[0], lo2, hi2), sw_pair::<8>(s[1], lo2, hi2), sw_pair::<8>(s[2], lo2, hi2), sw_pair::<8>(s[3], lo2, hi2)];
        let sw3 = [sw_pair::<4>(sw2[0], lo1, hi1), sw_pair::<4>(sw2[1], lo1, hi1), sw_pair::<4>(sw2[2], lo1, hi1), sw_pair::<4>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_mix_z(s: V8) -> V8 {
        let lo1 = _mm512_set1_epi64(MASK_Z1_LO as i64);
        let hi1 = _mm512_set1_epi64(MASK_Z1_HI as i64);
        let sw1 = [sw_pair::<16>(s[0], lo1, hi1), sw_pair::<16>(s[1], lo1, hi1), sw_pair::<16>(s[2], lo1, hi1), sw_pair::<16>(s[3], lo1, hi1)];
        let sw2 = [
            _mm512_rol_epi64::<32>(s[0]),
            _mm512_rol_epi64::<32>(s[1]),
            _mm512_rol_epi64::<32>(s[2]),
            _mm512_rol_epi64::<32>(s[3]),
        ];
        let sw3 = [sw_pair::<16>(sw2[0], lo1, hi1), sw_pair::<16>(sw2[1], lo1, hi1), sw_pair::<16>(sw2[2], lo1, hi1), sw_pair::<16>(sw2[3], lo1, hi1)];
        v_xor(v_xor(s, v_mul2(v_xor(sw1, sw3))), v_mul4(v_xor(sw2, sw3)))
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_dual_mix(s: V8, phase: usize) -> V8 {
        match phase % 3 {
            0 => v_mix_y(v_mix_x(s)),
            1 => v_mix_z(v_mix_y(s)),
            _ => v_mix_x(v_mix_z(s)),
        }
    }

    /// Ternary `dst ^ (a & b)` in ONE `vpternlogq` instruction (imm8 = 0x78).
    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn xor_and(dst: __m512i, a: __m512i, b: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x78>(dst, a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_entangle_nl(mut s: V8) -> V8 {
        let [p3, p2, p1, p0] = s;
        s[1] = xor_and(
            xor_and(p2, _mm512_rol_epi64::<11>(p0), _mm512_rol_epi64::<7>(p1)),
            _mm512_rol_epi64::<19>(p0),
            _mm512_rol_epi64::<3>(p1),
        );
        s[0] = xor_and(
            xor_and(p3, _mm512_rol_epi64::<5>(p0), _mm512_rol_epi64::<26>(p1)),
            _mm512_rol_epi64::<29>(p0),
            _mm512_rol_epi64::<44>(p1),
        );
        let [q3, q2, q1, q0] = s;
        s[3] = xor_and(
            xor_and(q0, _mm512_rol_epi64::<18>(q2), _mm512_rol_epi64::<11>(q3)),
            _mm512_rol_epi64::<23>(q2),
            _mm512_rol_epi64::<1>(q3),
        );
        s[2] = xor_and(
            xor_and(q1, _mm512_rol_epi64::<13>(q2), _mm512_rol_epi64::<35>(q3)),
            _mm512_rol_epi64::<37>(q2),
            _mm512_rol_epi64::<53>(q3),
        );
        s
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    unsafe fn v_tweak_step(mut t: V8, bk: V8, step: usize) -> V8 {
        if (step & 1) == 0 {
            let a0 = _mm512_xor_si512(t[3], bk[3]);
            let a1 = _mm512_xor_si512(t[2], bk[2]);
            t[1] = xor_and(
                xor_and(t[1], _mm512_rol_epi64::<11>(t[3]), _mm512_rol_epi64::<7>(a1)),
                _mm512_rol_epi64::<19>(a0),
                _mm512_rol_epi64::<3>(bk[2]),
            );
            t[0] = xor_and(
                xor_and(t[0], _mm512_rol_epi64::<5>(bk[3]), _mm512_rol_epi64::<26>(a1)),
                _mm512_rol_epi64::<29>(a0),
                _mm512_rol_epi64::<44>(t[2]),
            );
        } else {
            let b2 = _mm512_xor_si512(t[1], bk[1]);
            let b3 = _mm512_xor_si512(t[0], bk[0]);
            t[3] = xor_and(
                xor_and(t[3], _mm512_rol_epi64::<18>(t[1]), _mm512_rol_epi64::<11>(b3)),
                _mm512_rol_epi64::<23>(b2),
                _mm512_rol_epi64::<1>(bk[0]),
            );
            t[2] = xor_and(
                xor_and(t[2], _mm512_rol_epi64::<13>(bk[1]), _mm512_rol_epi64::<35>(b3)),
                _mm512_rol_epi64::<37>(b2),
                _mm512_rol_epi64::<53>(t[0]),
            );
        }
        v_xor(v_rotl::<11>(v_dual_mix(t, (step + 1) % 3)), v_bcast(CONSTS.rc_t[step]))
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    pub unsafe fn encrypt_8x_avx512(
        bks: &BaseKeySchedule,
        tweaks: &[[u8; 32]; 8],
        pts: &[[u8; 32]; 8],
    ) -> [[u8; 32]; 8] {
        let mut t_arr = [[0u64; 8]; 4];
        let mut p_arr = [[0u64; 8]; 4];
        for lane in 0..8 {
            let ts = xor_state(bytes_to_state(&tweaks[lane]), CONSTS.iv_t);
            let ps = bytes_to_state(&pts[lane]);
            for pl in 0..4 {
                t_arr[pl][lane] = ts[pl];
                p_arr[pl][lane] = ps[pl];
            }
        }
        let mut t: V8 = [
            _mm512_loadu_si512(t_arr[0].as_ptr() as *const _),
            _mm512_loadu_si512(t_arr[1].as_ptr() as *const _),
            _mm512_loadu_si512(t_arr[2].as_ptr() as *const _),
            _mm512_loadu_si512(t_arr[3].as_ptr() as *const _),
        ];
        let mut s: V8 = [
            _mm512_loadu_si512(p_arr[0].as_ptr() as *const _),
            _mm512_loadu_si512(p_arr[1].as_ptr() as *const _),
            _mm512_loadu_si512(p_arr[2].as_ptr() as *const _),
            _mm512_loadu_si512(p_arr[3].as_ptr() as *const _),
        ];

        for st in 0..TWEAK_PRE_WHITENING {
            t = v_tweak_step(t, v_bcast(bks.bk_pre[st]), st);
        }
        s = v_xor(s, v_xor(v_bcast(bks.bk[0]), t));

        for r in 0..DEFAULT_ROUNDS {
            s = v_xor(v_entangle_nl(s), v_bcast(CONSTS.rc_d[r]));
            s = v_rotl::<7>(v_dual_mix(s, r % 3));
            let bk_v = v_bcast(bks.bk[r + 1]);
            t = v_tweak_step(t, bk_v, TWEAK_PRE_WHITENING + r);
            s = v_xor(s, v_xor(bk_v, t));
        }

        let mut out_planes = [[0u64; 8]; 4];
        for pl in 0..4 {
            _mm512_storeu_si512(out_planes[pl].as_mut_ptr() as *mut _, s[pl]);
        }
        let mut out = [[0u8; 32]; 8];
        for lane in 0..8 {
            out[lane] = state_to_bytes([
                out_planes[0][lane],
                out_planes[1][lane],
                out_planes[2][lane],
                out_planes[3][lane],
            ]);
        }
        for pl in 0..4 {
            zeroize_u64_slice(&mut t_arr[pl]);
            zeroize_u64_slice(&mut p_arr[pl]);
            zeroize_u64_slice(&mut out_planes[pl]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Unit tests: exact parity against Python AE2-TV1..AE2-TV5 + SIMD 104 blocks
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_32(s: &str) -> [u8; 32] {
        assert_eq!(s.len(), 64);
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    #[test]
    fn test_official_v02_vectors() {
        let zero = [0u8; 32];
        let mut bit0 = [0u8; 32];
        bit0[0] = 1;
        let mut inc_k = [0u8; 32];
        let mut inc_t = [0u8; 32];
        let mut inc_p = [0u8; 32];
        for i in 0..32 {
            inc_k[i] = i as u8;
            inc_t[i] = (32 + i) as u8;
            inc_p[i] = (64 + i) as u8;
        }

        let cases = [
            (
                "AE2-TV1",
                zero,
                zero,
                zero,
                "6eb0e49410b81a4f4ab9ba1a062cb7ad03503c8a90e0340c42c33a5ca50b75a4",
            ),
            (
                "AE2-TV2",
                inc_k,
                inc_t,
                inc_p,
                "d277b885e45c128dc678733977981784e94a6cec8f257355f196c1a8430a0b4a",
            ),
            (
                "AE2-TV3",
                zero,
                zero,
                bit0,
                "95763c30c48b7b090e9304cc8ecb68e9ffbb63faeaea7e78a97178b94df0e661",
            ),
            (
                "AE2-TV4",
                bit0,
                zero,
                zero,
                "983d09f967d5f8f3ebe1f074fe9040f77fe2b7e9f61d479f8d83f22a54e6da13",
            ),
            (
                "AE2-TV5",
                zero,
                bit0,
                zero,
                "4af610456fc973939df27b99f0cd11dcb7da9bffe044d18bf7f01ac831839580",
            ),
        ];

        for (name, k, t, p, expected_hex) in cases {
            let ct = encrypt_block(&k, &t, &p);
            assert_eq!(ct, hex_to_32(expected_hex), "CT mismatch on {name}");
            let pt = decrypt_block(&k, &t, &ct);
            assert_eq!(pt, p, "Round-trip mismatch on {name}");
        }
    }

    #[test]
    fn test_simd_104_blocks_parity() {
        let mut seed = 0x2026_1202_u64;
        let mut next_bytes = || {
            let mut b = [0u8; 32];
            for chunk in b.chunks_mut(8) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&seed.to_le_bytes());
            }
            b
        };
        let key = next_bytes();
        let bks = expand_base_key(&key);
        let mut tweaks = [[0u8; 32]; 104];
        let mut pts = [[0u8; 32]; 104];
        let mut scalar_cts = [[0u8; 32]; 104];
        for i in 0..104 {
            tweaks[i] = next_bytes();
            pts[i] = next_bytes();
            scalar_cts[i] = encrypt_block_with_base_keys(&bks, &tweaks[i], &pts[i]);
            assert_eq!(
                decrypt_block_with_base_keys(&bks, &tweaks[i], &scalar_cts[i]),
                pts[i]
            );
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                for chunk in 0..(104 / 4) {
                    let base = chunk * 4;
                    let tw: [[u8; 32]; 4] = tweaks[base..base + 4].try_into().unwrap();
                    let pt: [[u8; 32]; 4] = pts[base..base + 4].try_into().unwrap();
                    let out = unsafe { avx2::encrypt_4x_avx2(&bks, &tw, &pt) };
                    for j in 0..4 {
                        assert_eq!(out[j], scalar_cts[base + j], "AVX2 mismatch at block {}", base + j);
                    }
                }
            }
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
            {
                for chunk in 0..(104 / 8) {
                    let base = chunk * 8;
                    let tw: [[u8; 32]; 8] = tweaks[base..base + 8].try_into().unwrap();
                    let pt: [[u8; 32]; 8] = pts[base..base + 8].try_into().unwrap();
                    let out = unsafe { avx512::encrypt_8x_avx512(&bks, &tw, &pt) };
                    for j in 0..8 {
                        assert_eq!(out[j], scalar_cts[base + j], "AVX-512 mismatch at block {}", base + j);
                    }
                }
            }
        }
    }
}
