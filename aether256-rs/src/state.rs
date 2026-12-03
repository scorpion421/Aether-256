//! Canonical bitslice state representation, SWAR bit-packing, compile-time LFSR constants,
//! and constant-time memory utilities for Aether-256 v0.5.

use core::hint::black_box;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

/// Default round count for Aether-256 v0.5.
pub const DEFAULT_ROUNDS: usize = 36;

/// Mask for lanes x in {0, 1} injected with the round tweak each round (128 bits).
pub const INJ_MASK: u64 = 0x0000_0000_FFFF_FFFF;

/// Lane masks for the four 16-bit x-lanes inside each 64-bit bitslice word.
pub const LANE_MASKS: [u64; 4] = [
    0x0000_0000_0000_FFFF,
    0x0000_0000_FFFF_0000,
    0x0000_FFFF_0000_0000,
    0xFFFF_0000_0000_0000,
];

/// Four 64-bit bit-planes stored in canonical MSB-to-LSB order: `[r3, r2, r1, r0]`.
pub type State = [u64; 4];

/// Branchless SWAR extraction of plane bit `p` (0..4) from 16 packed little-endian nibbles in `w`.
#[inline(always)]
pub const fn pack_plane16(w: u64, p: u32) -> u64 {
    let mut t = (w >> p) & 0x1111_1111_1111_1111;
    t = (t | (t >> 3)) & 0x0303_0303_0303_0303;
    t = (t | (t >> 6)) & 0x000F_000F_000F_000F;
    t = (t | (t >> 12)) & 0x0000_00FF_0000_00FF;
    (t | (t >> 24)) & 0xFFFF
}

/// Branchless SWAR expansion of 16 plane bits into low bits of 16 packed nibbles in a `u64`.
#[inline(always)]
pub const fn unpack_plane16(lane: u64) -> u64 {
    let mut t = lane & 0xFFFF;
    t = (t | (t << 24)) & 0x0000_00FF_0000_00FF;
    t = (t | (t << 12)) & 0x000F_000F_000F_000F;
    t = (t | (t << 6)) & 0x0303_0303_0303_0303;
    (t | (t << 3)) & 0x1111_1111_1111_1111
}

/// Constant-time packing of 32 bytes into bitslice `[r3, r2, r1, r0]`.
#[inline(always)]
pub fn bytes_to_state(b: &[u8; 32]) -> State {
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);

    let mut out = [0u64; 4];
    let mut p = 0u32;
    while p < 4 {
        let rp = pack_plane16(w0, p)
            | (pack_plane16(w1, p) << 16)
            | (pack_plane16(w2, p) << 32)
            | (pack_plane16(w3, p) << 48);
        out[3 - (p as usize)] = rp;
        p += 1;
    }
    out
}

/// Constant-time unpacking of bitslice `[r3, r2, r1, r0]` into 32 bytes.
#[inline(always)]
pub fn state_to_bytes(s: State) -> [u8; 32] {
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

/// XOR two 256-bit bitslice states.
#[inline(always)]
pub const fn xor_state(a: State, b: State) -> State {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

/// XOR a 32-byte block in place with another 32-byte slice.
#[inline]
pub fn xor_bytes_32(dst: &mut [u8; 32], rhs: &[u8; 32]) {
    let mut i = 0usize;
    while i < 32 {
        dst[i] ^= rhs[i];
        i += 1;
    }
}

/// One branchless Galois step of the 16-bit maximal-length LFSR (x^16 + x^14 + x^13 + x^11 + 1).
#[inline(always)]
const fn lfsr_step(lfsr: u16) -> u16 {
    let mask = 0u16.wrapping_sub(lfsr & 1);
    (lfsr >> 1) ^ (0xB400 & mask)
}

/// Precompute all 40 asymmetric round constants (4 whitening + 36 key-schedule rounds) at compile time.
const fn generate_round_constants() -> [State; 40] {
    let mut rcs = [[0u64; 4]; 40];
    let mut lfsr: u16 = 0x0001;
    let mut idx = 0usize;
    while idx < 40 {
        let w0 = lfsr as u64;
        lfsr = lfsr_step(lfsr);
        let w1 = lfsr as u64;
        lfsr = lfsr_step(lfsr);
        let w2 = lfsr as u64;
        lfsr = lfsr_step(lfsr);
        let w3 = lfsr as u64;
        lfsr = lfsr_step(lfsr);
        rcs[idx] = [w3, w2, w1, w0];
        idx += 1;
    }
    rcs
}

/// 40 precomputed asymmetric round constants placed in lane x=0 (`[r3, r2, r1, r0]`).
pub const ROUND_CONSTANTS: [State; 40] = generate_round_constants();

/// Constant-time equality check over equal-length byte slices.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    let mut i = 0usize;
    while i < a.len() {
        diff |= black_box(a[i] ^ b[i]);
        i += 1;
    }
    black_box(diff) == 0
}

/// Zeroize a byte buffer using word-sized volatile writes and a compiler memory fence.
#[inline(never)]
pub fn zeroize_bytes(buf: &mut [u8]) {
    // SAFETY: Any byte slice can be safely reinterpreted into prefix/mid/suffix u64 words.
    let (prefix, words, suffix) = unsafe { buf.align_to_mut::<u64>() };
    for b in prefix.iter_mut() {
        unsafe {
            write_volatile(b as *mut u8, 0);
        }
    }
    for w in words.iter_mut() {
        unsafe {
            write_volatile(w as *mut u64, 0);
        }
    }
    for b in suffix.iter_mut() {
        unsafe {
            write_volatile(b as *mut u8, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Zeroize a contiguous slice of 32-byte blocks using word-sized volatile writes.
#[inline(never)]
pub fn zeroize_block_slice(blocks: &mut [[u8; 32]]) {
    if blocks.is_empty() {
        return;
    }
    // SAFETY: `[[u8; 32]]` has contiguous byte layout of length `blocks.len() * 32`.
    let flat = unsafe {
        core::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, blocks.len() * 32)
    };
    zeroize_bytes(flat);
}

/// Zeroize a single bitslice state in place using volatile writes and a compiler memory fence.
#[inline(never)]
pub fn zeroize_state(st: &mut State) {
    for word in st.iter_mut() {
        // SAFETY: `word` is a valid mutable reference to an initialized u64.
        unsafe {
            write_volatile(word as *mut u64, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Zeroize a slice of bitslice states using volatile writes and a compiler memory fence.
#[inline(never)]
pub fn zeroize_states(buf: &mut [State]) {
    for st in buf.iter_mut() {
        for word in st.iter_mut() {
            // SAFETY: `word` is a valid mutable reference to an initialized u64.
            unsafe {
                write_volatile(word as *mut u64, 0);
            }
        }
    }
    compiler_fence(Ordering::SeqCst);
}
