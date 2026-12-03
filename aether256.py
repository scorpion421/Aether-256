"""Aether-256 v1.0.0 reference implementation, nibble oracle, Aether-SIV-256, and Aether-Wide-256.

Design summary (v1.0.0):
- State: 256-bit 4x4x4 cube of 64 nibbles packed into 4 x 64-bit registers
  (r3, r2, r1, r0), idx(x, y, z) = 16*x + 4*y + z.
- S-box (SubNibbles): Involutory normal-basis-conjugated GF(2^4) inversion S_nb2
  (DU=4, |LAT|<=8, all 15 nonzero components algebraic degree 3, BCT beta=6 with
  0 probability-1 switches, 15/16 GF(16)[x] univariate monomials, provably optimal
  6 AND gates at multiplicative depth 2, 13 XOR, 2 NOT, 0 pre-layer-1 XORs).
- Linear layer: Alternating ShiftY (even rounds) / ShiftZ (odd rounds) +
  involutory 4x4 MDS matrix H = had(1, alpha, alpha^2, alpha+alpha^2) over
  GF(2)[alpha]/(alpha^4 + alpha + 1) along the x-axis (branch number 5).
- Round constants (v1.0.0): 79 full 256-bit (4-lane) asymmetric constants drawn from
  the maximal-length 16-bit Galois LFSR (x^16 + x^14 + x^13 + x^11 + 1, 1,264 steps):
  40 key-schedule constants (4 whitening + 36 rounds), 37 direct data-path round
  constants (pre-XORed into RK[0..36]), and 2 tweak-whitening subkey constants.
- Key schedule (v1.0.0): 4 full whitening rounds with strictly alternating
  Shift_{w+1} (Z, Y, Z, Y) producing ks_base, branching into:
  (1) 2 dedicated keyed tweak-whitening subkeys (rk_tw0, rk_tw1) via ShiftY/ShiftZ, and
  (2) direct bijective data round keys RK[r] = KS[r] XOR DATA_RC[r] (rank 256/256).
- Tweak schedule (v1.0.0): 2-round keyed nonlinear tweak whitening before Round 0
  (adds >= 5 active S-boxes to any nonzero tweak difference before Round 0), followed
  by partial-state 128-bit injection into lanes x in {0, 1}, branchless 64-cycle
  permutation `half_p64_lfsr`, heterogeneous per-lane GF(2^4) multiplication
  (alpha, alpha^2, alpha^3, alpha^5) with symmetric 5-XOR div_alpha inverse, and
  invertible non-GF(16) cross-plane LFSR tap mat=(1, 3, 8, 5) at nibble 60 yielding a
  primitive degree-256 minimal polynomial over GF(2) (exact maximal period 2^256 - 1,
  zero proper GF(2)-invariant subspaces, zero GF(16)-scalar orbits).
- Default round count: DEFAULT_ROUNDS = 36 (SK >= 360, TK1 >= 150, 4W+2TW+36R TK2 >= 245).
"""

from __future__ import annotations

import hmac
from typing import Sequence

MASK64 = (1 << 64) - 1
DEFAULT_ROUNDS = 36
KEY_SCHEDULE_WORDS = DEFAULT_ROUNDS + 3

# Lane masks for 16-bit x-lanes inside a 64-bit bitslice register
LANE_MASKS = (
    0x000000000000FFFF,
    0x00000000FFFF0000,
    0x0000FFFF00000000,
    0xFFFF000000000000,
)
# Partial-state tweak injection mask: lanes x in {0, 1} (128 bits per round)
INJ_MASK = LANE_MASKS[0] | LANE_MASKS[1]

# ---------------------------------------------------------------------------
# Bit-packing helpers (canonical little-endian nibble order)
# ---------------------------------------------------------------------------


def bytes_to_state(b: bytes) -> tuple[int, int, int, int]:
    """Pack 32 bytes into 4 bitslice 64-bit words (r3, r2, r1, r0)."""
    if len(b) != 32:
        raise ValueError(f"Expected 32 bytes, got {len(b)}")
    r0 = r1 = r2 = r3 = 0
    for byte_i, val in enumerate(b):
        lo = val & 0x0F
        hi = (val >> 4) & 0x0F
        idx0 = 2 * byte_i
        idx1 = idx0 + 1
        r0 |= (lo & 1) << idx0 | (hi & 1) << idx1
        r1 |= ((lo >> 1) & 1) << idx0 | ((hi >> 1) & 1) << idx1
        r2 |= ((lo >> 2) & 1) << idx0 | ((hi >> 2) & 1) << idx1
        r3 |= ((lo >> 3) & 1) << idx0 | ((hi >> 3) & 1) << idx1
    return (r3, r2, r1, r0)


def state_to_bytes(state: tuple[int, int, int, int]) -> bytes:
    """Unpack 4 bitslice 64-bit words (r3, r2, r1, r0) into 32 bytes."""
    r3, r2, r1, r0 = state
    out = bytearray(32)
    for byte_i in range(32):
        idx0 = 2 * byte_i
        idx1 = idx0 + 1
        lo = (
            ((r0 >> idx0) & 1)
            | (((r1 >> idx0) & 1) << 1)
            | (((r2 >> idx0) & 1) << 2)
            | (((r3 >> idx0) & 1) << 3)
        )
        hi = (
            ((r0 >> idx1) & 1)
            | (((r1 >> idx1) & 1) << 1)
            | (((r2 >> idx1) & 1) << 2)
            | (((r3 >> idx1) & 1) << 3)
        )
        out[byte_i] = lo | (hi << 4)
    return bytes(out)


def xor_state(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3])


def mask_state(
    s: tuple[int, int, int, int], mask: int
) -> tuple[int, int, int, int]:
    return (s[0] & mask, s[1] & mask, s[2] & mask, s[3] & mask)


# ---------------------------------------------------------------------------
# Bitslice round primitives
# ---------------------------------------------------------------------------


def sub_nibbles(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Involutory normal-basis-conjugated GF(2^4)-inversion S-box S_nb2.

    Provably optimal at multiplicative depth 2: 6 AND, 13 XOR, 2 NOT,
    zero pre-layer-1 XORs. DU=4, max|WHT|=8, all 15 components deg=3, BCT beta=6.
    """
    x3, x2, x1, x0 = state
    x1 ^= MASK64
    p0 = x0 & x3
    p1 = x1 & x2
    u = x0 ^ x1
    v = x2 ^ x3
    q0 = p1 & x0
    q1 = p0 & x1
    q2 = (p1 ^ x0) & v
    q3 = (p0 ^ u) & v
    y0 = u ^ p1 ^ q1
    y1 = x1 ^ p0 ^ q0
    y2 = y0 ^ x3 ^ p0 ^ q2
    y3 = y1 ^ x2 ^ q3
    y1 ^= MASK64
    return (y3 & MASK64, y2 & MASK64, y1 & MASK64, y0 & MASK64)


def _shift_y_word(w: int) -> int:
    l0 = w & 0xFFFF
    l1 = (w >> 16) & 0xFFFF
    l2 = (w >> 32) & 0xFFFF
    l3 = (w >> 48) & 0xFFFF
    l1 = ((l1 << 4) | (l1 >> 12)) & 0xFFFF
    l2 = ((l2 << 8) | (l2 >> 8)) & 0xFFFF
    l3 = ((l3 << 12) | (l3 >> 4)) & 0xFFFF
    return l0 | (l1 << 16) | (l2 << 32) | (l3 << 48)


def _inv_shift_y_word(w: int) -> int:
    l0 = w & 0xFFFF
    l1 = (w >> 16) & 0xFFFF
    l2 = (w >> 32) & 0xFFFF
    l3 = (w >> 48) & 0xFFFF
    l1 = ((l1 >> 4) | (l1 << 12)) & 0xFFFF
    l2 = ((l2 >> 8) | (l2 << 8)) & 0xFFFF
    l3 = ((l3 >> 12) | (l3 << 4)) & 0xFFFF
    return l0 | (l1 << 16) | (l2 << 32) | (l3 << 48)


def _shift_z_word(w: int) -> int:
    l0 = w & 0x000000000000FFFF
    l1 = ((w << 1) & 0x00000000EEEE0000) | ((w >> 3) & 0x0000000011110000)
    l2 = ((w << 2) & 0x0000CCCC00000000) | ((w >> 2) & 0x0000333300000000)
    l3 = ((w << 3) & 0x8888000000000000) | ((w >> 1) & 0x7777000000000000)
    return l0 | l1 | l2 | l3


def _inv_shift_z_word(w: int) -> int:
    l0 = w & 0x000000000000FFFF
    l1 = ((w << 3) & 0x0000000088880000) | ((w >> 1) & 0x0000000077770000)
    l2 = ((w << 2) & 0x0000CCCC00000000) | ((w >> 2) & 0x0000333300000000)
    l3 = ((w << 1) & 0xEEEE000000000000) | ((w >> 3) & 0x1111000000000000)
    return l0 | l1 | l2 | l3


def shift_y(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        _shift_y_word(state[0]),
        _shift_y_word(state[1]),
        _shift_y_word(state[2]),
        _shift_y_word(state[3]),
    )


def inv_shift_y(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        _inv_shift_y_word(state[0]),
        _inv_shift_y_word(state[1]),
        _inv_shift_y_word(state[2]),
        _inv_shift_y_word(state[3]),
    )


def shift_z(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        _shift_z_word(state[0]),
        _shift_z_word(state[1]),
        _shift_z_word(state[2]),
        _shift_z_word(state[3]),
    )


def inv_shift_z(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        _inv_shift_z_word(state[0]),
        _inv_shift_z_word(state[1]),
        _inv_shift_z_word(state[2]),
        _inv_shift_z_word(state[3]),
    )


def shift_r(state: tuple[int, int, int, int], r: int) -> tuple[int, int, int, int]:
    return shift_y(state) if (r & 1) == 0 else shift_z(state)


def inv_shift_r(state: tuple[int, int, int, int], r: int) -> tuple[int, int, int, int]:
    return inv_shift_y(state) if (r & 1) == 0 else inv_shift_z(state)


def mul_alpha(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Multiply all 64 nibbles by alpha in GF(2)[alpha]/(alpha^4 + alpha + 1)."""
    r3, r2, r1, r0 = state
    return (r2, r1, r0 ^ r3, r3)


def div_alpha(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Divide all 64 nibbles by alpha (multiply by alpha^-1 = alpha^14)."""
    r3, r2, r1, r0 = state
    return (r0, r3, r2, r1 ^ r0)


def _swap16(w: int) -> int:
    return ((w & 0x0000FFFF0000FFFF) << 16) | ((w >> 16) & 0x0000FFFF0000FFFF)


def _rot32(w: int) -> int:
    return ((w << 32) | (w >> 32)) & MASK64


def mix_x(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Involutory 4x4 MDS H = had(1, alpha, alpha^2, alpha+alpha^2) along x."""
    a = mul_alpha(state)
    b = mul_alpha(a)
    c = xor_state(a, b)
    out = []
    for k in range(4):
        out.append(
            state[k]
            ^ _swap16(a[k])
            ^ _rot32(b[k])
            ^ _swap16(_rot32(c[k]))
        )
    return (out[0], out[1], out[2], out[3])


# ---------------------------------------------------------------------------
# LFSR round constants (x^16 + x^14 + x^13 + x^11 + 1, period 65535)
# ---------------------------------------------------------------------------


def lfsr_step(lfsr: int) -> int:
    """One Galois step of maximal-length 16-bit LFSR (taps 16, 14, 13, 11)."""
    lsb = lfsr & 1
    lfsr >>= 1
    if lsb:
        lfsr ^= 0xB400
    return lfsr


def generate_all_constants() -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int]],
]:
    """Generate all 79 full 256-bit (4-lane) v1.0.0 round constants from the 16-bit LFSR.

    Returns (KS_RC[40], DATA_RC[37], TW_RC[2]).
    """
    lfsr = 0x0001
    all_rcs: list[tuple[int, int, int, int]] = []
    for _ in range(79):
        words = []
        for _p in range(4):
            l0 = lfsr
            lfsr = lfsr_step(lfsr)
            l1 = lfsr
            lfsr = lfsr_step(lfsr)
            l2 = lfsr
            lfsr = lfsr_step(lfsr)
            l3 = lfsr
            lfsr = lfsr_step(lfsr)
            words.append(l0 | (l1 << 16) | (l2 << 32) | (l3 << 48))
        all_rcs.append((words[3], words[2], words[1], words[0]))
    return all_rcs[:40], all_rcs[40:77], all_rcs[77:79]


ROUND_CONSTANTS, DATA_ROUND_CONSTANTS, TWEAK_WHITEN_CONSTANTS = generate_all_constants()


def generate_round_constants(count: int) -> list[tuple[int, int, int, int]]:
    """Return the first `count` full 256-bit key-schedule round constants (count <= 40)."""
    if count <= 40:
        return list(ROUND_CONSTANTS[:count])
    lfsr = 0x0001
    rcs: list[tuple[int, int, int, int]] = []
    for _ in range(count):
        words = []
        for _p in range(4):
            l0 = lfsr
            lfsr = lfsr_step(lfsr)
            l1 = lfsr
            lfsr = lfsr_step(lfsr)
            l2 = lfsr
            lfsr = lfsr_step(lfsr)
            l3 = lfsr
            lfsr = lfsr_step(lfsr)
            words.append(l0 | (l1 << 16) | (l2 << 32) | (l3 << 48))
        rcs.append((words[3], words[2], words[1], words[0]))
    return rcs


# ---------------------------------------------------------------------------
# v1.0.0 Key Schedule (4 whitening + branched tweak-whitening + direct data RKs)
# ---------------------------------------------------------------------------


def expand_key(key: bytes, rounds: int = DEFAULT_ROUNDS) -> list[tuple[int, int, int, int]]:
    """Expand 256-bit key into `rounds + 3` states:
    `rks[0..=rounds]` effective data round keys (`KS[r] XOR DATA_RC[r]`),
    `rks[rounds + 1]` = `rk_tw0`, `rks[rounds + 2]` = `rk_tw1`.
    """
    if rounds > DEFAULT_ROUNDS:
        raise ValueError(f"rounds must be <= {DEFAULT_ROUNDS}, got {rounds}")
    k_state = bytes_to_state(key)

    s = k_state
    for w in range(4):
        s = xor_state(mix_x(shift_r(sub_nibbles(s), w + 1)), ROUND_CONSTANTS[w])
    ks_base = s

    rk_tw0 = xor_state(mix_x(shift_y(sub_nibbles(ks_base))), TWEAK_WHITEN_CONSTANTS[0])
    rk_tw1 = xor_state(mix_x(shift_z(sub_nibbles(rk_tw0))), TWEAK_WHITEN_CONSTANTS[1])

    rks: list[tuple[int, int, int, int]] = [xor_state(ks_base, DATA_ROUND_CONSTANTS[0])]
    cur = ks_base
    for r in range(1, rounds + 1):
        cur = xor_state(mix_x(shift_r(sub_nibbles(cur), r)), ROUND_CONSTANTS[3 + r])
        rks.append(xor_state(cur, DATA_ROUND_CONSTANTS[r]))

    rks.append(rk_tw0)
    rks.append(rk_tw1)
    return rks


def tweak_whiten(
    t_state: tuple[int, int, int, int],
    rk_tw0: tuple[int, int, int, int],
    rk_tw1: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Apply 2-round keyed nonlinear tweak whitening before Round 0."""
    t = mix_x(shift_y(sub_nibbles(xor_state(t_state, rk_tw0))))
    return mix_x(shift_z(sub_nibbles(xor_state(t, rk_tw1))))


def inv_tweak_whiten(
    t0: tuple[int, int, int, int],
    rk_tw0: tuple[int, int, int, int],
    rk_tw1: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Invert 2-round keyed nonlinear tweak whitening."""
    t = xor_state(sub_nibbles(inv_shift_z(mix_x(t0))), rk_tw1)
    return xor_state(sub_nibbles(inv_shift_y(mix_x(t))), rk_tw0)


def inv_key_step(
    ks_cur: tuple[int, int, int, int],
    rc: tuple[int, int, int, int],
    shift_idx: int,
) -> tuple[int, int, int, int]:
    """Invert one bijective key-schedule round (supports on-the-fly decryption)."""
    s = xor_state(ks_cur, rc)
    s = mix_x(s)
    s = inv_shift_r(s, shift_idx)
    return sub_nibbles(s)


# ---------------------------------------------------------------------------
# v0.3 Tweak Schedule (branchless 64-cycle P_T + TweakMul + 1-nibble LFSR tap)
# ---------------------------------------------------------------------------


def _build_tweak_perm() -> tuple[list[int], list[int]]:
    x_map = (2, 3, 1, 0)
    c_off = (1, 2, 3, 5)
    perm = [0] * 64
    inv_perm = [0] * 64
    for j in range(64):
        x = (j >> 4) & 3
        u = j & 15
        nx = x_map[x]
        nu = (7 * u + c_off[x]) & 15
        dst = (nx << 4) | nu
        perm[j] = dst
        inv_perm[dst] = j
    return perm, inv_perm


TWEAK_PERM, INV_TWEAK_PERM = _build_tweak_perm()


def _mul7_all_lanes64(w: int) -> int:
    """Apply involutory u -> (7*u) & 15 simultaneously in all four 16-bit lanes."""
    return (
        (w & 0x0101010101010101)
        | ((w & 0x0808080808080808) << 2)
        | ((w & 0x2020202020202020) >> 2)
        | ((w & 0x0040004000400040) << 4)
        | ((w & 0x0400040004000400) >> 4)
        | ((w & 0x0202020202020202) << 6)
        | ((w & 0x8080808080808080) >> 6)
        | ((w & 0x0010001000100010) << 8)
        | ((w & 0x1000100010001000) >> 8)
        | ((w & 0x0004000400040004) << 12)
        | ((w & 0x4000400040004000) >> 12)
    )


def _permute_word(w: int) -> int:
    """Branchless 64-bit nibble permutation P_T (single 64-cycle)."""
    m = _mul7_all_lanes64(w)
    l0 = m & 0xFFFF
    l1 = (m >> 16) & 0xFFFF
    l2 = (m >> 32) & 0xFFFF
    l3 = (m >> 48) & 0xFFFF
    l0 = ((l0 << 1) | (l0 >> 15)) & 0xFFFF
    l1 = ((l1 << 2) | (l1 >> 14)) & 0xFFFF
    l2 = ((l2 << 3) | (l2 >> 13)) & 0xFFFF
    l3 = ((l3 << 5) | (l3 >> 11)) & 0xFFFF
    return l3 | (l2 << 16) | (l0 << 32) | (l1 << 48)


def _inv_permute_word(w: int) -> int:
    """Exact branchless inverse of _permute_word."""
    l0 = (w >> 32) & 0xFFFF
    l1 = (w >> 48) & 0xFFFF
    l2 = (w >> 16) & 0xFFFF
    l3 = w & 0xFFFF
    l0 = ((l0 >> 1) | (l0 << 15)) & 0xFFFF
    l1 = ((l1 >> 2) | (l1 << 14)) & 0xFFFF
    l2 = ((l2 >> 3) | (l2 << 13)) & 0xFFFF
    l3 = ((l3 >> 5) | (l3 << 11)) & 0xFFFF
    return _mul7_all_lanes64(l0 | (l1 << 16) | (l2 << 32) | (l3 << 48))


def _mul_alpha_pow(state: tuple[int, int, int, int], exp: int) -> tuple[int, int, int, int]:
    cur = state
    for _ in range(exp):
        cur = mul_alpha(cur)
    return cur


def _tweak_mul(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Multiply lanes x=0,1,2,3 by alpha^1, alpha^2, alpha^3, alpha^5 (sum=11, gcd(11,15)=1)."""
    m1 = mul_alpha(state)
    m2 = mul_alpha(m1)
    m3 = mul_alpha(m2)
    m5 = mul_alpha(mul_alpha(m3))
    return (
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
    )


def _inv_tweak_mul(state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Symmetric 5-XOR inverse of _tweak_mul via div_alpha: alpha^-1, alpha^-2, alpha^-3, alpha^-5."""
    d1 = div_alpha(state)
    d2 = div_alpha(d1)
    d3 = div_alpha(d2)
    d5 = div_alpha(div_alpha(d3))
    return (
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
    )


def tweak_step(t_state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Advance 256-bit tweak state by one v1.0.0 round: CrossPlaneTap(TweakMul(P_T(T)))."""
    p = (
        _permute_word(t_state[0]),
        _permute_word(t_state[1]),
        _permute_word(t_state[2]),
        _permute_word(t_state[3]),
    )
    m = _tweak_mul(p)
    b0 = (m[0] >> 60) & 1
    b1 = (m[1] >> 60) & 1
    b2 = (m[2] >> 60) & 1
    b3 = (m[3] >> 60) & 1
    return (
        m[0] ^ b0,
        m[1] ^ b0 ^ b1,
        m[2] ^ b3,
        m[3] ^ b0 ^ b2,
    )


def inv_tweak_step(t_state: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Invert one round of v1.0.0 tweak_step."""
    b0 = (t_state[0] >> 60) & 1
    b1 = (t_state[1] >> 60) & 1
    b2 = (t_state[2] >> 60) & 1
    b3 = (t_state[3] >> 60) & 1
    untap = (
        t_state[0] ^ b0,
        t_state[1] ^ b0 ^ b1,
        t_state[2] ^ b3,
        t_state[3] ^ b0 ^ b2,
    )
    u = _inv_tweak_mul(untap)
    return (
        _inv_permute_word(u[0]),
        _inv_permute_word(u[1]),
        _inv_permute_word(u[2]),
        _inv_permute_word(u[3]),
    )


def expand_tweak(
    tweak: bytes,
    rounds: int = DEFAULT_ROUNDS,
    rk_tw0: tuple[int, int, int, int] | None = None,
    rk_tw1: tuple[int, int, int, int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Generate `rounds + 1` round tweaks T[0..rounds] (with optional keyed tweak whitening)."""
    t = bytes_to_state(tweak)
    if rk_tw0 is not None and rk_tw1 is not None:
        t = tweak_whiten(t, rk_tw0, rk_tw1)
    ts = [t]
    for _ in range(rounds):
        t = tweak_step(t)
        ts.append(t)
    return ts


# ---------------------------------------------------------------------------
# Block cipher encrypt / decrypt (bitslice)
# ---------------------------------------------------------------------------


def encrypt_block_with_rks(
    rks: Sequence[tuple[int, int, int, int]],
    tweak: bytes,
    plaintext: bytes,
    rounds: int = DEFAULT_ROUNDS,
) -> bytes:
    """Encrypt one 32-byte block using pre-expanded round keys."""
    if len(rks) != rounds + 3:
        raise ValueError("Round key count mismatch")
    s = bytes_to_state(plaintext)
    ts = expand_tweak(tweak, rounds, rks[rounds + 1], rks[rounds + 2])
    for r in range(rounds):
        s = xor_state(s, xor_state(rks[r], mask_state(ts[r], INJ_MASK)))
        s = sub_nibbles(s)
        s = shift_r(s, r)
        if r < rounds - 1:
            s = mix_x(s)
    s = xor_state(s, xor_state(rks[rounds], mask_state(ts[rounds], INJ_MASK)))
    return state_to_bytes(s)


def decrypt_block_with_rks(
    rks: Sequence[tuple[int, int, int, int]],
    tweak: bytes,
    ciphertext: bytes,
    rounds: int = DEFAULT_ROUNDS,
) -> bytes:
    """Decrypt one 32-byte block using pre-expanded round keys."""
    if len(rks) != rounds + 3:
        raise ValueError("Round key count mismatch")
    s = bytes_to_state(ciphertext)
    ts = expand_tweak(tweak, rounds, rks[rounds + 1], rks[rounds + 2])
    s = xor_state(s, xor_state(rks[rounds], mask_state(ts[rounds], INJ_MASK)))
    for r in range(rounds - 1, -1, -1):
        if r < rounds - 1:
            s = mix_x(s)
        s = inv_shift_r(s, r)
        s = sub_nibbles(s)
        s = xor_state(s, xor_state(rks[r], mask_state(ts[r], INJ_MASK)))
    return state_to_bytes(s)


def encrypt_block(
    key: bytes, tweak: bytes, plaintext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Encrypt one 32-byte block under 256-bit key and 256-bit tweak."""
    return encrypt_block_with_rks(expand_key(key, rounds), tweak, plaintext, rounds)


def decrypt_block(
    key: bytes, tweak: bytes, ciphertext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Decrypt one 32-byte block under 256-bit key and 256-bit tweak."""
    return decrypt_block_with_rks(expand_key(key, rounds), tweak, ciphertext, rounds)


# ---------------------------------------------------------------------------
# Independent [4][4][4] nibble-array oracle (no bitslicing)
# ---------------------------------------------------------------------------

NOEKEON_SBOX_TABLE = (
    0x7, 0xA, 0x2, 0xC,
    0x4, 0x8, 0xF, 0x0,
    0x5, 0x9, 0x1, 0xE,
    0x3, 0xD, 0xB, 0x6,
)

SBOX_TABLE = (
    0xD, 0x8, 0x2, 0x7,
    0xC, 0xF, 0xA, 0x3,
    0x1, 0xB, 0x6, 0x9,
    0x4, 0x0, 0xE, 0x5,
)


def gf4_mul(a: int, b: int) -> int:
    """Multiply two elements in GF(2)[alpha]/(alpha^4 + alpha + 1)."""
    res = 0
    for _ in range(4):
        if b & 1:
            res ^= a
        hi = a & 0x8
        a = (a << 1) & 0xF
        if hi:
            a ^= 0x3
        b >>= 1
    return res


H_MATRIX = (
    (1, 2, 4, 6),
    (2, 1, 6, 4),
    (4, 6, 1, 2),
    (6, 4, 2, 1),
)


def _bytes_to_cube(b: bytes) -> list[list[list[int]]]:
    if len(b) != 32:
        raise ValueError(f"Expected 32 bytes, got {len(b)}")
    cube = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for j in range(64):
        byte_val = b[j >> 1]
        nib = (byte_val & 0x0F) if (j & 1) == 0 else ((byte_val >> 4) & 0x0F)
        x = (j >> 4) & 3
        y = (j >> 2) & 3
        z = j & 3
        cube[x][y][z] = nib
    return cube


def _cube_to_bytes(cube: list[list[list[int]]]) -> bytes:
    out = bytearray(32)
    for j in range(64):
        x = (j >> 4) & 3
        y = (j >> 2) & 3
        z = j & 3
        nib = cube[x][y][z] & 0x0F
        if (j & 1) == 0:
            out[j >> 1] |= nib
        else:
            out[j >> 1] |= nib << 4
    return bytes(out)


def _cube_xor(a: list[list[list[int]]], b: list[list[list[int]]]) -> list[list[list[int]]]:
    return [
        [[a[x][y][z] ^ b[x][y][z] for z in range(4)] for y in range(4)]
        for x in range(4)
    ]


def _cube_sub(cube: list[list[list[int]]]) -> list[list[list[int]]]:
    return [
        [[SBOX_TABLE[cube[x][y][z]] for z in range(4)] for y in range(4)]
        for x in range(4)
    ]


def _cube_shift_r(cube: list[list[list[int]]], r: int, inv: bool = False) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for x in range(4):
        for y in range(4):
            for z in range(4):
                if (r & 1) == 0:
                    ny = (y - x) & 3 if inv else (y + x) & 3
                    out[x][ny][z] = cube[x][y][z]
                else:
                    nz = (z - x) & 3 if inv else (z + x) & 3
                    out[x][y][nz] = cube[x][y][z]
    return out


def _cube_mix_x(cube: list[list[list[int]]]) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for y in range(4):
        for z in range(4):
            for nx in range(4):
                acc = 0
                for x in range(4):
                    acc ^= gf4_mul(H_MATRIX[nx][x], cube[x][y][z])
                out[nx][y][z] = acc
    return out


def _cube_rc(rc_state: tuple[int, int, int, int]) -> list[list[list[int]]]:
    return _bytes_to_cube(state_to_bytes(rc_state))


def _cube_expand_key(
    key: bytes, rounds: int
) -> tuple[list[list[list[list[int]]]], list[list[list[int]]], list[list[list[int]]]]:
    k_cube = _bytes_to_cube(key)
    ks_rcs = [_cube_rc(rc) for rc in ROUND_CONSTANTS]
    data_rcs = [_cube_rc(rc) for rc in DATA_ROUND_CONSTANTS]
    tw_rcs = [_cube_rc(rc) for rc in TWEAK_WHITEN_CONSTANTS]

    s = k_cube
    for w in range(4):
        s = _cube_xor(_cube_mix_x(_cube_shift_r(_cube_sub(s), w + 1)), ks_rcs[w])
    ks_base = s

    rk_tw0 = _cube_xor(_cube_mix_x(_cube_shift_r(_cube_sub(ks_base), 0)), tw_rcs[0])
    rk_tw1 = _cube_xor(_cube_mix_x(_cube_shift_r(_cube_sub(rk_tw0), 1)), tw_rcs[1])

    rks = [_cube_xor(ks_base, data_rcs[0])]
    cur = ks_base
    for r in range(1, rounds + 1):
        cur = _cube_xor(_cube_mix_x(_cube_shift_r(_cube_sub(cur), r)), ks_rcs[3 + r])
        rks.append(_cube_xor(cur, data_rcs[r]))
    return rks, rk_tw0, rk_tw1


def _cube_tweak_whiten(
    t_cube: list[list[list[int]]],
    rk_tw0: list[list[list[int]]],
    rk_tw1: list[list[list[int]]],
) -> list[list[list[int]]]:
    t = _cube_mix_x(_cube_shift_r(_cube_sub(_cube_xor(t_cube, rk_tw0)), 0))
    return _cube_mix_x(_cube_shift_r(_cube_sub(_cube_xor(t, rk_tw1)), 1))


def _cube_tweak_step(t_cube: list[list[list[int]]]) -> list[list[list[int]]]:
    x_map = (2, 3, 1, 0)
    c_off = (1, 2, 3, 5)
    # alpha^1=2, alpha^2=4, alpha^3=8, alpha^5=6 in GF(2^4)
    lane_coeff = (2, 4, 8, 6)
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for x in range(4):
        for y in range(4):
            for z in range(4):
                nx = x_map[x]
                u = (y << 2) | z
                nu = (7 * u + c_off[x]) & 15
                out[nx][nu >> 2][nu & 3] = gf4_mul(lane_coeff[nx], t_cube[x][y][z])
    # Cross-plane primitive LFSR feedback tap mat=(1, 3, 8, 5) at nibble 60 (idx(3, 3, 0))
    nib60 = out[3][3][0]
    b0 = (nib60 >> 3) & 1
    b1 = (nib60 >> 2) & 1
    b2 = (nib60 >> 1) & 1
    b3 = nib60 & 1
    tap_nib = (b0 << 3) | ((b0 ^ b1) << 2) | (b3 << 1) | (b0 ^ b2)
    out[0][0][0] ^= tap_nib
    return out


def _cube_inject_tweak(t_cube: list[list[list[int]]]) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for x in (0, 1):
        for y in range(4):
            for z in range(4):
                out[x][y][z] = t_cube[x][y][z]
    return out


def encrypt_block_oracle(
    key: bytes, tweak: bytes, plaintext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Reference [4][4][4] nibble-array encryption oracle without bitslicing."""
    rks, rk_tw0, rk_tw1 = _cube_expand_key(key, rounds)
    t_cur = _cube_tweak_whiten(_bytes_to_cube(tweak), rk_tw0, rk_tw1)
    ts = [t_cur]
    for _ in range(rounds):
        t_cur = _cube_tweak_step(t_cur)
        ts.append(t_cur)
    s = _bytes_to_cube(plaintext)
    for r in range(rounds):
        s = _cube_xor(s, _cube_xor(rks[r], _cube_inject_tweak(ts[r])))
        s = _cube_sub(s)
        s = _cube_shift_r(s, r, inv=False)
        if r < rounds - 1:
            s = _cube_mix_x(s)
    s = _cube_xor(s, _cube_xor(rks[rounds], _cube_inject_tweak(ts[rounds])))
    return _cube_to_bytes(s)


def decrypt_block_oracle(
    key: bytes, tweak: bytes, ciphertext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Reference [4][4][4] nibble-array decryption oracle without bitslicing."""
    rks, rk_tw0, rk_tw1 = _cube_expand_key(key, rounds)
    t_cur = _cube_tweak_whiten(_bytes_to_cube(tweak), rk_tw0, rk_tw1)
    ts = [t_cur]
    for _ in range(rounds):
        t_cur = _cube_tweak_step(t_cur)
        ts.append(t_cur)
    s = _bytes_to_cube(ciphertext)
    s = _cube_xor(s, _cube_xor(rks[rounds], _cube_inject_tweak(ts[rounds])))
    for r in range(rounds - 1, -1, -1):
        if r < rounds - 1:
            s = _cube_mix_x(s)
        s = _cube_shift_r(s, r, inv=True)
        s = _cube_sub(s)
        s = _cube_xor(s, _cube_xor(rks[r], _cube_inject_tweak(ts[r])))
    return _cube_to_bytes(s)


# ---------------------------------------------------------------------------
# Aether-SIV-256 (Tweakable Davies-Meyer Binary-Tree SIV; CMT-4 design target)
# ---------------------------------------------------------------------------


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _pad_10star_64(data: bytes) -> bytes:
    rem = len(data) % 64
    pad_len = 64 - rem if rem != 0 else 64
    return data + b"\x80" + (b"\x00" * (pad_len - 1))


def _pad_nonce(nonce: bytes) -> bytes:
    if len(nonce) > 32:
        raise ValueError(f"Nonce length must be <= 32 bytes, got {len(nonce)}")
    return nonce + b"\x00" * (32 - len(nonce))


def _derive_subkeys(
    master_rks: Sequence[tuple[int, int, int, int]], rounds: int
) -> dict[str, list[tuple[int, int, int, int]]]:
    """Derive domain-separated subkeys via Tweakable Davies-Meyer."""
    domains = {
        "LEAF": 1,
        "NODE": 2,
        "ROOT": 3,
        "ENC": 4,
        "FINAL": 5,
    }
    subkeys: dict[str, list[tuple[int, int, int, int]]] = {}
    for name, dom_id in domains.items():
        dom_tweak = dom_id.to_bytes(32, "little")
        dom_const = (0xA500 | dom_id).to_bytes(32, "little")
        raw = _xor_bytes(
            encrypt_block_with_rks(master_rks, dom_tweak, dom_const, rounds),
            dom_const,
        )
        subkeys[name] = expand_key(raw, rounds)
    return subkeys


def _tdm_compress(
    rks: Sequence[tuple[int, int, int, int]],
    left: bytes,
    right: bytes,
    rounds: int,
) -> bytes:
    """Tweakable Davies-Meyer: f_K(L, R) = E_K^L(R) XOR R."""
    return _xor_bytes(encrypt_block_with_rks(rks, left, right, rounds), right)


def _compute_siv_tag(
    subkeys: dict[str, list[tuple[int, int, int, int]]],
    nonce: bytes,
    ad: bytes,
    plaintext: bytes,
    rounds: int,
) -> bytes:
    padded = _pad_10star_64(ad + plaintext)
    nodes = [
        _tdm_compress(
            subkeys["LEAF"],
            padded[i : i + 32],
            padded[i + 32 : i + 64],
            rounds,
        )
        for i in range(0, len(padded), 64)
    ]

    while len(nodes) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(nodes), 2):
            if i + 1 < len(nodes):
                next_level.append(
                    _tdm_compress(subkeys["NODE"], nodes[i], nodes[i + 1], rounds)
                )
            else:
                next_level.append(nodes[i])
        nodes = next_level

    len_block = (
        len(ad).to_bytes(8, "little")
        + len(plaintext).to_bytes(8, "little")
        + len(nonce).to_bytes(8, "little")
        + (b"\x00" * 8)
    )
    h_final = _tdm_compress(subkeys["FINAL"], nodes[0], len_block, rounds)
    nonce_blk = _pad_nonce(nonce)
    return _tdm_compress(subkeys["ROOT"], nonce_blk, h_final, rounds)


def _ctr_tweak_crypt(
    enc_rks: Sequence[tuple[int, int, int, int]],
    tag_v: bytes,
    data: bytes,
    rounds: int,
) -> bytes:
    out = bytearray()
    n_blocks = (len(data) + 31) // 32
    for idx_blk in range(n_blocks):
        tweak_i = _xor_bytes(tag_v, idx_blk.to_bytes(32, "little"))
        ks = encrypt_block_with_rks(enc_rks, tweak_i, tag_v, rounds)
        chunk = data[idx_blk * 32 : (idx_blk + 1) * 32]
        out.extend(_xor_bytes(chunk, ks[: len(chunk)]))
    return bytes(out)


def aether_siv_encrypt(
    key: bytes,
    nonce: bytes,
    ad: bytes,
    plaintext: bytes,
    rounds: int = DEFAULT_ROUNDS,
) -> tuple[bytes, bytes]:
    """Authenticate and encrypt with Aether-SIV-256 (MRAE and CMT-4 are design targets pending formal security reduction)."""
    master_rks = expand_key(key, rounds)
    subkeys = _derive_subkeys(master_rks, rounds)
    tag_v = _compute_siv_tag(subkeys, nonce, ad, plaintext, rounds)
    ciphertext = _ctr_tweak_crypt(subkeys["ENC"], tag_v, plaintext, rounds)
    return ciphertext, tag_v


def aether_siv_decrypt(
    key: bytes,
    nonce: bytes,
    ad: bytes,
    ciphertext: bytes,
    tag: bytes,
    rounds: int = DEFAULT_ROUNDS,
) -> bytes | None:
    """Decrypt and verify with Aether-SIV-256; returns None on tag mismatch."""
    if len(tag) != 32:
        return None
    master_rks = expand_key(key, rounds)
    subkeys = _derive_subkeys(master_rks, rounds)
    plaintext = _ctr_tweak_crypt(subkeys["ENC"], tag, ciphertext, rounds)
    expected_tag = _compute_siv_tag(subkeys, nonce, ad, plaintext, rounds)
    if not hmac.compare_digest(tag, expected_tag):
        return None
    return plaintext


# ---------------------------------------------------------------------------
# Aether-SIV-256 Chunked Streaming AEAD (dom_id = 6, tag-chained)
# ---------------------------------------------------------------------------


def _derive_domain_raw_key(
    master_rks: Sequence[tuple[int, int, int, int]], dom_id: int, rounds: int
) -> bytes:
    dom_tweak = dom_id.to_bytes(32, "little")
    dom_const = (0xA500 | dom_id).to_bytes(32, "little")
    return _tdm_compress(master_rks, dom_tweak, dom_const, rounds)


def _build_stream_chunk_nonce(
    base_nonce: bytes, chunk_index: int, is_final: bool
) -> bytes:
    return (
        base_nonce
        + (b"\x00" * (16 - len(base_nonce)))
        + chunk_index.to_bytes(8, "little")
        + len(base_nonce).to_bytes(4, "little")
        + (1 if is_final else 0).to_bytes(4, "little")
    )


class AetherSivStreamEncryptor:
    """Chunked, tag-chained Aether-SIV-256 streaming encryptor (constant RAM per chunk)."""

    def __init__(
        self,
        key: bytes,
        base_nonce: bytes,
        stream_ad: bytes = b"",
        rounds: int = DEFAULT_ROUNDS,
    ) -> None:
        if len(base_nonce) > 16:
            raise ValueError(f"Stream base_nonce length must be <= 16 bytes, got {len(base_nonce)}")
        self._rounds = rounds
        master_rks = expand_key(key, rounds)
        stream_key = _derive_domain_raw_key(master_rks, 6, rounds)
        self._subkeys = _derive_subkeys(expand_key(stream_key, rounds), rounds)
        self._base_nonce = base_nonce
        self._stream_ad = stream_ad
        self._prev_tag = b"\x00" * 32
        self._chunk_index = 0
        self._finished = False

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def chunk_index(self) -> int:
        return self._chunk_index

    def encrypt_chunk(self, plaintext: bytes, is_final: bool = False) -> tuple[bytes, bytes]:
        if self._finished:
            raise ValueError("Stream already finished")
        chunk_nonce = _build_stream_chunk_nonce(self._base_nonce, self._chunk_index, is_final)
        ad = self._stream_ad if self._chunk_index == 0 else self._prev_tag
        tag = _compute_siv_tag(self._subkeys, chunk_nonce, ad, plaintext, self._rounds)
        ct = _ctr_tweak_crypt(self._subkeys["ENC"], tag, plaintext, self._rounds)
        self._prev_tag = tag
        if self._chunk_index == 0:
            self._stream_ad = b""
        self._chunk_index += 1
        if is_final:
            self._finished = True
        return ct, tag


    def finish(self) -> None:
        """Verify that a final chunk (is_final=True) was emitted and the stream is closed."""
        if not self._finished:
            raise ValueError("Stream not finished: final chunk was not emitted")


class AetherSivStreamDecryptor:
    """Chunked, tag-chained Aether-SIV-256 streaming decryptor (constant RAM per chunk).

    Individual chunks are authenticated incrementally, but the complete stream MUST NOT be
    treated as truncation-free until finish() succeeds without raising ValueError.
    """

    def __init__(
        self,
        key: bytes,
        base_nonce: bytes,
        stream_ad: bytes = b"",
        rounds: int = DEFAULT_ROUNDS,
    ) -> None:
        if len(base_nonce) > 16:
            raise ValueError(f"Stream base_nonce length must be <= 16 bytes, got {len(base_nonce)}")
        self._rounds = rounds
        master_rks = expand_key(key, rounds)
        stream_key = _derive_domain_raw_key(master_rks, 6, rounds)
        self._subkeys = _derive_subkeys(expand_key(stream_key, rounds), rounds)
        self._base_nonce = base_nonce
        self._stream_ad = stream_ad
        self._prev_tag = b"\x00" * 32
        self._chunk_index = 0
        self._finished = False

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def chunk_index(self) -> int:
        return self._chunk_index

    def decrypt_chunk(
        self, ciphertext: bytes, tag: bytes, is_final: bool = False
    ) -> bytes | None:
        if self._finished:
            raise ValueError("Stream already finished")
        if len(tag) != 32:
            return None
        chunk_nonce = _build_stream_chunk_nonce(self._base_nonce, self._chunk_index, is_final)
        ad = self._stream_ad if self._chunk_index == 0 else self._prev_tag
        pt = _ctr_tweak_crypt(self._subkeys["ENC"], tag, ciphertext, self._rounds)
        expected = _compute_siv_tag(self._subkeys, chunk_nonce, ad, pt, self._rounds)
        if not hmac.compare_digest(tag, expected):
            return None
        self._prev_tag = tag
        if self._chunk_index == 0:
            self._stream_ad = b""
        self._chunk_index += 1
        if is_final:
            self._finished = True
        return pt

    def finish(self) -> None:
        """Verify that a valid final chunk (is_final=True) was authenticated (prevents truncation)."""
        if not self._finished:
            raise ValueError("Stream not finished: final chunk was not authenticated")


# ---------------------------------------------------------------------------
# Aether-Wide-256 (HCTR2-inspired custom wide-block cipher; STPRP design goal, unauthenticated)
# ---------------------------------------------------------------------------


def _derive_wide_subkeys(
    master_rks: Sequence[tuple[int, int, int, int]], rounds: int
) -> dict[str, list[tuple[int, int, int, int]]]:
    domains = {
        "LEAF": 7,
        "NODE": 8,
        "FINAL": 9,
        "ROOT": 10,
        "MID": 11,
        "CTR": 12,
    }
    return {
        name: expand_key(_derive_domain_raw_key(master_rks, dom_id, rounds), rounds)
        for name, dom_id in domains.items()
    }


def _wide_hash(
    subkeys: dict[str, list[tuple[int, int, int, int]]],
    tweak: bytes,
    data: bytes,
    rounds: int,
) -> bytes:
    padded = _pad_10star_64(data)
    nodes = [
        _tdm_compress(
            subkeys["LEAF"],
            padded[i : i + 32],
            padded[i + 32 : i + 64],
            rounds,
        )
        for i in range(0, len(padded), 64)
    ]
    while len(nodes) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(nodes), 2):
            if i + 1 < len(nodes):
                next_level.append(
                    _tdm_compress(subkeys["NODE"], nodes[i], nodes[i + 1], rounds)
                )
            else:
                next_level.append(nodes[i])
        nodes = next_level

    meta = (
        len(data).to_bytes(8, "little")
        + len(tweak).to_bytes(8, "little")
        + (b"\x00" * 16)
    )
    h_final = _tdm_compress(subkeys["FINAL"], nodes[0], meta, rounds)
    tweak_blk = tweak + (b"\x00" * (32 - len(tweak)))
    return _tdm_compress(subkeys["ROOT"], tweak_blk, h_final, rounds)


def aether_wide_encrypt(
    key: bytes, tweak: bytes, plaintext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Length-preserving HCTR2-inspired wide-block encryption (STPRP design goal, unauthenticated, len >= 32)."""
    if len(tweak) > 32:
        raise ValueError(f"Tweak length must be <= 32 bytes, got {len(tweak)}")
    if len(plaintext) < 32:
        raise ValueError(f"Aether-Wide-256 requires at least 32 bytes, got {len(plaintext)}")
    master_rks = expand_key(key, rounds)
    subkeys = _derive_wide_subkeys(master_rks, rounds)
    tweak_blk = tweak + (b"\x00" * (32 - len(tweak)))

    m = plaintext[:32]
    n = plaintext[32:]
    h_in = _wide_hash(subkeys, tweak, n, rounds)
    mm = _xor_bytes(m, h_in)
    uu = encrypt_block_with_rks(subkeys["MID"], tweak_blk, mm, rounds)
    s = _xor_bytes(_xor_bytes(mm, uu), tweak_blk)
    v = _ctr_tweak_crypt(subkeys["CTR"], s, n, rounds) if n else b""
    h_out = _wide_hash(subkeys, tweak, v, rounds)
    u = _xor_bytes(uu, h_out)
    return u + v


def aether_wide_decrypt(
    key: bytes, tweak: bytes, ciphertext: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Length-preserving HCTR2-inspired wide-block decryption (STPRP design goal, unauthenticated, len >= 32)."""
    if len(tweak) > 32:
        raise ValueError(f"Tweak length must be <= 32 bytes, got {len(tweak)}")
    if len(ciphertext) < 32:
        raise ValueError(f"Aether-Wide-256 requires at least 32 bytes, got {len(ciphertext)}")
    master_rks = expand_key(key, rounds)
    subkeys = _derive_wide_subkeys(master_rks, rounds)
    tweak_blk = tweak + (b"\x00" * (32 - len(tweak)))

    u = ciphertext[:32]
    v = ciphertext[32:]
    h_out = _wide_hash(subkeys, tweak, v, rounds)
    uu = _xor_bytes(u, h_out)
    mm = decrypt_block_with_rks(subkeys["MID"], tweak_blk, uu, rounds)
    s = _xor_bytes(_xor_bytes(mm, uu), tweak_blk)
    n = _ctr_tweak_crypt(subkeys["CTR"], s, v, rounds) if v else b""
    h_in = _wide_hash(subkeys, tweak, n, rounds)
    m = _xor_bytes(mm, h_in)
    return m + n
