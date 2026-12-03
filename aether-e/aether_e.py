"""Aether-E v0.2 (Entangled 256-bit Tweakable Block Cipher) reference implementation and 3D oracle.

Design summary (v0.2 upgrades over v0.1):
- Block / Key / Tweak: 256 / 256 / 256 bits.
- Rounds: R = 24 uniform rounds (8 * 3 isotropic 3-axis cycles).
- State geometry: 4x4x4 cube of GF(2^4) nibbles packed into 4 x 64-bit bitslice planes
  (p3, p2, p1, p0) with p3 = MSB, p0 = LSB, bit index i = 16*z + 4*y + x (x, y, z in 0..3).
- Baustein A v0.2 (Two-stage precomputable base key + lightweight depth-1 K*T entanglement):
  * Stage 1 (expand_base_key, once per key): 30 bijective steps of entangle_nl + DualAxisMDS + rotl64(7) + RC_K
    (W_K = 2 discarded pre-whitening, W_T = 3 tweak pre-whitening keys bk_pre[0..3], and 25 round base keys bk[0..25]).
  * Stage 2 (tweak_entangle_step, per block): 27 depth-1 involutory alternating bilinear half-Feistel steps
    (4 u64 ANDs = 256 AND gates/step, all shifts nonzero, full T*T + K*T + K*K cross-terms) + asymmetric
    DualAxisMDS((step + 1) % 3) + rotl64(11) + RC_T[step]. Cuts per-block K*T ANDs by 3.85x (26,624 -> 6,912)
    and total data + KT ANDs by 50.7% (38,912 -> 19,200) while preserving full 512/512 bijectivity and
    key-dependent TK1 non-cancellation.
- Baustein B v0.2 (non-separable depth-2 entangled nonlinear layer, zero shift-0 terms):
  8 u64 bitwise ANDs (512 AND gates/round), multiplicative depth 2 (forward & inverse), algebraic degree 4/round,
  cross-axis nonzero shifts Q1_U2=((11,7),(19,3)), Q1_U3=((5,26),(29,44)), Q2_U0=((18,11),(23,1)),
  Q2_U1=((13,35),(37,53)). Eliminates all 1-nibble self-feedback (max 1-nibble localization <= 2^-4 = 0.0625).
- Baustein C (3-phase Dual-Axis involutory MDS + base-4 carry rotation):
  Involutory H = had(1, 2, 4, 6) over GF(2)[alpha]/(alpha^4 + alpha + 1) cycling (X,Y) -> (Y,Z) -> (Z,X) + rotl64(7).
- Baustein D (constant-time algebraic dynamics):
  100% branchless, zero-LUT bitwise AND/XOR/ROL operations suitable for SIMD lockstep and DOM/HPC2 masking.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1
DEFAULT_ROUNDS = 24
KEY_PRE_WHITENING = 2
TWEAK_PRE_WHITENING = 3
TOTAL_BK_STEPS = KEY_PRE_WHITENING + TWEAK_PRE_WHITENING + 1 + DEFAULT_ROUNDS  # 30
TOTAL_TK_STEPS = TWEAK_PRE_WHITENING + DEFAULT_ROUNDS  # 27

State = tuple[int, int, int, int]  # (p3, p2, p1, p0)
BaseKeySchedule = tuple[tuple[State, ...], tuple[State, ...]]  # (bk_pre[3], bk[25])

# Swap masks for Hadamard MDS along X (stride 1), Y (stride 4), Z (stride 16)
MASK_X1_LO = 0x5555555555555555
MASK_X1_HI = 0xAAAAAAAAAAAAAAAA
MASK_X2_LO = 0x3333333333333333
MASK_X2_HI = 0xCCCCCCCCCCCCCCCC

MASK_Y1_LO = 0x0F0F0F0F0F0F0F0F
MASK_Y1_HI = 0xF0F0F0F0F0F0F0F0
MASK_Y2_LO = 0x00FF00FF00FF00FF
MASK_Y2_HI = 0xFF00FF00FF00FF00

MASK_Z1_LO = 0x0000FFFF0000FFFF
MASK_Z1_HI = 0xFFFF0000FFFF0000


# ---------------------------------------------------------------------------
# Bitwise primitives
# ---------------------------------------------------------------------------


def rotl64(x: int, n: int) -> int:
    n &= 63
    if n == 0:
        return x & MASK64
    return ((x << n) | (x >> (64 - n))) & MASK64


def rotr64(x: int, n: int) -> int:
    n &= 63
    if n == 0:
        return x & MASK64
    return ((x >> n) | (x << (64 - n))) & MASK64


def xor_state(a: State, b: State) -> State:
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3])


def rotl64_state(s: State, n: int) -> State:
    return (rotl64(s[0], n), rotl64(s[1], n), rotl64(s[2], n), rotl64(s[3], n))


def rotr64_state(s: State, n: int) -> State:
    return (rotr64(s[0], n), rotr64(s[1], n), rotr64(s[2], n), rotr64(s[3], n))


# ---------------------------------------------------------------------------
# Canonical little-endian nibble packing (bit i = 16*z + 4*y + x)
# ---------------------------------------------------------------------------


def bytes_to_state(b: bytes) -> State:
    """Pack 32 bytes into 4 bitslice 64-bit planes (p3, p2, p1, p0)."""
    if len(b) != 32:
        raise ValueError(f"Expected 32 bytes, got {len(b)}")
    p0 = p1 = p2 = p3 = 0
    for byte_i, val in enumerate(b):
        lo = val & 0x0F
        hi = (val >> 4) & 0x0F
        idx0 = 2 * byte_i
        idx1 = idx0 + 1
        p0 |= ((lo & 1) << idx0) | ((hi & 1) << idx1)
        p1 |= (((lo >> 1) & 1) << idx0) | (((hi >> 1) & 1) << idx1)
        p2 |= (((lo >> 2) & 1) << idx0) | (((hi >> 2) & 1) << idx1)
        p3 |= (((lo >> 3) & 1) << idx0) | (((hi >> 3) & 1) << idx1)
    return (p3, p2, p1, p0)


def state_to_bytes(s: State) -> bytes:
    """Unpack 4 bitslice 64-bit planes (p3, p2, p1, p0) into 32 bytes."""
    p3, p2, p1, p0 = s
    out = bytearray(32)
    for byte_i in range(32):
        idx0 = 2 * byte_i
        idx1 = idx0 + 1
        lo = (
            ((p0 >> idx0) & 1)
            | (((p1 >> idx0) & 1) << 1)
            | (((p2 >> idx0) & 1) << 2)
            | (((p3 >> idx0) & 1) << 3)
        )
        hi = (
            ((p0 >> idx1) & 1)
            | (((p1 >> idx1) & 1) << 1)
            | (((p2 >> idx1) & 1) << 2)
            | (((p3 >> idx1) & 1) << 3)
        )
        out[byte_i] = lo | (hi << 4)
    return bytes(out)


# ---------------------------------------------------------------------------
# Maximal-period 16-bit LFSR round constants (x^16 + x^14 + x^13 + x^11 + 1)
# ---------------------------------------------------------------------------


def lfsr16_step(x: int) -> int:
    lsb = x & 1
    x >>= 1
    if lsb:
        x ^= 0xB400
    return x


def _generate_constants() -> tuple[State, State, tuple[State, ...], tuple[State, ...], tuple[State, ...]]:
    reg = 0xACE1

    def next_state() -> State:
        nonlocal reg
        words = []
        for _ in range(4):
            w = 0
            for lane in range(4):
                w |= (reg & 0xFFFF) << (16 * lane)
                reg = lfsr16_step(reg)
            words.append(w)
        return (words[0], words[1], words[2], words[3])

    iv_k = next_state()
    iv_t = next_state()
    rc_k = tuple(next_state() for _ in range(TOTAL_BK_STEPS))
    rc_t = tuple(next_state() for _ in range(TOTAL_TK_STEPS))
    rc_d = tuple(next_state() for _ in range(DEFAULT_ROUNDS))
    return iv_k, iv_t, rc_k, rc_t, rc_d


IV_K, IV_T, RC_K, RC_T, RC_D = _generate_constants()


# ---------------------------------------------------------------------------
# Baustein C: Involutory Hadamard MDS H = had(1, 2, 4, 6) along X, Y, Z
# ---------------------------------------------------------------------------


def mul2_state(s: State) -> State:
    """Multiply all 64 GF(2^4) nibbles by alpha (poly alpha^4 + alpha + 1)."""
    p3, p2, p1, p0 = s
    return (p2, p1, p0 ^ p3, p3)


def mul4_state(s: State) -> State:
    """Multiply all 64 GF(2^4) nibbles by alpha^2."""
    p3, p2, p1, p0 = s
    return (p1, p0 ^ p3, p3 ^ p2, p2)


def _sw1_x(w: int) -> int:
    return (((w & MASK_X1_LO) << 1) | ((w & MASK_X1_HI) >> 1)) & MASK64


def _sw2_x(w: int) -> int:
    return (((w & MASK_X2_LO) << 2) | ((w & MASK_X2_HI) >> 2)) & MASK64


def _sw1_y(w: int) -> int:
    return (((w & MASK_Y1_LO) << 4) | ((w & MASK_Y1_HI) >> 4)) & MASK64


def _sw2_y(w: int) -> int:
    return (((w & MASK_Y2_LO) << 8) | ((w & MASK_Y2_HI) >> 8)) & MASK64


def _sw1_z(w: int) -> int:
    return (((w & MASK_Z1_LO) << 16) | ((w & MASK_Z1_HI) >> 16)) & MASK64


def _sw2_z(w: int) -> int:
    return rotl64(w, 32)


def _mix_axis(s: State, sw1_fn, sw2_fn) -> State:
    sw1 = (sw1_fn(s[0]), sw1_fn(s[1]), sw1_fn(s[2]), sw1_fn(s[3]))
    sw2 = (sw2_fn(s[0]), sw2_fn(s[1]), sw2_fn(s[2]), sw2_fn(s[3]))
    sw3 = (sw1_fn(sw2[0]), sw1_fn(sw2[1]), sw1_fn(sw2[2]), sw1_fn(sw2[3]))
    m2 = mul2_state(xor_state(sw1, sw3))
    m4 = mul4_state(xor_state(sw2, sw3))
    return xor_state(xor_state(s, m2), m4)


def mix_x(s: State) -> State:
    return _mix_axis(s, _sw1_x, _sw2_x)


def mix_y(s: State) -> State:
    return _mix_axis(s, _sw1_y, _sw2_y)


def mix_z(s: State) -> State:
    return _mix_axis(s, _sw1_z, _sw2_z)


def dual_mix_only(s: State, phase: int) -> State:
    """Involutory Dual-Axis MDS pair cycling (X,Y) -> (Y,Z) -> (Z,X)."""
    p = phase % 3
    if p == 0:
        return mix_y(mix_x(s))
    if p == 1:
        return mix_z(mix_y(s))
    return mix_x(mix_z(s))


def dual_mix_layer(s: State, r: int) -> State:
    return rotl64_state(dual_mix_only(s, r % 3), 7)


def inv_dual_mix_layer(s: State, r: int) -> State:
    return dual_mix_only(rotr64_state(s, 7), r % 3)


# ---------------------------------------------------------------------------
# Baustein B v0.2: Non-separable depth-2 entangled nonlinear layer (zero shift-0)
# ---------------------------------------------------------------------------

# Verified cross-axis nonzero offset quadruples (all 8 shifts nonzero & distinct per stage):
# Stage 1 (Q1_D): u2 = (rotl(p0, 11) & rotl(p1, 7)) ^ (rotl(p0, 19) & rotl(p1, 3))
#                 u3 = (rotl(p0, 5) & rotl(p1, 26)) ^ (rotl(p0, 29) & rotl(p1, 44))
# Stage 2 (Q2_D): u0 = (rotl(p2, 18) & rotl(p3, 11)) ^ (rotl(p2, 23) & rotl(p3, 1))
#                 u1 = (rotl(p2, 13) & rotl(p3, 35)) ^ (rotl(p2, 37) & rotl(p3, 53))
Q1_U2 = ((11, 7), (19, 3))
Q1_U3 = ((5, 26), (29, 44))
Q2_U0 = ((18, 11), (23, 1))
Q2_U1 = ((13, 35), (37, 53))


def _stage1_nl(s: State) -> State:
    p3, p2, p1, p0 = s
    p2 ^= (rotl64(p0, 11) & rotl64(p1, 7)) ^ (rotl64(p0, 19) & rotl64(p1, 3))
    p3 ^= (rotl64(p0, 5) & rotl64(p1, 26)) ^ (rotl64(p0, 29) & rotl64(p1, 44))
    return (p3, p2, p1, p0)


def _stage2_nl(s: State) -> State:
    p3, p2, p1, p0 = s
    p0 ^= (rotl64(p2, 18) & rotl64(p3, 11)) ^ (rotl64(p2, 23) & rotl64(p3, 1))
    p1 ^= (rotl64(p2, 13) & rotl64(p3, 35)) ^ (rotl64(p2, 37) & rotl64(p3, 53))
    return (p3, p2, p1, p0)


def entangle_nl(s: State) -> State:
    """Depth-2 non-separable entangled nonlinear bijection (8 u64 ANDs, deg 4, zero shift-0)."""
    return _stage2_nl(_stage1_nl(s))


def inv_entangle_nl(s: State) -> State:
    """Exact depth-2 inverse of entangle_nl (stage 2 then stage 1)."""
    return _stage1_nl(_stage2_nl(s))


# ---------------------------------------------------------------------------
# Baustein A v0.2: Two-stage precomputable BK + lightweight depth-1 K*T
# ---------------------------------------------------------------------------


def base_key_step(bk: State, step: int) -> State:
    """One bijective 256-bit base key schedule transition (computed once per key)."""
    return xor_state(rotl64_state(dual_mix_only(entangle_nl(bk), step % 3), 7), RC_K[step])


def inv_base_key_step(bk: State, step: int) -> State:
    """Exact 256-bit inverse of base_key_step."""
    return inv_entangle_nl(dual_mix_only(rotr64_state(xor_state(bk, RC_K[step]), 7), step % 3))


def expand_base_key(key: bytes) -> BaseKeySchedule:
    """Precompute base key schedule (bk_pre[3], bk[25]) once per master key."""
    bk = xor_state(bytes_to_state(key), IV_K)
    for s in range(KEY_PRE_WHITENING):
        bk = base_key_step(bk, s)
    bk_pre: list[State] = []
    for i in range(TWEAK_PRE_WHITENING):
        bk = base_key_step(bk, KEY_PRE_WHITENING + i)
        bk_pre.append(bk)
    bk = base_key_step(bk, KEY_PRE_WHITENING + TWEAK_PRE_WHITENING)
    bks: list[State] = [bk]
    for r in range(DEFAULT_ROUNDS):
        bk = base_key_step(bk, KEY_PRE_WHITENING + TWEAK_PRE_WHITENING + 1 + r)
        bks.append(bk)
    return (tuple(bk_pre), tuple(bks))


def _tweak_feistel_half(t: State, bk: State, step: int) -> State:
    """Involutory depth-1 bilinear half-Feistel with T*T, K*T, and K*K cross-terms (4 u64 ANDs)."""
    t3, t2, t1, t0 = t
    k3, k2, k1, k0 = bk
    if (step & 1) == 0:
        a0 = t0 ^ k0
        a1 = t1 ^ k1
        t2 ^= (rotl64(t0, 11) & rotl64(a1, 7)) ^ (rotl64(a0, 19) & rotl64(k1, 3))
        t3 ^= (rotl64(k0, 5) & rotl64(a1, 26)) ^ (rotl64(a0, 29) & rotl64(t1, 44))
    else:
        b2 = t2 ^ k2
        b3 = t3 ^ k3
        t0 ^= (rotl64(t2, 18) & rotl64(b3, 11)) ^ (rotl64(b2, 23) & rotl64(k3, 1))
        t1 ^= (rotl64(k2, 13) & rotl64(b3, 35)) ^ (rotl64(b2, 37) & rotl64(t3, 53))
    return (t3, t2, t1, t0)


def tweak_entangle_step(t: State, bk: State, step: int) -> State:
    """One bijective 256-bit depth-1 key-tweak entanglement step (4 u64 ANDs)."""
    t = _tweak_feistel_half(t, bk, step)
    return xor_state(rotl64_state(dual_mix_only(t, (step + 1) % 3), 11), RC_T[step])


def inv_tweak_entangle_step(t: State, bk: State, step: int) -> State:
    """Exact 256-bit inverse of tweak_entangle_step given bk."""
    t = dual_mix_only(rotr64_state(xor_state(t, RC_T[step]), 11), (step + 1) % 3)
    return _tweak_feistel_half(t, bk, step)


def expand_round_keys(
    base_keys: BaseKeySchedule, tweak: bytes, rounds: int = DEFAULT_ROUNDS
) -> list[State]:
    """Expand precomputed base key schedule and 256-bit tweak into rounds + 1 entangled round subkeys."""
    if rounds > DEFAULT_ROUNDS:
        raise ValueError(f"rounds={rounds} exceeds DEFAULT_ROUNDS={DEFAULT_ROUNDS}")
    bk_pre, bks = base_keys
    t = xor_state(bytes_to_state(tweak), IV_T)
    for s in range(TWEAK_PRE_WHITENING):
        t = tweak_entangle_step(t, bk_pre[s], s)
    rks = [xor_state(bks[0], t)]
    for r in range(rounds):
        t = tweak_entangle_step(t, bks[r + 1], TWEAK_PRE_WHITENING + r)
        rks.append(xor_state(bks[r + 1], t))
    return rks


def expand_key_tweak(key: bytes, tweak: bytes, rounds: int = DEFAULT_ROUNDS) -> list[State]:
    """Convenience wrapper expanding master key and tweak into rounds + 1 entangled round subkeys."""
    return expand_round_keys(expand_base_key(key), tweak, rounds=rounds)


# ---------------------------------------------------------------------------
# Full block encryption and decryption
# ---------------------------------------------------------------------------


def encrypt_block_with_base_keys(
    base_keys: BaseKeySchedule, tweak: bytes, pt: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Encrypt one 256-bit block on-the-fly using precomputed base keys."""
    if rounds > DEFAULT_ROUNDS:
        raise ValueError(f"rounds={rounds} exceeds DEFAULT_ROUNDS={DEFAULT_ROUNDS}")
    bk_pre, bks = base_keys
    t = xor_state(bytes_to_state(tweak), IV_T)
    for st in range(TWEAK_PRE_WHITENING):
        t = tweak_entangle_step(t, bk_pre[st], st)
    s = xor_state(bytes_to_state(pt), xor_state(bks[0], t))
    for r in range(rounds):
        s = xor_state(entangle_nl(s), RC_D[r])
        s = dual_mix_layer(s, r)
        t = tweak_entangle_step(t, bks[r + 1], TWEAK_PRE_WHITENING + r)
        s = xor_state(s, xor_state(bks[r + 1], t))
    return state_to_bytes(s)


def decrypt_block_with_base_keys(
    base_keys: BaseKeySchedule, tweak: bytes, ct: bytes, rounds: int = DEFAULT_ROUNDS
) -> bytes:
    """Decrypt one 256-bit block using precomputed base keys."""
    rks = expand_round_keys(base_keys, tweak, rounds=rounds)
    s = bytes_to_state(ct)
    for r in range(rounds - 1, -1, -1):
        s = xor_state(s, rks[r + 1])
        s = inv_dual_mix_layer(s, r)
        s = inv_entangle_nl(xor_state(s, RC_D[r]))
    s = xor_state(s, rks[0])
    return state_to_bytes(s)


def encrypt_block_rounds(key: bytes, tweak: bytes, pt: bytes, rounds: int = DEFAULT_ROUNDS) -> bytes:
    return encrypt_block_with_base_keys(expand_base_key(key), tweak, pt, rounds=rounds)


def decrypt_block_rounds(key: bytes, tweak: bytes, ct: bytes, rounds: int = DEFAULT_ROUNDS) -> bytes:
    return decrypt_block_with_base_keys(expand_base_key(key), tweak, ct, rounds=rounds)


def encrypt_block(key: bytes, tweak: bytes, pt: bytes) -> bytes:
    return encrypt_block_rounds(key, tweak, pt, DEFAULT_ROUNDS)


def decrypt_block(key: bytes, tweak: bytes, ct: bytes) -> bytes:
    return decrypt_block_rounds(key, tweak, ct, DEFAULT_ROUNDS)


# ---------------------------------------------------------------------------
# Independent 3D [4][4][4] nibble oracle for cross-verification
# ---------------------------------------------------------------------------

MDS_H = (
    (1, 2, 4, 6),
    (2, 1, 6, 4),
    (4, 6, 1, 2),
    (6, 4, 2, 1),
)


def gf16_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(4):
        if b & 1:
            res ^= a
        hi = a & 8
        a = (a << 1) & 0xF
        if hi:
            a ^= 0x3  # alpha^4 + alpha + 1
        b >>= 1
    return res


def state_to_cube(s: State) -> list[list[list[int]]]:
    p3, p2, p1, p0 = s
    cube = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for z in range(4):
        for y in range(4):
            for x in range(4):
                i = 16 * z + 4 * y + x
                cube[x][y][z] = (
                    ((p0 >> i) & 1)
                    | (((p1 >> i) & 1) << 1)
                    | (((p2 >> i) & 1) << 2)
                    | (((p3 >> i) & 1) << 3)
                )
    return cube


def cube_to_state(cube: list[list[list[int]]]) -> State:
    p0 = p1 = p2 = p3 = 0
    for z in range(4):
        for y in range(4):
            for x in range(4):
                i = 16 * z + 4 * y + x
                v = cube[x][y][z]
                p0 |= (v & 1) << i
                p1 |= ((v >> 1) & 1) << i
                p2 |= ((v >> 2) & 1) << i
                p3 |= ((v >> 3) & 1) << i
    return (p3, p2, p1, p0)


def oracle_mix_x(cube: list[list[list[int]]]) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for z in range(4):
        for y in range(4):
            for nx in range(4):
                acc = 0
                for x in range(4):
                    acc ^= gf16_mul(MDS_H[nx][x], cube[x][y][z])
                out[nx][y][z] = acc
    return out


def oracle_mix_y(cube: list[list[list[int]]]) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for z in range(4):
        for x in range(4):
            for ny in range(4):
                acc = 0
                for y in range(4):
                    acc ^= gf16_mul(MDS_H[ny][y], cube[x][y][z])
                out[x][ny][z] = acc
    return out


def oracle_mix_z(cube: list[list[list[int]]]) -> list[list[list[int]]]:
    out = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for y in range(4):
        for x in range(4):
            for nz in range(4):
                acc = 0
                for z in range(4):
                    acc ^= gf16_mul(MDS_H[nz][z], cube[x][y][z])
                out[x][y][nz] = acc
    return out


def oracle_encrypt_block(key: bytes, tweak: bytes, pt: bytes) -> bytes:
    """Encrypt using the 3D nibble oracle for all MDS axis operations."""
    rks = expand_key_tweak(key, tweak, rounds=DEFAULT_ROUNDS)
    s = xor_state(bytes_to_state(pt), rks[0])
    for r in range(DEFAULT_ROUNDS):
        s = xor_state(entangle_nl(s), RC_D[r])
        cube = state_to_cube(s)
        p = r % 3
        if p == 0:
            cube = oracle_mix_y(oracle_mix_x(cube))
        elif p == 1:
            cube = oracle_mix_z(oracle_mix_y(cube))
        else:
            cube = oracle_mix_x(oracle_mix_z(cube))
        s = rotl64_state(cube_to_state(cube), 7)
        s = xor_state(s, rks[r + 1])
    return state_to_bytes(s)


# ---------------------------------------------------------------------------
# Official v0.2 reference test vectors
# ---------------------------------------------------------------------------


def reference_vectors() -> list[tuple[str, bytes, bytes, bytes, bytes]]:
    zero = bytes(32)
    pt_bit0 = bytes([1]) + bytes(31)
    key_bit0 = bytes([1]) + bytes(31)
    twk_bit0 = bytes([1]) + bytes(31)
    inc_k = bytes(range(32))
    inc_t = bytes(range(32, 64))
    inc_p = bytes(range(64, 96))

    cases = [
        ("AE2-TV1 (all-zero)", zero, zero, zero),
        ("AE2-TV2 (incremental)", inc_k, inc_t, inc_p),
        ("AE2-TV3 (1-bit PT flip)", zero, zero, pt_bit0),
        ("AE2-TV4 (1-bit Key flip)", key_bit0, zero, zero),
        ("AE2-TV5 (1-bit Tweak flip)", zero, twk_bit0, zero),
    ]
    out = []
    for name, k, t, p in cases:
        ct = encrypt_block(k, t, p)
        assert decrypt_block(k, t, ct) == p, f"Round-trip failed for {name}"
        out.append((name, k, t, p, ct))
    return out


if __name__ == "__main__":
    print(
        f"=== Aether-E v0.2 Official Reference Test Vectors "
        f"(R={DEFAULT_ROUNDS}, W_K={KEY_PRE_WHITENING}, W_T={TWEAK_PRE_WHITENING}) ==="
    )
    for name, k, t, p, ct in reference_vectors():
        print(f"{name}:")
        print(f"  K  = {k.hex()}")
        print(f"  T  = {t.hex()}")
        print(f"  PT = {p.hex()}")
        print(f"  CT = {ct.hex()}")
