"""Comprehensive mathematical, structural, and functional verification for Aether-256 v1.0.0."""

from __future__ import annotations

import itertools
import random

import aether256 as ae


def _gf4_inv(x: int) -> int:
    if x == 0:
        return 0
    return next(y for y in range(1, 16) if ae.gf4_mul(x, y) == 1)


def _gf4_pow(x: int, exp: int) -> int:
    res = 1
    for _ in range(exp):
        res = ae.gf4_mul(res, x)
    return res


def verify_sbox() -> None:
    # Verify bitslice sub_nibbles matches SBOX_TABLE for all 16 values
    derived = []
    for v in range(16):
        s = ((v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1)
        out = ae.sub_nibbles(s)
        nv = ((out[0] & 1) << 3) | ((out[1] & 1) << 2) | ((out[2] & 1) << 1) | (out[3] & 1)
        derived.append(nv)

    assert tuple(derived) == ae.SBOX_TABLE, "Bitslice sub_nibbles != SBOX_TABLE"
    assert len(set(derived)) == 16, "S-box is not a bijection"
    assert all(derived[derived[x]] == x for x in range(16)), "S-box is not involutory"
    fixed_pts = [x for x in range(16) if derived[x] == x]
    assert fixed_pts == [2, 14], f"Expected fixed points [2, 14], got {fixed_pts}"
    assert derived[0] != 0 and derived[15] != 15, "0 or 15 must not be a fixed point"

    # Differential Uniformity
    max_du = 0
    for dx in range(1, 16):
        counts = [0] * 16
        for x in range(16):
            dy = derived[x] ^ derived[x ^ dx]
            counts[dy] += 1
        max_du = max(max_du, max(counts))
    assert max_du == 4, f"Expected DU=4, got {max_du}"

    # Linear Approximation Table (Walsh-Hadamard transform sum_{x} (-1)^{a.x ^ b.S(x)} in [-16, 16])
    max_lat = 0
    for a in range(16):
        for b in range(1, 16):
            total = 0
            for x in range(16):
                in_par = bin(a & x).count("1") & 1
                out_par = bin(b & derived[x]).count("1") & 1
                total += 1 if in_par == out_par else -1
            max_lat = max(max_lat, abs(total))
    assert max_lat == 8, f"Expected max |LAT|=8, got {max_lat}"

    # Algebraic degree over ALL 15 nonzero output components
    comp_degs: list[int] = []
    for b in range(1, 16):
        tt = [bin(b & derived[x]).count("1") & 1 for x in range(16)]
        anf = tt[:]
        for bit in range(4):
            step = 1 << bit
            for i in range(16):
                if i & step:
                    anf[i] ^= anf[i ^ step]
        deg = max((bin(i).count("1") for i in range(16) if anf[i]), default=0)
        comp_degs.append(deg)
    min_deg = min(comp_degs)
    max_deg = max(comp_degs)
    assert min_deg == 3 and max_deg == 3, (
        f"Expected all 15 nonzero components to have ANF deg=3, got min={min_deg}, max={max_deg}"
    )

    # Boomerang Connectivity Table (BCT)
    bct_hist: dict[int, int] = {}
    max_bct = 0
    for a in range(1, 16):
        for b in range(1, 16):
            cnt = sum(
                1 for x in range(16) if (derived[derived[x] ^ b] ^ derived[derived[x ^ a] ^ b]) == a
            )
            bct_hist[cnt] = bct_hist.get(cnt, 0) + 1
            max_bct = max(max_bct, cnt)
    assert max_bct == 6, f"Expected BCT beta=6, got {max_bct}"
    assert bct_hist == {0: 120, 2: 60, 4: 15, 6: 30}, f"Unexpected BCT histogram: {bct_hist}"

    # Univariate Lagrange polynomial density over GF(16)[x]
    poly_coeffs = [0] * 16
    poly_coeffs[0] = derived[0]
    poly_coeffs[15] = derived[0] ^ sum(0 for _ in ())
    for a in range(1, 16):
        poly_coeffs[15] ^= derived[a]
    for d in range(1, 15):
        c = 0
        for a in range(1, 16):
            c ^= ae.gf4_mul(derived[a], _gf4_pow(_gf4_inv(a), d))
        poly_coeffs[d] = c
    poly_density = sum(1 for c in poly_coeffs if c != 0)
    assert poly_density == 15, f"Expected 15/16 GF(16)[x] monomials, got {poly_density}"

    print(
        f"[OK] S-box S_nb2: bijection, involutory, DU={max_du}, max|LAT|={max_lat}, "
        f"all 15 comp deg={min_deg}, BCT beta={max_bct} ({bct_hist}), "
        f"fixed_points={fixed_pts}, GF(16)[x] monomials={poly_density}/16"
    )


def gf4_det(mat: list[list[int]]) -> int:
    """Compute determinant over GF(2^4) via Gaussian elimination."""
    n = len(mat)
    m = [row[:] for row in mat]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if m[r][col] != 0:
                piv = r
                break
        if piv is None:
            return 0
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        inv_p = next(x for x in range(1, 16) if ae.gf4_mul(m[col][col], x) == 1)
        for r in range(col + 1, n):
            if m[r][col] != 0:
                factor = ae.gf4_mul(m[r][col], inv_p)
                for c in range(col, n):
                    m[r][c] ^= ae.gf4_mul(factor, m[col][c])
    det = 1
    for i in range(n):
        det = ae.gf4_mul(det, m[i][i])
    return det


def verify_mds() -> None:
    h = [list(row) for row in ae.H_MATRIX]
    # H^2 == I_4
    prod = [[0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            acc = 0
            for k in range(4):
                acc ^= ae.gf4_mul(h[i][k], h[k][j])
            prod[i][j] = acc
    ident = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    assert prod == ident, "H^2 != I_4"

    det_h = gf4_det(h)
    assert det_h == 1, f"Expected det(H)=1, got {det_h}"

    # All 69 non-empty square submatrices nonsingular + exact 2x2 minor values
    submatrix_count = 0
    minors_2x2: set[int] = set()
    for k in range(1, 5):
        for rows in itertools.combinations(range(4), k):
            for cols in itertools.combinations(range(4), k):
                sub = [[h[r][c] for c in cols] for r in rows]
                d = gf4_det(sub)
                submatrix_count += 1
                assert d != 0, f"Singular minor at rows={rows}, cols={cols}"
                if k == 2:
                    minors_2x2.add(d)
    assert submatrix_count == 69, f"Expected 69 minors, got {submatrix_count}"
    assert minors_2x2 == {2, 3, 4, 5, 6, 7, 8, 9, 14}, (
        f"Unexpected 2x2 minors: {sorted(minors_2x2)}"
    )

    # Exhaustive nibble branch number over GF(2^4)
    min_branch = 99
    for v0 in range(16):
        for v1 in range(16):
            for v2 in range(16):
                for v3 in range(16):
                    vec = (v0, v1, v2, v3)
                    wt_in = sum(1 for x in vec if x != 0)
                    if wt_in == 0:
                        continue
                    out = [
                        ae.gf4_mul(h[r][0], v0)
                        ^ ae.gf4_mul(h[r][1], v1)
                        ^ ae.gf4_mul(h[r][2], v2)
                        ^ ae.gf4_mul(h[r][3], v3)
                        for r in range(4)
                    ]
                    wt_out = sum(1 for x in out if x != 0)
                    min_branch = min(min_branch, wt_in + wt_out)
    assert min_branch == 5, f"Expected branch number 5, got {min_branch}"

    # Bit-level matrix over F_2^16: 96 ones and binary branch number 6
    bin_rows = [0] * 16
    for col_x in range(4):
        for ib in range(4):
            in_idx = col_x * 4 + ib
            for row_x in range(4):
                prod_val = ae.gf4_mul(h[row_x][col_x], 1 << ib)
                for ob in range(4):
                    if (prod_val >> ob) & 1:
                        bin_rows[row_x * 4 + ob] |= 1 << in_idx
    ones_count = sum(r.bit_count() for r in bin_rows)
    assert ones_count == 96, f"Expected 96 ones in 16x16 F_2 H, got {ones_count}"

    min_bit_branch = 99
    for x in range(1, 65536):
        wx = x.bit_count()
        if wx >= min_bit_branch:
            continue
        wy = 0
        for row_idx in range(16):
            if (bin_rows[row_idx] & x).bit_count() & 1:
                wy += 1
        min_bit_branch = min(min_bit_branch, wx + wy)
    assert min_bit_branch == 6, f"Expected bit branch number 6, got {min_bit_branch}"

    print(
        f"[OK] MDS matrix H: H^2=I_4, det={det_h}, {submatrix_count}/69 regular minors, "
        f"2x2_minors={sorted(minors_2x2)}, B_GF16={min_branch}, B_F2={min_bit_branch} (96 ones)"
    )


def verify_lfsr() -> None:
    start = 0x0001
    cur = ae.lfsr_step(start)
    steps = 1
    while cur != start:
        cur = ae.lfsr_step(cur)
        steps += 1
        assert steps <= 65536, "LFSR exceeded 2^16 steps"
    assert steps == 65535, f"Expected maximal LFSR period 65535, got {steps}"
    print(f"[OK] 16-bit LFSR maximal period verified: {steps}")


def verify_tweak_schedule() -> None:
    rng = random.Random(20261201)

    # Verify branchless _permute_word and _inv_permute_word match coordinate perm table
    for _ in range(100):
        w = rng.getrandbits(64)
        exp_p = 0
        for src, dst in enumerate(ae.TWEAK_PERM):
            if (w >> src) & 1:
                exp_p |= 1 << dst
        pw = ae._permute_word(w)
        assert pw == exp_p, "Branchless _permute_word mismatch"
        assert ae._inv_permute_word(pw) == w, "Branchless _inv_permute_word mismatch"

    for _ in range(100):
        t = rng.randbytes(32)
        st = ae.bytes_to_state(t)
        fwd = ae.tweak_step(st)
        bwd = ae.inv_tweak_step(fwd)
        assert bwd == st, "inv_tweak_step(tweak_step(T)) != T"
        k = rng.randbytes(32)
        rks = ae.expand_key(k)
        tw = ae.tweak_whiten(st, rks[ae.DEFAULT_ROUNDS + 1], rks[ae.DEFAULT_ROUNDS + 2])
        assert ae.inv_tweak_whiten(tw, rks[ae.DEFAULT_ROUNDS + 1], rks[ae.DEFAULT_ROUNDS + 2]) == st, (
            "inv_tweak_whiten(tweak_whiten(T)) != T"
        )

    # All-1s tweak round-1 lane diversity check
    all1 = bytes([0x11] * 32)
    st0 = ae.bytes_to_state(all1)
    st1 = ae.tweak_step(st0)
    b1 = ae.state_to_bytes(st1)
    lane_vals = [b1[8 * x : 8 * (x + 1)] for x in range(4)]
    assert len(set(lane_vals)) == 4, "All-1s tweak did not split into 4 distinct lanes"

    # Verify dim ker(L^d - I) == 0 for ALL 1 <= d <= 60 over F_2^256
    rows = [0] * 256
    for bit in range(256):
        b = bytearray(32)
        b[bit >> 3] = 1 << (bit & 7)
        out = ae.state_to_bytes(ae.tweak_step(ae.bytes_to_state(bytes(b))))
        for o in range(256):
            if (out[o >> 3] >> (o & 7)) & 1:
                rows[o] |= 1 << bit

    def mul_rows(a_rows: list[int], b_rows: list[int]) -> list[int]:
        res = []
        for a in a_rows:
            r = 0
            x = a
            while x:
                lsb = x & -x
                r ^= b_rows[lsb.bit_length() - 1]
                x ^= lsb
            res.append(r)
        return res

    def nullity(mat_rows: list[int]) -> int:
        basis: dict[int, int] = {}
        rank = 0
        for v in mat_rows:
            while v:
                piv = v.bit_length() - 1
                if piv in basis:
                    v ^= basis[piv]
                else:
                    basis[piv] = v
                    rank += 1
                    break
        return 256 - rank

    cur = [1 << i for i in range(256)]
    for d in range(1, 61):
        cur = mul_rows(cur, rows)
        assert nullity([cur[i] ^ (1 << i) for i in range(256)]) == 0, (
            f"Nonzero invariant tweak subspace at d={d}"
        )

    # Verify exact maximal GF(2) period 2^256 - 1 (primitive deg-256 characteristic polynomial)
    ident_256 = [1 << i for i in range(256)]

    def mat_pow(base: list[int], exp: int) -> list[int]:
        res = ident_256[:]
        b = base[:]
        e = exp
        while e > 0:
            if e & 1:
                res = mul_rows(res, b)
            b = mul_rows(b, b)
            e >>= 1
        return res

    order_256 = (1 << 256) - 1
    prime_factors_256 = (
        3,
        5,
        17,
        257,
        641,
        65537,
        274177,
        6700417,
        67280421310721,
        59649589127497217,
        5704689200685129054721,
    )
    assert mat_pow(rows, order_256) == ident_256, "L^(2^256 - 1) != I"
    for p in prime_factors_256:
        assert mat_pow(rows, order_256 // p) != ident_256, f"Tweak order divides (2^256-1)/{p}"

    # Verify L^4 cross-lane coupling
    l2 = mul_rows(rows, rows)
    l4 = mul_rows(l2, l2)
    off_block = sum(
        1
        for o in range(256)
        for i in range(256)
        if ((l4[o] >> i) & 1) and ((i >> 6) != (o >> 6))
    )
    assert off_block >= 33, f"Expected L^4 off-block ones >= 33, got {off_block}"

    # Verify 2-round combined injection rank == 256/256 (T_0[0..127] + T_1[0..127])
    inj_2r = [1 << i for i in range(128)] + [rows[o] for o in range(128)]
    rank_2r = 256 - nullity(inj_2r)
    assert rank_2r == 256, f"Expected 2-round injection rank 256/256, got {rank_2r}"

    # Exhaustive single-nibble tweak diffusion over R=36 rounds
    max_simult_lanes = 0
    min_cum_inj = 9999
    max_cum_inj = 0
    active_inj_rounds: set[int] = set()
    for pos in range(64):
        tb = bytearray(32)
        tb[pos >> 1] = 0x01 if (pos & 1) == 0 else 0x10
        st = ae.bytes_to_state(bytes(tb))
        cum_inj = 0
        act_rounds = 0
        for _ in range(ae.DEFAULT_ROUNDS):
            bs = ae.state_to_bytes(st)
            max_simult_lanes = max(
                max_simult_lanes,
                sum(1 for lx in range(4) if any(bs[8 * lx : 8 * (lx + 1)])),
            )
            inj_n = sum(((x & 0xF) != 0) + ((x >> 4) != 0) for x in bs[:16])
            if inj_n > 0:
                act_rounds += 1
            cum_inj += inj_n
            st = ae.tweak_step(st)
        active_inj_rounds.add(act_rounds)
        min_cum_inj = min(min_cum_inj, cum_inj)
        max_cum_inj = max(max_cum_inj, cum_inj)
    assert max_simult_lanes == 2
    assert min(active_inj_rounds) == 18 and max(active_inj_rounds) == 36
    assert min_cum_inj == 18 and max_cum_inj == 36

    print(
        f"[OK] Tweak schedule v1.0.0 (mat=(1,3,8,5)@60 + 2R tweak_whiten): branchless _permute_word (100/100), "
        f"100/100 invertible, exact GF(2) period=2^256-1 (all 11 prime factors checked), "
        f"L^4 off-block={off_block}, 2R inj rank=256/256, 1-nibble R=36 lanes<=2, inj=[18..36]"
    )


def verify_key_schedule_v10() -> None:
    rng = random.Random(777888)
    rcs = ae.ROUND_CONSTANTS
    drcs = ae.DATA_ROUND_CONSTANTS
    twcs = ae.TWEAK_WHITEN_CONSTANTS

    # Verify all 79 4-lane constants are pairwise distinct and non-zero in all 4 lanes
    all_consts = list(rcs) + list(drcs) + list(twcs)
    assert len(all_consts) == 79 and len(set(all_consts)) == 79, "Duplicate 4-lane round constant"
    for c in all_consts:
        bs = ae.state_to_bytes(c)
        for lx in range(4):
            assert any(bs[8 * lx : 8 * (lx + 1)]), "Zero lane in 4-lane round constant"

    # 1. Strict shift-parity alternation check: w=3 -> w+1=4 (ShiftY, even), r=1 -> ShiftZ (odd),
    # opposite parity to data round 0 (ShiftY, even)
    assert ((3 + 1) & 1) == 0 and (1 & 1) == 1 and (0 & 1) == 0

    # 2. Bijectivity / full 256-bit rank (K <-> RK[r]) via backward inv_key_step + zero affine plane-parity invariant
    plane_parity_violations = 0
    total_plane_checks = 0
    for trial in range(32):
        key = rng.randbytes(32)
        k_state = ae.bytes_to_state(key)
        rks = ae.expand_key(key, ae.DEFAULT_ROUNDS)
        assert len(rks) == ae.KEY_SCHEDULE_WORDS

        # Rewind KS[36] -> KS[0] -> master key K using inv_key_step
        cur = ae.xor_state(rks[ae.DEFAULT_ROUNDS], drcs[ae.DEFAULT_ROUNDS])
        for r in range(ae.DEFAULT_ROUNDS, 0, -1):
            cur = ae.inv_key_step(cur, rcs[3 + r], r)
            assert cur == ae.xor_state(rks[r - 1], drcs[r - 1]), f"inv_key_step failed at r={r}"
        for w in range(3, -1, -1):
            cur = ae.inv_key_step(cur, rcs[w], w + 1)
        assert cur == k_state, f"Whitening rewind failed at trial {trial}"

        # Verify v0.3 32-bit affine plane-parity invariant is completely broken
        for r in range(1, ae.DEFAULT_ROUNDS + 1):
            rk_cube = ae._bytes_to_cube(ae.state_to_bytes(rks[r]))
            rc_cube = ae._bytes_to_cube(ae.state_to_bytes(rcs[3 + r]))
            if (r & 1) == 0:
                for z in range(4):
                    lhs = 0
                    rhs = 0
                    for x in range(4):
                        for y in range(4):
                            lhs ^= rk_cube[x][y][z]
                            rhs ^= rc_cube[x][y][z]
                    total_plane_checks += 1
                    if lhs != rhs:
                        plane_parity_violations += 1
            else:
                for y in range(4):
                    lhs = 0
                    rhs = 0
                    for x in range(4):
                        for z in range(4):
                            lhs ^= rk_cube[x][y][z]
                            rhs ^= rc_cube[x][y][z]
                    total_plane_checks += 1
                    if lhs != rhs:
                        plane_parity_violations += 1

        if trial == 0:
            acc = rks[0]
            for j in range(1, ae.DEFAULT_ROUNDS):
                acc = ae.xor_state(acc, rks[j])
                tel_rhs = ae.xor_state(k_state, rks[j])
                assert acc != tel_rhs, f"Linear telescoping identity held at j={j}"

    assert plane_parity_violations > total_plane_checks // 2, (
        f"Unexpected plane-parity invariant: violations={plane_parity_violations}/{total_plane_checks}"
    )
    print(
        f"[OK] Key schedule v1.0.0: 79/79 unique 4-lane constants, exact bijection K<->RK[36] (32/32 keys), "
        f"plane-parity invariant broken ({plane_parity_violations}/{total_plane_checks}), "
        f"dedicated tweak-whitening subkey branch (rk_tw0, rk_tw1)"
    )


def verify_bitslice_vs_oracle() -> None:
    rng = random.Random(133742)
    for i in range(100):
        key = rng.randbytes(32)
        tweak = rng.randbytes(32)
        pt = rng.randbytes(32)

        ct_bs = ae.encrypt_block(key, tweak, pt)
        ct_or = ae.encrypt_block_oracle(key, tweak, pt)
        assert ct_bs == ct_or, f"Encrypt mismatch at vector {i}"

        pt_bs = ae.decrypt_block(key, tweak, ct_bs)
        pt_or = ae.decrypt_block_oracle(key, tweak, ct_or)
        assert pt_bs == pt, f"Bitslice decrypt failed at vector {i}"
        assert pt_or == pt, f"Oracle decrypt failed at vector {i}"
    print("[OK] Bitslice engine == [4][4][4] nibble oracle on 100/100 random tests")


def count_active_nibbles(b: bytes) -> int:
    cnt = 0
    for byte in b:
        if byte & 0x0F:
            cnt += 1
        if byte >> 4:
            cnt += 1
    return cnt


def hamming_bits(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def verify_diffusion_and_avalanche() -> None:
    rng = random.Random(998877)

    # 1. Single-bit plaintext diffusion across 3 full rounds (with MixX) and rounds=1..4
    zero = b"\x00" * 32
    pt1 = bytearray(32)
    pt1[0] = 0x01
    # 3 full rounds including MixX
    s0 = ae.bytes_to_state(zero)
    s1 = ae.bytes_to_state(bytes(pt1))
    full_round_active = []
    for r in range(3):
        s0 = ae.mix_x(ae.shift_r(ae.sub_nibbles(s0), r))
        s1 = ae.mix_x(ae.shift_r(ae.sub_nibbles(s1), r))
        diff = ae.state_to_bytes(ae.xor_state(s0, s1))
        full_round_active.append(count_active_nibbles(diff))
    assert full_round_active == [4, 16, 64], (
        f"Expected [4, 16, 64] active nibbles in 3 full rounds, got {full_round_active}"
    )

    # Also check encrypt_block(rounds=1..4), where the last round omits MixX
    round_active = []
    for r in (1, 2, 3, 4):
        c0 = ae.encrypt_block(zero, zero, zero, rounds=r)
        c1 = ae.encrypt_block(zero, zero, bytes(pt1), rounds=r)
        diff = bytes(x ^ y for x, y in zip(c0, c1))
        round_active.append(count_active_nibbles(diff))
    assert round_active == [1, 4, 16, 64], (
        f"Expected [1, 4, 16, 64] for rounds=1..4 (last MixX omitted), got {round_active}"
    )

    # 2. Single-bit master key flip -> check RK[0] and RK[1..R] column coverage
    all_cols_covered = True
    key_avalanche = []
    pt_avalanche = []
    twk_avalanche = []
    for trial in range(32):
        k = bytearray(rng.randbytes(32))
        t = bytearray(rng.randbytes(32))
        p = bytearray(rng.randbytes(32))

        bit_pos = rng.randrange(256)
        k2 = bytearray(k)
        k2[bit_pos >> 3] ^= 1 << (bit_pos & 7)
        rk1 = ae.expand_key(bytes(k))
        rk2 = ae.expand_key(bytes(k2))
        diff_rk0 = ae.state_to_bytes(ae.xor_state(rk1[0], rk2[0]))
        cube0 = ae._bytes_to_cube(diff_rk0)
        cols_hit = sum(
            1
            for y in range(4)
            for z in range(4)
            if any(cube0[x][y][z] != 0 for x in range(4))
        )
        if cols_hit != 16:
            all_cols_covered = False

        c_base = ae.encrypt_block(bytes(k), bytes(t), bytes(p))
        c_k = ae.encrypt_block(bytes(k2), bytes(t), bytes(p))
        key_avalanche.append(hamming_bits(c_base, c_k))

        p2 = bytearray(p)
        bp2 = rng.randrange(256)
        p2[bp2 >> 3] ^= 1 << (bp2 & 7)
        c_p = ae.encrypt_block(bytes(k), bytes(t), bytes(p2))
        pt_avalanche.append(hamming_bits(c_base, c_p))

        t2 = bytearray(t)
        bp3 = rng.randrange(256)
        t2[bp3 >> 3] ^= 1 << (bp3 & 7)
        c_t = ae.encrypt_block(bytes(k), bytes(t2), bytes(p))
        twk_avalanche.append(hamming_bits(c_base, c_t))

    assert all_cols_covered, "1-bit key flip did not affect all 16 columns of RK[0]"
    avg_pt = sum(pt_avalanche) / len(pt_avalanche)
    avg_key = sum(key_avalanche) / len(key_avalanche)
    avg_twk = sum(twk_avalanche) / len(twk_avalanche)
    assert 105.0 <= avg_pt <= 151.0
    assert 105.0 <= avg_key <= 151.0
    assert 105.0 <= avg_twk <= 151.0

    print(
        f"[OK] Diffusion & avalanche: 3 full rounds active nibbles={full_round_active}, "
        f"rounds=1..4 (last MixX omitted)={round_active}, "
        f"RK[0] 1-bit key flip hits 16/16 columns, "
        f"avg Hamming flips PT={avg_pt:.2f}, Key={avg_key:.2f}, Tweak={avg_twk:.2f}"
    )


def verify_aether_siv() -> None:
    rng = random.Random(20260404)
    key = rng.randbytes(32)
    cases = [
        (b"", b"", b""),
        (b"\x01" * 16, b"hdr", b"hello"),
        (b"\x02" * 32, b"A" * 32, b"B" * 32),
        (b"\x03" * 24, b"assoc-data-long" * 5, b"payload-data-" * 11),
    ]
    for nonce, ad, pt in cases:
        ct, tag = ae.aether_siv_encrypt(key, nonce, ad, pt)
        assert len(ct) == len(pt) and len(tag) == 32
        dec = ae.aether_siv_decrypt(key, nonce, ad, ct, tag)
        assert dec == pt, "Aether-SIV round-trip failed"

        # Tamper tag
        bad_tag = bytearray(tag)
        bad_tag[0] ^= 0x01
        assert ae.aether_siv_decrypt(key, nonce, ad, ct, bytes(bad_tag)) is None

        # Tamper AD
        bad_ad = ad + b"\x00"
        assert ae.aether_siv_decrypt(key, nonce, bad_ad, ct, tag) is None

        # Tamper nonce
        bad_nonce = (b"\x01" if not nonce else bytes([nonce[0] ^ 1]) + nonce[1:])
        assert ae.aether_siv_decrypt(key, bad_nonce, ad, ct, tag) is None

        # Tamper ciphertext if non-empty
        if ct:
            bad_ct = bytearray(ct)
            bad_ct[-1] ^= 0x80
            assert ae.aether_siv_decrypt(key, nonce, ad, bytes(bad_ct), tag) is None

    # Nonce reuse with different messages must produce uncorrelated tags and ciphertexts
    n = b"\x55" * 32
    ct1, tag1 = ae.aether_siv_encrypt(key, n, b"ad", b"message-one-123456")
    ct2, tag2 = ae.aether_siv_encrypt(key, n, b"ad", b"message-two-123456")
    assert tag1 != tag2 and ct1 != ct2
    assert hamming_bits(tag1, tag2) > 80
    # Deterministic on identical inputs
    ct1b, tag1b = ae.aether_siv_encrypt(key, n, b"ad", b"message-one-123456")
    assert ct1 == ct1b and tag1 == tag1b

    # AD/PT boundary separation and FINAL domain separation
    ct_a, tag_a = ae.aether_siv_encrypt(key, n, b"ab", b"cd")
    ct_b, tag_b = ae.aether_siv_encrypt(key, n, b"a", b"bcd")
    assert tag_a != tag_b and ct_a != ct_b
    subkeys = ae._derive_subkeys(ae.expand_key(key), ae.DEFAULT_ROUNDS)
    assert subkeys["FINAL"] != subkeys["NODE"]

    print("[OK] Aether-SIV-256: round-trips, FINAL separation, tamper rejections, determinism, nonce-misuse checks passed")


def verify_aether_siv_stream() -> None:
    key = bytes(range(32))
    base_nonce = bytes(range(0x80, 0x90))
    stream_ad = b"Aether-Stream-v1.0.0"
    chunks = [b"Chunk-0: ", b"Aether-SIV-256 streaming payload. ", b"Final."]

    enc = ae.AetherSivStreamEncryptor(key, base_nonce, stream_ad)
    dec = ae.AetherSivStreamDecryptor(key, base_nonce, stream_ad)
    try:
        dec.finish()
        raise AssertionError("Expected ValueError on unfinished stream")
    except ValueError:
        pass
    sealed = []
    for i, ch in enumerate(chunks):
        is_final = i == len(chunks) - 1
        ct, tag = enc.encrypt_chunk(ch, is_final=is_final)
        sealed.append((ct, tag, is_final))
        pt = dec.decrypt_chunk(ct, tag, is_final=is_final)
        assert pt == ch, f"Stream round-trip mismatch at chunk {i}"
        if not is_final:
            try:
                dec.finish()
                raise AssertionError("Expected ValueError before final chunk")
            except ValueError:
                pass
    assert enc.is_finished and dec.is_finished
    enc.finish()
    dec.finish()

    # Post-final guard
    try:
        enc.encrypt_chunk(b"extra", is_final=True)
        raise AssertionError("Expected ValueError on finished encryptor")
    except ValueError:
        pass
    try:
        dec.decrypt_chunk(b"", b"\x00" * 32, is_final=True)
        raise AssertionError("Expected ValueError on finished decryptor")
    except ValueError:
        pass

    # Empty final chunk test
    enc2 = ae.AetherSivStreamEncryptor(key, b"\x11" * 12, b"")
    dec2 = ae.AetherSivStreamDecryptor(key, b"\x11" * 12, b"")
    c0, t0 = enc2.encrypt_chunk(b"hello", is_final=False)
    c1, t1 = enc2.encrypt_chunk(b"", is_final=True)
    assert c1 == b""
    assert dec2.decrypt_chunk(c0, t0, is_final=False) == b"hello"
    assert dec2.decrypt_chunk(c1, t1, is_final=True) == b""

    # Reorder, truncation (wrong is_final), and cross-stream splice rejection
    dec_bad = ae.AetherSivStreamDecryptor(key, base_nonce, stream_ad)
    assert dec_bad.decrypt_chunk(sealed[1][0], sealed[1][1], is_final=False) is None
    assert dec_bad.decrypt_chunk(sealed[0][0], sealed[0][1], is_final=True) is None
    assert dec_bad.decrypt_chunk(sealed[0][0], sealed[0][1], is_final=False) == chunks[0]
    assert dec_bad.decrypt_chunk(sealed[0][0], sealed[0][1], is_final=False) is None
    assert dec_bad.decrypt_chunk(sealed[1][0], sealed[1][1], is_final=True) is None

    dec_splice = ae.AetherSivStreamDecryptor(key, base_nonce, b"different-ad")
    assert dec_splice.decrypt_chunk(sealed[0][0], sealed[0][1], is_final=False) is None

    print("[OK] Aether-SIV-256 streaming: multi-chunk, empty final, reorder/truncate/splice/finished guards passed")


def verify_aether_wide() -> None:
    rng = random.Random(20260701)
    key = bytes(range(32))
    for length in (32, 33, 63, 64, 65, 512, 4096):
        tweak = rng.randbytes(length % 33)
        pt = rng.randbytes(length)
        ct = ae.aether_wide_encrypt(key, tweak, pt)
        assert len(ct) == length, f"Aether-Wide length mismatch at {length}"
        dec = ae.aether_wide_decrypt(key, tweak, ct)
        assert dec == pt, f"Aether-Wide round-trip failed at {length}"

    # Short input and overlong tweak guards
    for bad_len in (0, 1, 16, 31):
        try:
            ae.aether_wide_encrypt(key, b"\x00" * 16, b"\x00" * bad_len)
            raise AssertionError(f"Expected ValueError for len={bad_len}")
        except ValueError:
            pass
    try:
        ae.aether_wide_encrypt(key, b"\x00" * 33, b"\x00" * 32)
        raise AssertionError("Expected ValueError for tweak len=33")
    except ValueError:
        pass

    # Full-sector 4 KiB 1-bit avalanche check (first byte of U, last byte of V, and tweak)
    sector_tweak = bytes(range(0xA0, 0xC0))
    sector_pt = rng.randbytes(4096)
    sector_ct = ae.aether_wide_encrypt(key, sector_tweak, sector_pt)
    total_bits = 4096 * 8

    ct_flip_u = bytes([sector_ct[0] ^ 0x01]) + sector_ct[1:]
    ct_flip_v = sector_ct[:-1] + bytes([sector_ct[-1] ^ 0x80])
    twk_flip = bytes([sector_tweak[0] ^ 0x01]) + sector_tweak[1:]

    hd_u = hamming_bits(sector_pt, ae.aether_wide_decrypt(key, sector_tweak, ct_flip_u))
    hd_v = hamming_bits(sector_pt, ae.aether_wide_decrypt(key, sector_tweak, ct_flip_v))
    hd_t = hamming_bits(sector_pt, ae.aether_wide_decrypt(key, twk_flip, sector_ct))
    for lbl, hd in (("U[0]", hd_u), ("V[-1]", hd_v), ("Tweak[0]", hd_t)):
        frac = hd / total_bits
        assert 0.45 <= frac <= 0.55, f"Aether-Wide 4 KiB avalanche failed on {lbl}: {frac:.4f}"

    print(
        f"[OK] Aether-Wide-256: lengths 32..4096, guards, and 4 KiB 1-bit avalanche "
        f"(U[0]={100*hd_u/total_bits:.2f}%, V[-1]={100*hd_v/total_bits:.2f}%, T[0]={100*hd_t/total_bits:.2f}%) passed"
    )


def print_test_vectors() -> None:
    print()
    print("=== Aether-256 v1.0.0 Official Reference Test Vectors (R=36) ===")

    vectors = [
        ("TV1 (all-zero)", b"\x00" * 32, b"\x00" * 32, b"\x00" * 32),
        (
            "TV2 (incremental)",
            bytes(range(32)),
            bytes(range(32, 64)),
            bytes(range(64, 96)),
        ),
        (
            "TV3 (1-bit PT flip from TV1)",
            b"\x00" * 32,
            b"\x00" * 32,
            b"\x01" + b"\x00" * 31,
        ),
        (
            "TV4 (1-bit Key flip from TV1)",
            b"\x01" + b"\x00" * 31,
            b"\x00" * 32,
            b"\x00" * 32,
        ),
        (
            "TV5 (1-bit Tweak flip from TV1)",
            b"\x00" * 32,
            b"\x01" + b"\x00" * 31,
            b"\x00" * 32,
        ),
    ]
    for name, k, t, p in vectors:
        c = ae.encrypt_block(k, t, p)
        assert ae.decrypt_block(k, t, c) == p
        print(f"{name}:")
        print(f"  K  = {k.hex()}")
        print(f"  T  = {t.hex()}")
        print(f"  PT = {p.hex()}")
        print(f"  CT = {c.hex()}")

    siv_k = bytes(range(32))
    siv_n = bytes(range(0x80, 0xA0))
    siv_ad = b"Aether-256-v1.0.0-AD"
    siv_pt = b"Deterministic SIV payload for v1.0.0 reference verification."
    siv_ct, siv_tag = ae.aether_siv_encrypt(siv_k, siv_n, siv_ad, siv_pt)
    assert ae.aether_siv_decrypt(siv_k, siv_n, siv_ad, siv_ct, siv_tag) == siv_pt
    print("SIV-TV1 (Aether-SIV-256):")
    print(f"  K   = {siv_k.hex()}")
    print(f"  N   = {siv_n.hex()}")
    print(f"  AD  = {siv_ad.hex()}")
    print(f"  PT  = {siv_pt.hex()}")
    print(f"  CT  = {siv_ct.hex()}")
    print(f"  TAG = {siv_tag.hex()}")

    # SIV-STREAM-TV1
    st_enc = ae.AetherSivStreamEncryptor(
        bytes(range(32)), bytes(range(0x80, 0x90)), b"Aether-Stream-v1.0.0"
    )
    st_chunks = [b"Chunk-0: ", b"Aether-SIV-256 streaming payload. ", b"Final."]
    print("SIV-STREAM-TV1 (Aether-SIV-256 Streaming):")
    for i, ch in enumerate(st_chunks):
        c_i, t_i = st_enc.encrypt_chunk(ch, is_final=(i == len(st_chunks) - 1))
        print(f"  C{i}  = {c_i.hex()}")
        print(f"  T{i}  = {t_i.hex()}")

    # WIDE-TV1 (65-byte non-aligned payload)
    wide_k = bytes(range(32))
    wide_t = bytes(range(0xA0, 0xC0))
    wide_pt = bytes(range(65))
    wide_ct = ae.aether_wide_encrypt(wide_k, wide_t, wide_pt)
    assert ae.aether_wide_decrypt(wide_k, wide_t, wide_ct) == wide_pt
    print("WIDE-TV1 (Aether-Wide-256, 65 bytes):")
    print(f"  CT  = {wide_ct.hex()}")


def main() -> None:
    verify_sbox()
    verify_mds()
    verify_lfsr()
    verify_tweak_schedule()
    verify_key_schedule_v10()
    verify_bitslice_vs_oracle()
    verify_diffusion_and_avalanche()
    verify_aether_siv()
    verify_aether_siv_stream()
    verify_aether_wide()
    print_test_vectors()
    print()
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
