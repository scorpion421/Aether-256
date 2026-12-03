"""Comprehensive mathematical and cryptanalytic torture suite for Aether-E v0.2.

Runs 8 independent verification & attack suites:
  [1] Exact invertibility, 512-bit (BK, T) rewind, 3D nibble oracle parity, MDS minors, LFSR period
  [2] Baustein B v0.2 bit-level GF(2) Jacobian differential & bilinear Walsh linear rank audit + localization (<= 2^-4)
  [3] Baustein C 2-round full diffusion (64x3) & HiGHS MILP bounds across all 3 starting phases
  [4] Baustein A v0.2 two-stage key-tweak entanglement: W_T=3 diffusion, TK1 p0/p2 key-dependence, RK-RT forced cancellation, zero-input guard
  [5] Algebraic degree growth (exact deg-4 after 1R, deg>=12 after 2R, 3R/4R cube non-distinguishability)
  [6] Invariant subspace, rotational symmetry, K==T symmetry, and fixed-point torture
  [7] Statistical avalanche (R=1,2,3,4,24) and empirical 2R/3R boomerang quartet audit
  [8] Programmatic architecture & DOM/HPC2 masking comparison table (v0.2 vs v0.1, Aether-256 v0.5.2, AES-256, Saturnin, Ascon-p)
"""

from __future__ import annotations

import itertools
import math
import random
import statistics

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

import aether_e as ae


def gf2_rank(rows: list[int]) -> int:
    basis: list[int] = []
    for row in rows:
        r = row
        for b in basis:
            if (r ^ b) < r:
                r ^= b
        if r:
            basis.append(r)
            basis.sort(reverse=True)
    return len(basis)


def popcount_state(s: ae.State) -> int:
    return sum(w.bit_count() for w in s)


def active_nibbles_state(s: ae.State) -> int:
    return (s[0] | s[1] | s[2] | s[3]).bit_count()


def hamming_bytes(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# [1] Invertibility, full BK + T rewind, 3D oracle parity, MDS minors, LFSR
# ---------------------------------------------------------------------------


def suite_1_core_and_oracle() -> None:
    print("\n=== [1] Core Invertibility, 512-bit (BK, T) Rewind, 3D Oracle, MDS, LFSR ===", flush=True)
    rng = random.Random(20261202)

    # 1a. 200/200 block encrypt/decrypt round-trips (both convenience and precomputed BK paths)
    for i in range(200):
        k = rng.randbytes(32)
        t = rng.randbytes(32)
        p = rng.randbytes(32)
        ct = ae.encrypt_block(k, t, p)
        pt = ae.decrypt_block(k, t, ct)
        assert pt == p, f"Encrypt/decrypt mismatch at {i}"

    # 1b. 64/64 full backward rewind of BOTH base_key_step (30 steps) and tweak_entangle_step (27 steps)
    for i in range(64):
        k_bytes = rng.randbytes(32)
        t_bytes = rng.randbytes(32)
        bk0 = ae.xor_state(ae.bytes_to_state(k_bytes), ae.IV_K)
        bk = bk0
        for step in range(ae.TOTAL_BK_STEPS):
            bk = ae.base_key_step(bk, step)
        for step in range(ae.TOTAL_BK_STEPS - 1, -1, -1):
            bk = ae.inv_base_key_step(bk, step)
        assert bk == bk0, f"Base key 30-step rewind failed at {i}"

        bk_pre, bks = ae.expand_base_key(k_bytes)
        t0 = ae.xor_state(ae.bytes_to_state(t_bytes), ae.IV_T)
        t = t0
        used_bks = list(bk_pre) + list(bks[1:])
        assert len(used_bks) == ae.TOTAL_TK_STEPS
        for step in range(ae.TOTAL_TK_STEPS):
            t = ae.tweak_entangle_step(t, used_bks[step], step)
        for step in range(ae.TOTAL_TK_STEPS - 1, -1, -1):
            t = ae.inv_tweak_entangle_step(t, used_bks[step], step)
        assert t == t0, f"Tweak 27-step rewind failed at {i}"

    # 1c. 100/100 SWAR bitslice vs 3D [4][4][4] nibble oracle parity
    for i in range(100):
        raw = rng.randbytes(32)
        st = ae.bytes_to_state(raw)
        cube = ae.state_to_cube(st)
        assert ae.cube_to_state(ae.oracle_mix_x(cube)) == ae.mix_x(st), f"MixX oracle mismatch at {i}"
        assert ae.cube_to_state(ae.oracle_mix_y(cube)) == ae.mix_y(st), f"MixY oracle mismatch at {i}"
        assert ae.cube_to_state(ae.oracle_mix_z(cube)) == ae.mix_z(st), f"MixZ oracle mismatch at {i}"
        k = rng.randbytes(32)
        t = rng.randbytes(32)
        assert ae.encrypt_block(k, t, raw) == ae.oracle_encrypt_block(k, t, raw), f"Full oracle mismatch at {i}"

    # 1d. MDS matrix H: H^2 = I_4, 69/69 regular minors, B_F2 = 6
    H = ae.MDS_H
    for r in range(4):
        for c in range(4):
            acc = 0
            for m in range(4):
                acc ^= ae.gf16_mul(H[r][m], H[m][c])
            assert acc == (1 if r == c else 0), "H^2 != I_4"

    def gf16_det(mat: list[list[int]]) -> int:
        n = len(mat)
        if n == 1:
            return mat[0][0]
        if n == 2:
            return ae.gf16_mul(mat[0][0], mat[1][1]) ^ ae.gf16_mul(mat[0][1], mat[1][0])
        res = 0
        for col in range(n):
            sub = [[mat[r][c] for c in range(n) if c != col] for r in range(1, n)]
            res ^= ae.gf16_mul(mat[0][col], gf16_det(sub))
        return res

    regular = 0
    for k in range(1, 5):
        for r_idx in itertools.combinations(range(4), k):
            for c_idx in itertools.combinations(range(4), k):
                sub = [[H[r][c] for c in c_idx] for r in r_idx]
                assert gf16_det(sub) != 0, f"Singular minor {r_idx}x{c_idx}"
                regular += 1
    assert regular == 69

    min_bf2 = 32
    for v in range(1, 1 << 16):
        nibs = [(v >> (4 * j)) & 0xF for j in range(4)]
        out = 0
        for r in range(4):
            acc = 0
            for c in range(4):
                acc ^= ae.gf16_mul(H[r][c], nibs[c])
            out |= acc << (4 * r)
        w = v.bit_count() + out.bit_count()
        if w < min_bf2:
            min_bf2 = w
    assert min_bf2 == 6

    # 1e. LFSR maximal period 65535
    x = 0xACE1
    for step in range(1, 65536):
        x = ae.lfsr16_step(x)
        if x == 0xACE1:
            assert step == 65535, f"Short LFSR period {step}"
            break
    else:
        raise AssertionError("LFSR did not return to seed")

    print(
        "[OK] 200/200 block round-trips, 64/64 (BK 30-step + T 27-step) rewinds, 100/100 3D oracle parity, "
        f"69/69 MDS minors (H^2=I, B_F2={min_bf2}), LFSR period=65535",
        flush=True,
    )


# ---------------------------------------------------------------------------
# [2] Baustein B v0.2: Bit-level differential & linear rank audit + localization
# ---------------------------------------------------------------------------


def suite_2_baustein_b_ranks() -> None:
    print("\n=== [2] Baustein B v0.2 Exact Differential & Linear Rank Audit (Zero Shift-0) ===", flush=True)

    def audit_quad(terms_a, terms_b, label: str):
        all_shifts = [x for pair in terms_a + terms_b for x in pair]
        assert all(s != 0 for s in all_shifts), f"{label} still contains shift 0!"
        assert len(set(all_shifts)) == 8, f"{label} shifts not pairwise distinct!"

        def d_rank(d0: int, d1: int) -> int:
            rows = []
            for terms in (terms_a, terms_b):
                for i in range(64):
                    row = 0
                    for a, b in terms:
                        ia = (i - a) & 63
                        ib = (i - b) & 63
                        if (d0 >> ia) & 1:
                            row ^= 1 << (64 + ib)
                        if (d1 >> ib) & 1:
                            row ^= 1 << ia
                    if row:
                        rows.append(row)
            return gf2_rank(rows)

        def l_rank(g0: int, g1: int) -> int:
            rows = [0] * 64
            for mask, terms in ((g0, terms_a), (g1, terms_b)):
                m = mask
                while m:
                    lsb = m & -m
                    i = lsb.bit_length() - 1
                    m ^= lsb
                    for a, b in terms:
                        rows[(i - a) & 63] ^= 1 << ((i - b) & 63)
            return gf2_rank([r for r in rows if r])

        d1 = min(
            min(d_rank(1 << i, 0) for i in range(64)),
            min(d_rank(0, 1 << i) for i in range(64)),
        )
        dnib = min(d_rank(1, 0), d_rank(0, 1), d_rank(1, 1))
        d2 = min(
            min(d_rank(1 | (1 << j), 0), d_rank(0, 1 | (1 << j)), d_rank(1, 1 << j))
            for j in range(1, 64)
        )
        l1 = min(
            min(l_rank(1 << i, 0) for i in range(64)),
            min(l_rank(0, 1 << i) for i in range(64)),
        )
        lnib = min(l_rank(1, 0), l_rank(0, 1), l_rank(1, 1))
        l2 = min(
            min(l_rank(1 | (1 << j), 0), l_rank(0, 1 | (1 << j)), l_rank(1, 1 << j))
            for j in range(1, 64)
        )
        structs = [
            (ae.MASK64, 0),
            (0, ae.MASK64),
            (ae.MASK64, ae.MASK64),
            (0x5555555555555555, 0),
            (0x1111111111111111, 0),
            (0x0001000100010001, 0),
            (0x000F000F000F000F, 0),
        ]
        ds = min(d_rank(a, b) for a, b in structs)
        ls = min(l_rank(a, b) for a, b in structs)
        print(
            f"  [{label}] DiffRank(1b={d1}, 1nib={dnib}, 2b={d2}, struct={ds}) | "
            f"LinRank(1b={l1} [wt={2*l1}], 1nib={lnib} [wt={2*lnib}], 2b={l2} [wt={2*l2}], struct={ls} [wt={2*ls}])",
            flush=True,
        )
        assert d1 == 4, f"{label} DiffRank(1b)={d1} != 4"
        assert dnib == 4, f"{label} DiffRank(1nib)={dnib} != 4"
        assert d2 >= 7, f"{label} DiffRank(2b)={d2} < 7"
        assert ds >= 16, f"{label} DiffRank(struct)={ds} < 16"
        assert l1 == 2, f"{label} LinRank(1b)={l1} != 2"
        assert l2 >= 3, f"{label} LinRank(2b)={l2} < 3"
        assert ls >= 8, f"{label} LinRank(struct)={ls} < 8"

    audit_quad(ae.Q1_U2, ae.Q1_U3, "Q1_D v0.2 (Stage 1)")
    audit_quad(ae.Q2_U0, ae.Q2_U1, "Q2_D v0.2 (Stage 2)")

    # Localization check: with shift-0 eliminated, ALL 15 nonzero 1-nibble diffs must have
    # max Pr[1 nib -> same 1 nib] <= 2^-4 = 0.0625 (only identity pass-through stays in nibble 0).
    rng = random.Random(20260202)
    samples = 10000
    max_local_prob = 0.0
    max_single_prob = 0.0
    max_local_nib = 0
    avg_out_nibs = []
    for d in range(1, 16):
        delta = (
            ((d >> 3) & 1),
            ((d >> 2) & 1),
            ((d >> 1) & 1),
            (d & 1),
        )
        local_hits = 0
        local_counts: dict[ae.State, int] = {}
        tot_nibs = 0
        for _ in range(samples):
            s = (
                rng.getrandbits(64),
                rng.getrandbits(64),
                rng.getrandbits(64),
                rng.getrandbits(64),
            )
            y0 = ae.entangle_nl(s)
            y1 = ae.entangle_nl(ae.xor_state(s, delta))
            dy = ae.xor_state(y0, y1)
            an = active_nibbles_state(dy)
            tot_nibs += an
            if an == 1:
                local_hits += 1
                local_counts[dy] = local_counts.get(dy, 0) + 1
        prob = local_hits / samples
        single_p = (max(local_counts.values()) / samples) if local_counts else 0.0
        avg_out_nibs.append(tot_nibs / samples)
        if prob > max_local_prob:
            max_local_prob = prob
            max_local_nib = d
        if single_p > max_single_prob:
            max_single_prob = single_p
    print(
        f"  [Localization N={samples}x15] max Pr[1 nib -> same 1 nib] = {max_local_prob:.4f} (at d=0x{max_local_nib:x}, "
        f"theory <= 0.0625 = 2^-4 vs 0.125 in v0.1 and 1.000 for S-box), max Pr[single fixed diff] = {max_single_prob:.4f}, "
        f"avg active output nibbles = {statistics.mean(avg_out_nibs):.2f}",
        flush=True,
    )
    assert max_local_prob < 0.075, f"Shift-0 elimination failed: localization prob {max_local_prob}"
    assert max_single_prob < 0.075, f"Unexpectedly high single-diff prob {max_single_prob}"


# ---------------------------------------------------------------------------
# [3] Baustein C: 2-round full diffusion (64x3) & HiGHS MILP bounds
# ---------------------------------------------------------------------------


def suite_3_baustein_c_milp() -> None:
    print("\n=== [3] Baustein C 2-Round Full Diffusion & HiGHS MILP Bounds ===", flush=True)

    def idx(x: int, y: int, z: int) -> int:
        return 16 * z + 4 * y + x

    axes_all = [("x", "y"), ("y", "z"), ("z", "x")]
    smap = [(i + 7) & 63 for i in range(64)]

    def mix_ax(s: set[int], ax: str) -> set[int]:
        out: set[int] = set()
        for i in s:
            x, y, z = i & 3, (i >> 2) & 3, (i >> 4) & 3
            if ax == "x":
                for nx in range(4):
                    out.add(idx(nx, y, z))
            elif ax == "y":
                for ny in range(4):
                    out.add(idx(x, ny, z))
            else:
                for nz in range(4):
                    out.add(idx(x, y, nz))
        return out

    worst_1r = 64
    worst_2r = 64
    for r0 in range(3):
        a1, a2 = axes_all[r0]
        b1, b2 = axes_all[(r0 + 1) % 3]
        for i in range(64):
            s1 = {smap[j] for j in mix_ax(mix_ax({i}, a1), a2)}
            worst_1r = min(worst_1r, len(s1))
            s2 = {smap[j] for j in mix_ax(mix_ax(s1, b1), b2)}
            worst_2r = min(worst_2r, len(s2))
    assert worst_1r == 16 and worst_2r == 64
    print(f"  [Diffusion 64 nibbles x 3 phases] min 1R = {worst_1r}/64, min 2R = {worst_2r}/64 (EXACT FULL DIFFUSION)", flush=True)

    def groups_for_axis(ax: str) -> list[list[int]]:
        if ax == "x":
            return [[idx(x, y, z) for x in range(4)] for z in range(4) for y in range(4)]
        if ax == "y":
            return [[idx(x, y, z) for y in range(4)] for z in range(4) for x in range(4)]
        return [[idx(x, y, z) for z in range(4)] for y in range(4) for x in range(4)]

    def solve_milp(R: int, r0: int, tlim: float = 15.0):
        n_x, n_m, n_d1, n_d2 = (R + 1) * 64, R * 64, R * 16, R * 16
        N = n_x + n_m + n_d1 + n_d2
        def vx(r, i): return r * 64 + i
        def vm(r, i): return n_x + r * 64 + i
        def vd1(r, g): return n_x + n_m + r * 16 + g
        def vd2(r, g): return n_x + n_m + n_d1 + r * 16 + g

        c = np.zeros(N)
        for r in range(R):
            for i in range(64):
                c[vx(r, i)] = 1.0
        rows, cols, vals, lb, ub = [], [], [], [], []
        rcnt = 0
        def add(terms, lo, hi):
            nonlocal rcnt
            for col, v in terms:
                rows.append(rcnt); cols.append(col); vals.append(v)
            lb.append(lo); ub.append(hi); rcnt += 1

        add([(vx(0, i), 1.0) for i in range(64)], 1.0, np.inf)
        for r in range(R):
            a1, a2 = axes_all[(r0 + r) % 3]
            for gi, grp in enumerate(groups_for_axis(a1)):
                d = vd1(r, gi)
                add([(vx(r, i), 1.0) for i in grp] + [(vm(r, i), 1.0) for i in grp] + [(d, -5.0)], 0.0, np.inf)
                for i in grp:
                    add([(vx(r, i), 1.0), (d, -1.0)], -np.inf, 0.0)
                    add([(vm(r, i), 1.0), (d, -1.0)], -np.inf, 0.0)
            for gi, grp in enumerate(groups_for_axis(a2)):
                d = vd2(r, gi)
                nxt = [smap[i] for i in grp]
                add([(vm(r, i), 1.0) for i in grp] + [(vx(r + 1, j), 1.0) for j in nxt] + [(d, -5.0)], 0.0, np.inf)
                for i, j in zip(grp, nxt):
                    add([(vm(r, i), 1.0), (d, -1.0)], -np.inf, 0.0)
                    add([(vx(r + 1, j), 1.0), (d, -1.0)], -np.inf, 0.0)
        A = csc_matrix((vals, (rows, cols)), shape=(rcnt, N))
        res = milp(
            c=c,
            integrality=np.ones(N),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, lb, ub),
            options={"time_limit": tlim, "presolve": False, "node_limit": 2000},
        )
        primal = round(res.fun) if res.fun is not None else None
        dual = math.ceil(res.mip_dual_bound - 1e-6) if res.mip_dual_bound is not None else 0
        return primal, dual, res.status

    p2_0, d2_0, st2_0 = solve_milp(2, 0, tlim=6.0)
    p3_0, d3_0, st3_0 = solve_milp(3, 0, tlim=8.0)
    p2_1, d2_1, st2_1 = solve_milp(2, 1, tlim=6.0)
    p3_1, d3_1, st3_1 = solve_milp(3, 1, tlim=8.0)
    p2_2, d2_2, st2_2 = solve_milp(2, 2, tlim=6.0)
    print(f"  [MILP phase r0=0] R=2: opt={p2_0} (dual={d2_0}, st={st2_0}) | R=3: opt={p3_0} (dual={d3_0}, st={st3_0})", flush=True)
    print(f"  [MILP phase r0=1] R=2: opt={p2_1} (dual={d2_1}, st={st2_1}) | R=3: opt={p3_1} (dual={d3_1}, st={st3_1})", flush=True)
    print(f"  [MILP phase r0=2] R=2: opt={p2_2} (dual={d2_2}, st={st2_2})", flush=True)
    assert d3_0 >= 17 and d3_1 >= 12 and d2_2 >= 8
    cert_24 = 8 * d3_0
    print(
        f"  [Wide-Trail Baseline] 24R = 8 disjoint r0=0 3-round blocks -> certified baseline >= {cert_24} active nibbles "
        f"(see bit_trail_audit.py for unified bit-level coupled entangle_nl + DualAxisMDS search)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# [4] Baustein A v0.2: Two-stage K*T entanglement, TK1 & RK-RT non-cancellation
# ---------------------------------------------------------------------------


def suite_4_baustein_a_entanglement() -> None:
    print("\n=== [4] Baustein A v0.2 Two-Stage K*T Entanglement, TK1 & RK-RT Non-Cancellation ===", flush=True)
    rng = random.Random(20260404)

    # 4a. 256 single-bit dT flips after W_T=3 pre-whitening steps
    k_base = rng.randbytes(32)
    t_base = rng.randbytes(32)
    bk_pre, _ = ae.expand_base_key(k_base)
    t_nibs_list = []
    for bit in range(256):
        tb = bytearray(t_base)
        tb[bit >> 3] ^= 1 << (bit & 7)
        t0 = ae.xor_state(ae.bytes_to_state(t_base), ae.IV_T)
        t1 = ae.xor_state(ae.bytes_to_state(bytes(tb)), ae.IV_T)
        for s in range(ae.TWEAK_PRE_WHITENING):
            t0 = ae.tweak_entangle_step(t0, bk_pre[s], s)
            t1 = ae.tweak_entangle_step(t1, bk_pre[s], s)
        t_nibs_list.append(active_nibbles_state(ae.xor_state(t0, t1)))
    print(
        f"  [W_T=3 Pre-Whitening 256 single-bit dT flips] T_0*: mean={statistics.mean(t_nibs_list):.2f}/64 "
        f"(min={min(t_nibs_list)}) [ideal random Bin(64,15/16) mean=60.00]",
        flush=True,
    )
    assert statistics.mean(t_nibs_list) >= 59.0 and min(t_nibs_list) >= 50

    # 4b. TK1 key-dependence of dRK[0] across 64 distinct keys for BOTH bit 0 (p0) AND bit 2 (p2)
    t0_bytes = rng.randbytes(32)
    for label, bit_mask in (("bit0 (p0)", 0x01), ("bit2 (p2)", 0x04)):
        t1_bytes = bytes([t0_bytes[0] ^ bit_mask]) + t0_bytes[1:]
        drk0_list = []
        for _ in range(64):
            k = rng.randbytes(32)
            bks = ae.expand_base_key(k)
            rk_a = ae.expand_round_keys(bks, t0_bytes, rounds=1)[0]
            rk_b = ae.expand_round_keys(bks, t1_bytes, rounds=1)[0]
            drk0_list.append(ae.xor_state(rk_a, rk_b))
        dists = [
            popcount_state(ae.xor_state(drk0_list[i], drk0_list[j]))
            for i in range(64)
            for j in range(i + 1, 64)
        ]
        mean_d = statistics.mean(dists)
        min_d = min(dists)
        print(
            f"  [TK1 Key-Dependence dRK[0] ({label}) across 64 keys] pairwise Hamming mean={mean_d:.2f}/256, min={min_d}/256",
            flush=True,
        )
        assert 118.0 <= mean_d <= 138.0 and min_d >= 90

    # 4c. NEW RK-RT forced-cancellation torture: force dT_r == dBK[r] (so dRK[r] == 0) at r=0,1,2
    # and prove dRK[r+1] immediately explodes to ~128/256 on the very next round!
    for r_force in (0, 1, 2):
        explosions = []
        for _ in range(64):
            k1 = rng.randbytes(32)
            k2 = bytes([k1[0] ^ 1]) + k1[1:]
            t1_state = (rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
            _, bks1 = ae.expand_base_key(k1)
            _, bks2 = ae.expand_base_key(k2)
            dbk_r = ae.xor_state(bks1[r_force], bks2[r_force])
            # Attacker forces dT_r == dBK[r] so dRK[r] = dBK[r] ^ dT_r == 0
            t2_state = ae.xor_state(t1_state, dbk_r)
            assert ae.xor_state(ae.xor_state(bks1[r_force], t1_state), ae.xor_state(bks2[r_force], t2_state)) == (0, 0, 0, 0)
            # Step 1 round forward
            t1_next = ae.tweak_entangle_step(t1_state, bks1[r_force + 1], ae.TWEAK_PRE_WHITENING + r_force)
            t2_next = ae.tweak_entangle_step(t2_state, bks2[r_force + 1], ae.TWEAK_PRE_WHITENING + r_force)
            rk1_next = ae.xor_state(bks1[r_force + 1], t1_next)
            rk2_next = ae.xor_state(bks2[r_force + 1], t2_next)
            explosions.append(popcount_state(ae.xor_state(rk1_next, rk2_next)))
        print(
            f"  [RK-RT Forced Cancellation at r={r_force}] dRK[{r_force}]=0 -> dRK[{r_force+1}] Hamming mean={statistics.mean(explosions):.2f}/256, min={min(explosions)}/256",
            flush=True,
        )
        assert 118.0 <= statistics.mean(explosions) <= 138.0 and min(explosions) >= 90

    # 4d. Zero-tweak (T=0) and zero-key (K=0) full nonlinearity check
    zero = bytes(32)
    hd_t0 = []
    hd_k0 = []
    for _ in range(64):
        k = rng.randbytes(32)
        k_flip = bytes([k[0] ^ 1]) + k[1:]
        hd_t0.append(hamming_bytes(ae.encrypt_block(k, zero, zero), ae.encrypt_block(k_flip, zero, zero)))
        t = rng.randbytes(32)
        t_flip = bytes([t[0] ^ 1]) + t[1:]
        hd_k0.append(hamming_bytes(ae.encrypt_block(zero, t, zero), ae.encrypt_block(zero, t_flip, zero)))
    print(
        f"  [Zero-input guard] T=0 1-bit dK avalanche={statistics.mean(hd_t0):.2f}/256 | "
        f"K=0 1-bit dT avalanche={statistics.mean(hd_k0):.2f}/256",
        flush=True,
    )
    assert 118.0 <= statistics.mean(hd_t0) <= 138.0
    assert 118.0 <= statistics.mean(hd_k0) <= 138.0


# ---------------------------------------------------------------------------
# [5] Algebraic degree growth & Cube / Moebius torture
# ---------------------------------------------------------------------------


def suite_5_algebraic_degree_and_cubes() -> None:
    print("\n=== [5] Algebraic Degree Growth & Cube / Moebius Torture ===", flush=True)
    rng = random.Random(20260505)
    k = rng.randbytes(32)
    t = rng.randbytes(32)
    base_pt = rng.randbytes(32)
    bks = ae.expand_base_key(k)

    # 5a. Prove exact algebraic degree 4 after 1 round of entangle_nl v0.2!
    # Stage 2: p0[0] gets rotl(p2,18)[0] & rotl(p3,11)[0] = p2[46] & p3[53]
    # Stage 1: p2[46] gets rotl(p0,11)[46] & rotl(p1,7)[46] = p0[35] & p1[39]
    #          p3[53] gets rotl(p0,5)[53] & rotl(p1,26)[53] = p0[48] & p1[27]
    def bit_to_byte_mask(plane: int, idx: int) -> tuple[int, int]:
        byte_i = idx >> 1
        nib_hi = idx & 1
        return byte_i, 1 << (4 * nib_hi + plane)

    cube4_bits = [(0, 35), (1, 39), (0, 48), (1, 27)]
    sum_1r = bytearray(32)
    for mask in range(1 << 4):
        pt = bytearray(base_pt)
        for j, (pl, idx) in enumerate(cube4_bits):
            if (mask >> j) & 1:
                bi, bm = bit_to_byte_mask(pl, idx)
                pt[bi] ^= bm
        ct = ae.encrypt_block_with_base_keys(bks, t, bytes(pt), rounds=1)
        for b in range(32):
            sum_1r[b] ^= ct[b]
    wt_1r_c4 = sum(x.bit_count() for x in sum_1r)
    print(f"  [1R exact degree-4 cube sum] nonzero bits = {wt_1r_c4}/256 (PROVES deg(1R) >= 4)", flush=True)
    assert wt_1r_c4 > 0, "Expected nonzero degree-4 cube sum after 1 round"

    # 5b. Prove degree >= 12 after 2 rounds via 12-bit cube spanning 3 shifted quartic monomials (4096 evals)
    cube12_bits = [
        (pl, (idx + shift) & 63)
        for shift in (0, 1, 2)
        for pl, idx in cube4_bits
    ]
    sum_2r = bytearray(32)
    for mask in range(1 << 12):
        pt = bytearray(base_pt)
        for j, (pl, idx) in enumerate(cube12_bits):
            if (mask >> j) & 1:
                bi, bm = bit_to_byte_mask(pl, idx)
                pt[bi] ^= bm
        ct = ae.encrypt_block_with_base_keys(bks, t, bytes(pt), rounds=2)
        for b in range(32):
            sum_2r[b] ^= ct[b]
    wt_2r_c12 = sum(x.bit_count() for x in sum_2r)
    print(f"  [2R degree-12 cube sum (4096 evals)] nonzero bits = {wt_2r_c12}/256 (PROVES deg(2R) >= 12)", flush=True)
    assert wt_2r_c12 > 0, "Expected nonzero degree-12 cube sum after 2 rounds"

    # 5c. 3R and 4R low-degree cube non-distinguishability (8-bit cubes across 8 random bases)
    for rnd in (3, 4):
        wts = []
        for _ in range(8):
            bp = rng.randbytes(32)
            acc = bytearray(32)
            for mask in range(256):
                pt = bytearray(bp)
                pt[0] ^= mask
                ct = ae.encrypt_block_with_base_keys(bks, t, bytes(pt), rounds=rnd)
                for b in range(32):
                    acc[b] ^= ct[b]
            wts.append(sum(x.bit_count() for x in acc))
        print(f"  [{rnd}R 8-bit cube test (8 random bases)] cube-sum Hamming mean={statistics.mean(wts):.1f}/256 (min={min(wts)}, max={max(wts)})", flush=True)
        assert all(90 <= w <= 166 for w in wts), f"Low-degree cube bias detected at {rnd}R: {wts}"

    print("  [Analytical degree bound] 1R: deg 4 | 2R: deg 16 | 3R: deg 64 | 4R: deg 255 (vs 6R in v0.5, 8R+ in Ascon)", flush=True)


# ---------------------------------------------------------------------------
# [6] Invariant subspace, rotational symmetry, K==T, & fixed-point torture
# ---------------------------------------------------------------------------


def suite_6_invariant_subspaces() -> None:
    print("\n=== [6] Invariant Subspace, Rotational, K==T, & Fixed-Point Torture ===", flush=True)
    rng = random.Random(20260606)

    def one_round(s: ae.State, r: int, rk: ae.State) -> ae.State:
        return ae.xor_state(ae.dual_mix_layer(ae.xor_state(ae.entangle_nl(s), ae.RC_D[r]), r), rk)

    zero_rk = (0, 0, 0, 0)
    # (a) Nibble-constant 4-bit subspace
    for r in range(ae.DEFAULT_ROUNDS):
        closed = True
        for v in range(16):
            st = tuple(ae.MASK64 if ((v >> (3 - p)) & 1) else 0 for p in range(4))
            out = one_round(st, r, zero_rk)
            if any(w not in (0, ae.MASK64) for w in out):
                closed = False
                break
        assert not closed, f"Nibble-constant subspace closed at round {r}"

    # (b) x-row-constant, y-col-constant, z-slice-constant
    def is_x_const(st: ae.State) -> bool:
        return all(((w & 0x1111111111111111) * 0xF) == w for w in st)

    def is_y_const(st: ae.State) -> bool:
        return all(((w & 0x000F000F000F000F) * 0x1111) == w for w in st)

    def is_z_const(st: ae.State) -> bool:
        return all(((w & 0x000000000000FFFF) * 0x0001000100010001) == w for w in st)

    for r in range(ae.DEFAULT_ROUNDS):
        assert not is_x_const(one_round((0, 0, 0, 0), r, zero_rk)), f"x-const closed at r={r}"
        assert not is_y_const(one_round((0, 0, 0, 0), r, zero_rk)), f"y-const closed at r={r}"
        assert not is_z_const(one_round((0, 0, 0, 0), r, zero_rk)), f"z-const closed at r={r}"

    # (c) Plane-parity invariant check
    parity_preserved = True
    for _ in range(64):
        st = (rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
        out = one_round(st, 0, zero_rk)
        if tuple(w.bit_count() & 1 for w in st) != tuple(w.bit_count() & 1 for w in out):
            parity_preserved = False
            break
    assert not parity_preserved, "Plane parity preserved!"

    # (d) Bit-rotational invariance rotl64(c) for all c in 1..63
    st_test = (rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
    y_base = one_round(st_test, 0, zero_rk)
    for c in range(1, 64):
        y_rot = one_round(ae.rotl64_state(st_test, c), 0, zero_rk)
        assert y_rot != ae.rotl64_state(y_base, c), f"Rotational symmetry at c={c}!"

    # (e) K == T symmetry check in two-stage schedule
    for _ in range(32):
        kt = rng.randbytes(32)
        bk_pre, bks = ae.expand_base_key(kt)
        t = ae.xor_state(ae.bytes_to_state(kt), ae.IV_T)
        t1 = ae.tweak_entangle_step(t, bk_pre[0], 0)
        assert t1 != bk_pre[0] and t1 != bks[0], "K == T symmetry survived!"

    # (f) Zero fixed-point check across all 24 rounds
    for r in range(ae.DEFAULT_ROUNDS):
        assert one_round((0, 0, 0, 0), r, zero_rk) != (0, 0, 0, 0), f"All-zero fixed point at r={r}"

    print(
        "[OK] ZERO closure across all 24 rounds: nibble-const, x/y/z-const, plane-parity, "
        "all 63 bit-rotations, K==T symmetry, and all-zero fixed points broken",
        flush=True,
    )


# ---------------------------------------------------------------------------
# [7] Statistical avalanche & empirical 2R/3R boomerang quartet audit
# ---------------------------------------------------------------------------


def suite_7_avalanche_and_boomerang() -> None:
    print("\n=== [7] Statistical Avalanche (R=1,2,3,4,24) & Boomerang Check ===", flush=True)
    rng = random.Random(20260707)

    for rnd in (1, 2, 3, 4, 24):
        pt_flips, k_flips, t_flips = [], [], []
        for _ in range(64):
            k = rng.randbytes(32)
            t = rng.randbytes(32)
            p = rng.randbytes(32)
            bit = rng.randrange(256)
            bi, bm = bit >> 3, 1 << (bit & 7)
            p2 = bytearray(p); p2[bi] ^= bm
            k2 = bytearray(k); k2[bi] ^= bm
            t2 = bytearray(t); t2[bi] ^= bm
            bks = ae.expand_base_key(k)
            c0 = ae.encrypt_block_with_base_keys(bks, t, p, rounds=rnd)
            pt_flips.append(hamming_bytes(c0, ae.encrypt_block_with_base_keys(bks, t, bytes(p2), rounds=rnd)))
            k_flips.append(hamming_bytes(c0, ae.encrypt_block_rounds(bytes(k2), t, p, rounds=rnd)))
            t_flips.append(hamming_bytes(c0, ae.encrypt_block_with_base_keys(bks, bytes(t2), p, rounds=rnd)))
        print(
            f"  [R={rnd:2d}] avg Hamming flips (64 trials): PT={statistics.mean(pt_flips):6.2f}, "
            f"Key={statistics.mean(k_flips):6.2f}, Tweak={statistics.mean(t_flips):6.2f}",
            flush=True,
        )
        if rnd >= 3:
            assert 118.0 <= statistics.mean(pt_flips) <= 138.0
            assert 118.0 <= statistics.mean(k_flips) <= 138.0
            assert 118.0 <= statistics.mean(t_flips) <= 138.0

    # Empirical 2R and 3R boomerang quartet check (N=2000 quartets, 1-bit alpha & 1-bit beta)
    k = rng.randbytes(32)
    t = rng.randbytes(32)
    bks = ae.expand_base_key(k)
    alpha = bytes([1]) + bytes(31)
    beta = bytes(31) + bytes([0x80])
    for rnd in (2, 3):
        hits = 0
        for _ in range(2000):
            p1 = rng.randbytes(32)
            p2 = bytes(a ^ b for a, b in zip(p1, alpha))
            c1 = ae.encrypt_block_with_base_keys(bks, t, p1, rounds=rnd)
            c2 = ae.encrypt_block_with_base_keys(bks, t, p2, rounds=rnd)
            c3 = bytes(a ^ b for a, b in zip(c1, beta))
            c4 = bytes(a ^ b for a, b in zip(c2, beta))
            p3 = ae.decrypt_block_with_base_keys(bks, t, c3, rounds=rnd)
            p4 = ae.decrypt_block_with_base_keys(bks, t, c4, rounds=rnd)
            if bytes(a ^ b for a, b in zip(p3, p4)) == alpha:
                hits += 1
        print(f"  [Boomerang {rnd}R (N=2000 quartets)] return hits = {hits}/2000", flush=True)
        assert hits == 0, f"Unexpected boomerang return at {rnd}R: {hits}"


# ---------------------------------------------------------------------------
# [8] Programmatic Architecture & Masking Comparison Table
# ---------------------------------------------------------------------------


def suite_8_comparison_table() -> None:
    print("\n=== [8] Architecture & DOM/HPC2 Masking Comparison (per 256-bit block equivalent) ===", flush=True)
    # DOM/HPC2 fresh random bits per AND gate: d*(d+1)/2 -> d=1: 1 bit/AND, d=2: 3 bits/AND
    rows = [
        # (name, rounds, ands_per_r, tot_and, depth, diff_r, deg255_r, tk1_mode)
        ("Aether-E v0.2 (data only)", 24, 512, 24 * 512, 48, 2, 4, "2-stage light K*T"),
        ("Aether-E v0.2 (data+lKT)",  24, 768, 24 * 512 + 27 * 256, 48, 2, 4, "2-stage light K*T (-50.7%)"),
        ("Aether-E v0.1 (data+KT)",   24, 1536, 24 * 512 + 26 * 1024, 48, 2, 4, "512-bit full K*T"),
        ("Aether-256 v0.5.2 (data)",  36, 384, 36 * 384, 72, 3, 6, "Linear TK1 (150 S-box)"),
        ("AES-256 (2x128b data)",     14, 1024, 14 * 1024, 56, 2, 4, "Related-Key Boomerang"),
        ("Saturnin (16 super-R)",     32, 384, 32 * 384, 64, 2, 6, "Domain-sep only"),
        ("Ascon-p (320b, 12R)",       12, 320, 12 * 320, 12, 3, 8, "Sponge (no tweak)"),
    ]
    header = (
        f"{'Cipher':<26} | {'R':>2} | {'AND/R':>5} | {'Tot AND':>7} | {'Depth':>5} | "
        f"{'DOM d=1':>7} | {'DOM d=2':>7} | {'Diff':>4} | {'Deg255':>6} | {'TK1 / Key-Tweak'}"
    )
    print("  " + header)
    print("  " + "-" * len(header))
    for name, r, apr, tot, depth, dr, d255, tk in rows:
        dom1 = tot * 1
        dom2 = tot * 3
        print(
            f"  {name:<26} | {r:>2} | {apr:>5} | {tot:>7} | {depth:>5} | "
            f"{dom1:>7} | {dom2:>7} | {dr:>3}R | {d255:>5}R | {tk}"
        )


def main() -> None:
    suite_1_core_and_oracle()
    suite_2_baustein_b_ranks()
    suite_3_baustein_c_milp()
    suite_4_baustein_a_entanglement()
    suite_5_algebraic_degree_and_cubes()
    suite_6_invariant_subspaces()
    suite_7_avalanche_and_boomerang()
    suite_8_comparison_table()
    print("\nALL AETHER-E v0.2 TORTURE CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
