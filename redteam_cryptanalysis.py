"""Aether-256 v0.5 Red-Team Cryptanalysis & Mode-Breaking Suite.

Executes offensive mathematical, algebraic, MILP, and real-world simulated attacks
specifically targeting our frozen Aether-256 v0.5 cipher and custom modes:
  Attack 1 : Deep TK2 coupled RK-RT (data_only & combined) MILP over R=4, 5, 6
  Attack 2 : Exhaustive affine coset & nonlinear invariant scanner (S_nb2 + MixX + RCs)
  Attack 3 : Exhaustive truncated impossible-differential (miss-in-the-middle) search (R=3..8)
  Attack 4 : 2-round slide & self-similarity audit (RC deltas, L^2 kernel, RK[r] vs RK[r+2])
  Attack 5 : High-speed native Rust redteam_audit (Boomerang, real differential key recovery,
             active TK2 cancellation, d=4..16 higher-order integrals, Wide-256 STPRP CCA,
             SIV-256 tree malleability, 16,384-msg nonce-misuse, key-commitment, streaming)
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np

import aether256 as ae
import p0_analysis as p0

ROOT = Path(__file__).resolve().parent
RS_DIR = ROOT / "aether256-rs"
DEFAULT_REPORT_PATH = Path(
    os.environ.get(
        "AETHER256_REDTEAM_REPORT_JSON",
        str(Path(tempfile.gettempdir()) / "aether256_redteam_report.json"),
    )
)


def gf2_rank_bits(rows: list[int], width: int) -> int:
    mat = [r for r in rows if r != 0]
    rank = 0
    for col in range(width - 1, -1, -1):
        bit = 1 << col
        pivot = -1
        for i in range(rank, len(mat)):
            if mat[i] & bit:
                pivot = i
                break
        if pivot == -1:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        pv = mat[rank]
        for i in range(rank + 1, len(mat)):
            if mat[i] & bit:
                mat[i] ^= pv
        rank += 1
    return rank


# ---------------------------------------------------------------------------
# Attack 1: Deep TK2 Coupled RK-RT (data_only & combined) MILP (R=4, 5, 6)
# ---------------------------------------------------------------------------


def attack1_tk2_data_only_milp() -> dict:
    print("\n[Attack 1] Deep TK2 Coupled RK-RT MILP (data_only online bound & combined bound, R=4..6)")
    cases = [
        ("RK-RT (dK!=0, data_only)", 4, True, True, "data_only", 45.0),
        ("RK-RT (dK!=0, data_only)", 5, True, True, "data_only", 45.0),
        ("RK-RT (dK!=0, data_only)", 6, True, True, "data_only", 45.0),
        ("RK-RT (dK!=0, combined)", 4, True, True, "combined", 30.0),
        ("RK-RT (dK!=0, combined)", 5, True, True, "combined", 30.0),
        ("RK-RT (dK!=0, combined)", 6, True, True, "combined", 30.0),
    ]
    rows = []
    any_weak = False
    for label, r, rt, fk, obj, tlim in cases:
        res = p0.solve_rk_rt_milp(
            r,
            related_tweak=rt,
            force_nonzero_key=fk,
            objective=obj,
            time_limit=tlim,
        )
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        dlb = res["dual_lb"]
        inc = res["incumbent"]
        # Sub-additive implied 36-round weight lower bound from dual_lb (2 bits/S-box for DU=4)
        blocks_36 = 36 // r
        implied_36_sboxes = (dlb * blocks_36) if dlb is not None else 0
        implied_36_weight = 2 * implied_36_sboxes
        print(
            f"  {label:<26} R={r} | {tag:<14} | inc={str(inc):>3} dual_lb={str(dlb):>3} "
            f"| n_key={res['ks_act']} n_data={res['data_act']} [dK={res['dk_wt']}, dT={res['dt_wt']}] "
            f"| 36R_lb>={implied_36_sboxes} S-boxes (wt>={implied_36_weight}) | {res['time_s']:5.2f}s"
        )
        rows.append(
            {
                "label": label,
                "rounds": r,
                "objective": obj,
                "optimal": res["optimal"],
                "incumbent": inc,
                "dual_lb": dlb,
                "n_key": res["ks_act"],
                "n_data": res["data_act"],
                "dk_wt": res["dk_wt"],
                "dt_wt": res["dt_wt"],
                "implied_36r_sboxes": implied_36_sboxes,
                "implied_36r_weight": implied_36_weight,
                "time_s": round(res["time_s"], 2),
            }
        )
        # Flag if data_only incumbent drops to 0 at R>=5 (complete multi-round key+tweak cancellation!)
        if obj == "data_only" and r >= 5 and inc is not None and inc == 0:
            any_weak = True

    status = "WARN" if any_weak else "PASS"
    return {"status": status, "cases": rows}


# ---------------------------------------------------------------------------
# Attack 2: Exhaustive Affine Subspace & Nonlinear Invariant Scanner
# ---------------------------------------------------------------------------


def extract_sbox_table() -> list[int]:
    tbl = []
    for x in range(16):
        b = bytes([x]) + bytes(31)
        out = ae.state_to_bytes(ae.sub_nibbles(ae.bytes_to_state(b)))
        tbl.append(out[0] & 0x0F)
    return tbl


def all_gf2_4_subspaces() -> dict[int, list[frozenset[int]]]:
    by_dim: dict[int, set[frozenset[int]]] = {1: set(), 2: set(), 3: set()}
    nonzero = list(range(1, 16))
    for a in nonzero:
        by_dim[1].add(frozenset({0, a}))
    for a, b in combinations(nonzero, 2):
        sub = frozenset({0, a, b, a ^ b})
        if len(sub) == 4:
            by_dim[2].add(sub)
    for a, b, c in combinations(nonzero, 3):
        sub = frozenset({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c})
        if len(sub) == 8:
            by_dim[3].add(sub)
    return {d: sorted(list(s), key=lambda x: sorted(x)) for d, s in by_dim.items()}


def attack2_invariant_subspace_and_nonlinear() -> dict:
    print("\n[Attack 2] Exhaustive Affine Coset & Nonlinear Invariant Scanner (S_nb2 + MixX + RCs)")
    sbox = extract_sbox_table()
    fixed_pts = [x for x in range(16) if sbox[x] == x]
    # Check involution cycle decomposition
    cycles = []
    seen = set()
    for x in range(16):
        if x in seen:
            continue
        y = sbox[x]
        if y == x:
            cycles.append((x,))
            seen.add(x)
        else:
            cycles.append((x, y))
            seen.add(x)
            seen.add(y)

    # 2a. Exhaustive affine coset-to-coset check over GF(2)^4 (dims 1, 2, 3)
    subspaces = all_gf2_4_subspaces()
    all_cosets_by_dim: dict[int, set[frozenset[int]]] = {}
    for d, subs in subspaces.items():
        cosets: set[frozenset[int]] = set()
        for v in subs:
            for c in range(16):
                cosets.add(frozenset(x ^ c for x in v))
        all_cosets_by_dim[d] = cosets

    exact_coset_transitions = {1: 0, 2: 0, 3: 0}
    same_subspace_transitions = {1: 0, 2: 0, 3: 0}
    for d, subs in subspaces.items():
        valid_targets = all_cosets_by_dim[d]
        for v in subs:
            # Distinct cosets of v
            visited_c = set()
            for c in range(16):
                coset = frozenset(x ^ c for x in v)
                if coset in visited_c:
                    continue
                visited_c.add(coset)
                img = frozenset(sbox[x] for x in coset)
                if img in valid_targets:
                    exact_coset_transitions[d] += 1
                    # Check if img is a coset of the SAME linear subspace v
                    c2 = next(iter(img))
                    if frozenset(y ^ c2 for y in img) == v:
                        same_subspace_transitions[d] += 1

    # Check ALL 65 nontrivial GF(16) linear subspaces (dim 1, 2, 3) for MixX H=had(1,2,4,6) closure
    mixx_closed_subspaces: dict[int, int] = {1: 0, 2: 0, 3: 0}
    for d, subs in subspaces.items():
        for v in subs:
            if all(ae.gf4_mul(coeff, x) in v for coeff in (1, 2, 4, 6) for x in v):
                mixx_closed_subspaces[d] += 1

    # 2b. Exhaustive Todo-Leander-Sasaki nonlinear invariant check across MixX o S_nb2
    # Build all 65,536 4-nibble column transitions through H = had(1, 2, 4, 6) in GF(16)
    xs = np.arange(65536, dtype=np.uint16)
    x0 = (xs & 0xF).astype(np.uint8)
    x1 = ((xs >> 4) & 0xF).astype(np.uint8)
    x2 = ((xs >> 8) & 0xF).astype(np.uint8)
    x3 = ((xs >> 12) & 0xF).astype(np.uint8)

    mul_tbl = np.zeros((16, 16), dtype=np.uint8)
    for a in range(16):
        for b in range(16):
            mul_tbl[a, b] = ae.gf4_mul(a, b)

    # H = [[1, 2, 4, 6], [2, 1, 6, 4], [4, 6, 1, 2], [6, 4, 2, 1]]
    y0 = x0 ^ mul_tbl[2, x1] ^ mul_tbl[4, x2] ^ mul_tbl[6, x3]
    y1 = mul_tbl[2, x0] ^ x1 ^ mul_tbl[6, x2] ^ mul_tbl[4, x3]
    y2 = mul_tbl[4, x0] ^ mul_tbl[6, x1] ^ x2 ^ mul_tbl[2, x3]
    y3 = mul_tbl[6, x0] ^ mul_tbl[4, x1] ^ mul_tbl[2, x2] ^ x3

    # Enumerate ALL non-constant Boolean functions g: GF(2)^4 -> {0, 1} preserved (or inverted) by S_nb2
    # Since S_nb2 is an involution, g(S(x)) == g(x) iff g is constant on every 2-cycle;
    # g(S(x)) == g(x) ^ 1 iff S has 0 fixed points and g flips on every 2-cycle.
    n_cyc = len(cycles)
    sbox_invariants: list[np.ndarray] = []
    for mask in range(1, (1 << n_cyc) - 1):
        g = np.zeros(16, dtype=np.uint8)
        for ci, cyc in enumerate(cycles):
            bit = (mask >> ci) & 1
            for elem in cyc:
                g[elem] = bit
        sbox_invariants.append(g)

    sbox_anti_invariants: list[np.ndarray] = []
    if len(fixed_pts) == 0:
        for mask in range(1 << n_cyc):
            g = np.zeros(16, dtype=np.uint8)
            for ci, cyc in enumerate(cycles):
                bit = (mask >> ci) & 1
                g[cyc[0]] = bit
                g[cyc[1]] = bit ^ 1
            sbox_anti_invariants.append(g)

    # Test EVERY S_nb2 invariant & anti-invariant across ALL 65,536 columns of MixX!
    mixx_preserved_invariants = 0
    max_mixx_bias = 0.0
    for g in sbox_invariants + sbox_anti_invariants:
        lhs = g[x0] ^ g[x1] ^ g[x2] ^ g[x3]
        rhs = g[y0] ^ g[y1] ^ g[y2] ^ g[y3]
        eq_frac = float(np.mean(lhs == rhs))
        bias = abs(eq_frac - 0.5)
        if bias > max_mixx_bias:
            max_mixx_bias = bias
        if eq_frac == 1.0 or eq_frac == 0.0:
            mixx_preserved_invariants += 1

    # 2c. Round constants GF(2) subspace rank across all 36 rounds (lane x=0 -> 64 bits)
    rcs = ae.generate_round_constants(40)
    rc_64 = []
    for rc in rcs[:36]:
        # Pack the 16 active nibbles (64 bits) of lane x=0
        val = (
            ((rc[0] & 0xFFFF) << 48)
            | ((rc[1] & 0xFFFF) << 32)
            | ((rc[2] & 0xFFFF) << 16)
            | (rc[3] & 0xFFFF)
        )
        rc_64.append(val)
    rc_rank = gf2_rank_bits(rc_64, 64)
    rc_distinct = len(set(rc_64))

    print(
        f"  S_nb2 cycles={n_cyc}, fixed_pts={fixed_pts} | "
        f"S_nb2-only coset transitions (dim 1/2/3): {exact_coset_transitions}, same-subspace: {same_subspace_transitions} | "
        f"MixX-closed subspaces (dim 1/2/3): {mixx_closed_subspaces}"
    )
    print(
        f"  Nonlinear invariants of S_nb2 tested against MixX (65,536 cols each): "
        f"candidates={len(sbox_invariants) + len(sbox_anti_invariants)}, "
        f"preserved_by_MixX={mixx_preserved_invariants}, max|bias|={max_mixx_bias:.5f}"
    )
    print(
        f"  ROUND_CONSTANTS[0..36]: distinct={rc_distinct}/36, "
        f"GF(2) rank={rc_rank}/16 (16-bit LFSR full span across 4 coupled bit-planes)"
    )

    ok = (
        exact_coset_transitions[3] == 0
        and sum(mixx_closed_subspaces.values()) == 0
        and mixx_preserved_invariants == 0
        and rc_distinct == 36
        and rc_rank == 16
    )
    print(f"  Invariant-subspace & nonlinear-invariant verdict | {'PASS' if ok else 'FAIL'}")
    return {
        "status": "PASS" if ok else "FAIL",
        "sbox_cycles": n_cyc,
        "sbox_fixed_points": fixed_pts,
        "exact_coset_transitions_by_dim": exact_coset_transitions,
        "same_subspace_transitions_by_dim": same_subspace_transitions,
        "mixx_closed_subspaces_by_dim": mixx_closed_subspaces,
        "nonlinear_candidates_tested": len(sbox_invariants) + len(sbox_anti_invariants),
        "mixx_preserved_invariants": mixx_preserved_invariants,
        "max_mixx_invariant_bias": round(max_mixx_bias, 6),
        "rc_distinct": rc_distinct,
        "rc_gf2_rank": rc_rank,
    }


# ---------------------------------------------------------------------------
# Attack 3: Exhaustive Truncated Impossible-Differential Search (R=3..8)
# ---------------------------------------------------------------------------


def _idx(x: int, y: int, z: int) -> int:
    return (x << 4) | (y << 2) | z


def _shift_perm(parity: int) -> list[int]:
    # Returns perm[dst] = src so out[dst] = in[perm[dst]]
    perm = [0] * 64
    for x in range(4):
        for y in range(4):
            for z in range(4):
                src = _idx(x, y, z)
                if parity == 0:
                    dst = _idx(x, (y - x) & 3, z)
                else:
                    dst = _idx(x, y, (z - x) & 3)
                perm[dst] = src
    return perm


def _inv_perm(perm: list[int]) -> list[int]:
    inv = [0] * 64
    for dst, src in enumerate(perm):
        inv[src] = dst
    return inv


def _mix_prop_state(st: tuple[int, ...]) -> tuple[int, ...]:
    # 0 = zero, 1 = guaranteed nonzero, 2 = unknown (?)
    out = [0] * 64
    for y in range(4):
        for z in range(4):
            cols = [_idx(x, y, z) for x in range(4)]
            vals = [st[j] for j in cols]
            n_zero = vals.count(0)
            n_one = vals.count(1)
            if n_zero == 4:
                res = 0
            elif n_one == 1 and n_zero == 3:
                # MDS branch number B=5: 1 nonzero input -> all 4 outputs guaranteed nonzero!
                res = 1
            else:
                res = 2
            for j in cols:
                out[j] = res
    return tuple(out)


def _apply_perm_state(st: tuple[int, ...], perm: list[int]) -> tuple[int, ...]:
    return tuple(st[perm[dst]] for dst in range(64))


def attack3_impossible_differentials() -> dict:
    print("\n[Attack 3] Exhaustive Truncated Impossible-Differential (Miss-in-the-Middle) Search (R=3..8)")
    sh = [_shift_perm(0), _shift_perm(1)]
    ish = [_inv_perm(sh[0]), _inv_perm(sh[1])]

    # Precompute forward states after r rounds (starting from single active nibble j0, parity p0)
    # State recorded BOTH before MixX (after Shift) and after MixX for every round 0..8
    max_r = 8
    imp_counts: dict[str, dict[int, int]] = {"even_start": {}, "odd_start": {}}
    longest_imp = 0

    for p0, pname in [(0, "even_start"), (1, "odd_start")]:
        # Forward traces from each single-nibble input j0 (state before round r's S-box)
        fwd_before_mix: list[list[tuple[int, ...]]] = []  # [j0][r] = after Shift_r, before MixX_r
        fwd_after_mix: list[list[tuple[int, ...]]] = []   # [j0][r] = after MixX_r (input to round r+1)
        for j0 in range(64):
            st = tuple(1 if j == j0 else 0 for j in range(64))
            bm = []
            am = []
            for r in range(max_r):
                s_sh = _apply_perm_state(st, sh[(p0 + r) & 1])
                bm.append(s_sh)
                st = _mix_prop_state(s_sh)
                am.append(st)
            fwd_before_mix.append(bm)
            fwd_after_mix.append(am)

        for total_r in range(3, max_r + 1):
            # Backward traces from each single-nibble output j1 (after last round total_r-1, no MixX)
            bwd_after_mix: list[list[tuple[int, ...]]] = []  # [j1][r] = state entering round r+1 (after MixX_r)
            for j1 in range(64):
                # Undo final round (total_r - 1): no MixX, just inv_Shift_{total_r-1}
                st = tuple(1 if j == j1 else 0 for j in range(64))
                st = _apply_perm_state(st, ish[(p0 + total_r - 1) & 1])
                # st is now input to round total_r - 1 (which equals output after MixX of round total_r - 2)
                by_r = [None] * (total_r - 1)
                by_r[total_r - 2] = st
                for r in range(total_r - 2, 0, -1):
                    # Undo MixX_r and Shift_r to get state entering round r (== after MixX_{r-1})
                    st_bm = _mix_prop_state(st)
                    st = _apply_perm_state(st_bm, ish[(p0 + r) & 1])
                    by_r[r - 1] = st
                bwd_after_mix.append(by_r)

            n_imp = 0
            for j0 in range(64):
                for j1 in range(64):
                    contradiction = False
                    # Check direct contradiction at every internal boundary r in 0..total_r-2
                    for r in range(total_r - 1):
                        f_am = fwd_after_mix[j0][r]
                        b_am = bwd_after_mix[j1][r]
                        # 1) Direct 0 vs 1 contradiction after MixX_r
                        for j in range(64):
                            if (f_am[j] == 0 and b_am[j] == 1) or (f_am[j] == 1 and b_am[j] == 0):
                                contradiction = True
                                break
                        if contradiction:
                            break
                        # 2) MDS branch-number contradiction across MixX_r:
                        #    max possible active nibbles in (fwd_before_mix[r], bwd_after_mix[r]) < 5
                        #    while at least one side has a guaranteed nonzero nibble in that column!
                        f_bm = fwd_before_mix[j0][r]
                        for y in range(4):
                            for z in range(4):
                                cols = [_idx(x, y, z) for x in range(4)]
                                f_vals = [f_bm[j] for j in cols]
                                b_vals = [b_am[j] for j in cols]
                                has_one = (1 in f_vals) or (1 in b_vals)
                                max_act = sum(1 for v in f_vals if v != 0) + sum(
                                    1 for v in b_vals if v != 0
                                )
                                if has_one and max_act < 5:
                                    contradiction = True
                                    break
                            if contradiction:
                                break
                        if contradiction:
                            break
                    if contradiction:
                        n_imp += 1
            imp_counts[pname][total_r] = n_imp
            if n_imp > 0 and total_r > longest_imp:
                longest_imp = total_r

    print(f"  Impossible 1->1 nibble differentials (even_start, R=3..8): {imp_counts['even_start']}")
    print(f"  Impossible 1->1 nibble differentials (odd_start,  R=3..8): {imp_counts['odd_start']}")
    margin = 36 - longest_imp
    ok = longest_imp <= 6
    print(
        f"  Longest truncated impossible differential: R={longest_imp} (safety margin = {margin} rounds to R=36) | "
        f"{'PASS' if ok else 'WARN'}"
    )
    return {
        "status": "PASS" if ok else "WARN",
        "longest_impossible_rounds": longest_imp,
        "margin_to_36": margin,
        "counts": imp_counts,
    }


# ---------------------------------------------------------------------------
# Attack 4: 2-Round Slide & Self-Similarity Audit
# ---------------------------------------------------------------------------


def attack4_slide_and_self_similarity() -> dict:
    print("\n[Attack 4] 2-Round Slide & Self-Similarity Audit (RC[r]^RC[r+2], L^2 kernel, RK[r]^RK[r+2])")
    # 4a. Check RC[r] ^ RC[r+2] across all 36 rounds
    rcs = ae.generate_round_constants(40)
    rc_deltas_2 = []
    for r in range(34):
        d = tuple(rcs[r][k] ^ rcs[r + 2][k] for k in range(4))
        rc_deltas_2.append(d)
    zero_deltas = sum(1 for d in rc_deltas_2 if d == (0, 0, 0, 0))
    unique_deltas = len(set(rc_deltas_2))

    # 4b. Compute exact 256x256 GF(2) matrix of (L^2 - I) for v0.5 tweak_step
    rows_l2_minus_i = []
    for bit in range(256):
        b = bytearray(32)
        b[bit // 8] = 1 << (bit % 8)
        s0 = ae.bytes_to_state(bytes(b))
        s2 = ae.tweak_step(ae.tweak_step(s0))
        out = ae.state_to_bytes(ae.xor_state(s2, s0))
        rows_l2_minus_i.append(int.from_bytes(out, "little"))
    rank_l2_minus_i = gf2_rank_bits(rows_l2_minus_i, 256)
    ker_l2_minus_i = 256 - rank_l2_minus_i

    # 4c. Check RK[r] vs RK[r+2] pairwise Hamming distances across 256 random keys
    rng = random.Random(20261203)
    min_hd = 256
    sum_hd = 0
    total_pairs = 0
    for _ in range(256):
        rks = ae.expand_key(rng.randbytes(32), 36)
        for r in range(35):
            b0 = ae.state_to_bytes(rks[r])
            b2 = ae.state_to_bytes(rks[r + 2])
            hd = sum((x ^ y).bit_count() for x, y in zip(b0, b2))
            if hd < min_hd:
                min_hd = hd
            sum_hd += hd
            total_pairs += 1
    mean_hd = sum_hd / total_pairs

    ok = (
        zero_deltas == 0
        and unique_deltas == len(rc_deltas_2)
        and ker_l2_minus_i == 0
        and 126.0 <= mean_hd <= 130.0
        and min_hd >= 80
    )
    print(
        f"  2-round RC deltas: zero={zero_deltas}, unique={unique_deltas}/{len(rc_deltas_2)} | "
        f"rank(L^2 - I)={rank_l2_minus_i}/256 (ker={ker_l2_minus_i}) | "
        f"RK[r]^RK[r+2] HD mean={mean_hd:.2f}, min={min_hd} | {'PASS' if ok else 'FAIL'}"
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "rc_zero_2round_deltas": zero_deltas,
        "rc_unique_2round_deltas": unique_deltas,
        "tweak_l2_minus_i_rank": rank_l2_minus_i,
        "tweak_l2_minus_i_kernel": ker_l2_minus_i,
        "rk_2round_hd_mean": round(mean_hd, 3),
        "rk_2round_hd_min": min_hd,
    }


# ---------------------------------------------------------------------------
# Attack 5: Native Rust High-Speed Red-Team Simulations (`redteam_audit`)
# ---------------------------------------------------------------------------


def attack5_rust_redteam_simulations() -> dict:
    print("\n[Attack 5] High-Speed Native Rust Red-Team Simulations (Boomerang, Key-Recovery, TK2, Modes)")
    proc = subprocess.run(
        ["cargo", "run", "--release", "--bin", "redteam_audit"],
        cwd=str(RS_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    print(proc.stdout.rstrip())
    ok = proc.returncode == 0 and "REDTEAM_AUDIT_RUST: ALL SIMULATIONS PASSED." in proc.stdout
    return {
        "status": "PASS" if ok else "FAIL",
        "rc": proc.returncode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aether-256 v0.5 Red-Team Cryptanalysis Suite")
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="JSON output path for the red-team scorecard",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("===========================================================================")
    print("  Aether-256 v0.5: Red-Team Offensive Cryptanalysis & Mode-Breaking Suite")
    print("===========================================================================")

    report: dict = {"cipher_spec": "Aether-256 v0.5", "attacks": {}}
    report["attacks"]["attack1_tk2_data_only_milp"] = attack1_tk2_data_only_milp()
    report["attacks"]["attack2_invariant_subspace_nonlinear"] = attack2_invariant_subspace_and_nonlinear()
    report["attacks"]["attack3_impossible_differentials"] = attack3_impossible_differentials()
    report["attacks"]["attack4_slide_self_similarity"] = attack4_slide_and_self_similarity()
    report["attacks"]["attack5_rust_redteam_simulations"] = attack5_rust_redteam_simulations()

    elapsed = time.time() - t0
    statuses = [v["status"] for v in report["attacks"].values()]
    overall = (
        "FAIL"
        if "FAIL" in statuses
        else ("WARN" if "WARN" in statuses else "PASS")
    )
    report["overall_status"] = overall
    report["elapsed_sec"] = round(elapsed, 2)

    out_path = args.report.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===========================================================================")
    print(f"  RED-TEAM SCORECARD (elapsed {elapsed:.1f}s) | JSON: {out_path}")
    print("===========================================================================")
    for k, v in report["attacks"].items():
        print(f"  {k:<40}: {v['status']}")
    print(f"  OVERALL: {overall}")

    if overall == "FAIL":
        sys.exit(1)
    if overall == "WARN":
        sys.exit(2)


if __name__ == "__main__":
    main()
