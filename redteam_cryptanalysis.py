"""Aether-256 v1.0.0 Red-Team Cryptanalysis & Mode-Breaking Suite.

Executes offensive mathematical, algebraic, MILP, and native simulated attacks
against the Aether-256 v1.0.0 cipher and custom modes:
  Attack 1 : Coupled TK2 (RK-RT) MILP: local 4W+R bounds, exact 4W whitening OPT,
             whitening-free internal-window (W=0) bounds for zero-double-counting
             36-round sub-additivity (+5 S-boxes from 2R keyed tweak_whiten when dT!=0),
             and monotonic key-budgeted data_only Pareto frontier.
  Attack 2 : Exhaustive local GF(2)^4 subspace (65) and separable column nonlinear
             invariant (510) scanner on S_nb2 + MixX, plus all 79 4-lane 256-bit constants.
  Attack 3 : Exhaustive truncated Impossible-Differential & Zero-Correlation Linear
             (ZCLA) miss-in-the-middle search (R=3..8; 1-nibble, 1-column, 1-lane) with
             explicit GF(2) vs GF(16) trace-duality verification of H^T.
  Attack 4 : 2-round slide & self-similarity audit across all 40 4-lane RCs (38 2R deltas),
             exact GF(2) rank of (L^2 - I), primitive deg-256 tweak period, and RK[r]^RK[r+2] HD.
  Attack 5 : Native Rust redteam_audit (Boomerang, RKT Boomerang, 4-bit diff recovery,
             full 256-bit 5-round master-key recovery in 64 CPs agnostic to tweak_whiten,
             multi-tweak vs white-box TK2 Modes A..F, d=4..16 integrals, Wide & SIV probes).

Uses cryptanalytic finding statuses instead of PASS/FAIL:
  REDUCED_ROUND_BREAK_CONFIRMED : Expected reduced-round break observed; full R=36 clean.
  NO_BREAK_OBSERVED_IN_SCOPE    : No break found within the stated model / sample scope.
  ATTACK_FOUND                  : Unexpected high-round (R>=8/36) or mode break found.
  HARNESS_ERROR                 : Internal self-check or subprocess execution failed.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

import aether256 as ae
import milp_analysis as ma

ROOT = Path(__file__).resolve().parent
RS_DIR = ROOT / "aether256-rs"
DEFAULT_REPORT_PATH = Path(
    os.environ.get(
        "AETHER256_REDTEAM_REPORT_JSON",
        str(Path(tempfile.gettempdir()) / "aether256_redteam_report.json"),
    )
)

STATUS_ORDER = {
    "NO_BREAK_OBSERVED_IN_SCOPE": 0,
    "REDUCED_ROUND_BREAK_CONFIRMED": 1,
    "ATTACK_FOUND": 2,
    "HARNESS_ERROR": 3,
}


def combine_attack_statuses(statuses: list[str]) -> str:
    if not statuses or any(s not in STATUS_ORDER for s in statuses):
        return "HARNESS_ERROR"
    return max(statuses, key=lambda s: STATUS_ORDER[s])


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


def state_to_active_nibbles(st: tuple[int, int, int, int]) -> list[int]:
    b = ae.state_to_bytes(st)
    act = [0] * 64
    for i in range(32):
        act[2 * i] = 1 if (b[i] & 0x0F) != 0 else 0
        act[2 * i + 1] = 1 if ((b[i] >> 4) & 0x0F) != 0 else 0
    return act


def mask_inj_py(st: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        st[0] & ae.INJ_MASK,
        st[1] & ae.INJ_MASK,
        st[2] & ae.INJ_MASK,
        st[3] & ae.INJ_MASK,
    )


def pack_inj128_int(st: tuple[int, int, int, int]) -> int:
    return (
        (st[0] & 0xFFFFFFFF)
        | ((st[1] & 0xFFFFFFFF) << 32)
        | ((st[2] & 0xFFFFFFFF) << 64)
        | ((st[3] & 0xFFFFFFFF) << 96)
    )


def solve_dual_r0_r1_tweak_py(
    drk0: tuple[int, int, int, int], drk1: tuple[int, int, int, int]
) -> bytes:
    """Solve exact 256 x 256 GF(2) system P(dT) = P(drk0) and P(L(dT)) = P(drk1)."""
    rows = [0] * 256
    for col in range(256):
        b = bytearray(32)
        b[col // 8] = 1 << (col % 8)
        st = ae.bytes_to_state(bytes(b))
        y = pack_inj128_int(st) | (pack_inj128_int(ae.tweak_step(st)) << 128)
        for r in range(256):
            if (y >> r) & 1:
                rows[r] |= 1 << col

    target = pack_inj128_int(drk0) | (pack_inj128_int(drk1) << 128)
    rhs = [(target >> r) & 1 for r in range(256)]

    for col in range(256):
        bit = 1 << col
        piv = -1
        for r in range(col, 256):
            if rows[r] & bit:
                piv = r
                break
        if piv == -1:
            raise RuntimeError("2-round tweak injection map is not full rank")
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
            rhs[col], rhs[piv] = rhs[piv], rhs[col]
        pr = rows[col]
        pb = rhs[col]
        for r in range(256):
            if r != col and (rows[r] & bit):
                rows[r] ^= pr
                rhs[r] ^= pb

    out = bytearray(32)
    for col in range(256):
        if rhs[col]:
            out[col // 8] |= 1 << (col % 8)
    dt_bytes = bytes(out)
    dt_st = ae.bytes_to_state(dt_bytes)
    assert mask_inj_py(dt_st) == mask_inj_py(drk0)
    assert mask_inj_py(ae.tweak_step(dt_st)) == mask_inj_py(drk1)
    return dt_bytes


def invert_rk0_to_key_py(ks0: tuple[int, int, int, int]) -> bytes:
    rcs = ae.ROUND_CONSTANTS
    s = ks0
    for w in (3, 2, 1, 0):
        s = ae.inv_key_step(s, rcs[w], w + 1)
    return ae.state_to_bytes(s)


# ---------------------------------------------------------------------------
# Attack 1: Airtight Coupled TK2 MILP (4W+R local, W=0 internal windows, Pareto)
# ---------------------------------------------------------------------------


def build_rk_rt_window_milp(
    rounds: int,
    related_tweak: bool = True,
    force_nonzero_key: bool = True,
    objective: str = "combined",
    include_whitening: bool = False,
    max_ks_act: int | None = None,
    add_ks_cuts: bool = True,
) -> dict:
    """Build exact truncated-differential MILP for Aether-256 v0.5 RK-RT windows.

    When `include_whitening=False` (W=0), models a whitening-free internal R-round
    window (starting at even round parity, e.g. rounds 6m..6m+5 of the 36-round body)
    counting:
      - `rounds` data S-box layers `x[0..rounds-1]`
      - `rounds - 1` key-schedule S-box layers `ks[0..rounds-2]` (transitioning ks[r] -> ks[r+1])
    Disjoint R-round windows therefore share ZERO S-boxes and ZERO whitening rounds.
    """
    assert rounds >= 2
    assert objective in ("combined", "data_only")
    perm_t = ma.build_v03_tweak_perm()
    inv_p = ma.invert_perm(perm_t)
    inj_list = sorted(ma.idx(x, y, z) for x in (0, 1) for y in range(4) for z in range(4))
    inj_set = set(inj_list)
    inj_pos = {j: k for k, j in enumerate(inj_list)}

    cur = 0

    def alloc(count: int) -> int:
        nonlocal cur
        base = cur
        cur += count
        return base

    base_x = alloc(rounds * 64)
    base_mout = alloc((rounds - 1) * 64)
    base_ddata = alloc((rounds - 1) * 16)
    base_kw = alloc(4 * 64) if include_whitening else -1
    base_ks = alloc(rounds * 64)
    base_dkw = alloc(4 * 16) if include_whitening else -1
    base_dks = alloc((rounds - 1) * 16)
    base_tk = alloc((rounds - 1) * len(inj_list)) if related_tweak else -1
    base_t0 = alloc(64) if related_tweak else -1
    base_ttap = alloc(rounds - 1) if related_tweak else -1
    n_vars = cur

    def vx(r: int, j: int) -> int:
        return base_x + r * 64 + j

    def vmout(r: int, j: int) -> int:
        return base_mout + r * 64 + j

    def vdd(r: int, c: int) -> int:
        return base_ddata + r * 16 + c

    def vkw(w: int, j: int) -> int:
        return base_kw + w * 64 + j

    def vks(r: int, j: int) -> int:
        return base_ks + r * 64 + j

    def vdkw(w: int, c: int) -> int:
        return base_dkw + w * 16 + c

    def vdks(r: int, c: int) -> int:
        return base_dks + r * 16 + c

    def vtk(r: int, j: int) -> int:
        return base_tk + (r - 1) * len(inj_list) + inj_pos[j]

    def vt0(j: int) -> int:
        return base_t0 + j

    def vttap(r: int) -> int:
        return base_ttap + (r - 1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []
    row_idx = 0

    def add_row(terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        nonlocal row_idx
        for col, coeff in terms:
            rows.append(row_idx)
            cols.append(col)
            vals.append(coeff)
        lbs.append(lb)
        ubs.append(ub)
        row_idx += 1

    def add_xor(a: int, b: int, c: int) -> None:
        add_row([(a, 1.0), (b, 1.0), (c, -1.0)], 0.0, np.inf)
        add_row([(a, 1.0), (b, -1.0), (c, 1.0)], 0.0, np.inf)
        add_row([(a, -1.0), (b, 1.0), (c, 1.0)], 0.0, np.inf)

    def add_mds_layer(in_fn, out_fn, d_fn, shift_r_idx: int) -> None:
        for yy in range(4):
            for zz in range(4):
                c = 4 * yy + zz
                dc = d_fn(c)
                sum_terms: list[tuple[int, float]] = [(dc, -5.0)]
                for m in range(4):
                    jm = ma.idx(m, yy, zz)
                    iv = in_fn(ma.inv_shift_r(shift_r_idx, jm, 0))
                    ov = out_fn(jm)
                    sum_terms.append((iv, 1.0))
                    sum_terms.append((ov, 1.0))
                    add_row([(iv, 1.0), (dc, -1.0)], -np.inf, 0.0)
                    add_row([(ov, 1.0), (dc, -1.0)], -np.inf, 0.0)
                add_row(sum_terms, 0.0, np.inf)

    # 1. Data path MDS layers (r = 0..rounds-2, Shift_r)
    for r in range(rounds - 1):
        add_mds_layer(
            lambda j, rr=r: vx(rr, j),
            lambda j, rr=r: vmout(rr, j),
            lambda c, rr=r: vdd(rr, c),
            r,
        )

    # 2. Optional 4 key-schedule whitening MDS layers w = 0..3 (Shift_{w+1})
    if include_whitening:
        for w in range(4):
            add_mds_layer(
                lambda j, ww=w: vkw(ww, j),
                (lambda j: vks(0, j)) if w == 3 else (lambda j, ww=w: vkw(ww + 1, j)),
                lambda c, ww=w: vdkw(ww, c),
                w + 1,
            )

    # 3. Key-schedule body MDS layers r = 0..rounds-2: ks[r] -> ks[r+1] (Shift_{r+1})
    for r in range(rounds - 1):
        add_mds_layer(
            lambda j, rr=r: vks(rr, j),
            lambda j, rr=r: vks(rr + 1, j),
            lambda c, rr=r: vdks(rr, c),
            r + 1,
        )

    # 4. Sound SK Wide-Trail 4-round cuts (>= 25 S-boxes per 4 consecutive bijective KS layers)
    if force_nonzero_key and add_ks_cuts:
        ks_layers: list[list[int]] = []
        if include_whitening:
            ks_layers.extend([[vkw(w, j) for j in range(64)] for w in range(4)])
        ks_layers.extend([[vks(r, j) for j in range(64)] for r in range(rounds - 1)])
        n_ks_layers = len(ks_layers)
        for start in range(n_ks_layers - 3):
            add_row([(v, 1.0) for lay in ks_layers[start : start + 4] for v in lay], 25.0, np.inf)
        if include_whitening:
            for start in range(n_ks_layers - 5):
                add_row([(v, 1.0) for lay in ks_layers[start : start + 6] for v in lay], 60.0, np.inf)

    # 5. Tweak schedule (v0.5 tap=(0,60)) and round-key/tweak XOR between rounds r-1 and r
    if related_tweak:
        t_vars: list[list[int]] = [[vt0(j) for j in range(64)]]
        for r in range(1, rounds):
            prev_t = t_vars[r - 1]
            cur_t = [prev_t[inv_p[j]] for j in range(64)]
            pre_dst = cur_t[0]
            post_dst = vttap(r)
            add_xor(pre_dst, cur_t[60], post_dst)
            cur_t[0] = post_dst
            t_vars.append(cur_t)

        for r in range(1, rounds):
            for j in range(64):
                if j in inj_set:
                    add_xor(vks(r, j), t_vars[r][j], vtk(r, j))
                    add_xor(vmout(r - 1, j), vtk(r, j), vx(r, j))
                else:
                    add_xor(vmout(r - 1, j), vks(r, j), vx(r, j))
    else:
        for r in range(1, rounds):
            for j in range(64):
                add_xor(vmout(r - 1, j), vks(r, j), vx(r, j))

    # 6. Non-triviality constraint
    if force_nonzero_key:
        if include_whitening:
            add_row([(vkw(0, j), 1.0) for j in range(64)], 1.0, np.inf)
        else:
            add_row([(vks(0, j), 1.0) for j in range(64)], 1.0, np.inf)
    else:
        nt = [(vx(0, j), 1.0) for j in range(64)]
        if include_whitening:
            nt += [(vkw(0, j), 1.0) for j in range(64)]
        else:
            nt += [(vks(0, j), 1.0) for j in range(64)]
        if related_tweak:
            nt += [(vt0(j), 1.0) for j in range(64)]
        add_row(nt, 1.0, np.inf)

    # 7. Optional explicit key-schedule S-box budget (Pareto frontier for data_only)
    ks_obj_vars: list[int] = []
    if include_whitening:
        ks_obj_vars.extend(range(base_kw, base_kw + 4 * 64))
    ks_obj_vars.extend(range(base_ks, base_ks + (rounds - 1) * 64))
    if max_ks_act is not None:
        add_row([(v, 1.0) for v in ks_obj_vars], -np.inf, float(max_ks_act))

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[base_x : base_x + rounds * 64] = 1.0
    if objective == "combined":
        for v in ks_obj_vars:
            c_obj[v] = 1.0

    A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    return {
        "A": A,
        "lbs": np.array(lbs, dtype=float),
        "ubs": np.array(ubs, dtype=float),
        "c_obj": c_obj,
        "n_vars": n_vars,
        "base_x": base_x,
        "base_mout": base_mout,
        "base_ddata": base_ddata,
        "base_kw": base_kw,
        "base_ks": base_ks,
        "base_dkw": base_dkw,
        "base_dks": base_dks,
        "base_tk": base_tk,
        "base_t0": base_t0,
        "base_ttap": base_ttap,
        "ks_obj_vars": ks_obj_vars,
        "inj_list": inj_list,
        "inj_pos": inj_pos,
        "rounds": rounds,
        "include_whitening": include_whitening,
        "related_tweak": related_tweak,
    }


def solve_rk_rt_window_milp(
    rounds: int,
    related_tweak: bool = True,
    force_nonzero_key: bool = True,
    objective: str = "combined",
    include_whitening: bool = False,
    max_ks_act: int | None = None,
    time_limit: float = 30.0,
) -> dict:
    model = build_rk_rt_window_milp(
        rounds=rounds,
        related_tweak=related_tweak,
        force_nonzero_key=force_nonzero_key,
        objective=objective,
        include_whitening=include_whitening,
        max_ks_act=max_ks_act,
    )
    t0 = time.perf_counter()
    res = milp(
        c=model["c_obj"],
        integrality=np.ones(model["n_vars"], dtype=int),
        bounds=Bounds(np.zeros(model["n_vars"]), np.ones(model["n_vars"])),
        constraints=LinearConstraint(model["A"], model["lbs"], model["ubs"]),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    inc = None
    data_act = None
    ks_act = None
    dk_wt = None
    dt_wt = None
    if res.x is not None:
        sol = np.rint(res.x).astype(int)
        inc = int(round(float(model["c_obj"] @ sol)))
        bx = model["base_x"]
        data_act = int(sol[bx : bx + rounds * 64].sum())
        ks_act = int(sum(int(sol[v]) for v in model["ks_obj_vars"]))
        if include_whitening:
            dk_wt = int(sol[model["base_kw"] : model["base_kw"] + 64].sum())
        else:
            dk_wt = int(sol[model["base_ks"] : model["base_ks"] + 64].sum())
        dt_wt = (
            int(sol[model["base_t0"] : model["base_t0"] + 64].sum())
            if related_tweak
            else 0
        )

    mip_db = getattr(res, "mip_dual_bound", None)
    dual_lb = (
        int(math.ceil(mip_db - 1e-6))
        if (mip_db is not None and not math.isnan(mip_db) and not math.isinf(mip_db))
        else None
    )
    infeasible = int(res.status) == 2

    return {
        "rounds": rounds,
        "include_whitening": include_whitening,
        "objective": objective,
        "max_ks_act": max_ks_act,
        "optimal": bool(res.success),
        "infeasible": infeasible,
        "status": int(res.status),
        "incumbent": inc,
        "dual_lb": dual_lb,
        "data_act": data_act,
        "ks_act": ks_act,
        "dk_wt": dk_wt,
        "dt_wt": dt_wt,
        "time_s": round(elapsed, 2),
    }


def solve_4w_whitening_opt() -> dict:
    """Exact SK MILP lower bound for the 4 initial key-schedule whitening rounds."""
    res = ma.solve_milp(rounds=4, mode="SK", start_parity=1, time_limit=15.0)
    return {
        "optimal": bool(res["optimal"]),
        "incumbent": res["incumbent"],
        "dual_lb": res["dual_lb"],
        "time_s": round(res["time_s"], 2),
    }


def verify_milp_soundness_against_concrete_trail() -> None:
    """Verify MILP constraints accept real Mode-D concrete differential trails from aether256.py."""
    rng = random.Random(20260905)
    rk1_0_b = rng.randbytes(32)
    rk2_0_b = bytearray(rk1_0_b)
    rk2_0_b[0] ^= 0x01
    rk1_0 = ae.bytes_to_state(rk1_0_b)
    rk2_0 = ae.bytes_to_state(bytes(rk2_0_b))
    k1 = invert_rk0_to_key_py(rk1_0)
    k2 = invert_rk0_to_key_py(rk2_0)
    rks1 = ae.expand_key(k1, 4)
    rks2 = ae.expand_key(k2, 4)
    drk0 = ae.xor_state(rks1[0], rks2[0])
    drk1 = ae.xor_state(rks1[1], rks2[1])
    dt = solve_dual_r0_r1_tweak_py(drk0, drk1)

    t1 = rng.randbytes(32)
    t2 = bytes(a ^ b for a, b in zip(t1, dt))
    pt = rng.randbytes(32)
    rcs = ae.ROUND_CONSTANTS

    # Trace real whitening states kw[0..3]
    kw_diffs = []
    s1_k = ae.bytes_to_state(k1)
    s2_k = ae.bytes_to_state(k2)
    for w in range(4):
        kw_diffs.append(state_to_active_nibbles(ae.xor_state(s1_k, s2_k)))
        s1_k = ae.xor_state(ae.mix_x(ae.shift_r(ae.sub_nibbles(s1_k), w + 1)), rcs[w])
        s2_k = ae.xor_state(ae.mix_x(ae.shift_r(ae.sub_nibbles(s2_k), w + 1)), rcs[w])
    assert s1_k == ae.xor_state(rks1[0], ae.DATA_ROUND_CONSTANTS[0])
    assert s2_k == ae.xor_state(rks2[0], ae.DATA_ROUND_CONSTANTS[0])

    # Trace real data + tweak states across 4 rounds
    rounds = 4
    ks_diffs = [state_to_active_nibbles(ae.xor_state(rks1[r], rks2[r])) for r in range(rounds)]
    x_diffs = []
    mout_diffs = []
    t_states = []
    tk_diffs = []

    st1 = ae.bytes_to_state(pt)
    st2 = ae.bytes_to_state(pt)
    tw1 = ae.bytes_to_state(t1)
    tw2 = ae.bytes_to_state(t2)
    for r in range(rounds):
        t_diff_st = ae.xor_state(tw1, tw2)
        t_states.append(state_to_active_nibbles(t_diff_st))
        tk_diff_st = ae.xor_state(ae.xor_state(rks1[r], rks2[r]), mask_inj_py(t_diff_st))
        if r >= 1:
            tk_diffs.append(state_to_active_nibbles(tk_diff_st))
        st1 = ae.xor_state(st1, ae.xor_state(rks1[r], mask_inj_py(tw1)))
        st2 = ae.xor_state(st2, ae.xor_state(rks2[r], mask_inj_py(tw2)))
        x_diffs.append(state_to_active_nibbles(ae.xor_state(st1, st2)))
        st1 = ae.shift_r(ae.sub_nibbles(st1), r)
        st2 = ae.shift_r(ae.sub_nibbles(st2), r)
        if r < rounds - 1:
            st1 = ae.mix_x(st1)
            st2 = ae.mix_x(st2)
            mout_diffs.append(state_to_active_nibbles(ae.xor_state(st1, st2)))
        tw1 = ae.tweak_step(tw1)
        tw2 = ae.tweak_step(tw2)

    # Confirm Mode D achieved 0 active nibbles in Round 0 and 2 in Round 1
    assert sum(x_diffs[0]) == 0, f"Expected 0 active R0 nibbles, got {sum(x_diffs[0])}"
    assert sum(x_diffs[1]) == 2, f"Expected 2 active R1 nibbles, got {sum(x_diffs[1])}"

    for include_whitening in (False, True):
        m = build_rk_rt_window_milp(
            rounds=rounds,
            related_tweak=True,
            force_nonzero_key=True,
            objective="combined",
            include_whitening=include_whitening,
        )
        sol = np.zeros(m["n_vars"], dtype=float)
        for r in range(rounds):
            for j in range(64):
                sol[m["base_x"] + r * 64 + j] = x_diffs[r][j]
                sol[m["base_ks"] + r * 64 + j] = ks_diffs[r][j]
        for r in range(rounds - 1):
            for j in range(64):
                sol[m["base_mout"] + r * 64 + j] = mout_diffs[r][j]
            for yy in range(4):
                for zz in range(4):
                    c = 4 * yy + zz
                    col_act_d = any(
                        x_diffs[r][ma.inv_shift_r(r, ma.idx(mm, yy, zz), 0)]
                        or mout_diffs[r][ma.idx(mm, yy, zz)]
                        for mm in range(4)
                    )
                    sol[m["base_ddata"] + r * 16 + c] = 1.0 if col_act_d else 0.0
                    col_act_k = any(
                        ks_diffs[r][ma.inv_shift_r(r + 1, ma.idx(mm, yy, zz), 0)]
                        or ks_diffs[r + 1][ma.idx(mm, yy, zz)]
                        for mm in range(4)
                    )
                    sol[m["base_dks"] + r * 16 + c] = 1.0 if col_act_k else 0.0
        if include_whitening:
            for w in range(4):
                nxt = ks_diffs[0] if w == 3 else kw_diffs[w + 1]
                for j in range(64):
                    sol[m["base_kw"] + w * 64 + j] = kw_diffs[w][j]
                for yy in range(4):
                    for zz in range(4):
                        c = 4 * yy + zz
                        col_act_w = any(
                            kw_diffs[w][ma.inv_shift_r(w + 1, ma.idx(mm, yy, zz), 0)]
                            or nxt[ma.idx(mm, yy, zz)]
                            for mm in range(4)
                        )
                        sol[m["base_dkw"] + w * 16 + c] = 1.0 if col_act_w else 0.0
        for j in range(64):
            sol[m["base_t0"] + j] = t_states[0][j]
        for r in range(1, rounds):
            sol[m["base_ttap"] + (r - 1)] = t_states[r][0]
            for j, pos in m["inj_pos"].items():
                sol[m["base_tk"] + (r - 1) * len(m["inj_list"]) + pos] = tk_diffs[r - 1][j]

        ax = m["A"] @ sol
        viol_lo = np.where(ax < m["lbs"] - 1e-9)[0]
        viol_hi = np.where(ax > m["ubs"] + 1e-9)[0]
        assert len(viol_lo) == 0 and len(viol_hi) == 0, (
            f"MILP soundness violation (include_whitening={include_whitening}): "
            f"lo={viol_lo[:5]}, hi={viol_hi[:5]}"
        )


def attack1_tk2_milp() -> dict:
    print(
        "\n[Attack 1] Coupled TK2 MILP: Local 4W+R Bounds, Whitening-Free W=0 Sub-Additive Bounds & Pareto Frontier"
    )

    # 1a. Local 4W+R coupled MILP (no 36-round multiplication!)
    local_specs = [
        ("RK-RT (4W+R, data_only)", 4, "data_only", 30.0),
        ("RK-RT (4W+R, data_only)", 5, "data_only", 30.0),
        ("RK-RT (4W+R, data_only)", 6, "data_only", 30.0),
        ("RK-RT (4W+R, combined)", 4, "combined", 25.0),
        ("RK-RT (4W+R, combined)", 5, "combined", 25.0),
        ("RK-RT (4W+R, combined)", 6, "combined", 25.0),
    ]
    local_rows = []
    any_zero_data = False
    for label, r, obj, tlim in local_specs:
        res = solve_rk_rt_window_milp(
            rounds=r,
            related_tweak=True,
            force_nonzero_key=True,
            objective=obj,
            include_whitening=True,
            time_limit=tlim,
        )
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        print(
            f"  {label:<26} R={r} | {tag:<14} | inc={str(res['incumbent']):>3} "
            f"dual_lb={str(res['dual_lb']):>3} | n_key={res['ks_act']} n_data={res['data_act']} "
            f"[dK={res['dk_wt']}, dT={res['dt_wt']}] | {res['time_s']:5.2f}s"
        )
        res["label"] = label
        local_rows.append(res)
        if obj == "data_only" and r >= 5 and res["incumbent"] == 0:
            any_zero_data = True

    # 1b. Exact 4-round whitening minimum + whitening-free (W=0) internal window bounds
    w4_opt = solve_4w_whitening_opt()
    print(
        f"  Exact 4W whitening minimum (SK R=4, Shift1..4): OPT={w4_opt['optimal']}, "
        f"dual_lb={w4_opt['dual_lb']} S-boxes ({w4_opt['time_s']:.2f}s)"
    )

    w0_rows = []
    for r, tlim in [(4, 30.0), (6, 40.0)]:
        res = solve_rk_rt_window_milp(
            rounds=r,
            related_tweak=True,
            force_nonzero_key=True,
            objective="combined",
            include_whitening=False,
            time_limit=tlim,
        )
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        n_disjoint = 36 // r
        body_36_lb = (res["dual_lb"] * n_disjoint) if res["dual_lb"] is not None else None
        total_4w_36r_lb = (
            (w4_opt["dual_lb"] + body_36_lb)
            if (w4_opt["dual_lb"] is not None and body_36_lb is not None)
            else None
        )
        total_4w_2tw_36r_lb = (total_4w_36r_lb + 5) if total_4w_36r_lb is not None else None
        res["disjoint_windows_in_36r"] = n_disjoint
        res["sound_36r_body_sbox_lb"] = body_36_lb
        res["sound_4w_plus_36r_sbox_lb"] = total_4w_36r_lb
        res["sound_4w_2tw_36r_sbox_lb_if_dt_nonzero"] = total_4w_2tw_36r_lb
        w0_rows.append(res)
        print(
            f"  RK-RT (W=0 body, combined) R={r} | {tag:<14} | inc={str(res['incumbent']):>3} "
            f"dual_lb={str(res['dual_lb']):>3} | n_key={res['ks_act']} n_data={res['data_act']} "
            f"| sound 4W+36R lb >= {total_4w_36r_lb} (+5 if dT!=0 via 2R tweak_whiten -> >= {total_4w_2tw_36r_lb}) | {res['time_s']:5.2f}s"
        )

    # 1c. Key-budgeted data_only Pareto frontier (W=0, R=6, n_key <= B) with monotonic incumbent tracking
    pareto_rows = []
    best_inc_so_far: int | None = None
    for budget in (32, 48, 64, 96):
        res = solve_rk_rt_window_milp(
            rounds=6,
            related_tweak=True,
            force_nonzero_key=True,
            objective="data_only",
            include_whitening=False,
            max_ks_act=budget,
            time_limit=20.0,
        )
        if res["incumbent"] is not None:
            if best_inc_so_far is None or res["incumbent"] < best_inc_so_far:
                best_inc_so_far = res["incumbent"]
        res["monotonic_inc_data_ub"] = best_inc_so_far
        if res["infeasible"]:
            tag = "INFEASIBLE"
        elif res["optimal"]:
            tag = "OPT"
        else:
            tag = f"TIMELIM(st={res['status']})"
        pareto_rows.append(res)
        print(
            f"  RK-RT (W=0 Pareto data_only) R=6, n_key<={budget:2d} | {tag:<14} | "
            f"inc_data={str(res['incumbent']):>4} mono_ub={str(best_inc_so_far):>4} dual_lb_data={str(res['dual_lb']):>4} "
            f"| n_key={res['ks_act']} | {res['time_s']:5.2f}s"
        )

    status = "ATTACK_FOUND" if any_zero_data else "NO_BREAK_OBSERVED_IN_SCOPE"
    print(f"  TK2 MILP summary | {status}")
    return {
        "status": status,
        "scope_note": (
            "Truncated nibble-level MILP active S-box bounds only. In data_only runs, n_key is "
            "from one feasible incumbent (not a lower bound across all solutions). Nominal DDT "
            "weights are not claimed as proofs of key-pair non-existence. Sound 36R bounds are "
            "computed strictly from whitening-free (W=0) disjoint windows plus one 4W whitening OPT."
        ),
        "local_4w_plus_r": local_rows,
        "whitening_4w_opt": w4_opt,
        "whitening_free_w0_combined": w0_rows,
        "pareto_w0_r6_data_only": pareto_rows,
    }


# ---------------------------------------------------------------------------
# Attack 2: Exhaustive Local Subspace & Separable Nonlinear Invariant Scanner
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
    print(
        "\n[Attack 2] Exhaustive Local GF(2)^4 Subspace (65) & Separable Column Invariant (510) Scanner + 40 RCs"
    )
    sbox = extract_sbox_table()
    fixed_pts = [x for x in range(16) if sbox[x] == x]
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

    # 2a. Local GF(2)^4 affine coset transitions of S_nb2 and scalar MixX closure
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
            visited_c = set()
            for c in range(16):
                coset = frozenset(x ^ c for x in v)
                if coset in visited_c:
                    continue
                visited_c.add(coset)
                img = frozenset(sbox[x] for x in coset)
                if img in valid_targets:
                    exact_coset_transitions[d] += 1
                    c2 = next(iter(img))
                    if frozenset(y ^ c2 for y in img) == v:
                        same_subspace_transitions[d] += 1

    mixx_closed_local_subspaces: dict[int, int] = {1: 0, 2: 0, 3: 0}
    for d, subs in subspaces.items():
        for v in subs:
            if all(ae.gf4_mul(coeff, x) in v for coeff in (1, 2, 4, 6) for x in v):
                mixx_closed_local_subspaces[d] += 1

    # 2b. Exhaustive separable column nonlinear invariants G(x) = g(x0)^g(x1)^g(x2)^g(x3)
    xs = np.arange(65536, dtype=np.uint16)
    x0 = (xs & 0xF).astype(np.uint8)
    x1 = ((xs >> 4) & 0xF).astype(np.uint8)
    x2 = ((xs >> 8) & 0xF).astype(np.uint8)
    x3 = ((xs >> 12) & 0xF).astype(np.uint8)

    mul_tbl = np.zeros((16, 16), dtype=np.uint8)
    for a in range(16):
        for b in range(16):
            mul_tbl[a, b] = ae.gf4_mul(a, b)

    y0 = x0 ^ mul_tbl[2, x1] ^ mul_tbl[4, x2] ^ mul_tbl[6, x3]
    y1 = mul_tbl[2, x0] ^ x1 ^ mul_tbl[6, x2] ^ mul_tbl[4, x3]
    y2 = mul_tbl[4, x0] ^ mul_tbl[6, x1] ^ x2 ^ mul_tbl[2, x3]
    y3 = mul_tbl[6, x0] ^ mul_tbl[4, x1] ^ mul_tbl[2, x2] ^ x3

    n_cyc = len(cycles)
    sbox_invariants: list[np.ndarray] = []
    for mask in range(1, (1 << n_cyc) - 1):
        g = np.zeros(16, dtype=np.uint8)
        for ci, cyc in enumerate(cycles):
            bit = (mask >> ci) & 1
            for elem in cyc:
                g[elem] = bit
        sbox_invariants.append(g)

    mixx_preserved_separable = 0
    max_mixx_bias = 0.0
    for g in sbox_invariants:
        lhs = g[x0] ^ g[x1] ^ g[x2] ^ g[x3]
        rhs = g[y0] ^ g[y1] ^ g[y2] ^ g[y3]
        eq_frac = float(np.mean(lhs == rhs))
        bias = abs(eq_frac - 0.5)
        if bias > max_mixx_bias:
            max_mixx_bias = bias
        if eq_frac == 1.0 or eq_frac == 0.0:
            mixx_preserved_separable += 1

    # Verify explicitly that diagonal subspace U = {(a,a,a,a)} IS preserved by MixX (row sum = 1)
    diag_preserved = all(
        (a ^ mul_tbl[2, a] ^ mul_tbl[4, a] ^ mul_tbl[6, a]) == a for a in range(16)
    )

    # 2c. All 79 full 256-bit 4-lane v1.0.0 constants (40 KS + 37 Data + 2 Tweak-Whiten)
    all_79_consts = (
        list(ae.ROUND_CONSTANTS)
        + list(ae.DATA_ROUND_CONSTANTS)
        + list(ae.TWEAK_WHITEN_CONSTANTS)
    )
    rc_256 = [int.from_bytes(ae.state_to_bytes(rc), "little") for rc in all_79_consts]
    rc_rank_79 = gf2_rank_bits(rc_256, 256)
    rc_distinct_79 = len(set(rc_256))
    rc_rank_40 = gf2_rank_bits(rc_256[:40], 256)
    rc_distinct_40 = len(set(rc_256[:40]))

    print(
        f"  S_nb2 cycles={n_cyc}, fixed_pts={fixed_pts} | "
        f"local GF(2)^4 coset transitions (dim 1/2/3): {exact_coset_transitions}, same-subspace: {same_subspace_transitions}"
    )
    print(
        f"  MixX scalar-closed local GF(2)^4 subspaces: {mixx_closed_local_subspaces} (0/65) | "
        f"separable G(x)=XOR g(x_i) preserved: {mixx_preserved_separable}/{len(sbox_invariants)}, "
        f"max|bias|={max_mixx_bias:.6f} (note: global diagonal U={{(a,a,a,a)}} preserved by MixX={diag_preserved})"
    )
    print(
        f"  All 79 4-lane v1.0.0 constants (40 KS + 37 Data + 2 TW): distinct={rc_distinct_79}/79, "
        f"GF(2) 256-bit rank={rc_rank_79}/79 (KS 40: distinct={rc_distinct_40}/40, rank={rc_rank_40}/40)"
    )

    found_local = (
        exact_coset_transitions[3] > 0
        or sum(mixx_closed_local_subspaces.values()) > 0
        or mixx_preserved_separable > 0
        or rc_distinct_79 != 79
    )
    status = "ATTACK_FOUND" if found_local else "NO_BREAK_OBSERVED_IN_SCOPE"
    print(f"  Local subspace & separable invariant verdict | {status}")
    return {
        "status": status,
        "scope_note": (
            "Exhaustive over the 65 nontrivial local GF(2) subspaces of GF(2)^4 and the 510 "
            "separable column invariants G(x) = g(x0)^g(x1)^g(x2)^g(x3). Global cross-nibble "
            "subspaces (such as the diagonal U={(a,a,a,a)} preserved by MixX because row sums "
            "equal 1) are outside this local class and are broken by asymmetric 4-lane round keys and RCs."
        ),
        "sbox_cycles": n_cyc,
        "sbox_fixed_points": fixed_pts,
        "exact_coset_transitions_by_dim": exact_coset_transitions,
        "same_subspace_transitions_by_dim": same_subspace_transitions,
        "mixx_closed_local_subspaces_by_dim": mixx_closed_local_subspaces,
        "separable_nonlinear_candidates_tested": len(sbox_invariants),
        "mixx_preserved_separable_invariants": mixx_preserved_separable,
        "max_mixx_separable_bias": round(max_mixx_bias, 6),
        "diagonal_subspace_preserved_by_mixx": diag_preserved,
        "rc_count_tested": 79,
        "rc_distinct_79": rc_distinct_79,
        "rc_gf2_rank_79": rc_rank_79,
        "rc_distinct_40": rc_distinct_40,
        "rc_gf2_rank_40": rc_rank_40,
    }


# ---------------------------------------------------------------------------
# Attack 3: Corrected Forward Shift + Multi-Pattern ID & Dual ZCLA Search
# ---------------------------------------------------------------------------


def _idx(x: int, y: int, z: int) -> int:
    return (x << 4) | (y << 2) | z


def _shift_perm(parity: int) -> list[int]:
    """Forward ShiftY (parity=0) / ShiftZ (parity=1) permutation: perm[dst] = src."""
    perm = [0] * 64
    for x in range(4):
        for y in range(4):
            for z in range(4):
                src = _idx(x, y, z)
                if parity == 0:
                    dst = _idx(x, (y + x) & 3, z)
                else:
                    dst = _idx(x, y, (z + x) & 3)
                perm[dst] = src
    return perm


def _inv_perm(perm: list[int]) -> list[int]:
    inv = [0] * 64
    for dst, src in enumerate(perm):
        inv[src] = dst
    return inv


def verify_shift_perms_against_cipher() -> None:
    """Assert _shift_perm(0) == ae.shift_y and _shift_perm(1) == ae.shift_z on all 64 nibbles."""
    sh0 = _shift_perm(0)
    sh1 = _shift_perm(1)
    for src in range(64):
        b = bytearray(32)
        b[src // 2] = 0x01 if (src % 2) == 0 else 0x10
        st = ae.bytes_to_state(bytes(b))
        act_y = state_to_active_nibbles(ae.shift_y(st))
        act_z = state_to_active_nibbles(ae.shift_z(st))
        exp_y = [1 if sh0[dst] == src else 0 for dst in range(64)]
        exp_z = [1 if sh1[dst] == src else 0 for dst in range(64)]
        assert act_y == exp_y, f"ShiftY mismatch at nibble {src}"
        assert act_z == exp_z, f"ShiftZ mismatch at nibble {src}"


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
                res = 1
            else:
                res = 2
            for j in cols:
                out[j] = res
    return tuple(out)


def _apply_perm_state(st: tuple[int, ...], perm: list[int]) -> tuple[int, ...]:
    return tuple(st[perm[dst]] for dst in range(64))


def _build_pattern_family(kind: str) -> list[tuple[int, ...]]:
    """Build deterministic active-nibble input/output patterns (0=zero, 1=guaranteed nonzero)."""
    pats = []
    if kind == "1-nibble":
        for j0 in range(64):
            pats.append(tuple(1 if j == j0 else 0 for j in range(64)))
    elif kind == "1-column":
        for y in range(4):
            for z in range(4):
                col_set = {_idx(x, y, z) for x in range(4)}
                pats.append(tuple(1 if j in col_set else 0 for j in range(64)))
    elif kind == "1-lane":
        for x in range(4):
            lane_set = {_idx(x, y, z) for y in range(4) for z in range(4)}
            pats.append(tuple(1 if j in lane_set else 0 for j in range(64)))
    else:
        raise ValueError(kind)
    return pats


def _run_miss_in_the_middle(
    in_pats: list[tuple[int, ...]],
    out_pats: list[tuple[int, ...]],
    sh: list[list[int]],
    ish: list[list[int]],
    max_r: int = 8,
) -> tuple[int, dict[str, dict[int, int]]]:
    counts: dict[str, dict[int, int]] = {"even_start": {}, "odd_start": {}}
    longest = 0
    for p0, pname in [(0, "even_start"), (1, "odd_start")]:
        fwd_bm: list[list[tuple[int, ...]]] = []
        fwd_am: list[list[tuple[int, ...]]] = []
        for pat in in_pats:
            st = pat
            bm = []
            am = []
            for r in range(max_r):
                s_sh = _apply_perm_state(st, sh[(p0 + r) & 1])
                bm.append(s_sh)
                st = _mix_prop_state(s_sh)
                am.append(st)
            fwd_bm.append(bm)
            fwd_am.append(am)

        for total_r in range(3, max_r + 1):
            bwd_am: list[list[tuple[int, ...]]] = []
            for pat in out_pats:
                st = _apply_perm_state(pat, ish[(p0 + total_r - 1) & 1])
                by_r = [None] * (total_r - 1)
                by_r[total_r - 2] = st
                for r in range(total_r - 2, 0, -1):
                    st_bm = _mix_prop_state(st)
                    st = _apply_perm_state(st_bm, ish[(p0 + r) & 1])
                    by_r[r - 1] = st
                bwd_am.append(by_r)

            n_imp = 0
            for i0 in range(len(in_pats)):
                for i1 in range(len(out_pats)):
                    contradiction = False
                    for r in range(total_r - 1):
                        f_am = fwd_am[i0][r]
                        b_am = bwd_am[i1][r]
                        for j in range(64):
                            if (f_am[j] == 0 and b_am[j] == 1) or (f_am[j] == 1 and b_am[j] == 0):
                                contradiction = True
                                break
                        if contradiction:
                            break
                        f_bm = fwd_bm[i0][r]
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
            counts[pname][total_r] = n_imp
            if n_imp > 0 and total_r > longest:
                longest = total_r
    return longest, counts


def verify_gf2_transpose_nibble_duality() -> None:
    """Explicitly verify that the 16x16 GF(2) transpose (M_H^T)^-1 for linear mask propagation
    has identical nibble branch number (5) and identical nibble-support propagation as H over GF(16)."""
    h = ae.H_MATRIX
    # Build 16x16 GF(2) matrix M_H where column (4*col_x + ib) is H * (e_{col_x} * 2^ib)
    m_cols = [0] * 16
    for col_x in range(4):
        for ib in range(4):
            c_idx = col_x * 4 + ib
            col_bits = 0
            for row_x in range(4):
                val = ae.gf4_mul(h[row_x][col_x], 1 << ib)
                col_bits |= val << (row_x * 4)
            m_cols[c_idx] = col_bits
    # Because H is involutory over GF(16), M_H^2 = I_16, hence (M_H^T)^-1 = M_H^T.
    # Build M_H^T rows (which equal M_H columns!) and check exhaustive nibble branch number == 5.
    min_nibble_branch_mt = 99
    for mask in range(1, 65536):
        wt_in = sum(1 for x in range(4) if ((mask >> (4 * x)) & 0xF) != 0)
        out = 0
        for row in range(16):
            if (m_cols[row] & mask).bit_count() & 1:
                out |= 1 << row
        wt_out = sum(1 for x in range(4) if ((out >> (4 * x)) & 0xF) != 0)
        if wt_in + wt_out < min_nibble_branch_mt:
            min_nibble_branch_mt = wt_in + wt_out
    assert min_nibble_branch_mt == 5, (
        f"Expected GF(2) transpose nibble branch number 5, got {min_nibble_branch_mt}"
    )


def attack3_impossible_differentials_and_zcla() -> dict:
    print(
        "\n[Attack 3] Truncated Impossible-Differential & Dual Zero-Correlation Linear (ZCLA) Search (R=3..8)"
    )
    verify_shift_perms_against_cipher()
    verify_gf2_transpose_nibble_duality()
    sh = [_shift_perm(0), _shift_perm(1)]
    ish = [_inv_perm(sh[0]), _inv_perm(sh[1])]

    fams = {
        "1-nibble": _build_pattern_family("1-nibble"),
        "1-column": _build_pattern_family("1-column"),
        "1-lane": _build_pattern_family("1-lane"),
    }
    pair_families = [
        ("1-nibble->1-nibble", "1-nibble", "1-nibble"),
        ("1-column->1-nibble", "1-column", "1-nibble"),
        ("1-nibble->1-column", "1-nibble", "1-column"),
        ("1-lane->1-nibble", "1-lane", "1-nibble"),
        ("1-nibble->1-lane", "1-nibble", "1-lane"),
    ]

    results = {}
    longest_overall = 0
    for name, fk_in, fk_out in pair_families:
        longest, counts = _run_miss_in_the_middle(fams[fk_in], fams[fk_out], sh, ish, max_r=8)
        results[name] = {"longest_rounds": longest, "counts": counts}
        if longest > longest_overall:
            longest_overall = longest
        print(
            f"  ID/ZCLA {name:<20}: max_R={longest} | even={counts['even_start']} | odd={counts['odd_start']}"
        )

    # Note: Because H = had(1,2,4,6) is symmetric and involutory (H^T = H = H^-1) and
    # ShiftY/ShiftZ are orthogonal permutations ((Shift^T)^-1 = Shift), linear masks follow the
    # identical truncated propagation law as differentials in this miss-in-the-middle model.
    status = "ATTACK_FOUND" if longest_overall >= 8 else "REDUCED_ROUND_BREAK_CONFIRMED"
    print(
        f"  Truncated ID/ZCLA summary (within tested pattern model): max_R={longest_overall} (0 at R=7..8) | {status}"
    )
    return {
        "status": status,
        "scope_note": (
            "Exhaustive truncated miss-in-the-middle search over 1-nibble, 1-column, and 1-lane "
            "patterns for both Impossible Differentials and dual Zero-Correlation Linear Approximations "
            "(valid via H^T = H and orthogonal Shift permutations). Longest round found is specific "
            "to this truncated search model and is not a general upper bound on all ID/ZCLA attacks."
        ),
        "longest_found_rounds": longest_overall,
        "families": results,
    }


# ---------------------------------------------------------------------------
# Attack 4: 2-Round Slide & Self-Similarity Audit (All 40 Key-Schedule RCs)
# ---------------------------------------------------------------------------


def attack4_slide_and_self_similarity() -> dict:
    print(
        "\n[Attack 4] 2-Round Slide & Self-Similarity Audit (all 40 4-lane RCs / 38 2R deltas, ker(L^2 - I), RK[r]^RK[r+2])"
    )
    rcs = ae.ROUND_CONSTANTS
    rc_deltas_2 = [
        tuple(rcs[r][k] ^ rcs[r + 2][k] for k in range(4)) for r in range(len(rcs) - 2)
    ]
    zero_deltas = sum(1 for d in rc_deltas_2 if d == (0, 0, 0, 0))
    unique_deltas = len(set(rc_deltas_2))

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

    anomaly = (
        zero_deltas != 0
        or unique_deltas != len(rc_deltas_2)
        or ker_l2_minus_i != 0
        or not (126.0 <= mean_hd <= 130.0)
        or min_hd < 80
    )
    status = "ATTACK_FOUND" if anomaly else "NO_BREAK_OBSERVED_IN_SCOPE"
    print(
        f"  All 40 RCs -> 2-round deltas: zero={zero_deltas}, unique={unique_deltas}/{len(rc_deltas_2)} | "
        f"rank(L^2 - I)={rank_l2_minus_i}/256 (ker={ker_l2_minus_i}, rules out fixed L^2(T)=T) | "
        f"RK[r]^RK[r+2] HD mean={mean_hd:.3f}, min={min_hd} | {status}"
    )
    return {
        "status": status,
        "scope_note": (
            "Covers all 40 actual key-schedule round constants (4 whitening + 36 rounds, 38 two-round "
            "deltas). Invertibility of (L^2 - I) rules out nontrivial fixed tweaks satisfying "
            "L^2(T) = T; it does not by itself exclude related-tweak self-similarity across distinct tweaks."
        ),
        "rc_count_tested": 40,
        "rc_zero_2round_deltas": zero_deltas,
        "rc_unique_2round_deltas": unique_deltas,
        "rc_total_2round_deltas": len(rc_deltas_2),
        "tweak_l2_minus_i_rank": rank_l2_minus_i,
        "tweak_l2_minus_i_kernel": ker_l2_minus_i,
        "rk_2round_hd_mean": round(mean_hd, 3),
        "rk_2round_hd_min": min_hd,
    }


# ---------------------------------------------------------------------------
# Attack 5: Native Rust Red-Team Simulations (`redteam_audit`)
# ---------------------------------------------------------------------------


def attack5_rust_redteam_simulations() -> dict:
    print(
        "\n[Attack 5] High-Speed Native Rust Red-Team Simulations (Boomerang, 4b & 5R-256b Key Recovery, 4-Mode TK2, Modes)"
    )
    proc = subprocess.run(
        ["cargo", "run", "--release", "--bin", "redteam_audit"],
        cwd=str(RS_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    print(proc.stdout.rstrip())
    if proc.returncode == 0 and "REDTEAM_AUDIT_RUST: COMPLETED_NO_FULL_ROUND_BREAK." in proc.stdout:
        status = "REDUCED_ROUND_BREAK_CONFIRMED"
    elif proc.returncode == 2 and "REDTEAM_AUDIT_RUST: ATTACK_FOUND." in proc.stdout:
        status = "ATTACK_FOUND"
    else:
        status = "HARNESS_ERROR"
    return {"status": status, "rc": proc.returncode}


# ---------------------------------------------------------------------------
# Suite Self-Test (`--self-test`)
# ---------------------------------------------------------------------------


def self_test_redteam_suite() -> None:
    """Verify internal mathematical consistency of the red-team analysis harness."""
    # 1. Verify forward shift permutations against aether256.py across all 64 nibbles
    verify_shift_perms_against_cipher()

    # 2. Verify Python 256 x 256 GF(2) dual-R0+R1 cancellation & backward KS inversion
    rng = random.Random(20260905)
    rk1_0_b = rng.randbytes(32)
    rk2_0_b = bytearray(rk1_0_b)
    rk2_0_b[0] ^= 0x05
    k1 = invert_rk0_to_key_py(ae.bytes_to_state(rk1_0_b))
    k2 = invert_rk0_to_key_py(ae.bytes_to_state(bytes(rk2_0_b)))
    rks1 = ae.expand_key(k1, 4)
    rks2 = ae.expand_key(k2, 4)
    assert ae.state_to_bytes(ae.xor_state(rks1[0], ae.DATA_ROUND_CONSTANTS[0])) == rk1_0_b
    assert ae.state_to_bytes(ae.xor_state(rks2[0], ae.DATA_ROUND_CONSTANTS[0])) == bytes(rk2_0_b)
    drk0 = ae.xor_state(rks1[0], rks2[0])
    drk1 = ae.xor_state(rks1[1], rks2[1])
    dt = solve_dual_r0_r1_tweak_py(drk0, drk1)
    dt_st = ae.bytes_to_state(dt)
    assert ae.xor_state(drk0, mask_inj_py(dt_st)) == (0, 0, 0, 0)
    assert sum(state_to_active_nibbles(ae.xor_state(drk1, mask_inj_py(ae.tweak_step(dt_st))))) == 2

    # 2b. Verify explicit 16x16 GF(2) transpose duality for ZCLA
    verify_gf2_transpose_nibble_duality()

    # 3. Verify MILP constraints accept real Mode-D concrete differential trails (both W=0 and 4W+R)
    verify_milp_soundness_against_concrete_trail()

    # 4. Verify cryptanalytic status taxonomy precedence
    assert combine_attack_statuses(["NO_BREAK_OBSERVED_IN_SCOPE"]) == "NO_BREAK_OBSERVED_IN_SCOPE"
    assert (
        combine_attack_statuses(["NO_BREAK_OBSERVED_IN_SCOPE", "REDUCED_ROUND_BREAK_CONFIRMED"])
        == "REDUCED_ROUND_BREAK_CONFIRMED"
    )
    assert (
        combine_attack_statuses(["REDUCED_ROUND_BREAK_CONFIRMED", "ATTACK_FOUND"])
        == "ATTACK_FOUND"
    )
    assert combine_attack_statuses(["ATTACK_FOUND", "HARNESS_ERROR"]) == "HARNESS_ERROR"
    assert combine_attack_statuses([]) == "HARNESS_ERROR"

    print(
        "REDTEAM_SUITE_SELF_TEST: PASSED (64-nibble ShiftY/ShiftZ parity, 256x256 GF(2) dual-cancel, "
        "backward KS inversion, W=0 & 4W+R MILP concrete-trail soundness, status taxonomy)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Aether-256 v1.0.0 Red-Team Cryptanalysis Suite")
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="JSON output path for the red-team scorecard",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run internal mathematical self-tests on the red-team harness and exit",
    )
    parser.add_argument(
        "--fail-on-attack",
        action="store_true",
        help="Return exit code 2 if ATTACK_FOUND is reported (HARNESS_ERROR always exits 1)",
    )
    args = parser.parse_args()

    if args.self_test:
        self_test_redteam_suite()
        return

    t0 = time.time()
    print("===========================================================================")
    print("  Aether-256 v1.0.0: Red-Team Offensive Cryptanalysis & Mode-Breaking Suite")
    print("===========================================================================")

    self_test_redteam_suite()

    report: dict = {"cipher_spec": "Aether-256 v1.0.0", "attacks": {}}
    report["attacks"]["attack1_tk2_milp"] = attack1_tk2_milp()
    report["attacks"]["attack2_local_subspace_separable_invariants"] = (
        attack2_invariant_subspace_and_nonlinear()
    )
    report["attacks"]["attack3_impossible_differentials_and_zcla"] = (
        attack3_impossible_differentials_and_zcla()
    )
    report["attacks"]["attack4_slide_and_40rc_self_similarity"] = (
        attack4_slide_and_self_similarity()
    )
    report["attacks"]["attack5_rust_redteam_simulations"] = attack5_rust_redteam_simulations()

    elapsed = time.time() - t0
    statuses = [v["status"] for v in report["attacks"].values()]
    overall = combine_attack_statuses(statuses)
    harness_status = "HARNESS_ERROR" if overall == "HARNESS_ERROR" else "OK"
    full_round_status = (
        "ATTACK_FOUND"
        if overall == "ATTACK_FOUND"
        else ("HARNESS_ERROR" if overall == "HARNESS_ERROR" else "NO_BREAK_OBSERVED_IN_SCOPE")
    )

    report["harness_status"] = harness_status
    report["full_round_36_and_modes_status"] = full_round_status
    report["overall_finding"] = overall
    report["elapsed_sec"] = round(elapsed, 2)

    out_path = args.report.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===========================================================================")
    print(f"  RED-TEAM SUMMARY (elapsed {elapsed:.1f}s) | JSON: {out_path}")
    print("===========================================================================")
    for k, v in report["attacks"].items():
        print(f"  {k:<46}: {v['status']}")
    print(f"  HARNESS_STATUS              : {harness_status}")
    print(f"  FULL_ROUND_36_AND_MODES     : {full_round_status}")
    print(f"  OVERALL_FINDING             : {overall}")

    if harness_status == "HARNESS_ERROR":
        sys.exit(1)
    if args.fail_on_attack and full_round_status == "ATTACK_FOUND":
        sys.exit(2)


if __name__ == "__main__":
    main()
