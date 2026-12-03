"""MILP truncated-differential analysis for Aether-256 v0.5.

Evaluates Fixed-Tweak (SK) and partial-state Chosen-Tweak (TK1) active S-box
and differential trail-weight lower bounds using scipy.optimize.milp (HiGHS)
with mip_rel_gap=0.0, solver metadata logging, variable elimination on
un-tweaked lanes, sound sub-additive window cuts (parity-aware 2-state DP for
exact encryption-aligned bounds and parity-agnostic comparison), and 1-nibble
LFSR tap support for the `half_p64_lfsr` tweak schedule.
"""

import math
import time
import numpy as np
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def idx(x: int, y: int, z: int) -> int:
    """Map 3D nibble coordinates (x, y, z) in {0..3}^3 to index 0..63."""
    return 16 * x + 4 * y + z


def coords(j: int) -> tuple[int, int, int]:
    """Map linear nibble index 0..63 to (x, y, z)."""
    return (j >> 4) & 3, (j >> 2) & 3, j & 3


def inv_shift_y_idx(j: int) -> int:
    x, y, z = coords(j)
    return idx(x, (y - x) & 3, z)


def inv_shift_z_idx(j: int) -> int:
    x, y, z = coords(j)
    return idx(x, y, (z - x) & 3)


def inv_shift_r(r: int, j: int, start_parity: int = 0) -> int:
    """Inverse of round-r Shift permutation at nibble position j."""
    return inv_shift_y_idx(j) if ((r + start_parity) & 1) == 0 else inv_shift_z_idx(j)


def build_v03_tweak_perm() -> list[int]:
    """Build v0.3 `half_p64_lfsr` 64-cycle nibble permutation P_T."""
    x_map = (2, 3, 1, 0)
    c_off = (1, 2, 3, 5)
    perm = [0] * 64
    for j in range(64):
        x = (j >> 4) & 3
        u = j & 15
        perm[j] = (x_map[x] << 4) | ((7 * u + c_off[x]) & 15)
    assert len(set(perm)) == 64
    return perm


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for src, dst in enumerate(perm):
        inv[dst] = src
    return inv


def solve_milp(
    rounds: int,
    mode: str,
    perm: list[int] | None = None,
    injected_lanes: tuple[int, ...] = (0, 1, 2, 3),
    tweak_tap: tuple[int, int] | None = None,
    start_parity: int = 0,
    window_lbs: dict[tuple[int, int], int] | None = None,
    time_limit: float = 25.0,
) -> dict:
    """Solve exact truncated-differential MILP for `rounds` rounds (mip_rel_gap=0.0)."""
    assert rounds >= 1

    if mode == "SK":
        inj_list: list[int] = []
    elif mode == "TK1":
        inj_list = sorted(
            idx(x, y, z)
            for x in injected_lanes
            for y in range(4)
            for z in range(4)
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    inj_pos = {j: k for k, j in enumerate(inj_list)}
    n_inj = len(inj_list)

    n_x = rounds * 64
    n_y = (rounds - 1) * n_inj
    n_d = (rounds - 1) * 16
    if mode == "SK":
        n_t = 0
        n_t_tap = 0
    elif tweak_tap is None:
        n_t = 64
        n_t_tap = 0
    else:
        n_t = 64
        n_t_tap = rounds - 1

    n_vars = n_x + n_y + n_d + n_t + n_t_tap

    def var_x(r: int, j: int) -> int:
        return r * 64 + j

    def var_mix_out(r: int, j: int) -> int:
        pos = inj_pos.get(j)
        if pos is not None:
            return n_x + r * n_inj + pos
        return var_x(r + 1, j)

    def var_d(r: int, c: int) -> int:
        return n_x + n_y + r * 16 + c

    def var_t0(i: int) -> int:
        return n_x + n_y + n_d + i

    def var_t_tap(r: int) -> int:
        # r in 1..rounds-1
        return n_x + n_y + n_d + n_t + (r - 1)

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

    # MDS branch-number = 5 constraints for r = 0..rounds-2
    for r in range(rounds - 1):
        for yy in range(4):
            for zz in range(4):
                c = 4 * yy + zz
                d_col = var_d(r, c)
                sum_terms: list[tuple[int, float]] = [(d_col, -5.0)]
                for m in range(4):
                    jm = idx(m, yy, zz)
                    in_var = var_x(r, inv_shift_r(r, jm, start_parity))
                    out_var = var_mix_out(r, jm)
                    sum_terms.append((in_var, 1.0))
                    sum_terms.append((out_var, 1.0))
                    add_row([(in_var, 1.0), (d_col, -1.0)], -np.inf, 0.0)
                    add_row([(out_var, 1.0), (d_col, -1.0)], -np.inf, 0.0)
                add_row(sum_terms, 0.0, np.inf)

    if mode == "SK":
        add_row([(var_x(0, j), 1.0) for j in range(64)], 1.0, np.inf)
    else:
        assert perm is not None
        inv_p = invert_perm(perm)

        # Build round tweak variable aliases: t_vars[r][j] is variable index for T^(r)[j]
        t_vars: list[list[int]] = [[var_t0(j) for j in range(64)]]
        for r in range(1, rounds):
            prev_t = t_vars[r - 1]
            cur_t = [prev_t[inv_p[j]] for j in range(64)]
            if tweak_tap is not None:
                dst, src = tweak_tap
                pre_dst = cur_t[dst]
                post_dst = var_t_tap(r)
                t_src = cur_t[src]
                # Truncated XOR: post_dst = pre_dst XOR t_src
                add_row([(pre_dst, 1.0), (t_src, 1.0), (post_dst, -1.0)], 0.0, np.inf)
                add_row([(pre_dst, 1.0), (t_src, -1.0), (post_dst, 1.0)], 0.0, np.inf)
                add_row([(pre_dst, -1.0), (t_src, 1.0), (post_dst, 1.0)], 0.0, np.inf)
                cur_t[dst] = post_dst
            t_vars.append(cur_t)

        for r in range(rounds - 1):
            t_round = t_vars[r + 1]
            for j in inj_list:
                yv = var_mix_out(r, j)
                tv = t_round[j]
                xv = var_x(r + 1, j)
                add_row([(yv, 1.0), (tv, 1.0), (xv, -1.0)], 0.0, np.inf)
                add_row([(yv, 1.0), (tv, -1.0), (xv, 1.0)], 0.0, np.inf)
                add_row([(yv, -1.0), (tv, 1.0), (xv, 1.0)], 0.0, np.inf)

        nt_terms = [(var_x(0, j), 1.0) for j in range(64)] + [
            (var_t0(i), 1.0) for i in range(64)
        ]
        add_row(nt_terms, 1.0, np.inf)

    if window_lbs:
        for (wk, wpar), wlb in window_lbs.items():
            if wlb <= 0 or wk >= rounds:
                continue
            for r0 in range(rounds - wk + 1):
                if ((r0 + start_parity) & 1) == wpar:
                    w_terms = [
                        (var_x(rr, j), 1.0)
                        for rr in range(r0, r0 + wk)
                        for j in range(64)
                    ]
                    add_row(w_terms, float(wlb), np.inf)

    A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    constraints = LinearConstraint(A, lbs, ubs)
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:n_x] = 1.0
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))

    t0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    obj_val = None
    dual_lb = None
    profile = None
    tweak_wt = None

    if res.x is not None:
        x_sol = np.rint(res.x[:n_x]).astype(int)
        obj_val = int(x_sol.sum())
        profile = [int(x_sol[r * 64 : (r + 1) * 64].sum()) for r in range(rounds)]
        if mode == "TK1":
            t_sol = np.rint(res.x[n_x + n_y + n_d : n_x + n_y + n_d + 64]).astype(int)
            tweak_wt = int(t_sol.sum())

    mip_db = getattr(res, "mip_dual_bound", None)
    if mip_db is not None and not math.isnan(mip_db) and not math.isinf(mip_db):
        dual_lb = int(math.ceil(mip_db - 1e-6))

    mip_gap = (
        (obj_val - dual_lb)
        if (obj_val is not None and dual_lb is not None)
        else None
    )

    return {
        "rounds": rounds,
        "parity": start_parity,
        "mode": mode,
        "status": int(res.status),
        "optimal": bool(res.success),
        "incumbent": obj_val,
        "dual_lb": dual_lb,
        "mip_gap": mip_gap,
        "time_s": elapsed,
        "profile": profile,
        "tweak_wt": tweak_wt,
    }


def format_row(label: str, r_dict: dict) -> str:
    opt_tag = "OPT" if r_dict["optimal"] else f"TIMELIM(st={r_dict['status']})"
    inc = r_dict["incumbent"]
    dlb = r_dict["dual_lb"]
    gap = r_dict["mip_gap"]
    tw = f" tw0={r_dict['tweak_wt']}" if r_dict["tweak_wt"] is not None else ""
    return (
        f"{label:15s} R={r_dict['rounds']:2d} p={r_dict['parity']} | {opt_tag:14s} | "
        f"inc={str(inc):>4s} dual_lb={str(dlb):>4s} gap={str(gap):>3s} | "
        f"{r_dict['time_s']:5.2f}s{tw} | prof={r_dict['profile']}"
    )


def subadditive_lb(target_r: int, bounds_by_k: dict[int, int]) -> tuple[int, str]:
    """Compute best parity-agnostic proven sub-additive lower bound for `target_r` via DP."""
    dp = [0] * (target_r + 1)
    choice = [0] * (target_r + 1)
    for r in range(1, target_r + 1):
        best = 0
        best_k = 0
        for k, val in bounds_by_k.items():
            if k <= r:
                cand = dp[r - k] + val
                if cand > best:
                    best = cand
                    best_k = k
        dp[r] = best
        choice[r] = best_k
    parts: list[int] = []
    cur = target_r
    while cur > 0 and choice[cur] > 0:
        parts.append(choice[cur])
        cur -= choice[cur]
    return dp[target_r], "+".join(str(p) for p in parts)


def subadditive_lb_parity(
    target_r: int,
    bounds_by_kp: dict[tuple[int, int], int],
    start_parity: int = 0,
) -> tuple[int, str]:
    """Compute best parity-aware proven sub-additive lower bound via 2-state DP."""
    dp = [[0, 0] for _ in range(target_r + 1)]
    choice = [[0, 0] for _ in range(target_r + 1)]
    for rem in range(1, target_r + 1):
        for par in (0, 1):
            best = dp[rem - 1][(par + 1) & 1]
            best_k = -1
            for (k, p), val in bounds_by_kp.items():
                if p == par and k <= rem and val > 0:
                    cand = val + dp[rem - k][(par + k) & 1]
                    if cand > best:
                        best = cand
                        best_k = k
            dp[rem][par] = best
            choice[rem][par] = best_k

    parts: list[str] = []
    rem = target_r
    par = start_parity & 1
    while rem > 0:
        k = choice[rem][par]
        if k <= 0:
            rem -= 1
            par ^= 1
        else:
            parts.append(f"{k}(p{par})")
            rem -= k
            par = (par + k) & 1
    return dp[target_r][start_parity & 1], "+".join(parts)


def main() -> None:
    print(f"=== Aether-256 v0.5 MILP Analysis (SciPy {scipy.__version__}, HiGHS, mip_rel_gap=0.0) ===")
    print()

    print("[1] Fixed-Tweak (SK) reference bounds")
    sk_lbs: dict[int, int] = {}
    for r in [4, 6, 8]:
        res = solve_milp(r, "SK", time_limit=20.0)
        print(format_row("SK", res))
        if res["dual_lb"] is not None:
            sk_lbs[r] = res["dual_lb"]
    sk_kp = {(k, p): v for k, v in sk_lbs.items() for p in (0, 1)}
    sk36, sk36_desc = subadditive_lb_parity(36, sk_kp, start_parity=0)
    print(
        f"SK R=36 parity-aware bound: >= {sk36} active S-boxes ({sk36_desc}), "
        f"trail weight >= {2 * sk36}"
    )
    print()

    perm_v03 = build_v03_tweak_perm()
    configs = [
        ("p64_m7_tap05", (0, 5)),
        ("p64_m7_tap60", (0, 60)),
    ]

    for label, tap in configs:
        print(f"[2] TK1 incremental bounds for {label} (injected_lanes=(0, 1), tap={tap})")
        w_lbs: dict[tuple[int, int], int] = {}
        min_lbs: dict[int, int] = {}
        for r in [3, 4, 5, 6, 8]:
            tl = 25.0 if r <= 6 else 30.0
            par_lbs: list[int] = []
            for par in (0, 1):
                res = solve_milp(
                    r,
                    "TK1",
                    perm=perm_v03,
                    injected_lanes=(0, 1),
                    tweak_tap=tap,
                    start_parity=par,
                    window_lbs=w_lbs,
                    time_limit=tl,
                )
                print(format_row(label, res))
                if res["dual_lb"] is not None:
                    w_lbs[(r, par)] = res["dual_lb"]
                    par_lbs.append(res["dual_lb"])
            if len(par_lbs) == 2:
                min_lbs[r] = min(par_lbs)
        b36_any, d36_any = subadditive_lb(36, min_lbs)
        b36_par, d36_par = subadditive_lb_parity(36, w_lbs, start_parity=0)
        print(
            f"TK1 R=36 parity-agnostic bound ({label}): "
            f">= {b36_any} active S-boxes ({d36_any}), differential trail weight >= {2 * b36_any}"
        )
        print(
            f"TK1 R=36 parity-aware bound    ({label}, start_p=0): "
            f">= {b36_par} active S-boxes ({d36_par}), differential trail weight >= {2 * b36_par}"
        )
        print()


if __name__ == "__main__":
    main()
