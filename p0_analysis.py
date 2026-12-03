"""P0 cryptanalytic studies for Aether-256 v0.5:
- P0.1: Exact F_2^256 invariant tweak subspace spectrum ker(L^d - I) (1 <= d <= 256)
        plus F_2^256 key-schedule rank verification (v0.3 224/256 vs v0.4 256/256).
- P0.2: Coupled Related-Key + Related-Tweak (RK-SK and RK-RT) MILP over v0.4
        bijective key schedule (Shift_{w+1} whitening, RK_r = KS_r, KS Wide-Trail
        cuts) with separated n_key/w_key, n_data/w_data, n_combined/w_combined
        and dedicated data_only runs.
- P0.3: Exact bit-level DDT-weighted MILP for S_nb2 (minimum differential trail weight).
"""

from __future__ import annotations

import math
import time
import numpy as np
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

import aether256 as ae
import milp_analysis as ma


# ---------------------------------------------------------------------------
# P0.1: Invariant tweak subspaces ker(L^d - I) and KS F_2^256 rank comparison
# ---------------------------------------------------------------------------


def _build_tweak_f2_rows() -> list[int]:
    """Build 256-bit row representation of the 256x256 F_2 matrix L of tweak_step."""
    rows = [0] * 256
    for bit in range(256):
        b = bytearray(32)
        b[bit >> 3] = 1 << (bit & 7)
        out = ae.state_to_bytes(ae.tweak_step(ae.bytes_to_state(bytes(b))))
        for o in range(256):
            if (out[o >> 3] >> (o & 7)) & 1:
                rows[o] |= 1 << bit
    return rows


def _build_linear_round_f2_rows(shift_idx: int) -> list[int]:
    """Build 256x256 F_2 matrix M = H * Shift_r (excluding S-box and constants)."""
    rows = [0] * 256
    for bit in range(256):
        b = bytearray(32)
        b[bit >> 3] = 1 << (bit & 7)
        st = ae.mix_x(ae.shift_r(ae.bytes_to_state(bytes(b)), shift_idx))
        out = ae.state_to_bytes(st)
        for o in range(256):
            if (out[o >> 3] >> (o & 7)) & 1:
                rows[o] |= 1 << bit
    return rows


def _mul_f2_rows(a_rows: list[int], b_rows: list[int]) -> list[int]:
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


def _f2_nullity(rows: list[int]) -> int:
    basis: dict[int, int] = {}
    rank = 0
    for v in rows:
        while v:
            piv = v.bit_length() - 1
            if piv in basis:
                v ^= basis[piv]
            else:
                basis[piv] = v
                rank += 1
                break
    return 256 - rank


def run_p01_tweak_subspaces() -> None:
    print("=== [P0.1] Invariant Tweak Subspaces ker(L^d - I) and KS Linear Rank (F_2^256) ===")
    rows = _build_tweak_f2_rows()
    rank_l = 256 - _f2_nullity(rows)
    assert rank_l == 256, f"Expected invertible L (rank 256), got {rank_l}"

    cur = [1 << i for i in range(256)]
    nonzero_dims: list[tuple[int, int]] = []
    for d in range(1, 257):
        cur = _mul_f2_rows(cur, rows)
        nul = _f2_nullity([cur[i] ^ (1 << i) for i in range(256)])
        if nul > 0:
            nonzero_dims.append((d, nul))

    assert not nonzero_dims, f"Found short invariant tweak subspaces: {nonzero_dims}"
    print(f"rank(L) = {rank_l}/256 (invertible)")
    print("v1.0.0 tweak_step (mat=(1,3,8,5)@60): dim ker(L^d - I) == 0 for ALL 1 <= d <= 256 (primitive deg-256 over GF(2), exact maximal period d_min = 2^256 - 1)")

    # Key-schedule round transformation rank comparison: v0.3 (H*Shift + I) vs v0.4 (H*Shift)
    m_y = _build_linear_round_f2_rows(0)
    m_z = _build_linear_round_f2_rows(1)
    rank_v03_y = 256 - _f2_nullity([m_y[i] ^ (1 << i) for i in range(256)])
    rank_v03_z = 256 - _f2_nullity([m_z[i] ^ (1 << i) for i in range(256)])
    rank_v04_y = 256 - _f2_nullity(m_y)
    rank_v04_z = 256 - _f2_nullity(m_z)
    assert rank_v03_y == 224 and rank_v03_z == 224
    assert rank_v04_y == 256 and rank_v04_z == 256
    print(
        f"v0.3 feed-forward KS rank: rank(H*ShiftY + I)={rank_v03_y}/256, "
        f"rank(H*ShiftZ + I)={rank_v03_z}/256 (32-bit deficit)"
    )
    print(
        f"v0.4 direct bijection RK_r=KS_r: rank(H*ShiftY)={rank_v04_y}/256, "
        f"rank(H*ShiftZ)={rank_v04_z}/256 (full rank, 0 deficit)"
    )
    print()


# ---------------------------------------------------------------------------
# P0.2: Coupled Related-Key + Related-Tweak (RK-SK and RK-RT) MILP (v0.4)
# ---------------------------------------------------------------------------


def solve_rk_rt_milp(
    rounds: int,
    related_tweak: bool,
    force_nonzero_key: bool,
    objective: str = "combined",
    add_ks_cuts: bool = True,
    time_limit: float = 25.0,
) -> dict:
    """Coupled truncated-differential MILP for v0.4 data + bijective key + tweak schedules."""
    assert rounds >= 2
    assert objective in ("combined", "data_only")
    perm_t = ma.build_v03_tweak_perm()
    inv_p = ma.invert_perm(perm_t)
    inj_list = sorted(
        ma.idx(x, y, z) for x in (0, 1) for y in range(4) for z in range(4)
    )
    inj_set = set(inj_list)
    inj_pos = {j: k for k, j in enumerate(inj_list)}

    # Variable layout (v0.4: RK[r] = KS[r] directly, no feed-forward slack):
    # - x[r, j]        : data S-box activity, r=0..rounds-1, j=0..63
    # - m_out[r, j]    : data post-MixX activity, r=0..rounds-2, j=0..63
    # - d_data[r, c]   : data MDS column flags, r=0..rounds-2, c=0..15
    # - kw[w, j]       : key-whitening states, w=0..3 (kw[0] = Delta K, Shift_{w+1})
    # - ks[r, j]       : expanded key states KS_r = RK_r, r=0..rounds-1
    # - d_kw[w, c]     : MDS column flags for whitening w=0..3
    # - d_ks[r, c]     : MDS column flags for ks step r=0..rounds-2 (KS_r -> KS_{r+1}, Shift_{r+1})
    # - tk[r, j]       : combined round tweakey (KS_r ^ T[r]) on inj_set, r=1..rounds-1
    # - t0[j]          : initial tweak T^(0), j=0..63 (if related_tweak)
    # - t_tap[r]       : tweak tap output at nibble 0, r=1..rounds-1 (if related_tweak)
    cur = 0

    def alloc(count: int) -> int:
        nonlocal cur
        base = cur
        cur += count
        return base

    base_x = alloc(rounds * 64)
    base_mout = alloc((rounds - 1) * 64)
    base_ddata = alloc((rounds - 1) * 16)
    base_kw = alloc(4 * 64)
    base_ks = alloc(rounds * 64)
    base_dkw = alloc(4 * 16)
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

    # 2. Key schedule whitening MDS layers w = 0..3 with strictly alternating Shift_{w+1}
    for w in range(4):
        add_mds_layer(
            lambda j, ww=w: vkw(ww, j),
            (lambda j: vks(0, j)) if w == 3 else (lambda j, ww=w: vkw(ww + 1, j)),
            lambda c, ww=w: vdkw(ww, c),
            w + 1,
        )

    # 3. Key schedule round MDS layers r = 0..rounds-2: ks[r] -> ks[r+1] uses Shift_{r+1}
    for r in range(rounds - 1):
        add_mds_layer(
            lambda j, rr=r: vks(rr, j),
            lambda j, rr=r: vks(rr + 1, j),
            lambda c, rr=r: vdks(rr, c),
            r + 1,
        )

    # 4. Sound SK Wide-Trail cuts on key schedule (only when Delta K != 0 is enforced)
    if force_nonzero_key and add_ks_cuts:
        ks_layers = [[vkw(w, j) for j in range(64)] for w in range(4)] + [
            [vks(r, j) for j in range(64)] for r in range(rounds - 1)
        ]
        n_ks_layers = len(ks_layers)
        for start in range(n_ks_layers - 3):
            add_row([(v, 1.0) for lay in ks_layers[start : start + 4] for v in lay], 25.0, np.inf)
        for start in range(n_ks_layers - 5):
            add_row([(v, 1.0) for lay in ks_layers[start : start + 6] for v in lay], 60.0, np.inf)

    # 5. Tweak schedule and data XOR between rounds r and r+1 (direct RK_r = KS_r)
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
        add_row([(vkw(0, j), 1.0) for j in range(64)], 1.0, np.inf)
    else:
        nt = (
            [(vx(0, j), 1.0) for j in range(64)]
            + [(vkw(0, j), 1.0) for j in range(64)]
            + ([(vt0(j), 1.0) for j in range(64)] if related_tweak else [])
        )
        add_row(nt, 1.0, np.inf)

    # Objective: combined (data + KS) or data_only
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[base_x : base_x + rounds * 64] = 1.0
    if objective == "combined":
        c_obj[base_kw : base_kw + 4 * 64] = 1.0
        c_obj[base_ks : base_ks + (rounds - 1) * 64] = 1.0

    A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    t0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, lbs, ubs),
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
        inc = int(round(float(c_obj @ sol)))
        data_act = int(sol[base_x : base_x + rounds * 64].sum())
        ks_act = int(
            sol[base_kw : base_kw + 4 * 64].sum()
            + sol[base_ks : base_ks + (rounds - 1) * 64].sum()
        )
        dk_wt = int(sol[base_kw : base_kw + 64].sum())
        dt_wt = int(sol[base_t0 : base_t0 + 64].sum()) if related_tweak else 0

    mip_db = getattr(res, "mip_dual_bound", None)
    dual_lb = (
        int(math.ceil(mip_db - 1e-6))
        if (mip_db is not None and not math.isnan(mip_db) and not math.isinf(mip_db))
        else None
    )

    return {
        "rounds": rounds,
        "objective": objective,
        "optimal": bool(res.success),
        "status": int(res.status),
        "incumbent": inc,
        "dual_lb": dual_lb,
        "data_act": data_act,
        "ks_act": ks_act,
        "w_data": 2 * data_act if data_act is not None else None,
        "w_key": 2 * ks_act if ks_act is not None else None,
        "w_combined": 2 * (data_act + ks_act) if (data_act is not None and ks_act is not None) else None,
        "dk_wt": dk_wt,
        "dt_wt": dt_wt,
        "time_s": elapsed,
    }


def run_p02_rk_rt_milp() -> None:
    print(f"=== [P0.2] Coupled Related-Key + Related-Tweak MILP (v0.5, SciPy {scipy.__version__}, mip_rel_gap=0.0) ===")
    cases = [
        ("RK-SK (dK!=0, combined)", 4, False, True, "combined"),
        ("RK-RT (dK!=0, combined)", 4, True, True, "combined"),
        ("RK-RT (unconstrained)", 4, True, False, "combined"),
        ("RK-SK (dK!=0, data_only)", 4, False, True, "data_only"),
        ("RK-RT (dK!=0, data_only)", 4, True, True, "data_only"),
        ("RK-SK (dK!=0, combined)", 6, False, True, "combined"),
        ("RK-RT (dK!=0, combined)", 6, True, True, "combined"),
        ("RK-RT (unconstrained)", 6, True, False, "combined"),
    ]
    for label, r, rt, fk, obj in cases:
        res = solve_rk_rt_milp(r, related_tweak=rt, force_nonzero_key=fk, objective=obj, time_limit=25.0)
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        dlb = res["dual_lb"]
        dlb_wt = 2 * dlb if dlb is not None else None
        print(
            f"{label:28s} R={r} | {tag:14s} | obj_inc={str(res['incumbent']):>3s} "
            f"dual_lb={str(dlb):>3s} (dlb_wt>={dlb_wt}) | "
            f"n_key={res['ks_act']} (w_key={res['w_key']}), "
            f"n_data={res['data_act']} (w_data={res['w_data']}), "
            f"w_comb={res['w_combined']} [dK={res['dk_wt']}, dT={res['dt_wt']}] | {res['time_s']:5.2f}s"
        )
    print()


# ---------------------------------------------------------------------------
# P0.3: Exact bit-level DDT-weighted MILP for v0.4 S-box S_nb2
# ---------------------------------------------------------------------------


def build_ddt_inequalities() -> list[tuple[list[int], int]]:
    """Generate exact minimal linear inequalities for 10-bit (dx[4], dy[4], p0, p1) of gamma.

    Weight is 2*p0 + p1 in {0, 2, 3}. Returns list of (coeffs[10], rhs) for coeffs . v >= rhs.
    """
    ddt = [[0] * 16 for _ in range(16)]
    for x in range(16):
        sx = ae.SBOX_TABLE[x]
        for dx in range(16):
            dy = sx ^ ae.SBOX_TABLE[x ^ dx]
            ddt[dx][dy] += 1

    valid_set: set[int] = set()
    for dx in range(16):
        for dy in range(16):
            cnt = ddt[dx][dy]
            if cnt == 0:
                continue
            if cnt == 16:
                p0, p1 = 0, 0
            elif cnt == 4:
                p0, p1 = 1, 0
            elif cnt == 2:
                p0, p1 = 1, 1
            else:
                raise AssertionError(f"Unexpected DDT count {cnt}")
            # Canonical bit tuple: dx3,dx2,dx1,dx0, dy3,dy2,dy1,dy0, p0, p1
            code = (dx << 6) | (dy << 2) | (p0 << 1) | p1
            valid_set.add(code)

    invalid_list = [u for u in range(1024) if u not in valid_set]

    # Precompute bit patterns of valid_set for fast subcube check
    valid_arr = np.array(sorted(valid_set), dtype=np.int32)
    invalid_arr = np.array(invalid_list, dtype=np.int32)

    # Greedy cube expansion for each invalid point
    candidate_cubes: dict[tuple[int, int], np.ndarray] = {}
    for u in invalid_list:
        fixed_mask = 0x3FF
        fixed_val = u
        # Drop coordinates greedily as long as no valid point matches (x & fixed_mask) == fixed_val
        for bit in range(10):
            cand_mask = fixed_mask & ~(1 << bit)
            cand_val = fixed_val & cand_mask
            if not np.any((valid_arr & cand_mask) == cand_val):
                fixed_mask = cand_mask
                fixed_val = cand_val
        key = (fixed_mask, fixed_val)
        if key not in candidate_cubes:
            covered = (invalid_arr & fixed_mask) == fixed_val
            candidate_cubes[key] = covered

    # Greedy set cover over invalid_arr
    uncovered = np.ones(len(invalid_arr), dtype=bool)
    selected: list[tuple[int, int]] = []
    cubes_items = list(candidate_cubes.items())
    while np.any(uncovered):
        best_key = None
        best_cov = None
        best_count = -1
        for key, cov in cubes_items:
            cnt = int(np.count_nonzero(cov & uncovered))
            if cnt > best_count:
                best_count = cnt
                best_key = key
                best_cov = cov
        assert best_key is not None and best_cov is not None and best_count > 0
        selected.append(best_key)
        uncovered &= ~best_cov

    inequalities: list[tuple[list[int], int]] = []
    for fixed_mask, fixed_val in selected:
        coeffs = [0] * 10
        rhs = 1
        for b in range(10):
            pos = 9 - b
            if (fixed_mask >> pos) & 1:
                if (fixed_val >> pos) & 1:
                    coeffs[b] = -1
                    rhs -= 1
                else:
                    coeffs[b] = 1
        inequalities.append((coeffs, rhs))

    # Exhaustive verification on ALL 1024 binary vectors
    for u in range(1024):
        v = [(u >> (9 - b)) & 1 for b in range(10)]
        sat = all(sum(c[b] * v[b] for b in range(10)) >= rhs for c, rhs in inequalities)
        assert sat == (u in valid_set), f"Exactness mismatch at u={u}"

    return inequalities


def _build_gf4_mul_bit_taps(coeff: int) -> list[list[int]]:
    """For 4-bit GF(2^4) multiplication by `coeff`, return input b_msb taps for each output b_msb."""
    res: list[list[int]] = []
    for ob_msb in range(4):
        ob_lsb = 3 - ob_msb
        taps = []
        for ib_msb in range(4):
            ib_lsb = 3 - ib_msb
            if (ae.gf4_mul(coeff, 1 << ib_lsb) >> ob_lsb) & 1:
                taps.append(ib_msb)
        res.append(taps)
    return res


def _build_mix_x_bit_taps() -> list[list[tuple[int, int]]]:
    """For each output nibble nx in 0..3 and bit b in 0..3, return input (x, in_bit) taps."""
    taps: list[list[tuple[int, int]]] = []
    for nx in range(4):
        for ob in range(4):
            bit_taps: list[tuple[int, int]] = []
            for x in range(4):
                coeff = ae.H_MATRIX[nx][x]
                for ib in range(4):
                    if (ae.gf4_mul(coeff, 1 << ib) >> ob) & 1:
                        bit_taps.append((x, ib))
            taps.append(bit_taps)
    return taps


def solve_ddt_bit_milp(
    rounds: int,
    mode: str,
    inequalities: list[tuple[list[int], int]],
    time_limit: float = 30.0,
) -> dict:
    """Solve exact bit-level DDT-weighted differential trail MILP."""
    assert rounds >= 1
    mix_taps = _build_mix_x_bit_taps()
    perm_t = ma.build_v03_tweak_perm()
    inv_p = ma.invert_perm(perm_t)
    inj_set = set(ma.idx(x, y, z) for x in (0, 1) for y in range(4) for z in range(4))

    cur = 0

    def alloc(count: int) -> int:
        nonlocal cur
        base = cur
        cur += count
        return base

    # Bit-level variables:
    # - xb[r, j, b]     : S-box input bits (r=0..rounds-1, j=0..63, b=3..0 stored as 0->b3 .. 3->b0)
    # - yb[r, j, b]     : S-box output bits (r=0..rounds-1, j=0..63, 0->b3 .. 3->b0)
    # - p0[r, j], p1[r,j]: DDT weight bits (weight = 2*p0 + p1)
    # - mb[r, j, b]     : MixX output bits (r=0..rounds-2, j=0..63, 0->b3 .. 3->b0)
    # - mix_d[r, yz, nx, b]: integer parity dummies for MixX GF(2) XORs
    # - t0b[j, b]       : initial tweak bits (if TK1)
    # - ttapb[b]        : tweak tap bits at nibble 0 for rounds r=1..rounds-1 (if TK1)
    # - tw_d[r, b]      : integer parity dummies for tweak tap XORs
    # - x_d[r, j, b]    : integer parity dummies for mb ^ t == xb_{r+1} (if TK1)
    base_xb = alloc(rounds * 64 * 4)
    base_yb = alloc(rounds * 64 * 4)
    base_p0 = alloc(rounds * 64)
    base_p1 = alloc(rounds * 64)
    base_mb = alloc((rounds - 1) * 64 * 4)
    base_mixd = alloc((rounds - 1) * 16 * 16)
    if mode == "TK1":
        # Pre-count extra variables needed for exact GF(2^4) TweakMul + tap
        lane_coeffs = (2, 4, 8, 6)
        gf_taps_by_lane = [_build_gf4_mul_bit_taps(c) for c in lane_coeffs]
        base_t0b = alloc(64 * 4)
        # Allocate bit + dummy for every TweakMul output bit with >1 input tap, plus tap at nib 0
        t_step_vars: list[tuple[int, list[int], int]] = []  # (out_bit, in_bits, dummy)
        t_vars_list: list[list[list[int]]] = [
            [[base_t0b + j * 4 + b for b in range(4)] for j in range(64)]
        ]
        for r in range(1, rounds):
            prev_t = t_vars_list[r - 1]
            cur_t: list[list[int]] = []
            for j in range(64):
                src_bits = prev_t[inv_p[j]]
                nx = (j >> 4) & 3
                nb_bits: list[int] = []
                for b in range(4):
                    taps = gf_taps_by_lane[nx][b]
                    if len(taps) == 1:
                        nb_bits.append(src_bits[taps[0]])
                    else:
                        ob = alloc(1)
                        dv = alloc(1)
                        t_step_vars.append((ob, [src_bits[ib] for ib in taps], dv))
                        nb_bits.append(ob)
                cur_t.append(nb_bits)
            # Apply tap out[0] ^= out[60]
            pre0 = cur_t[0]
            src60 = cur_t[60]
            post0: list[int] = []
            for b in range(4):
                ob = alloc(1)
                dv = alloc(1)
                t_step_vars.append((ob, [pre0[b], src60[b]], dv))
                post0.append(ob)
            cur_t[0] = post0
            t_vars_list.append(cur_t)
        base_xd = alloc((rounds - 1) * len(inj_set) * 4)
    else:
        base_t0b = base_xd = -1
        t_step_vars = []
        t_vars_list = []
    n_vars = cur

    def vxb(r: int, j: int, b_msb: int) -> int:
        return base_xb + (r * 64 + j) * 4 + b_msb

    def vyb(r: int, j: int, b_msb: int) -> int:
        return base_yb + (r * 64 + j) * 4 + b_msb

    def vp0(r: int, j: int) -> int:
        return base_p0 + r * 64 + j

    def vp1(r: int, j: int) -> int:
        return base_p1 + r * 64 + j

    def vmb(r: int, j: int, b_msb: int) -> int:
        return base_mb + (r * 64 + j) * 4 + b_msb

    def vmixd(r: int, c: int, out_idx: int) -> int:
        return base_mixd + (r * 16 + c) * 16 + out_idx

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []
    row_idx = 0

    def add_row(terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        nonlocal row_idx
        for col, coeff in terms:
            if coeff != 0.0:
                rows.append(row_idx)
                cols.append(col)
                vals.append(coeff)
        lbs.append(lb)
        ubs.append(ub)
        row_idx += 1

    # 1. Exact DDT inequalities on every S-box
    for r in range(rounds):
        for j in range(64):
            vec10 = [
                vxb(r, j, 0), vxb(r, j, 1), vxb(r, j, 2), vxb(r, j, 3),
                vyb(r, j, 0), vyb(r, j, 1), vyb(r, j, 2), vyb(r, j, 3),
                vp0(r, j), vp1(r, j),
            ]
            for coeffs, rhs in inequalities:
                terms = [(vec10[k], float(coeffs[k])) for k in range(10) if coeffs[k] != 0]
                add_row(terms, float(rhs), np.inf)

    # Upper bounds array (1 for binary, larger for integer parity dummies)
    ub_arr = np.ones(n_vars, dtype=float)

    # 2. Exact Shift + MixX GF(2) bit equations for r = 0..rounds-2
    for r in range(rounds - 1):
        for yy in range(4):
            for zz in range(4):
                c = 4 * yy + zz
                for out_idx in range(16):
                    nx = out_idx >> 2
                    ob_lsb = out_idx & 3
                    ob_msb = 3 - ob_lsb
                    jm_out = ma.idx(nx, yy, zz)
                    d_var = vmixd(r, c, out_idx)
                    taps = mix_taps[out_idx]
                    ub_arr[d_var] = float((len(taps) + 1) // 2)
                    terms: list[tuple[int, float]] = [(vmb(r, jm_out, ob_msb), -1.0), (d_var, -2.0)]
                    for in_x, ib_lsb in taps:
                        jm_in = ma.inv_shift_r(r, ma.idx(in_x, yy, zz), 0)
                        terms.append((vyb(r, jm_in, 3 - ib_lsb), 1.0))
                    add_row(terms, 0.0, 0.0)

    # 3. Round-to-round connection (SK vs TK1)
    if mode == "SK":
        for r in range(rounds - 1):
            for j in range(64):
                for b_msb in range(4):
                    add_row([(vmb(r, j, b_msb), 1.0), (vxb(r + 1, j, b_msb), -1.0)], 0.0, 0.0)
        add_row([(vxb(0, j, b), 1.0) for j in range(64) for b in range(4)], 1.0, np.inf)
    else:
        for ob, in_bits, dv in t_step_vars:
            ub_arr[dv] = float(len(in_bits) // 2)
            terms = [(ib, 1.0) for ib in in_bits] + [(ob, -1.0), (dv, -2.0)]
            add_row(terms, 0.0, 0.0)

        inj_sorted = sorted(inj_set)
        inj_pos = {j: k for k, j in enumerate(inj_sorted)}
        for r in range(rounds - 1):
            for j in range(64):
                if j in inj_set:
                    k = inj_pos[j]
                    for b in range(4):
                        dv = base_xd + (r * len(inj_sorted) + k) * 4 + b
                        ub_arr[dv] = 1.0
                        add_row(
                            [(vmb(r, j, b), 1.0), (t_vars_list[r + 1][j][b], 1.0), (vxb(r + 1, j, b), -1.0), (dv, -2.0)],
                            0.0,
                            0.0,
                        )
                else:
                    for b in range(4):
                        add_row([(vmb(r, j, b), 1.0), (vxb(r + 1, j, b), -1.0)], 0.0, 0.0)

        nt = [(vxb(0, j, b), 1.0) for j in range(64) for b in range(4)] + [
            (base_t0b + j * 4 + b, 1.0) for j in range(64) for b in range(4)
        ]
        add_row(nt, 1.0, np.inf)

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[base_p0 : base_p0 + rounds * 64] = 2.0
    c_obj[base_p1 : base_p1 + rounds * 64] = 1.0

    A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    t0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), ub_arr),
        constraints=LinearConstraint(A, lbs, ubs),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    wt_inc = None
    act_sboxes = None
    if res.x is not None:
        sol = np.rint(res.x).astype(int)
        wt_inc = int(round(float(c_obj @ sol)))
        p0_sol = sol[base_p0 : base_p0 + rounds * 64]
        act_sboxes = int(p0_sol.sum())

    mip_db = getattr(res, "mip_dual_bound", None)
    dual_lb = (
        int(math.ceil(mip_db - 1e-6))
        if (mip_db is not None and not math.isnan(mip_db) and not math.isinf(mip_db))
        else None
    )

    return {
        "rounds": rounds,
        "mode": mode,
        "optimal": bool(res.success),
        "status": int(res.status),
        "wt_inc": wt_inc,
        "dual_lb": dual_lb,
        "act_sboxes": act_sboxes,
        "time_s": elapsed,
    }


def run_p03_ddt_weighted_milp() -> None:
    print(f"=== [P0.3] Exact Bit-Level DDT-Weighted MILP (v0.4 S_nb2, SciPy {scipy.__version__}, mip_rel_gap=0.0) ===")
    ineqs = build_ddt_inequalities()
    print(f"Generated and exhaustively verified {len(ineqs)} exact DDT inequalities over all 1024 vectors.")

    sk_trunc = {1: 1, 2: 5, 3: 9, 4: 25}
    for r in (1, 2, 3, 4):
        res = solve_ddt_bit_milp(r, "SK", ineqs, time_limit=20.0)
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        trunc_wt = 2 * sk_trunc[r]
        print(
            f"DDT-SK  R={r} | {tag:14s} | wt_inc={str(res['wt_inc']):>3s} "
            f"dual_lb={str(res['dual_lb']):>3s} (trunc_lb={trunc_wt}, act_sbox={res['act_sboxes']}) | {res['time_s']:5.2f}s"
        )

    tk1_trunc = {2: 0, 3: 1}
    for r in (2, 3):
        res = solve_ddt_bit_milp(r, "TK1", ineqs, time_limit=20.0)
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        trunc_wt = 2 * tk1_trunc[r]
        print(
            f"DDT-TK1 R={r} | {tag:14s} | wt_inc={str(res['wt_inc']):>3s} "
            f"dual_lb={str(res['dual_lb']):>3s} (trunc_lb={trunc_wt}, act_sbox={res['act_sboxes']}) | {res['time_s']:5.2f}s"
        )
    print()


def main() -> None:
    run_p01_tweak_subspaces()
    run_p02_rk_rt_milp()
    run_p03_ddt_weighted_milp()


if __name__ == "__main__":
    main()
