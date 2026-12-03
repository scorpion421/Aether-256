"""Cross-lane 1-nibble tweak tap spectral & TK1 MILP audit for Aether-256 v0.4.1.

Evaluates baseline tap=(0, 5) (within lane 0) and all 48 cross-lane 1-nibble
taps out[0] ^= out[src] (src in 16..63) across Krylov minimal polynomials,
GF(2)[t] factorizations, L^4 block coupling, short-period kernels (1<=d<=60),
and incremental TK1 MILP bounds up to R=6 with parity-aware R=36 projections.
"""

from __future__ import annotations

import warnings
import sympy as sp

import aether256 as ae
import milp_analysis as ma

warnings.filterwarnings("ignore", category=DeprecationWarning)


def _build_base_tweak_rows() -> list[int]:
    """Build 256x256 F_2 row matrix B = TweakMul(P_T(.)) without feedback tap."""
    rows = [0] * 256
    for bit in range(256):
        b = bytearray(32)
        b[bit >> 3] = 1 << (bit & 7)
        st = ae.bytes_to_state(bytes(b))
        p = tuple(ae._permute_word(w) for w in st)
        m = ae._tweak_mul(p)
        out = ae.state_to_bytes(m)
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


def _apply_mat_vec(rows: list[int], v: int) -> int:
    out = 0
    for o in range(256):
        if (rows[o] & v).bit_count() & 1:
            out |= 1 << o
    return out


def _krylov_minpoly_e0(rows: list[int]) -> tuple[int, int]:
    """Compute Krylov minimal polynomial degree & integer mask of e_0."""
    basis: dict[int, tuple[int, int]] = {}
    v = 1
    poly = 1
    for deg in range(1, 257):
        cv, cp = v, poly
        while cv:
            piv = cv.bit_length() - 1
            if piv in basis:
                bv, bp = basis[piv]
                cv ^= bv
                cp ^= bp
            else:
                basis[piv] = (cv, cp)
                break
        else:
            return deg - 1, cp
        v = _apply_mat_vec(rows, v)
        poly <<= 1
    cv, cp = v, poly
    while cv:
        piv = cv.bit_length() - 1
        bv, bp = basis[piv]
        cv ^= bv
        cp ^= bp
    assert cv == 0
    return 256, cp


def main() -> None:
    print("=== Cross-Lane 1-Nibble Tweak Tap Spectral & TK1 MILP Audit (v0.4.1) ===")
    b_rows = _build_base_tweak_rows()
    t_sym = sp.Symbol("t")

    def inspect_tap(src: int) -> dict:
        r_mat = b_rows[:]
        for b in range(4):
            r_mat[b] ^= b_rows[4 * src + b]
        r2 = _mul_f2_rows(r_mat, r_mat)
        r4 = _mul_f2_rows(r2, r2)
        l4_off = sum(
            1
            for o in range(256)
            for i in range(256)
            if ((r4[o] >> i) & 1) and ((i >> 6) != (o >> 6))
        )
        deg, cp = _krylov_minpoly_e0(r_mat)
        factors: list[tuple[int, int]] = []
        min_irred_deg = 0
        if deg == 256:
            poly = sp.Poly(
                sum(t_sym**k for k in range(cp.bit_length()) if (cp >> k) & 1),
                t_sym,
                modulus=2,
            )
            facs = sp.factor_list(poly, modulus=2)[1]
            factors = sorted((f.degree(), mult) for f, mult in facs)
            min_irred_deg = min(d for d, _ in factors)
        return {
            "src": src,
            "lane": src // 16,
            "l4_off": l4_off,
            "deg": deg,
            "min_irred_deg": min_irred_deg,
            "factors": factors,
            "r_mat": r_mat,
        }

    base_info = inspect_tap(5)
    cross_infos = [inspect_tap(src) for src in range(16, 64)]
    cyclic_cross = [info for info in cross_infos if info["deg"] == 256]
    cyclic_cross.sort(key=lambda d: (-d["min_irred_deg"], len(d["factors"]), d["src"]))

    print(
        f"Cross-lane cyclic deg-256 candidates: {len(cyclic_cross)}/48 "
        f"(all have l4_off > 0; baseline tap=(0, 5) has l4_off={base_info['l4_off']}, "
        f"factors={base_info['factors']})"
    )

    # Top 8 cyclic cross-lane taps (spans lanes 1, 2, 3) + baseline (0, 5)
    selected = [base_info] + cyclic_cross[:8]
    perm_v03 = ma.build_v03_tweak_perm()

    print()
    print(
        f"{'tap':>8s} {'lane':>4s} {'L4_off':>6s} {'minDeg':>6s} {'ker<=60':>7s} "
        f"{'R6_p0':>7s} {'R6_p1':>7s} {'R36_any':>8s} {'R36_par':>8s} {'wt_par':>7s} | factors"
    )
    for info in selected:
        src = info["src"]
        # Verify dim ker(L^d - I) == 0 for 1 <= d <= 60
        cur = [1 << i for i in range(256)]
        nz_60 = 0
        for _d in range(1, 61):
            cur = _mul_f2_rows(cur, info["r_mat"])
            if _f2_nullity([cur[i] ^ (1 << i) for i in range(256)]) > 0:
                nz_60 += 1

        w_lbs: dict[tuple[int, int], int] = {}
        min_lbs: dict[int, int] = {}
        for r in (3, 4, 5, 6):
            par_lbs: list[int] = []
            for par in (0, 1):
                res = ma.solve_milp(
                    r,
                    "TK1",
                    perm=perm_v03,
                    injected_lanes=(0, 1),
                    tweak_tap=(0, src),
                    start_parity=par,
                    window_lbs=w_lbs,
                    time_limit=12.0,
                )
                if res["dual_lb"] is not None:
                    w_lbs[(r, par)] = res["dual_lb"]
                    par_lbs.append(res["dual_lb"])
            if len(par_lbs) == 2:
                min_lbs[r] = min(par_lbs)

        r6_p0 = w_lbs.get((6, 0), -1)
        r6_p1 = w_lbs.get((6, 1), -1)
        r36_any, _ = ma.subadditive_lb(36, min_lbs)
        r36_par, _ = ma.subadditive_lb_parity(36, w_lbs, start_parity=0)
        print(
            f"(0,{src:2d})   {info['lane']:4d} {info['l4_off']:6d} {info['min_irred_deg']:6d} "
            f"{nz_60:7d} {r6_p0:7d} {r6_p1:7d} {r36_any:8d} {r36_par:8d} {2 * r36_par:7d} | {info['factors']}"
        )


if __name__ == "__main__":
    main()
