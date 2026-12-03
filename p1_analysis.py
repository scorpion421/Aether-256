"""P1 cryptanalytic studies for Aether-256 v0.4.1:
- P1.1: S-box optimality, exhaustive GL(4,2) fixed-point/branch classification,
        GF(16)[x] univariate density, Frobenius basis-duality of H under T,
        21 invariant quadratic F_2 equations, 2D coset breaking under H,
        ANF, and full DDT/LAT/BCT tables for S_nb2.
- P1.2: Comparative 1-round BCT and exhaustive multi-nibble 2-round column
        Sandwich Boomerang analysis (E_col = S o H o S): exhaustive wt_in=1,2
        and sampled/structured wt_in=3,4 across all 65,535 Delta_out.
- P1.3: Exact COPY (==) bit-based Division Property (Xiang et al., ASIACRYPT 2016)
        with Boura-Canteaut-De Canniere (FSE 2011) generic degree comparison
        across low-data (16, 32, 128 active bits) and high-data (R=6..8) regimes.
- P1.4: Exact bit-level LAT/WHT linear trail-weight MILP (SK, R=1..4) for S_nb2
        using exact H_bin^T mask propagation.
"""

from __future__ import annotations

import math
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

import aether256 as ae
import milp_analysis as ma


def _gf4_inv(x: int) -> int:
    if x == 0:
        return 0
    return next(y for y in range(1, 16) if ae.gf4_mul(x, y) == 1)


def _gf4_pow(x: int, exp: int) -> int:
    res = 1
    for _ in range(exp):
        res = ae.gf4_mul(res, x)
    return res


def _gf16_poly_terms(lut: tuple[int, ...] | list[int]) -> list[tuple[int, int]]:
    coeffs = [0] * 16
    coeffs[0] = lut[0]
    s_all = lut[0]
    for a in range(1, 16):
        s_all ^= lut[a]
    coeffs[15] = s_all
    for d in range(1, 15):
        c = 0
        for a in range(1, 16):
            c ^= ae.gf4_mul(lut[a], _gf4_pow(_gf4_inv(a), d))
        coeffs[d] = c
    return [(d, c) for d, c in enumerate(coeffs) if c != 0]


def _count_quadratic_f2_equations(sbox: tuple[int, ...] | list[int]) -> int:
    """Count linearly independent quadratic F_2 equations satisfied by y = S(x)."""
    # 37 monomials: [1] + 8 linear (x0..x3, y0..y3) + 28 quadratic pairs
    rows = []
    for x in range(16):
        y = sbox[x]
        bits = [((x >> b) & 1) for b in range(4)] + [((y >> b) & 1) for b in range(4)]
        vec = [1] + bits[:]
        for i in range(8):
            for j in range(i + 1, 8):
                vec.append(bits[i] & bits[j])
        assert len(vec) == 37
        rows.append(vec)

    # Row-reduction over GF(2) on 16 rows x 37 cols (compute rank via column pivots)
    col_basis: dict[int, int] = {}
    for col in range(37):
        v = 0
        for r in range(16):
            if rows[r][col]:
                v |= 1 << r
        while v:
            piv = v.bit_length() - 1
            if piv in col_basis:
                v ^= col_basis[piv]
            else:
                col_basis[piv] = v
                break
    return 37 - len(col_basis)


def _format_table_hex(mat: list[list[int]], title: str) -> str:
    lines = [f"{title} [16x16]:"]
    for row_idx, row in enumerate(mat):
        vals = " ".join(f"{v:3d}" for v in row)
        lines.append(f"  {row_idx:X}: {vals}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# P1.1: S-box optimality, basis-duality audit, and exact tables
# ---------------------------------------------------------------------------


def run_p11_sbox_optimality() -> None:
    print("=== [P1.1] S-Box Optimality, GL(4,2) Classification, and Basis-Duality Audits ===")
    s_raw = [0] + [_gf4_inv(x) for x in range(1, 16)]
    s_nb2 = list(ae.SBOX_TABLE)

    # Enumerate GL(4,2) (20,160 invertible 4x4 binary matrices)
    basis_vecs = list(range(1, 16))
    gl4: list[tuple[int, int, int, int]] = []
    for r0 in basis_vecs:
        for r1 in basis_vecs:
            if r1 == r0:
                continue
            s01 = {0, r0, r1, r0 ^ r1}
            for r2 in basis_vecs:
                if r2 in s01:
                    continue
                s012 = s01 | {v ^ r2 for v in s01}
                for r3 in basis_vecs:
                    if r3 not in s012:
                        gl4.append((r0, r1, r2, r3))
    assert len(gl4) == 20160

    fp_counts: dict[int, int] = {}
    bd3_count = 0
    bl3_count = 0

    for mat in gl4:
        m_tbl = [0] * 16
        minv_tbl = [0] * 16
        ms = [0] * 16
        for u in range(16):
            v = (
                (mat[0] if (u & 1) else 0)
                ^ (mat[1] if (u & 2) else 0)
                ^ (mat[2] if (u & 4) else 0)
                ^ (mat[3] if (u & 8) else 0)
            )
            m_tbl[u] = v
            minv_tbl[v] = u
        for u in range(16):
            sv = s_raw[u]
            ms[u] = (
                (mat[0] if (sv & 1) else 0)
                ^ (mat[1] if (sv & 2) else 0)
                ^ (mat[2] if (sv & 4) else 0)
                ^ (mat[3] if (sv & 8) else 0)
            )

        for d in range(16):
            is_inv = True
            for u in range(16):
                gu = ms[u] ^ d
                if (ms[gu] ^ d) != u:
                    is_inv = False
                    break
            if is_inv:
                fp = sum(1 for u in range(16) if (ms[u] ^ d) == u)
                fp_counts[fp] = fp_counts.get(fp, 0) + 1

        conj = [minv_tbl[s_raw[m_tbl[u]]] for u in range(16)]
        bd3 = True
        for dx in (1, 2, 4, 8):
            for x in range(16):
                if (conj[x] ^ conj[x ^ dx]) in (1, 2, 4, 8):
                    bd3 = False
                    break
            if not bd3:
                break
        if bd3:
            bd3_count += 1

        bl3 = True
        for a in (1, 2, 4, 8):
            for b in (1, 2, 4, 8):
                tot = sum(
                    1 if ((a & x).bit_count() & 1) == ((b & conj[x]).bit_count() & 1) else -1
                    for x in range(16)
                )
                if tot != 0:
                    bl3 = False
                    break
            if not bl3:
                break
        if bl3:
            bl3_count += 1

    assert fp_counts == {2: 15, 6: 3}
    assert bd3_count == 0 and bl3_count == 0

    dens_raw = len(_gf16_poly_terms(s_raw))
    dens_nb2 = len(_gf16_poly_terms(s_nb2))
    assert dens_raw == 1 and dens_nb2 == 15

    # Frobenius representation of H coefficients under normal-basis change T
    nb_basis = (12, 14, 6, 7)
    t_fwd = []
    for u in range(16):
        val = 0
        for i in range(4):
            if (u >> i) & 1:
                val ^= nb_basis[i]
        t_fwd.append(val)
    t_inv = [0] * 16
    for u in range(16):
        t_inv[t_fwd[u]] = u

    print(f"|GL(4,2)| = {len(gl4)}; affine involutions M*S(u)^d by FP count: {fp_counts} (min FP = 2)")
    print(f"Linear involutory conjugates A^-1 o inv o A with B_d=3: {bd3_count}, B_l=3: {bl3_count}")
    print(f"GF(16)[x] univariate density: S_raw={dens_raw}/16, S_nb2={dens_nb2}/16 (basis-dependent)")
    for c in (1, 2, 4, 6):
        lin_f = [t_fwd[ae.gf4_mul(c, t_inv[w])] for w in range(16)]
        terms = _gf16_poly_terms(lin_f)
        if c == 1:
            assert len(terms) == 1
        else:
            assert [d for d, _ in terms] == [1, 2, 4, 8]
        print(f"  Dual basis H coeff c={c}: T o mul_{c} o T^-1(w) -> {len(terms)} Frobenius terms {terms}")

    q_raw = _count_quadratic_f2_equations(s_raw)
    q_nb2 = _count_quadratic_f2_equations(s_nb2)
    q_gam = _count_quadratic_f2_equations(ae.NOEKEON_SBOX_TABLE)
    assert q_raw == 21 and q_nb2 == 21 and q_gam == 21
    print(f"Quadratic F_2 equations per S-box (invariant under affine eq): S_raw={q_raw}, S_nb2={q_nb2}, gamma={q_gam}")

    # Verify 1 MixX round destroys S_nb2's invariant 2D coset C = {2, 6, 10, 14}
    coset = (2, 6, 10, 14)
    assert sorted(s_nb2[u] for u in coset) == list(coset)
    proj0_coset = {
        ae.gf4_mul(ae.H_MATRIX[0][0], c0)
        ^ ae.gf4_mul(ae.H_MATRIX[0][1], c1)
        ^ ae.gf4_mul(ae.H_MATRIX[0][2], c2)
        ^ ae.gf4_mul(ae.H_MATRIX[0][3], c3)
        for c0 in coset
        for c1 in coset
        for c2 in coset
        for c3 in coset
    }
    assert len(proj0_coset) == 16
    print(f"Unique 2D invariant coset of S_nb2 = {coset}; MixX nibble-0 image size = {len(proj0_coset)}/16")

    names = ["x0", "x1", "x2", "x3"]
    print("S_nb2 ANF (x3=MSB .. x0=LSB):")
    for b in (3, 2, 1, 0):
        a = [(s_nb2[x] >> b) & 1 for x in range(16)]
        for bit in range(4):
            step = 1 << bit
            for i in range(16):
                if i & step:
                    a[i] ^= a[i ^ step]
        terms = [
            ("1" if i == 0 else "*".join(names[k] for k in range(4) if (i >> k) & 1))
            for i in range(16)
            if a[i]
        ]
        deg = max(i.bit_count() for i in range(16) if a[i])
        print(f"  y{b} (deg={deg}) = " + " ^ ".join(terms))

    ddt = [[0] * 16 for _ in range(16)]
    for x in range(16):
        for dx in range(16):
            ddt[dx][s_nb2[x] ^ s_nb2[x ^ dx]] += 1
    lat = [
        [
            sum(
                1 if ((a & x).bit_count() & 1) == ((b & s_nb2[x]).bit_count() & 1) else -1
                for x in range(16)
            )
            for b in range(16)
        ]
        for a in range(16)
    ]
    bct = [
        [
            sum(1 for x in range(16) if (s_nb2[s_nb2[x] ^ b] ^ s_nb2[s_nb2[x ^ a] ^ b]) == a)
            for b in range(16)
        ]
        for a in range(16)
    ]
    ddt_nz = [ddt[dx][dy] for dx in range(1, 16) for dy in range(1, 16)]
    lat_nz = [abs(lat[a][b]) for a in range(1, 16) for b in range(1, 16)]
    bct_nz = [bct[a][b] for a in range(1, 16) for b in range(1, 16)]
    print(f"S_nb2 DDT nonzero hist: { {k: ddt_nz.count(k) for k in sorted(set(ddt_nz))} }")
    print(f"S_nb2 |WHT| nonzero hist: { {k: lat_nz.count(k) for k in sorted(set(lat_nz))} }")
    print(f"S_nb2 BCT nonzero hist: { {k: bct_nz.count(k) for k in sorted(set(bct_nz))} }")
    print(_format_table_hex(ddt, "S_nb2 DDT(dx, dy)"))
    print(_format_table_hex(lat, "S_nb2 WHT(a, b)"))
    print(_format_table_hex(bct, "S_nb2 BCT(Delta_i, Delta_o)"))
    print()


# ---------------------------------------------------------------------------
# P1.2: Comparative 1R BCT & Exhaustive Multi-Nibble 2R S->H->S Boomerang
# ---------------------------------------------------------------------------


def _build_e_col(sbox: tuple[int, ...] | list[int]) -> np.ndarray:
    sb = np.array(sbox, dtype=np.uint16)
    mul = np.array(
        [[ae.gf4_mul(a, b) for b in range(16)] for a in range(16)],
        dtype=np.uint16,
    )
    x_arr = np.arange(65536, dtype=np.uint16)
    n0 = sb[(x_arr >> 12) & 0xF]
    n1 = sb[(x_arr >> 8) & 0xF]
    n2 = sb[(x_arr >> 4) & 0xF]
    n3 = sb[x_arr & 0xF]
    h = ae.H_MATRIX
    h0 = mul[h[0][0], n0] ^ mul[h[0][1], n1] ^ mul[h[0][2], n2] ^ mul[h[0][3], n3]
    h1 = mul[h[1][0], n0] ^ mul[h[1][1], n1] ^ mul[h[1][2], n2] ^ mul[h[1][3], n3]
    h2 = mul[h[2][0], n0] ^ mul[h[2][1], n1] ^ mul[h[2][2], n2] ^ mul[h[2][3], n3]
    h3 = mul[h[3][0], n0] ^ mul[h[3][1], n1] ^ mul[h[3][2], n2] ^ mul[h[3][3], n3]
    e_col = (sb[h0] << 12) | (sb[h1] << 8) | (sb[h2] << 4) | sb[h3]
    assert np.array_equal(e_col[e_col], x_arr), "E_col is not an involution"
    return e_col


def _nib_wt(v: int) -> int:
    return (
        ((v & 0xF) != 0)
        + (((v >> 4) & 0xF) != 0)
        + (((v >> 8) & 0xF) != 0)
        + (((v >> 12) & 0xF) != 0)
    )


_Y_ALL = np.arange(65536, dtype=np.uint16)
_NW_ALL = np.array([_nib_wt(v) for v in range(65536)], dtype=np.int8)


def _row_2r_bct_counts(e_col: np.ndarray, di: int) -> np.ndarray:
    """Exact 2R BCT row counts across all 65,536 Delta_out via level-set autocorrelation."""
    g = _Y_ALL ^ e_col[e_col ^ di]
    order = np.argsort(g, kind="mergesort")
    g_sorted = g[order]
    y_sorted = _Y_ALL[order]
    diffs = np.nonzero(np.diff(g_sorted))[0] + 1
    starts = np.concatenate(([0], diffs))
    ends = np.concatenate((diffs, [65536]))
    sizes = ends - starts

    counts = np.zeros(65536, dtype=np.int32)
    m2 = sizes == 2
    if np.any(m2):
        s2 = starts[m2]
        counts += 2 * np.bincount(y_sorted[s2] ^ y_sorted[s2 + 1], minlength=65536)

    m3 = sizes == 3
    if np.any(m3):
        s3 = starts[m3]
        counts += 2 * np.bincount(y_sorted[s3] ^ y_sorted[s3 + 1], minlength=65536)
        counts += 2 * np.bincount(y_sorted[s3] ^ y_sorted[s3 + 2], minlength=65536)
        counts += 2 * np.bincount(y_sorted[s3 + 1] ^ y_sorted[s3 + 2], minlength=65536)

    m4 = sizes >= 4
    if np.any(m4):
        for s, e in zip(starts[m4], ends[m4]):
            ys = y_sorted[s:e]
            xors = (ys[:, None] ^ ys[None, :]).ravel()
            np.add.at(counts, xors, 1)

    counts[0] = 0
    return counts


def _direct_2r_bct_eval(e_col: np.ndarray, di: int, do: int) -> int:
    hits = int(np.count_nonzero(e_col[e_col[_Y_ALL] ^ do] ^ e_col[e_col[_Y_ALL ^ di] ^ do] == di))
    return hits


def _analyze_2r_col_boomerang(name: str, sbox: tuple[int, ...] | list[int]) -> None:
    bct_nz = [
        sum(1 for x in range(16) if (sbox[sbox[x] ^ b] ^ sbox[sbox[x ^ a] ^ b]) == a)
        for a in range(1, 16)
        for b in range(1, 16)
    ]
    beta = max(bct_nz)

    best_cnt = -1
    best_cfg = None
    by_a: dict[int, tuple[int, float, tuple[int, int] | None]] = {}

    for a in (1, 2, 4, 6):
        max_cnt = 0
        max_pair = None
        for dx in range(1, 16):
            for dz in range(1, 16):
                cnt = 0
                for x in range(16):
                    sx = sbox[x]
                    dy = sx ^ sbox[x ^ dx]
                    u = ae.gf4_mul(a, dy)
                    for y in range(16):
                        y1 = sbox[sbox[y] ^ dz]
                        y2 = sbox[sbox[y ^ u] ^ dz]
                        if (y1 ^ y2) == u:
                            delta_s = ae.gf4_mul(a, y ^ y1)
                            if (sbox[sx ^ delta_s] ^ sbox[sx ^ dy ^ delta_s]) == dx:
                                cnt += 1
                if cnt > max_cnt:
                    max_cnt = cnt
                    max_pair = (dx, dz)
        by_a[a] = (max_cnt, max_cnt / 256.0, max_pair)
        if max_cnt > best_cnt:
            best_cnt = max_cnt
            best_cfg = (a, max_pair, max_cnt)

    assert best_cfg is not None and best_cfg[1] is not None
    a_best, (dx_b, dz_b), cnt_b = best_cfg
    p_in = 0
    p_out = list(ae.H_MATRIX[0]).index(a_best)
    e_col = _build_e_col(sbox)
    full_hits = _direct_2r_bct_eval(e_col, dx_b << (12 - 4 * p_in), dz_b << (12 - 4 * p_out))
    assert full_hits == cnt_b * 256
    p_1r = beta / 16.0
    p_2r = cnt_b / 256.0
    print(
        f"{name:18s} | 1R BCT beta={beta:2d} (p={p_1r:.4f}, 2^-{(-math.log2(p_1r)):.3f}, "
        f"p1_switches={bct_nz.count(16)}) | "
        f"2R (wt_in=wt_out=1) max={cnt_b:3d}/256 (p={p_2r:.5f}, 2^-{(-math.log2(p_2r)):.3f}, verified 65,536 cols)"
    )
    for a, (c, p, pair) in by_a.items():
        if p > 0 and pair is not None:
            print(
                f"    H-entry a={a}: max={c:3d}/256 (2^-{(-math.log2(p)):.3f}) at (dx=0x{pair[0]:x}, dz=0x{pair[1]:x})"
            )
        else:
            print(f"    H-entry a={a}: max=  0/256 (impossible)")


def _analyze_2r_multinibble(name: str, sbox: tuple[int, ...] | list[int]) -> None:
    """Exhaustive wt_in=1,2 and sampled/structured wt_in=3,4 2R BCT on E_col."""
    t0 = time.perf_counter()
    e_col = _build_e_col(sbox)

    # 1. Exhaustive wt_in=1 (15 canonical rows at pos 0 -> all (1, 1..4) and (1..4, 1) by Hadamard + involution symmetry)
    wt1_max = {w: (0, 0, 0) for w in (1, 2, 3, 4)}
    for dx in range(1, 16):
        di = dx << 12
        cnts = _row_2r_bct_counts(e_col, di)
        for w in (1, 2, 3, 4):
            masked = np.where(_NW_ALL == w, cnts, 0)
            do = int(np.argmax(masked))
            v = int(masked[do])
            if v > wt1_max[w][0]:
                wt1_max[w] = (v, di, do)
    for w in (1, 2, 3, 4):
        v, di, do = wt1_max[w]
        assert _direct_2r_bct_eval(e_col, di, do) == v

    # 2. Exhaustive wt_in=2 (360 canonical rows: pos (0,1),(0,2),(0,3) with 1<=a<=b<=15)
    wt2_rows = []
    for p1 in (1, 2, 3):
        sh1 = 12 - 4 * p1
        for a in range(1, 16):
            for b in range(a, 16):
                wt2_rows.append((a << 12) | (b << sh1))
    assert len(wt2_rows) == 360

    wt2_max = {w: (0, 0, 0) for w in (1, 2, 3, 4)}
    for di in wt2_rows:
        cnts = _row_2r_bct_counts(e_col, di)
        for w in (1, 2, 3, 4):
            masked = np.where(_NW_ALL == w, cnts, 0)
            do = int(np.argmax(masked))
            v = int(masked[do])
            if v > wt2_max[w][0]:
                wt2_max[w] = (v, di, do)
    for w in (1, 2, 3, 4):
        v, di, do = wt2_max[w]
        assert _direct_2r_bct_eval(e_col, di, do) == v

    # Cross-check Hadamard Klein-4 swap symmetry on non-canonical wt_in=2 examples
    for di_can, di_swap, do_can, do_swap in [
        (0x1200, 0x2100, 0x1200, 0x2100),  # (0<->1, 2<->3)
        (0x1020, 0x0201, 0x3040, 0x0403),  # (0<->3, 1<->2) on (0,2)->(1,3)
        (0x1002, 0x2001, 0x5006, 0x6005),  # (0<->3, 1<->2) on (0,3)->(3,0)
        (0x1002, 0x0210, 0x5006, 0x0650),  # (0<->2, 1<->3) on (0,3)->(1,2)
    ]:
        assert _direct_2r_bct_eval(e_col, di_can, do_can) == _direct_2r_bct_eval(e_col, di_swap, do_swap)

    # 3. Sampled + structured wt_in=3,4 (100 rows each x all 65,535 do)
    rng = np.random.default_rng(20260410)
    wt34_res = {}
    for wi in (3, 4):
        cands: list[int] = []
        if wi == 4:
            for c in range(1, 16):
                cands.append(
                    (c << 12)
                    | (ae.gf4_mul(2, c) << 8)
                    | (ae.gf4_mul(4, c) << 4)
                    | ae.gf4_mul(6, c)
                )
        while len(cands) < 100:
            cand = int(rng.integers(1, 65536))
            if _NW_ALL[cand] == wi and cand not in cands:
                cands.append(cand)
        best_v = 0
        best_pair = (0, 0)
        for di in cands:
            cnts = _row_2r_bct_counts(e_col, di)
            do = int(np.argmax(cnts))
            v = int(cnts[do])
            if v > best_v:
                best_v = v
                best_pair = (di, do)
        assert _direct_2r_bct_eval(e_col, best_pair[0], best_pair[1]) == best_v
        wt34_res[wi] = (best_v, best_pair[0], best_pair[1], int(_NW_ALL[best_pair[1]]))

    dt = time.perf_counter() - t0
    print(f"--- Multi-Nibble 2R S->H->S Column BCT: {name} ({dt:.2f}s) ---")
    for w in (1, 2, 3, 4):
        v, di, do = wt1_max[w]
        print(
            f"  [EXHAUSTIVE] wt_in=1, wt_out={w}: max={v:5d}/65536 = {v / 65536:.6f} "
            f"(2^-{(-math.log2(v / 65536)):.3f}) at (0x{di:04x}, 0x{do:04x})"
        )
    for w in (1, 2, 3, 4):
        v, di, do = wt2_max[w]
        print(
            f"  [EXHAUSTIVE] wt_in=2, wt_out={w}: max={v:5d}/65536 = {v / 65536:.6f} "
            f"(2^-{(-math.log2(v / 65536)):.3f}) at (0x{di:04x}, 0x{do:04x})"
        )
    for wi in (3, 4):
        v, di, do, wo = wt34_res[wi]
        print(
            f"  [100-ROW]    wt_in={wi}, wt_out={wo}: max={v:5d}/65536 = {v / 65536:.6f} "
            f"(2^-{(-math.log2(v / 65536)):.3f}) at (0x{di:04x}, 0x{do:04x})"
        )


def run_p12_boomerang_comparison() -> None:
    print("=== [P1.2] Comparative 1R BCT and Multi-Nibble 2R S->H->S Boomerang Analysis ===")
    s_raw = [0] + [_gf4_inv(x) for x in range(1, 16)]
    _analyze_2r_col_boomerang("NOEKEON gamma", ae.NOEKEON_SBOX_TABLE)
    _analyze_2r_col_boomerang("S_raw (x^-1)", s_raw)
    _analyze_2r_col_boomerang("S_nb2 (v0.4)", ae.SBOX_TABLE)
    print()
    _analyze_2r_multinibble("NOEKEON gamma", ae.NOEKEON_SBOX_TABLE)
    _analyze_2r_multinibble("S_nb2 (v0.4)", ae.SBOX_TABLE)
    print()


# ---------------------------------------------------------------------------
# P1.3: Exact COPY (==) Bit-Based Division Property + Boura-Canteaut Bounds
# ---------------------------------------------------------------------------


def build_divprop_inequalities(
    sbox: tuple[int, ...] | list[int],
) -> tuple[dict[int, list[int]], list[tuple[list[int], int]]]:
    """Compute minimal bit-based division trails and 256/256-exact MILP inequalities."""
    anfs = []
    for v in range(16):
        a = [1 if ((sbox[x] & v) == v) else 0 for x in range(16)]
        for bit in range(4):
            step = 1 << bit
            for i in range(16):
                if i & step:
                    a[i] ^= a[i ^ step]
        anfs.append(a)

    trails: dict[int, list[int]] = {}
    valid: set[int] = set()
    for u in range(16):
        vs = [
            v
            for v in range(16)
            if any((u2 & u) == u and anfs[v][u2] == 1 for u2 in range(16))
        ]
        min_vs = [v for v in vs if not any(v2 != v and (v2 & v) == v2 for v2 in vs)]
        trails[u] = min_vs
        for v in min_vs:
            valid.add((u << 4) | v)

    valid_arr = np.array(sorted(valid), dtype=np.int32)
    invalid_arr = np.array([u for u in range(256) if u not in valid], dtype=np.int32)

    cands: dict[tuple[int, int], np.ndarray] = {}
    for u in invalid_arr:
        fm = 0xFF
        fv = int(u)
        for bit in range(8):
            cm = fm & ~(1 << bit)
            cv = fv & cm
            if not np.any((valid_arr & cm) == cv):
                fm, fv = cm, cv
        if (fm, fv) not in cands:
            cands[(fm, fv)] = (invalid_arr & fm) == fv

    unc = np.ones(len(invalid_arr), dtype=bool)
    selected: list[tuple[int, int]] = []
    items = list(cands.items())
    while np.any(unc):
        best_key = None
        best_cov = None
        best_cnt = -1
        for k, cov in items:
            cnt = int(np.count_nonzero(cov & unc))
            if cnt > best_cnt:
                best_cnt = cnt
                best_key = k
                best_cov = cov
        assert best_key is not None and best_cov is not None and best_cnt > 0
        selected.append(best_key)
        unc &= ~best_cov

    ineqs: list[tuple[list[int], int]] = []
    for fm, fv in selected:
        coeffs = [0] * 8
        rhs = 1
        for b in range(8):
            pos = 7 - b
            if (fm >> pos) & 1:
                if (fv >> pos) & 1:
                    coeffs[b] = -1
                    rhs -= 1
                else:
                    coeffs[b] = 1
        ineqs.append((coeffs, rhs))

    for u in range(256):
        vec = [(u >> (7 - b)) & 1 for b in range(8)]
        sat = all(sum(c[b] * vec[b] for b in range(8)) >= rhs for c, rhs in ineqs)
        assert sat == (u in valid), f"Division property inequality mismatch at {u}"

    return trails, ineqs


def _build_h_edges(transpose: bool = False) -> tuple[list[tuple[int, int]], list[list[int]], list[list[int]]]:
    h_bin = [[0] * 16 for _ in range(16)]
    for nx in range(4):
        for x in range(4):
            coeff = ae.H_MATRIX[nx][x]
            for ib in range(4):
                prod = ae.gf4_mul(coeff, 1 << ib)
                for ob in range(4):
                    if (prod >> ob) & 1:
                        if transpose:
                            h_bin[x * 4 + ib][nx * 4 + ob] = 1
                        else:
                            h_bin[nx * 4 + ob][x * 4 + ib] = 1
    edges = [(i, j) for i in range(16) for j in range(16) if h_bin[i][j] == 1]
    edges_by_in: list[list[int]] = [[] for _ in range(16)]
    edges_by_out: list[list[int]] = [[] for _ in range(16)]
    for eidx, (i, j) in enumerate(edges):
        edges_by_in[j].append(eidx)
        edges_by_out[i].append(eidx)
    return edges, edges_by_in, edges_by_out


def test_divprop_feasibility(
    ineqs: list[tuple[list[int], int]],
    rounds: int,
    const_bits: set[int],
    target_bit: int,
    time_limit: float = 1.5,
) -> tuple[str, float]:
    """Check if unit output division vector e_{target_bit} is reachable (exact COPY ==)."""
    edges, edges_by_in, edges_by_out = _build_h_edges(transpose=False)
    cur = 0

    def alloc(n: int) -> int:
        nonlocal cur
        b = cur
        cur += n
        return b

    base_x = alloc((rounds + 1) * 256)
    base_y = alloc(rounds * 256)
    base_t = alloc(rounds * 16 * len(edges))
    n_vars = cur

    def vx(r: int, j: int, b: int) -> int:
        return base_x + r * 256 + j * 4 + b

    def vy(r: int, j: int, b: int) -> int:
        return base_y + r * 256 + j * 4 + b

    def vt(r: int, c: int, e: int) -> int:
        return base_t + (r * 16 + c) * len(edges) + e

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

    for r in range(rounds):
        for j in range(64):
            vec8 = [
                vx(r, j, 3), vx(r, j, 2), vx(r, j, 1), vx(r, j, 0),
                vy(r, j, 3), vy(r, j, 2), vy(r, j, 1), vy(r, j, 0),
            ]
            for coeffs, rhs in ineqs:
                add_row(
                    [(vec8[k], float(coeffs[k])) for k in range(8) if coeffs[k] != 0],
                    float(rhs),
                    np.inf,
                )
        for yy in range(4):
            for zz in range(4):
                c = 4 * yy + zz
                for x in range(4):
                    jm_in = ma.inv_shift_r(r, ma.idx(x, yy, zz), 0)
                    for ib in range(4):
                        in_var = vy(r, jm_in, ib)
                        e_list = edges_by_in[x * 4 + ib]
                        # Exact Xiang et al. COPY equality constraint
                        add_row(
                            [(vt(r, c, e), 1.0) for e in e_list] + [(in_var, -1.0)],
                            0.0,
                            0.0,
                        )
                for nx in range(4):
                    jm_out = ma.idx(nx, yy, zz)
                    for ob in range(4):
                        out_var = vx(r + 1, jm_out, ob)
                        e_list = edges_by_out[nx * 4 + ob]
                        add_row(
                            [(vt(r, c, e), 1.0) for e in e_list] + [(out_var, -1.0)],
                            0.0,
                            0.0,
                        )

    lb_v = np.zeros(n_vars)
    ub_v = np.ones(n_vars)
    for i in range(256):
        val = 0.0 if i in const_bits else 1.0
        lb_v[base_x + i] = val
        ub_v[base_x + i] = val
    for i in range(256):
        val = 1.0 if i == target_bit else 0.0
        lb_v[base_x + rounds * 256 + i] = val
        ub_v[base_x + rounds * 256 + i] = val

    a_mat = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    t0 = time.perf_counter()
    res = milp(
        c=np.zeros(n_vars),
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(lb_v, ub_v),
        constraints=LinearConstraint(a_mat, lbs, ubs),
        options={"time_limit": time_limit, "disp": False},
    )
    dt = time.perf_counter() - t0
    tag_map = {0: "UNK", 2: "BAL"}
    return tag_map.get(int(res.status), f"TL({res.status})"), dt


def run_p13_division_property() -> None:
    print("=== [P1.3] Exact COPY (==) Bit-Based Division Property & Boura-Canteaut Bounds ===")
    # Boura-Canteaut-De Canniere (FSE 2011) generic degree bound for 256-bit SPN with deg-3 4-bit S-box
    bc_bounds = [3]
    for _r in range(2, 9):
        prev = bc_bounds[-1]
        bc_bounds.append(min(3 * prev, 256 - math.ceil((256 - prev) / 3)))
    assert bc_bounds == [3, 9, 27, 81, 197, 236, 249, 253]
    print(f"Boura-Canteaut generic deg(E_r) upper bounds (R=1..8): {bc_bounds} (vs naive 3^r=[3,9,27,81,243]; 255-act trivial for R<=8; R=9 -> 255)")

    regimes = [
        ("16-act (4 nibs, deg<=16)", 3, set(range(16, 256))),
        ("16-act (4 nibs, deg<=16)", 4, set(range(16, 256))),
        ("32-act (8 nibs, deg<=32)", 4, set(range(32, 256))),
        ("32-act (8 nibs, deg<=32)", 5, set(range(32, 256))),
        ("128-act (32 nibs)", 5, set(range(128, 256))),
        ("128-act (32 nibs)", 6, set(range(128, 256))),
        ("255-act (const={0})", 6, {0}),
        ("255-act (const={0})", 7, {0}),
        ("255-act (const={0})", 8, {0}),
        ("255-act (const={0})", 9, {0}),
    ]

    for name, sbox in [("NOEKEON gamma", ae.NOEKEON_SBOX_TABLE), ("S_nb2 (v0.4)", ae.SBOX_TABLE)]:
        trails, ineqs = build_divprop_inequalities(sbox)
        wt3_to_wt1 = {
            format(u, "04b"): [format(v, "04b") for v in trails[u] if v.bit_count() == 1]
            for u in range(16)
            if u.bit_count() == 3
        }
        print(
            f"{name:15s}: minimal_trails={sum(len(v) for v in trails.values())}, "
            f"exact_256_ineqs={len(ineqs)}, wt3->wt1={wt3_to_wt1}"
        )
        for label, r, cbits in regimes:
            tags = []
            tot_t = 0.0
            for tb in range(4):
                st, dt = test_divprop_feasibility(ineqs, r, cbits, tb, time_limit=1.5)
                tags.append(st)
                tot_t += dt
            print(f"  {label:26s} R={r}: out[0..3]={tags} ({tot_t:.2f}s)")
    print()


# ---------------------------------------------------------------------------
# P1.4: Exact Bit-Level LAT/WHT Linear Trail-Weight MILP (SK, R=1..4)
# ---------------------------------------------------------------------------


def build_lat_inequalities(
    sbox: tuple[int, ...] | list[int],
) -> list[tuple[list[int], int]]:
    """Generate exact minimal linear inequalities for 10-bit (a[4], b[4], l0, l1).

    Linear weight is -log2(cor^2) = 2*l0 + 2*l1 in {0, 2, 4}.
    """
    valid_set: set[int] = set()
    for a in range(16):
        for b in range(16):
            w = abs(
                sum(
                    1 if ((a & x).bit_count() & 1) == ((b & sbox[x]).bit_count() & 1) else -1
                    for x in range(16)
                )
            )
            if w == 0:
                continue
            if w == 16:
                l0, l1 = 0, 0
            elif w == 8:
                l0, l1 = 1, 0
            elif w == 4:
                l0, l1 = 1, 1
            else:
                raise AssertionError(f"Unexpected WHT magnitude {w}")
            valid_set.add((a << 6) | (b << 2) | (l0 << 1) | l1)

    valid_arr = np.array(sorted(valid_set), dtype=np.int32)
    invalid_arr = np.array([u for u in range(1024) if u not in valid_set], dtype=np.int32)

    cands: dict[tuple[int, int], np.ndarray] = {}
    for u in invalid_arr:
        fm = 0x3FF
        fv = int(u)
        for bit in range(10):
            cm = fm & ~(1 << bit)
            cv = fv & cm
            if not np.any((valid_arr & cm) == cv):
                fm, fv = cm, cv
        if (fm, fv) not in cands:
            cands[(fm, fv)] = (invalid_arr & fm) == fv

    unc = np.ones(len(invalid_arr), dtype=bool)
    selected: list[tuple[int, int]] = []
    items = list(cands.items())
    while np.any(unc):
        best_key = None
        best_cov = None
        best_cnt = -1
        for k, cov in items:
            cnt = int(np.count_nonzero(cov & unc))
            if cnt > best_cnt:
                best_cnt = cnt
                best_key = k
                best_cov = cov
        assert best_key is not None and best_cov is not None and best_cnt > 0
        selected.append(best_key)
        unc &= ~best_cov

    inequalities: list[tuple[list[int], int]] = []
    for fm, fv in selected:
        coeffs = [0] * 10
        rhs = 1
        for b in range(10):
            pos = 9 - b
            if (fm >> pos) & 1:
                if (fv >> pos) & 1:
                    coeffs[b] = -1
                    rhs -= 1
                else:
                    coeffs[b] = 1
        inequalities.append((coeffs, rhs))

    for u in range(1024):
        v = [(u >> (9 - b)) & 1 for b in range(10)]
        sat = all(sum(c[b] * v[b] for b in range(10)) >= rhs for c, rhs in inequalities)
        assert sat == (u in valid_set), f"LAT exactness mismatch at u={u}"

    return inequalities


def _build_mix_x_transpose_bit_taps() -> tuple[list[list[tuple[int, int]]], int]:
    """Return input taps for z_mask = H^T * gamma and bit-level branch number of H^T."""
    ht_bin = [[0] * 16 for _ in range(16)]
    taps: list[list[tuple[int, int]]] = []
    for in_x in range(4):
        for ib in range(4):
            bit_taps: list[tuple[int, int]] = []
            for nx in range(4):
                coeff = ae.H_MATRIX[nx][in_x]
                for ob in range(4):
                    if (ae.gf4_mul(coeff, 1 << ib) >> ob) & 1:
                        bit_taps.append((nx, ob))
                        ht_bin[in_x * 4 + ib][nx * 4 + ob] = 1
            taps.append(bit_taps)

    # Verify (H_bin^T)^2 == I_16 and B_{F_2}(H_bin^T) == 6
    ht_rows = [sum((ht_bin[r][c] << c) for c in range(16)) for r in range(16)]
    for r in range(16):
        for c in range(16):
            dot = sum(ht_bin[r][k] & ht_bin[k][c] for k in range(16)) & 1
            assert dot == (1 if r == c else 0), "(H_bin^T)^2 != I_16"

    min_bb = 99
    for v in range(1, 65536):
        wv = v.bit_count()
        if wv >= min_bb:
            continue
        wo = sum(1 for r in range(16) if (ht_rows[r] & v).bit_count() & 1)
        min_bb = min(min_bb, wv + wo)
    assert min_bb == 6
    return taps, min_bb


def solve_lat_bit_milp(
    rounds: int,
    inequalities: list[tuple[list[int], int]],
    time_limit: float = 15.0,
) -> dict:
    """Solve exact bit-level LAT/WHT-weighted linear trail MILP (SK, R rounds)."""
    assert rounds >= 1
    ht_taps, _ = _build_mix_x_transpose_bit_taps()

    cur = 0

    def alloc(count: int) -> int:
        nonlocal cur
        base = cur
        cur += count
        return base

    base_a = alloc(rounds * 64 * 4)
    base_b = alloc(rounds * 64 * 4)
    base_l0 = alloc(rounds * 64)
    base_l1 = alloc(rounds * 64)
    base_mixd = alloc((rounds - 1) * 16 * 16)
    n_vars = cur

    va = lambda r, j, b_msb: base_a + (r * 64 + j) * 4 + b_msb
    vb = lambda r, j, b_msb: base_b + (r * 64 + j) * 4 + b_msb
    vl0 = lambda r, j: base_l0 + r * 64 + j
    vl1 = lambda r, j: base_l1 + r * 64 + j
    vmixd = lambda r, c, in_idx: base_mixd + (r * 16 + c) * 16 + in_idx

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

    ub_arr = np.ones(n_vars, dtype=float)

    for r in range(rounds):
        for j in range(64):
            vec10 = [
                va(r, j, 0), va(r, j, 1), va(r, j, 2), va(r, j, 3),
                vb(r, j, 0), vb(r, j, 1), vb(r, j, 2), vb(r, j, 3),
                vl0(r, j), vl1(r, j),
            ]
            for coeffs, rhs in inequalities:
                terms = [(vec10[k], float(coeffs[k])) for k in range(10) if coeffs[k] != 0]
                add_row(terms, float(rhs), np.inf)

    # Mask propagation across Shift_r and MixX:
    # beta[inv_shift_r(r, idx(in_x, yy, zz)), ib] == (H^T * alpha_{r+1})[in_x, yy, zz, ib] (mod 2)
    for r in range(rounds - 1):
        for yy in range(4):
            for zz in range(4):
                c = 4 * yy + zz
                for in_idx in range(16):
                    in_x = in_idx >> 2
                    ib_lsb = in_idx & 3
                    ib_msb = 3 - ib_lsb
                    jm_beta = ma.inv_shift_r(r, ma.idx(in_x, yy, zz), 0)
                    d_var = vmixd(r, c, in_idx)
                    taps = ht_taps[in_idx]
                    ub_arr[d_var] = float((len(taps) + 1) // 2)
                    terms: list[tuple[int, float]] = [(vb(r, jm_beta, ib_msb), -1.0), (d_var, -2.0)]
                    for nx, ob_lsb in taps:
                        jm_gamma = ma.idx(nx, yy, zz)
                        terms.append((va(r + 1, jm_gamma, 3 - ob_lsb), 1.0))
                    add_row(terms, 0.0, 0.0)

    # Non-trivial initial mask
    add_row([(va(0, j, b), 1.0) for j in range(64) for b in range(4)], 1.0, np.inf)

    # Objective: linear squared-correlation weight sum(2*l0 + 2*l1)
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[base_l0 : base_l0 + rounds * 64] = 2.0
    c_obj[base_l1 : base_l1 + rounds * 64] = 2.0

    a_mat = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    t0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), ub_arr),
        constraints=LinearConstraint(a_mat, lbs, ubs),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False},
    )
    elapsed = time.perf_counter() - t0

    wt_inc = None
    act_sboxes = None
    if res.x is not None:
        sol = np.rint(res.x).astype(int)
        wt_inc = int(round(float(c_obj @ sol)))
        act_sboxes = int(sol[base_l0 : base_l0 + rounds * 64].sum())

    mip_db = getattr(res, "mip_dual_bound", None)
    dual_lb = (
        int(math.ceil(mip_db - 1e-6))
        if (mip_db is not None and not math.isnan(mip_db) and not math.isinf(mip_db))
        else None
    )
    return {
        "rounds": rounds,
        "optimal": bool(res.success),
        "status": int(res.status),
        "wt_inc": wt_inc,
        "dual_lb": dual_lb,
        "act_sboxes": act_sboxes,
        "time_s": elapsed,
    }


def run_p14_linear_lat_milp() -> None:
    print("=== [P1.4] Exact Bit-Level LAT/WHT Linear Trail-Weight MILP (S_nb2, SK) ===")
    _taps, bb_ht = _build_mix_x_transpose_bit_taps()
    ineqs = build_lat_inequalities(ae.SBOX_TABLE)
    print(
        f"Verified (H_bin^T)^2 = I_16, B_F2(H_bin^T) = {bb_ht}; "
        f"generated & verified {len(ineqs)} exact 10-bit LAT inequalities (1024/1024)."
    )
    sk_trunc_wt = {1: 2, 2: 10, 3: 18, 4: 50}
    for r in (1, 2, 3, 4):
        res = solve_lat_bit_milp(r, ineqs, time_limit=15.0)
        tag = "OPT" if res["optimal"] else f"TIMELIM(st={res['status']})"
        print(
            f"LAT-SK  R={r} | {tag:14s} | wt_inc={str(res['wt_inc']):>3s} "
            f"dual_lb={str(res['dual_lb']):>3s} (trunc_wt={sk_trunc_wt[r]}, act_sbox={res['act_sboxes']}) | {res['time_s']:5.2f}s"
        )
    print()


def main() -> None:
    run_p11_sbox_optimality()
    run_p12_boomerang_comparison()
    run_p13_division_property()
    run_p14_linear_lat_milp()


if __name__ == "__main__":
    main()
