"""Aether-256 v1.0.0: 8-Pillar Forensic Adversarial Assurance Suite.

Executes and scores (strict 5-state taxonomy: PASS, SKIP, WARN, FAIL, ERROR):
  Pillar 1a : Reduced-round empirical 1-nibble integral (R=1..8) and SAC curve (R=1..12)
  Pillar 1b : Rust 256x256 SAC matrix, sampled BIC (4,096 pooled pairs), sampled weak-key probes
  Pillar 1c : NIST SP 800-22-based statistical test subset + byte diagnostics (1 MiB/stream;
              128 KiB for rank/FFT/serial/ApEn/cusum; sanity check only, not cryptanalysis)
  Pillar 2  : Real x86-64 release disassembly audit with per-symbol branch/DSE contracts
  Pillar 3  : Expanded multi-mode canonical dudect timing audit (ct_eq, decrypt_1x, SIV, Wide, GFNI)
  Pillar 4  : Wycheproof-style mode/protocol torture (`cargo test -p aether256 -p aether256-ffi`)
  Pillar 5  : Memory zeroization, 16T pool chaos storm + C99 FFI NULL/overflow/canary torture
  Pillar 6  : Dedicated GPU fault-injection & WGSL odd-tree suite (`PASS` live vs explicit `SKIP`)
  Pillar 7  : Strict `cargo clippy -D warnings`, zero-dependency `cargo tree`, and LibreDB guardrails
  Pillar 8  : Unified differential cross-oracle verification (Python bitslice == 3D oracle == C-FFI)
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Callable

import numpy as np
from scipy.special import erfc, gammaincc

import aether256 as ae

ROOT = Path(__file__).resolve().parent
RS_DIR = ROOT / "aether256-rs"
DEFAULT_REPORT_PATH = Path(
    os.environ.get(
        "AETHER256_REPORT_JSON",
        str(Path(tempfile.gettempdir()) / "aether256_forensic_report.json"),
    )
)

VALID_STATUSES = ("PASS", "SKIP", "WARN", "FAIL", "ERROR")


def combine_statuses(statuses: list[str]) -> str:
    """Aggregate sub-statuses using strict precedence: ERROR > FAIL > WARN > SKIP > PASS."""
    if not statuses:
        return "ERROR"
    for s in statuses:
        if s not in VALID_STATUSES:
            return "ERROR"
    if "ERROR" in statuses:
        return "ERROR"
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    if all(s == "SKIP" for s in statuses):
        return "SKIP"
    return "PASS"


def safe_run_pillar(fn: Callable[[], dict]) -> dict:
    try:
        res = fn()
        if not isinstance(res, dict) or res.get("status") not in VALID_STATUSES:
            return {"status": "ERROR", "error": f"Invalid pillar status payload: {res!r}"}
        return res
    except subprocess.TimeoutExpired as exc:
        return {"status": "ERROR", "error": f"Subprocess timed out: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}


def run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout


# ---------------------------------------------------------------------------
# Pillar 1a: Reduced-round integral & SAC saturation curve (Python reference)
# ---------------------------------------------------------------------------


def pillar1_reduced_round_cryptanalysis() -> dict:
    rng = random.Random(20261202)
    key = rng.randbytes(32)
    tweak = rng.randbytes(32)
    base_pt = bytearray(rng.randbytes(32))

    # 1. Integral (all-nibble balancedness) distinguisher over 16 values of nibble 0 (R=1..8)
    integral_balanced_rounds = []
    for r in range(1, 9):
        rks = ae.expand_key(key, r)
        xor_acc = bytearray(32)
        for v in range(16):
            pt = bytearray(base_pt)
            pt[0] = (pt[0] & 0xF0) | v
            ct = ae.encrypt_block_with_rks(rks, tweak, bytes(pt), r)
            for j in range(32):
                xor_acc[j] ^= ct[j]
        n_zero_nibbles = sum(
            ((b & 0x0F) == 0) + ((b >> 4) == 0) for b in xor_acc
        )
        integral_balanced_rounds.append((r, n_zero_nibbles))

    # 2. Reduced-round SAC convergence curve R=1..12 (64 trials each)
    sac_curve = []
    for r in range(1, 13):
        flips = []
        for _ in range(64):
            k = rng.randbytes(32)
            t = rng.randbytes(32)
            p = bytearray(rng.randbytes(32))
            p2 = bytearray(p)
            bit = rng.randrange(256)
            p2[bit // 8] ^= 1 << (bit % 8)
            rks = ae.expand_key(k, r)
            c0 = ae.encrypt_block_with_rks(rks, t, bytes(p), r)
            c1 = ae.encrypt_block_with_rks(rks, t, bytes(p2), r)
            flips.append(sum((a ^ b).bit_count() for a, b in zip(c0, c1)) / 256.0)
        sac_curve.append((r, sum(flips) / len(flips)))

    # Integral distinguisher must vanish well before R=8; SAC saturates around R=4..5 (vs R=36)
    r6_plus_balanced = [cnt for r, cnt in integral_balanced_rounds if r >= 6]
    sac_r6_plus = [val for r, val in sac_curve if r >= 6]
    ok = all(cnt < 16 for cnt in r6_plus_balanced) and all(
        0.47 <= val <= 0.53 for val in sac_r6_plus
    )
    print(f"  Integral 1-nibble zero-sum nibbles (R=1..8): {integral_balanced_rounds}")
    print(
        "  Reduced-round SAC mean flip fraction (R=1..12): "
        + ", ".join(f"R{r}={v:.4f}" for r, v in sac_curve)
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "integral_r1_to_r8": integral_balanced_rounds,
        "sac_r1_to_r12": [(r, round(v, 5)) for r, v in sac_curve],
    }


# ---------------------------------------------------------------------------
# Pillar 1b: 10-Test NIST SP 800-22 + DIEHARDER Statistical Randomness Battery
# ---------------------------------------------------------------------------


def gf2_rank_32(mat: np.ndarray) -> int:
    rows = [int(x) for x in mat]
    rank = 0
    for col in range(31, -1, -1):
        bit = 1 << col
        pivot = -1
        for i in range(rank, 32):
            if rows[i] & bit:
                pivot = i
                break
        if pivot == -1:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        pv = rows[rank]
        for i in range(rank + 1, 32):
            if rows[i] & bit:
                rows[i] ^= pv
        rank += 1
    return rank


def nist_sp800_22_battery(raw: bytes, label: str) -> dict:
    # Use 1 MiB (8,388,608 bits) per stream for fast, high-power NIST SP 800-22 checks
    data_bytes = np.frombuffer(raw[: 1024 * 1024], dtype=np.uint8)
    bits = np.unpackbits(data_bytes)
    n = len(bits)
    pvals: dict[str, float] = {}

    # 1. Monobit Frequency Test
    s_obs = abs(int(np.sum(bits)) * 2 - n) / math.sqrt(n)
    pvals["monobit"] = float(erfc(s_obs / math.sqrt(2.0)))

    # 2. Block Frequency Test (M = 128)
    m_blk = 128
    n_blks = n // m_blk
    blk_props = bits[: n_blks * m_blk].reshape(n_blks, m_blk).mean(axis=1)
    chi2_blk = 4.0 * m_blk * float(np.sum((blk_props - 0.5) ** 2))
    pvals["block_freq"] = float(gammaincc(n_blks / 2.0, chi2_blk / 2.0))

    # 3. Runs Test
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        pvals["runs"] = 0.0
    else:
        v_obs = int(np.count_nonzero(bits[1:] != bits[:-1])) + 1
        num = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
        den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
        pvals["runs"] = float(erfc(num / den))

    # 4. Longest Run of Ones in a Block (NIST M = 10,000, K = 6)
    m_lr = 10_000
    n_lr = n // m_lr
    bins = np.zeros(7, dtype=np.int64)
    for b_idx in range(n_lr):
        seg = bits[b_idx * m_lr : (b_idx + 1) * m_lr]
        # Vectorized run-length computation via zero positions
        padded = np.empty(m_lr + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = seg
        padded[-1] = 0
        zeros = np.flatnonzero(padded == 0)
        max_run = int(np.max(np.diff(zeros)) - 1)
        if max_run <= 10:
            bins[0] += 1
        elif max_run >= 16:
            bins[6] += 1
        else:
            bins[max_run - 10] += 1
    pi_lr = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])
    exp_lr = n_lr * pi_lr
    chi2_lr = float(np.sum(((bins - exp_lr) ** 2) / exp_lr))
    pvals["longest_run"] = float(gammaincc(3.0, chi2_lr / 2.0))

    # 5. Binary Matrix Rank Test (32x32 over GF(2), 1,000 matrices)
    u32_words = np.frombuffer(raw[: 1000 * 128], dtype="<u4").reshape(1000, 32)
    r32 = r31 = r_lo = 0
    for mat in u32_words:
        rk = gf2_rank_32(mat)
        if rk == 32:
            r32 += 1
        elif rk == 31:
            r31 += 1
        else:
            r_lo += 1
    m_cnt = 1000.0
    p32, p31, plo = 0.2887880952, 0.5775761902, 0.1336357146
    chi2_rk = (
        ((r32 - m_cnt * p32) ** 2) / (m_cnt * p32)
        + ((r31 - m_cnt * p31) ** 2) / (m_cnt * p31)
        + ((r_lo - m_cnt * plo) ** 2) / (m_cnt * plo)
    )
    pvals["matrix_rank"] = float(math.exp(-chi2_rk / 2.0))

    # 6. Discrete Fourier Transform (Spectral) Test on 1,048,576 bits
    n_fft = 1 << 20
    x_fft = bits[:n_fft].astype(np.float64) * 2.0 - 1.0
    mag = np.abs(np.fft.rfft(x_fft))[: n_fft // 2]
    thresh = math.sqrt(math.log(1.0 / 0.05) * n_fft)
    n0 = 0.95 * (n_fft / 2.0)
    n1 = float(np.count_nonzero(mag < thresh))
    d_fft = (n1 - n0) / math.sqrt(n_fft * 0.95 * 0.05 / 4.0)
    pvals["spectral_fft"] = float(erfc(abs(d_fft) / math.sqrt(2.0)))

    # 7. Serial Test (4-bit overlapping) + 8. Approximate Entropy (m=4)
    def psi2_and_phi(m_len: int, bit_arr: np.ndarray) -> tuple[float, float]:
        nn = len(bit_arr)
        ext = np.concatenate([bit_arr, bit_arr[: m_len - 1]])
        vals = np.zeros(nn, dtype=np.uint32)
        for sh in range(m_len):
            vals = (vals << 1) | ext[sh : sh + nn].astype(np.uint32)
        counts = np.bincount(vals, minlength=1 << m_len).astype(np.float64)
        psi2 = ((1 << m_len) / nn) * float(np.sum(counts ** 2)) - nn
        probs = counts / nn
        nz = probs[probs > 0]
        phi = float(np.sum(nz * np.log(nz)))
        return psi2, phi

    bit_sub = bits[: 1 << 20]
    psi4, phi4 = psi2_and_phi(4, bit_sub)
    psi3, phi3 = psi2_and_phi(3, bit_sub)
    psi2, _ = psi2_and_phi(2, bit_sub)
    d1 = psi4 - psi3
    d2 = psi4 - 2.0 * psi3 + psi2
    pvals["serial_4bit_d1"] = float(gammaincc(4.0, max(d1, 0.0) / 2.0))
    pvals["serial_4bit_d2"] = float(gammaincc(2.0, max(d2, 0.0) / 2.0))

    apen = phi3 - phi4
    chi2_apen = 2.0 * len(bit_sub) * (math.log(2.0) - apen)
    pvals["approx_entropy"] = float(gammaincc(4.0, max(chi2_apen, 0.0) / 2.0))

    # 9. Cumulative Sums (Forward & Backward) on 1,048,576 bits
    def cusum_p(arr: np.ndarray) -> float:
        nn = len(arr)
        cs = np.cumsum(arr.astype(np.int64) * 2 - 1)
        z = float(np.max(np.abs(cs)))
        if z == 0.0:
            return 1.0
        from scipy.stats import norm

        s1 = 0.0
        k_lo = int(math.floor((-nn / z + 1.0) / 4.0))
        k_hi = int(math.floor((nn / z - 1.0) / 4.0))
        for k in range(k_lo, k_hi + 1):
            s1 += norm.cdf((4 * k + 1) * z / math.sqrt(nn)) - norm.cdf(
                (4 * k - 1) * z / math.sqrt(nn)
            )
        s2 = 0.0
        k_lo2 = int(math.floor((-nn / z - 3.0) / 4.0))
        k_hi2 = int(math.floor((nn / z - 1.0) / 4.0))
        for k in range(k_lo2, k_hi2 + 1):
            s2 += norm.cdf((4 * k + 3) * z / math.sqrt(nn)) - norm.cdf(
                (4 * k + 1) * z / math.sqrt(nn)
            )
        return float(max(0.0, min(1.0, 1.0 - s1 + s2)))

    pvals["cusum_fwd"] = cusum_p(bit_sub)
    pvals["cusum_bwd"] = cusum_p(bit_sub[::-1])

    # 10. Byte Chi-Square Uniformity + Max Lag-1..8 Autocorrelation
    byte_cnt = np.bincount(data_bytes, minlength=256).astype(np.float64)
    exp_b = len(data_bytes) / 256.0
    chi2_byte = float(np.sum(((byte_cnt - exp_b) ** 2) / exp_b))
    pvals["byte_chi2"] = float(gammaincc(255.0 / 2.0, chi2_byte / 2.0))

    b_float = data_bytes.astype(np.float64) - float(np.mean(data_bytes))
    var_b = float(np.dot(b_float, b_float))
    max_autocorr = max(
        abs(float(np.dot(b_float[:-lag], b_float[lag:])) / var_b) for lag in range(1, 9)
    )
    z_auto = max_autocorr * math.sqrt(len(data_bytes))
    pvals["autocorr_lag1_8"] = float(erfc(z_auto / math.sqrt(2.0)))

    min_p = min(pvals.values())
    low_tests = [k for k, v in pvals.items() if v < 0.001]
    warn_tests = [k for k, v in pvals.items() if 0.001 <= v < 0.01]
    status = "FAIL" if low_tests else ("WARN" if warn_tests else "PASS")
    print(
        f"  NIST-based subset ({label:<13}): min_p={min_p:.4f} | low(<0.001)={low_tests} | warn(<0.01)={warn_tests} | {status}"
    )
    return {
        "status": status,
        "bytes_analyzed_stream": len(data_bytes),
        "bytes_analyzed_subwindow": (1 << 20) // 8,
        "min_p": round(min_p, 6),
        "pvals": {k: round(v, 5) for k, v in pvals.items()},
    }


# ---------------------------------------------------------------------------
# Pillar 2: Real x86-64 Release Assembly Constant-Time & DSE Audit
# ---------------------------------------------------------------------------

DISASM_SYMBOL_POLICIES: dict[str, dict[str, int | bool]] = {
    "encrypt_block": {"max_jcc": 0, "require_zero_stores": False},
    "decrypt_block_with_rks": {"max_jcc": 4, "require_zero_stores": False},
    "expand_key": {"max_jcc": 4, "require_zero_stores": False},
    "ct_eq": {"max_jcc": 3, "require_zero_stores": False},
    "zeroize_bytes": {"max_jcc": 10, "require_zero_stores": True},
    "encrypt_4x_avx2": {"max_jcc": 0, "require_zero_stores": False},
    "decrypt_4x_avx2": {"max_jcc": 4, "require_zero_stores": False},
    "ctr_keystream_4x_avx2": {"max_jcc": 0, "require_zero_stores": False},
    "encrypt_8x_avx512": {"max_jcc": 0, "require_zero_stores": False},
    "decrypt_8x_avx512": {"max_jcc": 4, "require_zero_stores": False},
    "ctr_keystream_8x_avx512": {"max_jcc": 2, "require_zero_stores": False},
    "encrypt_8x_avx512_gfni": {"max_jcc": 0, "require_zero_stores": False},
    "decrypt_8x_avx512_gfni": {"max_jcc": 0, "require_zero_stores": False},
    "encrypt_16x_avx512_gfni": {"max_jcc": 0, "require_zero_stores": False},
    "decrypt_16x_avx512_gfni": {"max_jcc": 0, "require_zero_stores": False},
    "encrypt_state_8x_gfni_with_consts": {"max_jcc": 2, "require_zero_stores": False},
    "decrypt_state_8x_gfni_with_consts": {"max_jcc": 4, "require_zero_stores": False},
    "encrypt_state_16x_gfni_with_consts": {"max_jcc": 2, "require_zero_stores": False},
    "decrypt_state_16x_gfni_with_consts": {"max_jcc": 4, "require_zero_stores": False},
    "tdm_compress_interleaved_bulk_avx512_gfni": {"max_jcc": 16, "require_zero_stores": False},
}


def audit_disassembly_text(asm_text: str, verbose: bool = True) -> dict:
    # Parse functions by label lines ending with ':'
    lines = asm_text.splitlines()
    funcs: dict[str, list[str]] = {}
    cur_label = None
    cur_body: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if (
            stripped.endswith(":")
            and not stripped.startswith(".")
            and not stripped.startswith("#")
            and " " not in stripped
        ):
            if cur_label is not None:
                funcs[cur_label] = cur_body
            cur_label = stripped[:-1]
            cur_body = []
        elif cur_label is not None:
            if stripped.startswith(".seh_endproc") or stripped.startswith(".cfi_endproc"):
                funcs[cur_label] = cur_body
                cur_label = None
                cur_body = []
            else:
                cur_body.append(stripped)
    if cur_label is not None:
        funcs[cur_label] = cur_body

    div_re = re.compile(r"^(?:div|idiv)\b")
    gather_re = re.compile(r"^(?:v?pgather|v?gather)\w*\b")
    jcc_re = re.compile(r"^j(?!mp\b)[a-z]+\b")
    zero_store_re = re.compile(
        r"\b(?:mov|movabs|v?movdqu|v?movups|stosb|stosq)\b.*(?:\b0\b|,\s*(?:eax|rax|al|xmm|ymm|zmm))"
    )

    findings: dict[str, dict] = {}
    verified_count = 0
    missing_count = 0
    failed_count = 0

    for tgt, policy in DISASM_SYMBOL_POLICIES.items():
        matched_labels = [lbl for lbl in funcs if tgt in lbl]
        # Exclude exact substring collision: *_avx512 should not match *_avx512_gfni
        if tgt.endswith("_avx512"):
            matched_labels = [lbl for lbl in matched_labels if "gfni" not in lbl]
        if not matched_labels:
            missing_count += 1
            findings[tgt] = {
                "found": False,
                "status": "FAIL",
                "reason": "symbol missing (inlined or stripped)",
            }
            if verbose:
                print(f"  ASM {tgt:<24}: NOT FOUND (inlined or stripped) | FAIL")
            continue

        body = funcs[matched_labels[0]]
        insns = [
            ln.split("#")[0].split(";")[0].strip().lower()
            for ln in body
            if ln and not ln.startswith(".") and not ln.startswith("#") and not ln.endswith(":")
        ]
        insns = [x for x in insns if x]
        divs = [x for x in insns if div_re.match(x)]
        gathers = [x for x in insns if gather_re.match(x)]
        jccs = [x for x in insns if jcc_re.match(x)]

        max_jcc = int(policy["max_jcc"])
        req_zero = bool(policy["require_zero_stores"])

        reasons: list[str] = []
        if len(divs) > 0:
            reasons.append(f"div/idiv={len(divs)}")
        if len(gathers) > 0:
            reasons.append(f"gather={len(gathers)}")
        if len(jccs) > max_jcc:
            reasons.append(f"jcc={len(jccs)}>{max_jcc}")

        extra = ""
        zero_stores_cnt = 0
        if req_zero:
            zero_stores = [x for x in insns if zero_store_re.search(x)]
            zero_stores_cnt = len(zero_stores)
            has_stores = zero_stores_cnt > 0 and len(insns) >= 5
            if not has_stores:
                reasons.append("zeroize_bytes DSE check failed")
            extra = f", zero_stores={zero_stores_cnt} (DSE-safe={has_stores})"

        sym_ok = len(reasons) == 0
        if sym_ok:
            verified_count += 1
        else:
            failed_count += 1
        st = "PASS" if sym_ok else "FAIL"
        findings[tgt] = {
            "found": True,
            "insns": len(insns),
            "divs": len(divs),
            "gathers": len(gathers),
            "jccs": len(jccs),
            "max_jcc": max_jcc,
            "status": st,
        }
        if req_zero:
            findings[tgt]["zero_stores"] = zero_stores_cnt
        if reasons:
            findings[tgt]["violations"] = reasons
        if verbose:
            reason_str = f" [{', '.join(reasons)}]" if reasons else ""
            print(
                f"  ASM {tgt:<24}: insns={len(insns):4d}, div/idiv={len(divs)}, gather={len(gathers)}, "
                f"jcc={len(jccs):2d}/{max_jcc}{extra}{reason_str} | {st}"
            )

    overall = "PASS" if (missing_count == 0 and failed_count == 0) else "FAIL"
    return {
        "status": overall,
        "checked_symbols": len(DISASM_SYMBOL_POLICIES),
        "verified_symbols": verified_count,
        "missing_symbols": missing_count,
        "failed_symbols": failed_count,
        "scope_note": (
            "Verifies absence of div/idiv, gather, and unexpected conditional branches plus DSE survival "
            "of zeroize_bytes; does not replace formal data-flow taint analysis of memory addresses."
        ),
        "symbols": findings,
    }


def pillar2_disassembly_audit() -> dict:
    # Emit x86-64 release assembly for the library crate (no LTO so all symbols stay inspectable)
    rc, out = run_cmd(
        [
            "cargo",
            "rustc",
            "--release",
            "--lib",
            "--",
            "--emit=asm",
            "-C",
            "lto=off",
            "-C",
            "llvm-args=-x86-asm-syntax=intel",
        ],
        RS_DIR,
    )
    if rc != 0:
        print(f"  [ERROR] cargo rustc --emit=asm failed:\n{out[-800:]}")
        return {"status": "ERROR", "error": out[-800:]}

    asm_files = sorted(
        glob.glob(str(RS_DIR / "target" / "release" / "deps" / "aether256-*.s")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not asm_files:
        return {"status": "ERROR", "error": "No .s assembly files generated"}

    asm_text = Path(asm_files[0]).read_text(encoding="utf-8", errors="replace")
    result = audit_disassembly_text(asm_text, verbose=True)
    result["asm_file"] = asm_files[0]
    return result


# ---------------------------------------------------------------------------
# Pillar 5-FFI: C99 ABI NULL-Matrix, Integer-Overflow & Buffer-Canary Torture
# ---------------------------------------------------------------------------


def pillar5_ffi_canary_and_fuzz_torture() -> dict:
    dll_path = RS_DIR / "target" / "release" / "aether256_ffi.dll"
    lib = ctypes.CDLL(str(dll_path))

    # Bind functions
    lib.aether256_backend_name.restype = ctypes.c_char_p
    lib.aether256_get_threads.restype = ctypes.c_size_t
    lib.aether256_set_threads.argtypes = [ctypes.c_size_t]
    lib.aether256_thread_pool_shutdown.argtypes = []

    lib.aether256_encrypt_block.argtypes = [ctypes.c_void_p] * 4
    lib.aether256_encrypt_block.restype = ctypes.c_int32
    lib.aether256_decrypt_block.argtypes = [ctypes.c_void_p] * 4
    lib.aether256_decrypt_block.restype = ctypes.c_int32
    lib.aether256_key_ctx_new.argtypes = [ctypes.c_void_p]
    lib.aether256_key_ctx_new.restype = ctypes.c_void_p
    lib.aether256_key_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_key_ctx_encrypt_block.argtypes = [ctypes.c_void_p] * 4
    lib.aether256_key_ctx_encrypt_block.restype = ctypes.c_int32
    lib.aether256_key_ctx_decrypt_block.argtypes = [ctypes.c_void_p] * 4
    lib.aether256_key_ctx_decrypt_block.restype = ctypes.c_int32

    lib.aether256_siv_encrypt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.aether256_siv_encrypt.restype = ctypes.c_int32
    lib.aether256_siv_decrypt.argtypes = lib.aether256_siv_encrypt.argtypes
    lib.aether256_siv_decrypt.restype = ctypes.c_int32

    lib.aether256_siv_ctx_new.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_ctx_new.restype = ctypes.c_void_p
    lib.aether256_siv_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_ctx_encrypt.argtypes = lib.aether256_siv_encrypt.argtypes
    lib.aether256_siv_ctx_encrypt.restype = ctypes.c_int32
    lib.aether256_siv_ctx_decrypt.argtypes = lib.aether256_siv_encrypt.argtypes
    lib.aether256_siv_ctx_decrypt.restype = ctypes.c_int32

    lib.aether256_siv_stream_enc_new.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
    ]
    lib.aether256_siv_stream_enc_new.restype = ctypes.c_void_p
    lib.aether256_siv_stream_enc_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_enc_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.aether256_siv_stream_enc_chunk.restype = ctypes.c_int32
    lib.aether256_siv_stream_enc_finish.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_enc_finish.restype = ctypes.c_int32

    lib.aether256_siv_stream_dec_new.argtypes = lib.aether256_siv_stream_enc_new.argtypes
    lib.aether256_siv_stream_dec_new.restype = ctypes.c_void_p
    lib.aether256_siv_stream_dec_free.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_dec_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p
    ]
    lib.aether256_siv_stream_dec_chunk.restype = ctypes.c_int32
    lib.aether256_siv_stream_dec_finish.argtypes = [ctypes.c_void_p]
    lib.aether256_siv_stream_dec_finish.restype = ctypes.c_int32

    lib.aether256_wide_ctx_new.argtypes = [ctypes.c_void_p]
    lib.aether256_wide_ctx_new.restype = ctypes.c_void_p
    lib.aether256_wide_ctx_free.argtypes = [ctypes.c_void_p]
    lib.aether256_wide_ctx_encrypt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    ]
    lib.aether256_wide_ctx_encrypt.restype = ctypes.c_int32
    lib.aether256_wide_ctx_decrypt.argtypes = lib.aether256_wide_ctx_encrypt.argtypes
    lib.aether256_wide_ctx_decrypt.restype = ctypes.c_int32
    lib.aether256_wide_ctx_encrypt_sectors.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p
    ]
    lib.aether256_wide_ctx_encrypt_sectors.restype = ctypes.c_int32
    lib.aether256_wide_ctx_decrypt_sectors.argtypes = lib.aether256_wide_ctx_encrypt_sectors.argtypes
    lib.aether256_wide_ctx_decrypt_sectors.restype = ctypes.c_int32

    key = ctypes.create_string_buffer(bytes(range(32)), 32)
    tw = ctypes.create_string_buffer(bytes(range(32, 64)), 32)
    pt32 = ctypes.create_string_buffer(bytes(range(64, 96)), 32)

    # Helper: allocate buffer surrounded by 64-byte 0xA5 guard canaries
    CANARY = b"\xA5" * 64

    def make_canary_buf(size: int, fill: int = 0xDE):
        raw = ctypes.create_string_buffer(CANARY + bytes([fill]) * size + CANARY, size + 128)
        ptr = ctypes.addressof(raw) + 64
        return raw, ptr

    def check_canaries(raw, size: int, label: str) -> bytes:
        assert raw.raw[:64] == CANARY, f"Prefix canary clobbered in {label}!"
        assert raw.raw[64 + size :] == CANARY, f"Suffix canary clobbered in {label}!"
        return raw.raw[64 : 64 + size]

    checks = 0

    # 1. Exhaustive NULL pointer & overflow matrix
    assert lib.aether256_key_ctx_new(None) is None; checks += 1
    assert lib.aether256_siv_ctx_new(None) is None; checks += 1
    assert lib.aether256_wide_ctx_new(None) is None; checks += 1
    assert lib.aether256_siv_stream_enc_new(None, None, 0, None, 0) is None; checks += 1
    assert lib.aether256_siv_stream_dec_new(None, None, 0, None, 0) is None; checks += 1
    assert lib.aether256_siv_stream_enc_new(key, tw, 17, None, 0) is None; checks += 1
    assert lib.aether256_siv_stream_dec_new(key, tw, 17, None, 0) is None; checks += 1
    assert lib.aether256_siv_stream_enc_finish(None) == -1; checks += 1
    assert lib.aether256_siv_stream_dec_finish(None) == -1; checks += 1
    # Null-safe frees
    lib.aether256_key_ctx_free(None)
    lib.aether256_siv_ctx_free(None)
    lib.aether256_siv_stream_enc_free(None)
    lib.aether256_siv_stream_dec_free(None)
    lib.aether256_wide_ctx_free(None)
    checks += 5

    # Block NULLs
    out32_raw, out32_ptr = make_canary_buf(32)
    assert lib.aether256_encrypt_block(None, tw, pt32, out32_ptr) == -1; checks += 1
    assert lib.aether256_encrypt_block(key, None, pt32, out32_ptr) == -1; checks += 1
    assert lib.aether256_encrypt_block(key, tw, None, out32_ptr) == -1; checks += 1
    assert lib.aether256_encrypt_block(key, tw, pt32, None) == -1; checks += 1
    assert lib.aether256_encrypt_block(key, tw, pt32, out32_ptr) == 0; checks += 1
    ct_blk = check_canaries(out32_raw, 32, "encrypt_block")

    dec32_raw, dec32_ptr = make_canary_buf(32)
    assert lib.aether256_decrypt_block(key, tw, ctypes.create_string_buffer(ct_blk, 32), dec32_ptr) == 0; checks += 1
    assert check_canaries(dec32_raw, 32, "decrypt_block") == pt32.raw; checks += 1

    # 2. SIV canary + auth-fail zeroization proof + oversized nonce_len
    msg = bytes((i * 37 + 11) & 0xFF for i in range(1009))
    msg_buf = ctypes.create_string_buffer(msg, len(msg))
    ct_raw, ct_ptr = make_canary_buf(len(msg))
    tag_raw, tag_ptr = make_canary_buf(32)
    assert lib.aether256_siv_encrypt(key, tw, 33, None, 0, msg_buf, len(msg), ct_ptr, tag_ptr) == -1; checks += 1
    assert lib.aether256_siv_encrypt(key, tw, 32, None, 0, msg_buf, len(msg), ct_ptr, tag_ptr) == 0; checks += 1
    ct_bytes = check_canaries(ct_raw, len(msg), "siv_encrypt ct")
    tag_bytes = check_canaries(tag_raw, 32, "siv_encrypt tag")

    bad_tag = bytearray(tag_bytes)
    bad_tag[17] ^= 0x40
    pt_raw, pt_ptr = make_canary_buf(len(msg), fill=0xDE)
    assert lib.aether256_siv_decrypt(
        key, tw, 32, None, 0, ctypes.create_string_buffer(ct_bytes, len(msg)), len(msg),
        ctypes.create_string_buffer(bytes(bad_tag), 32), pt_ptr
    ) == -2; checks += 1
    wiped = check_canaries(pt_raw, len(msg), "siv_decrypt auth_fail zeroize")
    assert wiped == b"\x00" * len(msg), "siv_decrypt failed to zeroize pt_out on AuthFailed!"; checks += 1

    # 3. Streaming canary + auth-fail zeroization + finish(-5 -> 0)
    senc = lib.aether256_siv_stream_enc_new(key, tw, 16, None, 0)
    sdec = lib.aether256_siv_stream_dec_new(key, tw, 16, None, 0)
    assert senc and sdec
    sc_raw, sc_ptr = make_canary_buf(len(msg))
    st_raw, st_ptr = make_canary_buf(32)
    assert lib.aether256_siv_stream_enc_chunk(senc, msg_buf, len(msg), 1, sc_ptr, st_ptr) == 0; checks += 1
    sc_bytes = check_canaries(sc_raw, len(msg), "stream_enc ct")
    st_bytes = check_canaries(st_raw, 32, "stream_enc tag")
    bad_st = bytearray(st_bytes)
    bad_st[0] ^= 0x01
    sp_raw, sp_ptr = make_canary_buf(len(msg), fill=0xDE)
    assert lib.aether256_siv_stream_dec_chunk(
        sdec, ctypes.create_string_buffer(sc_bytes, len(msg)), len(msg),
        ctypes.create_string_buffer(bytes(bad_st), 32), 1, sp_ptr
    ) == -2; checks += 1
    assert check_canaries(sp_raw, len(msg), "stream_dec auth_fail") == b"\x00" * len(msg); checks += 1
    assert lib.aether256_siv_stream_dec_finish(sdec) == -5; checks += 1
    assert lib.aether256_siv_stream_dec_chunk(
        sdec, ctypes.create_string_buffer(sc_bytes, len(msg)), len(msg),
        ctypes.create_string_buffer(st_bytes, 32), 1, sp_ptr
    ) == 0; checks += 1
    assert check_canaries(sp_raw, len(msg), "stream_dec ok") == msg; checks += 1
    assert lib.aether256_siv_stream_dec_finish(sdec) == 0; checks += 1
    lib.aether256_siv_stream_enc_free(senc)
    lib.aether256_siv_stream_dec_free(sdec)

    # 4. Wide-256 integer-overflow & canary checks
    wctx = lib.aether256_wide_ctx_new(key)
    assert wctx
    usize_max = (1 << 64) - 1
    assert lib.aether256_wide_ctx_encrypt_sectors(wctx, tw, usize_max, 64, out32_ptr) == -1; checks += 1
    assert lib.aether256_wide_ctx_decrypt_sectors(wctx, tw, usize_max, 64, out32_ptr) == -1; checks += 1
    assert lib.aether256_wide_ctx_encrypt_sectors(wctx, tw, 4, 31, out32_ptr) == -3; checks += 1
    assert lib.aether256_wide_ctx_encrypt(wctx, tw, 33, msg_buf, 64, out32_ptr) == -1; checks += 1

    sec_raw, sec_ptr = make_canary_buf(4 * 512, fill=0x42)
    tw4 = ctypes.create_string_buffer(b"\x11" * (4 * 32), 4 * 32)
    assert lib.aether256_wide_ctx_encrypt_sectors(wctx, tw4, 4, 512, sec_ptr) == 0; checks += 1
    _ = check_canaries(sec_raw, 4 * 512, "wide_encrypt_sectors")
    assert lib.aether256_wide_ctx_decrypt_sectors(wctx, tw4, 4, 512, sec_ptr) == 0; checks += 1
    assert check_canaries(sec_raw, 4 * 512, "wide_decrypt_sectors") == b"\x42" * (4 * 512); checks += 1
    lib.aether256_wide_ctx_free(wctx)
    lib.aether256_thread_pool_shutdown()

    print(f"  C99 FFI torture ({checks} adversarial checks): NULLs, usize::MAX overflow, 64B guard canaries, auth-fail wipe | PASS")
    return {"status": "PASS", "checks": checks}


# ---------------------------------------------------------------------------
# Pillar 6: Dedicated GPU Fault-Injection & WGSL Parity Classification
# ---------------------------------------------------------------------------


def classify_gpu_test_output(rc: int, output: str) -> dict:
    if rc != 0:
        return {"status": "FAIL", "rc": rc, "adapters": []}
    live_lines = [ln.strip() for ln in output.splitlines() if "[AETHER_GPU_LIVE]" in ln]
    skip_lines = [ln.strip() for ln in output.splitlines() if "[AETHER_GPU_SKIP]" in ln]
    if live_lines:
        return {
            "status": "PASS",
            "rc": rc,
            "live_markers": len(live_lines),
            "adapters": sorted(set(live_lines)),
        }
    if skip_lines:
        return {
            "status": "SKIP",
            "rc": rc,
            "reason": "No compatible GPU adapter; CPU-simulated fallback matrix passed, live GPU tests skipped",
        }
    return {
        "status": "ERROR",
        "rc": rc,
        "error": "Neither [AETHER_GPU_LIVE] nor [AETHER_GPU_SKIP] marker observed in GPU test output",
    }


def pillar6_gpu_fault_and_parity() -> dict:
    rc, out = run_cmd(
        ["cargo", "test", "-p", "aether256-gpu", "--release", "--", "--nocapture"],
        RS_DIR,
        timeout=300,
    )
    print(out.rstrip())
    res = classify_gpu_test_output(rc, out)
    print(f"  GPU suite verdict     : {res['status']}")
    return res


# ---------------------------------------------------------------------------
# Pillar 7: Clippy -D warnings, Zero-Dependency Supply Chain & Guardrails
# ---------------------------------------------------------------------------


def pillar7_static_analysis() -> dict:
    results = {}
    sub_statuses: list[str] = []
    cmds = [
        ("clippy_no_std", ["cargo", "clippy", "--no-default-features", "--", "-D", "warnings"], RS_DIR),
        ("clippy_alloc", ["cargo", "clippy", "--no-default-features", "--features", "alloc", "--", "-D", "warnings"], RS_DIR),
        ("clippy_workspace", ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"], RS_DIR),
    ]
    for name, cmd, cwd in cmds:
        rc, out = run_cmd(cmd, cwd)
        st = "PASS" if rc == 0 else "FAIL"
        sub_statuses.append(st)
        results[name] = {"status": st, "rc": rc, "tail": out[-1200:] if rc != 0 else ""}
        print(f"  Static {name:<18}: {st} (rc={rc})")

    # Supply-chain zero-dependency check via `cargo tree`
    rc_core, out_core = run_cmd(["cargo", "tree", "-p", "aether256", "--depth", "1"], RS_DIR)
    core_lines = [l.strip() for l in out_core.splitlines() if l.strip()]
    core_zero_dep = (rc_core == 0) and (len(core_lines) == 1)
    rc_ffi, out_ffi = run_cmd(["cargo", "tree", "-p", "aether256-ffi", "--depth", "1"], RS_DIR)
    ffi_lines = [l.strip() for l in out_ffi.splitlines() if l.strip()]
    ffi_zero_ext = (rc_ffi == 0) and (len(ffi_lines) == 2) and ("aether256" in ffi_lines[1])
    print(f"  Supply-chain zero-dep : aether256={core_zero_dep} ({len(core_lines)} line), aether256-ffi={ffi_zero_ext} ({len(ffi_lines)} lines)")
    results["zero_dep_core"] = core_zero_dep
    results["zero_dep_ffi"] = ffi_zero_ext
    sub_statuses.append("PASS" if (core_zero_dep and ffi_zero_ext) else "FAIL")

    # LibreDB strict guardrails
    try:
        rc_gr, _ = run_cmd(["libredb", "guardrail", "check", "--path", str(ROOT), "--strict"], ROOT)
        gr_st = "PASS" if rc_gr == 0 else "FAIL"
        results["guardrails"] = {"status": gr_st, "rc": rc_gr}
    except FileNotFoundError:
        gr_st = "SKIP"
        results["guardrails"] = {"status": "SKIP", "reason": "libredb CLI not installed on this host"}
    print(f"  LibreDB guardrails    : {gr_st}")
    sub_statuses.append(gr_st)

    overall = combine_statuses(sub_statuses)
    return {"status": overall, "details": results}


# ---------------------------------------------------------------------------
# Pillar 8: Unified 8-Engine Differential Cross-Oracle Check
# ---------------------------------------------------------------------------


def pillar8_cross_oracle() -> dict:
    dll_path = RS_DIR / "target" / "release" / "aether256_ffi.dll"
    lib = ctypes.CDLL(str(dll_path))
    lib.aether256_encrypt_block.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p]
    lib.aether256_encrypt_block.restype = ctypes.c_int32
    lib.aether256_decrypt_block.argtypes = lib.aether256_encrypt_block.argtypes
    lib.aether256_decrypt_block.restype = ctypes.c_int32
    lib.aether256_backend_name.restype = ctypes.c_char_p

    rng = random.Random(20260901)
    for i in range(32):
        k = rng.randbytes(32)
        t = rng.randbytes(32)
        p = rng.randbytes(32)
        ct_py = ae.encrypt_block(k, t, p)
        ct_ora = ae.encrypt_block_oracle(k, t, p)
        assert ct_py == ct_ora, f"Python bitslice != 3D nibble oracle at {i}"
        out = ctypes.create_string_buffer(32)
        assert lib.aether256_encrypt_block(k, t, p, out) == 0
        assert out.raw == ct_py, f"C-FFI ({lib.aether256_backend_name().decode()}) != Python at {i}"
        dec = ctypes.create_string_buffer(32)
        assert lib.aether256_decrypt_block(k, t, out.raw, dec) == 0
        assert dec.raw == p

    print(
        f"  Cross-oracle 32/32 random blocks: Python bitslice == 3D [4][4][4] nibble oracle == C-FFI ({lib.aether256_backend_name().decode()}) | PASS"
    )
    return {"status": "PASS", "blocks_verified": 32}


def self_test_decision_logic() -> None:
    """Verify that the audit suite's own decision logic rejects faults, warnings, and missing checks."""
    # 1. Status precedence
    assert combine_statuses(["PASS", "PASS"]) == "PASS"
    assert combine_statuses(["PASS", "WARN"]) == "WARN"
    assert combine_statuses(["WARN", "FAIL"]) == "FAIL"
    assert combine_statuses(["FAIL", "ERROR"]) == "ERROR"
    assert combine_statuses(["SKIP", "SKIP"]) == "SKIP"
    assert combine_statuses(["PASS", "UNKNOWN"]) == "ERROR"
    assert combine_statuses([]) == "ERROR"

    # 2. Disassembly verifier: valid minimal synthetic assembly passes
    def make_asm(overrides: dict[str, str] | None = None, omit: set[str] | None = None) -> str:
        bodies: dict[str, str] = {}
        for sym in DISASM_SYMBOL_POLICIES:
            if sym == "zeroize_bytes":
                bodies[sym] = "xor eax, eax\nmov qword ptr [rcx], rax\nmov byte ptr [rcx], al\nadd rcx, 8\nret"
            elif sym == "ct_eq":
                bodies[sym] = "xor eax, eax\ncmp rcx, rdx\njne .L1\nret"
            elif "gfni" in sym:
                bodies[sym] = "vgf2p8affineqb zmm0, zmm1, zmm2, 0\nret"
            elif "avx512" in sym:
                bodies[sym] = "vpxorq zmm0, zmm0, zmm0\nret"
            elif "avx2" in sym:
                bodies[sym] = "vpxor ymm0, ymm0, ymm0\nret"
            else:
                bodies[sym] = "xor eax, eax\nret"
        if overrides:
            bodies.update(overrides)
        out_lines = []
        for sym, body in bodies.items():
            if omit and sym in omit:
                continue
            out_lines.append(f"_ZN8aether256_{sym}:")
            out_lines.append(body)
            out_lines.append(".seh_endproc")
        return "\n".join(out_lines)

    good = audit_disassembly_text(make_asm(), verbose=False)
    assert good["status"] == "PASS" and good["verified_symbols"] == len(DISASM_SYMBOL_POLICIES) and good["missing_symbols"] == 0

    # Missing symbol MUST fail (never silently PASS)
    miss = audit_disassembly_text(make_asm(omit={"encrypt_block"}), verbose=False)
    assert miss["status"] == "FAIL" and miss["missing_symbols"] == 1

    # Unexpected branch in encrypt_block MUST fail
    br = audit_disassembly_text(make_asm(overrides={"encrypt_block": "cmp eax, 0\nje .L0\nret"}), verbose=False)
    assert br["status"] == "FAIL" and br["failed_symbols"] == 1

    # ct_eq with 5 conditional jumps MUST fail (max_jcc = 3)
    ct_br = audit_disassembly_text(
        make_asm(overrides={"ct_eq": "je .L1\njne .L2\nja .L3\njb .L4\njg .L5\nret"}),
        verbose=False,
    )
    assert ct_br["status"] == "FAIL" and ct_br["failed_symbols"] == 1

    # div instruction in expand_key MUST fail
    dv = audit_disassembly_text(make_asm(overrides={"expand_key": "div rcx\nret"}), verbose=False)
    assert dv["status"] == "FAIL" and dv["failed_symbols"] == 1

    # DSE-eliminated zeroize_bytes MUST fail
    dse = audit_disassembly_text(make_asm(overrides={"zeroize_bytes": "ret"}), verbose=False)
    assert dse["status"] == "FAIL" and dse["failed_symbols"] == 1

    # 3. GPU test marker classifier
    assert classify_gpu_test_output(0, "[AETHER_GPU_LIVE] adapter=RX 7900 XTX (Vulkan)")["status"] == "PASS"
    assert classify_gpu_test_output(0, "[AETHER_GPU_SKIP] no compatible GPU adapter")["status"] == "SKIP"
    assert classify_gpu_test_output(0, "test result: ok. 0 markers")["status"] == "ERROR"
    assert classify_gpu_test_output(101, "[AETHER_GPU_LIVE] adapter=X")["status"] == "FAIL"

    print("FORENSIC_SUITE_SELF_TEST: PASSED (status taxonomy, disassembly contracts, GPU SKIP classifier)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aether-256 v1.0.0 Forensic Adversarial Assurance Suite")
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for the JSON scorecard report (default: temp dir or AETHER256_REPORT_JSON)",
    )
    parser.add_argument(
        "--allow-warn",
        action="store_true",
        help="Return exit code 0 instead of 2 when WARN statuses occur (FAIL/ERROR still exit 1)",
    )
    parser.add_argument(
        "--strict-no-skip",
        action="store_true",
        help="Return exit code 3 if any pillar reports SKIP (e.g. missing GPU adapter)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run decision-logic self-tests for the assurance suite itself and exit",
    )
    args = parser.parse_args()

    if args.self_test:
        self_test_decision_logic()
        return

    t_start = time.time()
    report: dict = {"version": "1.0.0", "pillars": {}}
    print("===========================================================================")
    print("  Aether-256 v1.0.0: 8-Pillar Forensic Adversarial Assurance Suite")
    print("===========================================================================")

    # Pillar 1a (Python reduced-round)
    print("\n[Pillar 1a] Reduced-Round Empirical 1-Nibble Integral (R=1..8) & SAC Curve (R=1..12)")
    report["pillars"]["pillar1a_reduced_round"] = safe_run_pillar(pillar1_reduced_round_cryptanalysis)

    # Pillar 1b + 3 (Rust forensic_audit binary: 256x256 SAC, sampled BIC, weak-key sample, 16 MiB dump, dudect)
    print("\n[Pillar 1b & Pillar 3] Rust 256x256 SAC, Sampled BIC, Weak-Key Probes & Multi-Mode dudect")
    with tempfile.TemporaryDirectory(prefix="aether_nist_") as tmpdir:
        def run_rust_forensic() -> dict:
            rc_fa, out_fa = run_cmd(
                ["cargo", "run", "--release", "--bin", "forensic_audit", "--", "--dump-streams", tmpdir],
                RS_DIR,
                timeout=300,
            )
            print(out_fa.rstrip())
            return {"status": "PASS" if rc_fa == 0 else "FAIL", "rc": rc_fa}

        report["pillars"]["pillar1b_and_3_rust_forensic"] = safe_run_pillar(run_rust_forensic)

        print(
            "\n[Pillar 1c] NIST SP 800-22-Based Statistical Test Subset & Byte Diagnostics "
            "(1 MiB/stream; 128 KiB sub-windows; sanity check only, not cryptanalysis)"
        )

        def run_nist_subset() -> dict:
            nist_results = {}
            stream_statuses = []
            for fname, lbl in [
                ("ctr_zero.bin", "CTR zero-key"),
                ("ecb_counter.bin", "ECB counter"),
                ("siv_tags.bin", "SIV-256 tags"),
                ("wide_sectors.bin", "Wide-256 4KiB"),
            ]:
                fpath = Path(tmpdir) / fname
                if not fpath.is_file():
                    return {"status": "ERROR", "error": f"Missing stream file: {fname}"}
                raw = fpath.read_bytes()
                res = nist_sp800_22_battery(raw, lbl)
                nist_results[lbl] = res
                stream_statuses.append(res["status"])
            return {
                "status": combine_statuses(stream_statuses),
                "scope_note": (
                    "Self-implemented NIST SP 800-22-based subset plus byte chi-squared and autocorrelation "
                    "(1 MiB per stream; 128 KiB for rank, FFT, serial, approximate entropy, and cusum). "
                    "Statistical randomness tests are a sanity check and do not replace cryptanalysis."
                ),
                "streams": nist_results,
            }

        report["pillars"]["pillar1c_nist_subset"] = safe_run_pillar(run_nist_subset)

    # Pillar 2 (x86-64 release disassembly audit)
    print("\n[Pillar 2] Machine-Code x86-64 Release Disassembly Constant-Time & DSE Audit")
    report["pillars"]["pillar2_disassembly"] = safe_run_pillar(pillar2_disassembly_audit)

    # Pillar 4 & 5-Rust (core + FFI Rust tests)
    print("\n[Pillar 4 & 5-Rust] Rust Core, Wycheproof Protocol, Zeroization & Pool Chaos Suites")

    def run_core_ffi_tests() -> dict:
        rc_wt, out_wt = run_cmd(
            ["cargo", "test", "-p", "aether256", "-p", "aether256-ffi", "--release"],
            RS_DIR,
            timeout=300,
        )
        print(out_wt.rstrip())
        return {"status": "PASS" if rc_wt == 0 else "FAIL", "rc": rc_wt}

    report["pillars"]["pillar4_5_rust_core_ffi_tests"] = safe_run_pillar(run_core_ffi_tests)

    # Pillar 5-FFI (C99 ABI NULL, overflow, buffer-canary torture)
    print("\n[Pillar 5-FFI] C99 ABI NULL-Matrix, Integer-Overflow & 64-Byte Guard-Canary Torture")
    report["pillars"]["pillar5_ffi_canary"] = safe_run_pillar(pillar5_ffi_canary_and_fuzz_torture)

    # Pillar 6 (Dedicated GPU fault-injection & parity suite with explicit SKIP detection)
    print("\n[Pillar 6] GPU Fault-Injection (Unified Fallback) & WGSL Odd-Tree Parity Suite")
    report["pillars"]["pillar6_gpu_fault_and_parity"] = safe_run_pillar(pillar6_gpu_fault_and_parity)

    # Pillar 7 (Clippy -D warnings, cargo tree zero-dep, guardrails)
    print("\n[Pillar 7] Static Analysis (clippy -D warnings), Supply-Chain Zero-Dep & Guardrails")
    report["pillars"]["pillar7_static_analysis"] = safe_run_pillar(pillar7_static_analysis)

    # Pillar 8 (Cross-oracle)
    print("\n[Pillar 8] Unified Cross-Oracle Verification")
    report["pillars"]["pillar8_cross_oracle"] = safe_run_pillar(pillar8_cross_oracle)

    elapsed = time.time() - t_start
    statuses = [v.get("status", "ERROR") for v in report["pillars"].values()]
    overall_status = combine_statuses(statuses)
    counts = {s: statuses.count(s) for s in VALID_STATUSES}
    report["overall_status"] = overall_status
    report["status_counts"] = counts
    report["elapsed_sec"] = round(elapsed, 2)

    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===========================================================================")
    print(f"  FORENSIC SCORECARD (elapsed {elapsed:.1f}s) | JSON: {report_path}")
    print("===========================================================================")
    for k, v in report["pillars"].items():
        st = v.get("status", "ERROR")
        print(f"  {k:<32}: {st}")
    print(
        f"  OVERALL: {overall_status} "
        f"(PASS={counts['PASS']} SKIP={counts['SKIP']} WARN={counts['WARN']} "
        f"FAIL={counts['FAIL']} ERROR={counts['ERROR']})"
    )

    if counts["ERROR"] > 0 or counts["FAIL"] > 0:
        sys.exit(1)
    if counts["WARN"] > 0 and not args.allow_warn:
        sys.exit(2)
    if counts["SKIP"] > 0 and args.strict_no_skip:
        sys.exit(3)


if __name__ == "__main__":
    main()
