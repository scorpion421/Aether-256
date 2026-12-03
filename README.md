# Aether-256

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](aether256-rs/tests/cross_verify.rs)
[![Stack](https://img.shields.io/badge/stack-Rust%20%7C%20C99%20%7C%20Python-informational.svg)](aether256-rs/Cargo.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)

Aether-256 is a constant-time 256-bit tweakable block cipher (`256`-bit key, `256`-bit tweak, `36` rounds) with one-shot and chunked streaming `Aether-SIV-256` authenticated encryption plus length-preserving `Aether-Wide-256` wide-block encryption built on a 3D `4 x 4 x 4` bitslice SPN architecture. It delivers zero-dependency Rust (`no_std`, `alloc`, and `std`), C99 FFI bindings, optional vendor-neutral GPU compute (`wgpu`/WGSL), and an executable Python reference with automated MILP, red-team, forensic disassembly, and `dudect` constant-time verification.

> [!IMPORTANT]
> **Experimental cryptographic status:** Aether-256 (`v1.0.0` specification) is an experimental, unstandardized research design. Although its software implementation, constant-time engineering, and adversarial test suites are heavily hardened, and idealized-primitive mode reductions are provided in [MODE_PROOFS.md](MODE_PROOFS.md), Aether-256 has **not** undergone independent third-party cryptanalysis or external peer review of its mode proofs. Do **not** use Aether-256 to protect production secrets where standardized primitives (`AES-256-GCM-SIV`, `ChaCha20-Poly1305`, `Ascon`) are available. Independent cryptanalysis and attack attempts against the `v1.0.0` specification are explicitly welcomed.

## Table of contents

- [Executive summary](#executive-summary)
- [Installation and quickstart](#installation-and-quickstart)
- [Usage and commands](#usage-and-commands)
- [Architecture](#architecture)
- [Versioning and license](#versioning-and-license)

## Executive summary

| Dimension | Specification / verified result |
| --- | --- |
| Primitive | `Aether-256 v1.0.0` spec: `256`-bit block, `256`-bit key, `256`-bit tweak, `36` rounds (`4 x 4 x 4` nibbles; `TV1 = 272432af5cbb3c348c9bd36f08aaf2351f7d73fc574d1c8ab69fe8ca8f2df508`) |
| Nonlinear and linear layers | Involutory depth-2 S-box `S_nb2` (`DU=4`, `|LAT|<=8`, `deg=3`, `BCT=6`) + involutory Hadamard MDS `H = had(1,2,4,6)` (`B_GF16=5`, `B_F2=6`) |
| Key and tweak schedules | 4 whitening rounds (`rank=256/256`) + 2-round keyed nonlinear `tweak_whiten` (`>= 5` active S-boxes before Round 0 on any `dT != 0`), primitive deg-256 cross-plane LFSR tweak `mat=(1,3,8,5)` at nibble 60 (exact maximal `GF(2)` period `2^256 - 1`, symmetric 5-XOR `div_alpha` inverse), and `79` full 256-bit 4-lane LFSR constants (`40` KS + `37` Data + `2` Tweak-Whiten) |
| Authenticated encryption | `Aether-SIV-256`: parallel Tweakable Davies-Meyer binary-tree SIV (one-shot `dom_id=1..5`) plus constant-RAM chunked streaming (`dom_id=6`, sequence-indexed, `is_final`, tag-chained, explicit `finish()` truncation check) |
| Wide-block encryption | `Aether-Wide-256`: length-preserving unauthenticated HCTR2-inspired custom construction (STPRP design goal, `len >= 32`, `tweak <= 32`, `dom_id=7..12`); no authentication tag and HCTR2 proofs do not transfer automatically |
| Runtime SIMD backends | `scalar`, `avx2` (`4x` encrypt + decrypt), `avx512` (`8x` encrypt + decrypt), and `avx512_gfni` (`8x` and `16x` interleaved encrypt + decrypt; `1T decrypt_8x / 16x`: `245.01 / 327.40 MiB/s`), safely resolved via sealed `ResolvedBackend` |
| CPU multi-threading | Zero-dependency persistent scoped worker pool (`std`-gated, transparent 1T fallback under `no_std`/`alloc`), spawn-failure safe, configurable via `set_max_threads` and cleanly joinable via `shutdown_pool` |
| Zen 4 CTR throughput (1T / 16T) | `410.56 MiB/s` (1T `avx512_gfni`, 64 KiB, `9.76 cyc/B`, `12.75x`) -> **`2,986.25 MiB/s`** (16T `avx512_gfni`, 64 MiB; `2,964.23 MiB/s` at 4 MiB) |
| Zen 4 SIV-256 throughput (1T / 16T) | `174.48 / 188.31 MiB/s` (1T `avx512_gfni`, 64 KiB) -> **`1,058.62 / 1,156.38 MiB/s`** (16T `avx512_gfni`, 64 MiB; `851.48 / 883.24 MiB/s` at 4 MiB) |
| Zen 4 Wide-256 throughput (1T / 16T) | `71.16 / 73.49 MiB/s` (1T `avx512_gfni`, 4 KiB) -> **`635.90 / 580.73 MiB/s`** (16T `avx512_gfni`, `256 x 4 KiB` batch) |
| Optional GPU compute (`aether256-gpu`) | Strictly optional vendor-neutral `wgpu`/WGSL (Vulkan, DX12, Metal) with offset-safe CPU fallback (`AetherHybridEngine`, 16 MiB crossover) and best-effort synchronous VRAM clear; RX 7900 XTX Vulkan: **`22,108.27 MiB/s` (`21.59 GiB/s`)** VRAM-only CTR (`7.40x` over 16T CPU), **`943.42 / 1,026.47 MiB/s`** E2E 64 MiB SIV-256 |
| Constant-time verification | Canonical `dudect` (`N=100,096`/class, L2-resident): `48/48` core (`max|t| = 1.55 < 4.5`) + `48/48` expanded multi-mode (`ct_eq`, scalar & 8x/16x GFNI decrypt, SIV reject, Wide-256, `0x00 vs 0xFF`, `max|t| = 2.72 < 4.5`) `PASS` |
| Forensic assurance (`forensic_suite.py`) | **9/9 pillars `PASS` (`PASS=9 SKIP=0 WARN=0 FAIL=0 ERROR=0`)**: deterministic per-bit 256x256 SAC (`max|z| <= 4.88`), sampled BIC (`max|z| = 3.65`), 1-nibble integral (`R=1..8`) and 24-pair weak-key probes, NIST SP 800-22-based statistical test subset (`min_p >= 0.0399`), strict per-symbol x86-64 disassembly contracts (**`20/20` verified** including encrypt/decrypt/CTR/TDM SIMD kernels), 39/39 C99 FFI canary checks, live GPU fault injection + Vulkan/DX12 multi-API parity, 0 `clippy -D warnings` lints, and 0 guardrail violations |
| Red-team cryptanalysis ([REDTEAM_REPORT.md](REDTEAM_REPORT.md)) | **Self-tested offensive suite** (`HARNESS_STATUS: OK`, `FULL_ROUND_36_AND_MODES: NO_BREAK_OBSERVED_IN_SCOPE`): sound `4W+2TW+36R` TK2 MILP `>= 240` S-boxes (`dT != 0`), monotonic Pareto `mono_ub = 33`, `0/65` local `GF(2)^4` subspaces and `0/510` separable column invariants preserved, `79/79` distinct 4-lane constants, `16 x 16` `GF(2)` transpose duality check (`B_{GF(16)}(H^T) = 5`), truncated ID/ZCLA max `R=6`, **real 64-CP `R=5` full 256-bit master-key recovery** (`20/20` keys agnostic to secret `tweak_whiten`, `0/20` at `R=6`), multi-tweak TK2 collapse at `R=2`, white-box `Mode F` reach `R=5` (collapsing at `R=6`), and `0` anomalies on `Wide-256` / `SIV-256` probes |
| Formal mode reductions ([MODE_PROOFS.md](MODE_PROOFS.md)) | Unrefereed game-hopping security reductions in the ITBC / Ideal Cipher model (`dom_id = 1..12`): key-distinctness & `TDM-Tree` `epsilon`-AXU (`Lemma 1..3`), `Aether-SIV-256` MRAE/INT-CTXT (`Theorem 1`), verifier-accounted `q_total` CMT-4 (`Theorem 2`), quantitative multi-chunk streaming OAE2 (`Theorem 3`), and unified mixed-length `Aether-Wide-256` STPRP (`Theorem 4`) |

## Installation and quickstart

### Rust library (`no_std` / `alloc` / `std`)

Add `aether256` from `aether256-rs/` to your `Cargo.toml` (zero external dependencies):

```rust
use aether256::{
    AetherSiv256, AetherSivStreamDecryptor, AetherSivStreamEncryptor, AetherWide256,
    decrypt_block, encrypt_block,
};

let key = [0x11u8; 32];
let tweak = [0x22u8; 32];
let pt = [0x33u8; 32];

let ct = encrypt_block(&key, &tweak, &pt);
assert_eq!(decrypt_block(&key, &tweak, &ct), pt);

let siv = AetherSiv256::new(&key);
let (siv_ct, tag) = siv.encrypt(&[0xAAu8; 16], b"header", b"payload").unwrap();
let siv_pt = siv.decrypt(&[0xAAu8; 16], b"header", &siv_ct, &tag).unwrap();
assert_eq!(siv_pt, b"payload");

let mut enc = AetherSivStreamEncryptor::new(&key, &[0xBBu8; 16], b"stream-ad").unwrap();
let (c0, t0) = enc.encrypt_chunk(b"chunk-0", false).unwrap();
let (c1, t1) = enc.encrypt_chunk(b"chunk-1", true).unwrap();
enc.finish().unwrap();
let mut dec = AetherSivStreamDecryptor::new(&key, &[0xBBu8; 16], b"stream-ad").unwrap();
assert_eq!(dec.decrypt_chunk(&c0, &t0, false).unwrap(), b"chunk-0");
assert_eq!(dec.decrypt_chunk(&c1, &t1, true).unwrap(), b"chunk-1");
dec.finish().unwrap(); // Required to guarantee the stream was not truncated

let wide = AetherWide256::new(&key);
let sector = [0x55u8; 4096];
let wide_ct = wide.encrypt(&tweak, &sector).unwrap();
assert_eq!(wide.decrypt(&tweak, &wide_ct).unwrap(), sector);

// Multi-threaded batch sector encryption (0 = auto hardware threads, 1 = single-threaded)
aether256::set_max_threads(0);
let tweaks = [[0x44u8; 32]; 64];
let mut batch = vec![0x77u8; 64 * 4096];
wide.encrypt_sectors(&tweaks, &mut batch, 4096).unwrap();
wide.decrypt_sectors(&tweaks, &mut batch, 4096).unwrap();
```

### C99 FFI (`aether256_ffi.dll` / `aether256_ffi.lib`)

Build the C-ABI crate with `cargo build --release --workspace` inside `aether256-rs/`, include `aether256-rs/include/aether256.h`, and link against `aether256_ffi`:

```c
#include "aether256.h"

Aether256SivCtx *ctx = aether256_siv_ctx_new(key);
aether256_siv_ctx_encrypt(ctx, nonce, 16, ad, ad_len, pt, pt_len, ct_out, tag_out);
aether256_siv_ctx_free(ctx);
```

### Python reference

No third-party packages are required for `aether256.py`, `verify_core.py`, or `verify_ffi.py` (MILP analysis scripts additionally use `numpy` and `scipy`):

```powershell
python verify_core.py
python verify_ffi.py
```

## Usage and commands

```powershell
# Verify pure no_std and alloc-only builds
Set-Location aether256-rs
cargo check --no-default-features
cargo check --no-default-features --features alloc

# Run full Rust unit, cross-backend parity, and FFI test suites
cargo test --workspace
cargo test --workspace --release

# Build release DLL/staticlib and run Zen 4 benchmarks + 48-stat dudect audit
cargo build --release --workspace
cargo run --release --bin bench_and_dudect
cargo run --release --bin redteam_audit

# Optional: test and benchmark vendor-neutral GPU compute crate (Vulkan / DX12 / Metal)
cargo test -p aether256-gpu --release
cargo run --release -p aether256-gpu --bin bench_gpu

# Run Python reference, C-FFI cross-verification, forensic assurance, and self-tested red-team suites
Set-Location ..
python verify_core.py
python verify_ffi.py
python forensic_suite.py --self-test
python forensic_suite.py --strict-no-skip
python redteam_cryptanalysis.py --self-test
python redteam_cryptanalysis.py
```

## Architecture

Aether-256 v1.0.0 packs 64 `GF(2^4)` nibbles into four 64-bit bit-planes `[r3, r2, r1, r0]` so all 64 S-boxes execute in parallel without lookup tables. Before Round 0, every tweak passes through 2-round keyed nonlinear whitening (`tweak_whiten`) using dedicated subkeys `(rk_tw0, rk_tw1)`, followed by a primitive degree-256 cross-plane LFSR tweak schedule (`mat=(1,3,8,5)` at nibble 60, exact period `2^256 - 1`) and 79 full 4-lane round constants. On `x86_64`, `resolve_backend(Backend::Auto)` selects the fastest verified backend (`avx512_gfni` -> `avx512` -> `avx2` -> `scalar`) via a sealed `ResolvedBackend` token. The `avx512_gfni` kernel combines merge-masked `vgf2p8affineqb`, `avx512vbmi2` `vpshldw` rotations, masked 32-bit tweak injection, pure AVX-512 pack/unpack, stack-spill ZMM zeroization, and 2-way interleaved 16-block CTR/TDM and batch-decrypt pipelines.

```text
Aether/
|-- README.md                       Project overview and quickstart
|-- CHANGELOG.md                    Keep a Changelog 1.1.0 release history
|-- LICENSE                         Apache-2.0 license
|-- REDTEAM_REPORT.md               Offensive red-team cryptanalysis and mode-breaking report
|-- MODE_PROOFS.md                  Formal ITBC / IC game-hopping mode reductions (SIV, Stream, Wide)
|-- aether256.py                    Aether-256 v1.0.0 Python reference and 3D oracle
|-- verify_core.py                  Algebraic, structural, primitive-period, and test-vector suite
|-- verify_ffi.py                   Python <-> Rust C-ABI FFI cross-verification
|-- forensic_suite.py               9-pillar forensic adversarial assurance orchestrator (20 ASM contracts)
|-- redteam_cryptanalysis.py        Self-tested TK2 MILP (W=0/4W+2TW+R), ID/ZCLA, subspace, and 79-RC suite
|-- milp_analysis.py                HiGHS SK/TK1 MILP active S-box bounds
|-- p0_analysis.py                  Coupled RK/RT and bit-level DDT MILP studies
|-- p1_analysis.py                  2R-BCT, division property, and bit-level LAT studies
|-- tweak_tap_audit.py              Cross-lane LFSR tweak tap audit
|-- AETHER256_V03_REPORT.md         v0.3 scientific analysis report
|-- AETHER256_V04_REPORT.md         v0.4 S_nb2 and key-schedule report
|-- AETHER256_V04_1_REPORT.md       v0.4.1 multi-nibble BCT and parity MILP report
|-- AETHER256_V05_REPORT.md         v0.5 spec freeze, Rust SIMD, and dudect report
|-- aether256-rs/                   Zero-dependency Rust workspace + optional GPU crate
|   |-- Cargo.toml                  Root no_std library crate (aether256 v1.0.0)
|   |-- include/aether256.h         C99 FFI header and memory contracts
|   |-- src/
|   |   |-- lib.rs                  Crate exports and no_std/alloc feature gates
|   |   |-- parallel.rs             Zero-dependency std worker pool (no_std passthrough)
|   |   |-- state.rs                SWAR packing, 79 4-lane LFSR constants, zeroization
|   |   |-- scalar.rs               Constant-time scalar core, tweak_whiten, and key schedule
|   |   |-- simd_avx2.rs            4-way horizontal AVX2 encrypt + decrypt kernel
|   |   |-- simd_avx512.rs          8-way horizontal AVX-512 encrypt + decrypt kernel
|   |   |-- simd_avx512_gfni.rs     8x/16x horizontal AVX-512 + GFNI + VBMI2 encrypt + decrypt kernel
|   |   |-- siv.rs                  Parallel Aether-SIV-256 one-shot + streaming AEAD
|   |   |-- wide.rs                 Length-preserving HCTR2-style Aether-Wide-256 STPRP
|   |   |-- bin/bench_and_dudect.rs Zen 4 throughput benchmarks and 48-stat dudect audit
|   |   |-- bin/forensic_audit.rs   Deterministic 256x256 SAC/BIC, weak-key probes, and 48-stat dudect
|   |   |-- bin/redteam_audit.rs    Native Rust red-team attack simulations (Sims 1-6, 1b, 2b, Mode F)
|   |-- tests/cross_verify.rs       Cross-backend parity, SIV sweep, and v1.0.0 vector tests
|   |-- tests/forensic_wycheproof.rs Wycheproof protocol, zeroization, and pool chaos suite
|   |-- aether256-ffi/              Zero-dependency C99 cdylib + staticlib wrapper crate
|   |-- aether256-gpu/              Optional vendor-neutral wgpu/WGSL GPU compute crate (+ forensic_gpu.rs)
|-- aether-e/                       Archived experimental Aether-E v0.2 research branch
|-- dist/                           Packaged release archives (ZIP)
```

## Versioning and license

This project adheres to [Semantic Versioning 2.0.0](https://semver.org/) and [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Licensed under the [Apache License 2.0](LICENSE).
