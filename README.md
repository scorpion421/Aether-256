# Aether-256

[![Version](https://img.shields.io/badge/version-0.9.5-blue.svg)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](aether256-rs/tests/cross_verify.rs)
[![Stack](https://img.shields.io/badge/stack-Rust%20%7C%20C99%20%7C%20Python-informational.svg)](aether256-rs/Cargo.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)

Aether-256 is a constant-time 256-bit tweakable block cipher (`256`-bit key, `256`-bit tweak, `36` rounds) with one-shot and chunked streaming `Aether-SIV-256` authenticated encryption plus length-preserving `Aether-Wide-256` wide-block encryption built on a 3D `4 x 4 x 4` bitslice SPN architecture. It delivers zero-dependency Rust (`no_std`, `alloc`, and `std`), C99 FFI bindings, and an executable Python reference with automated MILP, division-property, boomerang, and `dudect` constant-time verification.

> [!IMPORTANT]
> **Experimental cryptographic status:** Aether-256 (`v0.5` frozen specification) is an experimental, unstandardized research design. Although its software implementation, constant-time engineering, and adversarial test suites are heavily hardened, and idealized-primitive mode reductions are provided in [MODE_PROOFS.md](MODE_PROOFS.md), Aether-256 has **not** undergone independent third-party cryptanalysis or external peer review of its mode proofs. Do **not** use Aether-256 to protect production secrets where standardized primitives (`AES-256-GCM-SIV`, `ChaCha20-Poly1305`, `Ascon`) are available. Independent cryptanalysis and attack attempts against the frozen `v0.5` specification are explicitly welcomed.

## Table of contents

- [Executive summary](#executive-summary)
- [Installation and quickstart](#installation-and-quickstart)
- [Usage and commands](#usage-and-commands)
- [Architecture](#architecture)
- [Versioning and license](#versioning-and-license)

## Executive summary

| Dimension | Specification / verified result |
| --- | --- |
| Primitive | `Aether-256 v0.5` frozen spec: `256`-bit block, `256`-bit key, `256`-bit tweak, `36` rounds (`4 x 4 x 4` nibbles) |
| Nonlinear and linear layers | Involutory depth-2 S-box `S_nb2` (`DU=4`, `|LAT|<=8`, `deg=3`, `BCT=6`) + involutory Hadamard MDS `H = had(1,2,4,6)` (`B_GF16=5`, `B_F2=6`) |
| Key and tweak schedules | Bijective 3D key schedule (`rank=256/256`); cross-lane LFSR tweak `tap=(0,60)` (`d_min = 366,503,875,925`, `SK >= 360`, `TK1 >= 150` S-boxes) |
| Authenticated encryption | `Aether-SIV-256`: parallel Tweakable Davies-Meyer binary-tree SIV (one-shot `dom_id=1..5`) plus constant-RAM chunked streaming (`dom_id=6`, sequence-indexed, `is_final`, tag-chained, explicit `finish()` truncation check) |
| Wide-block encryption | `Aether-Wide-256`: length-preserving unauthenticated HCTR2-inspired custom construction (STPRP design goal, `len >= 32`, `tweak <= 32`, `dom_id=7..12`); no authentication tag and HCTR2 proofs do not transfer automatically |
| Runtime SIMD backends | `scalar`, `avx2` (4x), `avx512` (8x), and `avx512_gfni` (8x/16x interleaved `vgf2p8affineqb` + `avx512vbmi2` `vpshldw` + pure AVX-512 pack/unpack), safely resolved via sealed `ResolvedBackend` |
| CPU multi-threading | Zero-dependency persistent scoped worker pool (`std`-gated, transparent 1T fallback under `no_std`/`alloc`), spawn-failure safe, configurable via `set_max_threads` and cleanly joinable via `shutdown_pool` |
| Zen 4 CTR throughput (1T / 16T) | `422.34 MiB/s` (1T `avx512_gfni`, 64 KiB, `9.48 cyc/B`; `450.62 MiB/s` 1T 4 MiB) -> **`3,415.34 MiB/s`** (16T `avx512_gfni`, 4 MiB) |
| Zen 4 SIV-256 throughput (1T / 16T) | `210.87 / 214.22 MiB/s` (1T `avx512_gfni`, 64 KiB) -> **`1,096.52 / 1,118.92 MiB/s`** (16T `avx512_gfni`, 4 MiB) |
| Zen 4 Wide-256 throughput (1T / 16T) | `76.37 / 77.13 MiB/s` (1T `avx512_gfni`, 4 KiB) -> **`594.69 / 675.13 MiB/s`** (16T `avx512_gfni`, 256x4 KiB batch) |
| Optional GPU compute (`aether256-gpu`) | Strictly optional vendor-neutral `wgpu`/WGSL (Vulkan, DX12, Metal) with offset-safe CPU fallback (`AetherHybridEngine`, 16 MiB crossover) and best-effort synchronous VRAM clear; RX 7900 XTX Vulkan: **`22.00 GiB/s`** VRAM-only CTR, **`1,000.69 / 1,153.01 MiB/s`** E2E 64 MiB SIV-256 |
| Constant-time verification | Canonical `dudect` (`N=100,096`/class, L2-resident): `48/48` core (including 8x and 16x `avx512_gfni`) + `40/40` expanded multi-mode (`ct_eq`, decrypt, SIV reject, Wide-256, 8x/16x GFNI `0x00 vs 0xFF`, all `|t| < 4.5`) `PASS` |
| Forensic assurance (`forensic_suite.py`) | **9/9 pillars `PASS` (5-state CI taxonomy: `PASS`/`SKIP`/`WARN`/`FAIL`/`ERROR`)**: 256x256 SAC (`max|z| <= 4.81`), sampled BIC (4,096 pooled output pairs), 1-nibble integral (`R=1..8`) and 24-pair weak-key probes, NIST SP 800-22-based statistical test subset (1 MiB/stream, 128 KiB sub-windows; sanity check only, not cryptanalysis), strict per-symbol x86-64 disassembly contracts (`11/11` verified including outlined 8x/16x GFNI bodies), 39/39 C99 FFI canary checks, unified live GPU fault injection + Vulkan/DX12 multi-API parity, 0 `clippy -D warnings` lints, and `2/2` Miri `-Zmiri-tree-borrows` (`state.rs`, `parallel.rs`) `PASS` |
| Red-team cryptanalysis ([REDTEAM_REPORT.md](REDTEAM_REPORT.md)) | **Self-tested offensive suite** (`redteam_cryptanalysis.py --self-test` + `redteam_audit`, `FULL_ROUND_36_AND_MODES: NO_BREAK_OBSERVED_IN_SCOPE`): sound zero-double-counting `4W+36R` TK2 MILP `>= 235` S-boxes (`6x35 + 25` from whitening-free `W=0` `R=6`), `0/65` local `GF(2)^4` subspaces and `0/510` separable column invariants preserved by `MixX`, `40/40` distinct RCs (`38/38` unique 2R deltas, `ker(L^2-I)=0`), truncated ID/ZCLA max `R=6` (`1-nibble`), **real 5-round full 256-bit master-key recovery** (`20/20` keys at `R=5`, `0/20` at `R=6`), backward-inverted sparse-`dRK_0` + simultaneous `R0+R1` TK2 stress reach `R=4` (collapsing at `R=5`), and `0` anomalies on `Wide-256` / `SIV-256` probes |
| Formal mode reductions ([MODE_PROOFS.md](MODE_PROOFS.md)) | Unrefereed game-hopping security reductions in the ITBC / Ideal Cipher model (`dom_id = 1..12`): `TDM-Tree` collision resistance & `epsilon`-AXU (`Lemma 1..3`), `Aether-SIV-256` MRAE/INT-CTXT (`Theorem 1`), CMT-4 key commitment (`Theorem 2`), streaming OAE2 (`Theorem 3`), and `Aether-Wide-256` STPRP (`Theorem 4`) |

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
cargo build --release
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
python forensic_suite.py
python redteam_cryptanalysis.py --self-test
python redteam_cryptanalysis.py
```

## Architecture

Aether-256 packs 64 `GF(2^4)` nibbles into four 64-bit bit-planes `[r3, r2, r1, r0]` so all 64 S-boxes execute in parallel without lookup tables. On `x86_64`, `resolve_backend(Backend::Auto)` selects the fastest verified backend (`avx512_gfni` -> `avx512` -> `avx2` -> `scalar`) via a sealed `ResolvedBackend` token. The `avx512_gfni` kernel combines merge-masked `vgf2p8affineqb` (`ShiftZ` in 3 ops/plane and `mul7` in 4 ops), `avx512vbmi2` `vpshldw` 16-bit rotations (`ShiftY` in 3 ops/plane, `permute_word` in 9 ops/plane), masked 32-bit tweak injection, pure AVX-512 pack/unpack, and 2-way interleaved 16-block CTR/TDM pipelines.

```text
Aether/
|-- README.md                       Project overview and quickstart
|-- CHANGELOG.md                    Keep a Changelog 1.1.0 release history
|-- LICENSE                         Apache-2.0 license
|-- REDTEAM_REPORT.md               Offensive red-team cryptanalysis and mode-breaking report
|-- MODE_PROOFS.md                  Formal ITBC / IC game-hopping mode reductions (SIV, Stream, Wide)
|-- aether256.py                    Frozen Aether-256 v0.5 Python reference and 3D oracle
|-- verify_core.py                  Algebraic, structural, diffusion, and test-vector suite
|-- verify_ffi.py                   Python <-> Rust C-ABI FFI cross-verification
|-- forensic_suite.py               9-pillar forensic adversarial assurance orchestrator
|-- redteam_cryptanalysis.py        Self-tested TK2 MILP (W=0/4W+R), ID/ZCLA, subspace, and 40-RC suite
|-- milp_analysis.py                HiGHS SK/TK1 MILP active S-box bounds
|-- p0_analysis.py                  Coupled RK/RT and bit-level DDT MILP studies
|-- p1_analysis.py                  2R-BCT, division property, and bit-level LAT studies
|-- tweak_tap_audit.py              Cross-lane LFSR tweak tap audit
|-- AETHER256_V03_REPORT.md         v0.3 scientific analysis report
|-- AETHER256_V04_REPORT.md         v0.4 S_nb2 and key-schedule report
|-- AETHER256_V04_1_REPORT.md       v0.4.1 multi-nibble BCT and parity MILP report
|-- AETHER256_V05_REPORT.md         v0.5 spec freeze, Rust SIMD, and dudect report
|-- aether256-rs/                   Zero-dependency Rust workspace + optional GPU crate
|   |-- Cargo.toml                  Root no_std library crate (aether256 v0.9.5)
|   |-- include/aether256.h         C99 FFI header and memory contracts
|   |-- src/
|   |   |-- lib.rs                  Crate exports and no_std/alloc feature gates
|   |   |-- parallel.rs             Zero-dependency std worker pool (no_std passthrough)
|   |   |-- state.rs                SWAR packing, compile-time LFSR constants, zeroization
|   |   |-- scalar.rs               Constant-time scalar core and key schedule
|   |   |-- simd_avx2.rs            4-way horizontal AVX2 kernel
|   |   |-- simd_avx512.rs          8-way horizontal AVX-512 kernel
|   |   |-- simd_avx512_gfni.rs     8x/16x horizontal AVX-512 + GFNI + VBMI2 kernel
|   |   |-- siv.rs                  Parallel Aether-SIV-256 one-shot + streaming AEAD
|   |   |-- wide.rs                 Length-preserving HCTR2-style Aether-Wide-256 STPRP
|   |   |-- bin/bench_and_dudect.rs Zen 4 throughput benchmarks and 48-stat dudect audit
|   |   |-- bin/forensic_audit.rs   256x256 SAC/BIC, weak-key probes, and 40-stat dudect
|   |   |-- bin/redteam_audit.rs    Native Rust red-team attack simulations (Sims 1-6)
|   |-- tests/cross_verify.rs       Cross-backend parity, SIV sweep, and vector tests
|   |-- tests/forensic_wycheproof.rs Wycheproof protocol, zeroization, and pool chaos suite
|   |-- aether256-ffi/              Zero-dependency C99 cdylib + staticlib wrapper crate
|   |-- aether256-gpu/              Optional vendor-neutral wgpu/WGSL GPU compute crate (+ forensic_gpu.rs)
|-- aether-e/                       Archived experimental Aether-E v0.2 research branch
|-- dist/                           Packaged release archives (ZIP)
```

## Versioning and license

This project adheres to [Semantic Versioning 2.0.0](https://semver.org/) and [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Licensed under the [Apache License 2.0](LICENSE).
