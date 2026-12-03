# Changelog

All notable changes to Aether-256 are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-03

### Breaking

- Lifted the experimental `v0.5` specification freeze to introduce three core cipher hardening upgrades across all engines (`Rust` scalar/AVX2/AVX-512/AVX-512+GFNI, `C99 FFI`, `WGSL` Vulkan/DX12 GPU, and `Python` bitslice/3D oracle), updating all official reference test vectors (`TV1 = 272432af5cbb3c348c9bd36f08aaf2351f7d73fc574d1c8ab69fe8ca8f2df508`):
  - **2-round keyed nonlinear tweak whitening**: Every tweak now passes through two keyed nonlinear SPN rounds before Round 0 using dedicated subkeys branched from the whitened master key, adding at least 5 active S-boxes to any nonzero tweak difference and collapsing black-box multi-tweak TK2 cancellation at Round 2.
  - **Maximal-period primitive degree-256 tweak LFSR**: Replaced the `v0.5` tweak feedback tap with a self-inverse cross-plane `GF(2)` tap (`mat=(1,3,8,5)` at nibble 60) proven primitive against all 11 prime factors of `2^256 - 1` (exact maximal period `2^256 - 1`, zero proper `GF(2)`-invariant subspaces, non-`GF(16)`-linear), paired with a symmetric 5-XOR inverse multiplier.
  - **Full 4-lane 256-bit round constants**: Expanded the round constant schedule to 79 distinct 256-bit constants spanning all four lanes (`40` key-schedule constants, `37` direct data-path constants pre-XORed into the expanded round keys, and `2` tweak-whitening subkey constants), eliminating single-lane constant asymmetry.

### Added

- Added constant-time SIMD batch decryption entry points across all x86-64 backends (`decrypt_4x_avx2`, `decrypt_8x_avx512`, `decrypt_8x_avx512_gfni`, and `decrypt_16x_avx512_gfni`), reaching `245.01 MiB/s` (8x) and `327.40 MiB/s` (16x) single-threaded on Zen 4 with full `dudect` and release disassembly verification.
- Upgraded the red-team cryptanalysis suite (`redteam_audit.rs`, `redteam_cryptanalysis.py`, `REDTEAM_REPORT.md`) with a Related-Key-Tweak Boomerang simulation (`Sim 1b`), a 64-chosen-plaintext full 256-bit master-key recovery on 5-round `v1.0.0` that works even without knowing the secret tweak-whitening subkeys (`20/20` at `R=5`, `0/20` at `R=6`), and white-box fixed-tweak-pair `Mode F` TK2 stress testing (`R=5` reach, collapsing at `R=6`).

### Security

- Closed all 6 P0, P1, and P2 findings from an independent audit of `v0.9.5`:
  - Fixed `MODE_PROOFS.md` security reductions: unified mixed-length `|M_tail| = 0` and `|M_tail| > 0` queries in `Theorem 4` (STPRP) with explicit transcript independence, accounted for verifier IC queries `q_total = q_ic + sigma_eval` in `Theorem 2` (CMT-4), added a quantitative multi-chunk streaming bound in `Theorem 3` (OAE2), and tightened key-distinctness accounting in `Lemma 1` and `Theorem 1`.
  - Added deterministic zeroization of all ZMM stack-spill locals in `simd_avx512_gfni.rs` bulk CTR and TDM pipelines, and expanded Pillar 2 release disassembly contracts in `forensic_suite.py` from 11 to 20 security-critical symbols (`20/20 PASS`).
  - Serialized process-global worker-pool tests in `cross_verify.rs` with a mutex to prevent parallel test interference, seeded `forensic_audit.rs` SAC PRNGs deterministically per `(target, in_bit)`, added explicit `16 x 16` `GF(2)` transpose duality verification for ZCLA in `redteam_cryptanalysis.py`, and enforced monotonic Pareto upper-bound tracking in MILP budget sweeps.

### Changed

- Re-verified the full `v1.0.0` release across CPU and GPU: `25/25` Rust workspace tests, `9/9` forensic pillars (`PASS=9 SKIP=0 WARN=0 FAIL=0 ERROR=0`), `48/48` core + `48/48` expanded `dudect` stats (`max|t| <= 2.72 < 4.5`), `0` strict clippy warnings, `410.56 MiB/s` 1T / `2,986.25 MiB/s` 16T CTR and `1,058.62 / 1,156.38 MiB/s` 16T SIV-256 on Zen 4, and `22,108.27 MiB/s` VRAM CTR with Vulkan + DX12 bit-exact parity on RX 7900 XTX.

## [0.9.5] - 2026-12-03

### Added

- Added formal game-hopping security reductions in the Ideal Tweakable Block Cipher (ITBC) and Ideal Cipher (IC) models in `MODE_PROOFS.md`, covering the 12-domain subkey derivation matrix (`dom_id = 1..12`), fixed-topology `TDM-Tree` collision resistance and `epsilon`-AXU proof (`Lemma 1..3`), `Aether-SIV-256` MRAE/INT-CTXT (`Theorem 1`), CMT-4 key commitment (`Theorem 2`), streaming OAE2 (`Theorem 3`), and `Aether-Wide-256` STPRP (`Theorem 4`, explicitly covering `len = 32` XEX, `T = ""` vs `0x00` length separation, and short-tail `1..31` byte collisions).
- Added a real **full 256-bit master-key recovery attack on 5-round Aether-256** (`Sim 2b` in `redteam_audit.rs`) combining 4-round integral balance, partial R5 nibble decryption (`128` chosen plaintexts per key), and exact bijective key-schedule inversion (`20/20` exact 256-bit master keys recovered with `64.00/64` unique nibbles at `R=5`, collapsing to `0/20` at `R=6`).
- Upgraded the TK2 known-key-difference stress suite (`Sim 3`) with exact `256 x 256` `GF(2)` simultaneous Round-0 + Round-1 tweak cancellation (`Mode C`, strengthening `R=2` to `max|z| = 128.00`) and a stronger backward key-schedule inversion construction (`Mode D`: sparse 1-nibble `dRK_0` inverted through 4 whitening rounds to real master keys `(K_1, K_2)` + simultaneous `R0+R1` cancellation -> verified `0/64` active R0 nibbles and `2/64` R1 nibbles, doubling empirical TK2 reach to `R=4` before collapsing cleanly at `R=5`).
- Added whitening-free internal-window MILP (`W=0`, `R=4, 6`), exact 4-round whitening MILP (`OPT = 25`), key-budgeted `W=0` `R=6` `data_only` Pareto queries (`n_key <= 32, 48, 64, 96`), multi-pattern Impossible-Differential and dual Zero-Correlation Linear Approximation (ZCLA) scanning (`1-nibble`, `1-column`, `1-lane`), and `python redteam_cryptanalysis.py --self-test` (verifying 64-nibble forward shift parity, `GF(2)` dual-cancel solver, backward KS inversion, and MILP constraint soundness against live `aether256.py` Mode-D trails).

### Changed

- Fixed all P0, P1, and P2 cryptanalytic reporting and harness findings from external review without modifying the frozen Aether-256 v0.5 cipher specification:
  - Removed the invalid probability-impossibility claim (`2^-592` key-pair non-existence) and removed the invalid 6x whitening-duplicated 36-round MILP extrapolation (`516`), replacing it with a mathematically sound zero-double-counting `4W + 36R` combined S-box lower bound (`>= 235` S-boxes from `6 x 35 + 25` via disjoint whitening-free `W=0` `R=6` windows).
  - Fixed `_shift_perm()` in `redteam_cryptanalysis.py` from inverse `(y - x)` / `(z - x)` to exact forward `(y + x) & 3` / `(z + x) & 3` (with automated 64-nibble parity assertion against `aether256.py`), confirming unchanged `R=6` (`1-nibble -> 1-nibble`) bounds.
  - Corrected `Sim 2` (4-bit differential last-round recovery) to remove the non-selective `dx == 0` explanation, report `strict_rank1` and `tied_rank1` separately, and explain `R=3` anti-correlation with the fixed `DDT[1]` template.
  - Expanded round-constant and 2-round slide checks to all `40` actual key-schedule constants (`40/40` distinct, `38/38` unique nonzero 2-round deltas), narrowed local subspace/separable invariant claims (explicitly noting `MixX` preservation of the global diagonal subspace `U = {(a,a,a,a)}`) and `ker(L^2 - I) = {0}` fixed-tweak scope, clarified `Sim 5`/`Sim 6` probe scopes, and replaced `PASS`/`FAIL` in the red-team suite with cryptanalytic finding statuses (`REDUCED_ROUND_BREAK_CONFIRMED`, `NO_BREAK_OBSERVED_IN_SCOPE`, `ATTACK_FOUND`, `HARNESS_ERROR`).

## [0.9.4] - 2026-12-03

### Added

- Added an offensive red-team cryptanalysis and mode-breaking suite (`redteam_cryptanalysis.py`, `aether256-rs/src/bin/redteam_audit.rs`) and a public technical summary (`REDTEAM_REPORT.md`) targeting the frozen Aether-256 v0.5 specification, `Aether-SIV-256` (one-shot and streaming), and `Aether-Wide-256`. It exercises coupled TK2 (`dK + dT`) MILP bounds (`RK-RT data_only` and `combined`), exhaustive invariant-subspace and nonlinear-invariant scans (`0/65` subspaces and `0/510` invariants preserved by `MixX`), exhaustive truncated impossible differentials (max `R=6`, 30-round margin), 2-round slide analysis (`rank(L^2 - I) = 256/256`), and six native Rust attack simulations (real boomerang quartets, real last-round key recovery breaking `R=2..4` and collapsing at `R=5`, active TK2 lane cancellation collapsing at `R=3`, higher-order integrals `d=4..16`, `Aether-Wide-256` STPRP CCA/splicing, and `Aether-SIV-256` tree-substitution/nonce-misuse/key-commitment probes).
- Added a public 16-way interleaved `AVX-512 + GFNI + VBMI2` encryption entry point (`encrypt_16x_avx512_gfni`) with bit-exact scalar parity tests in `cross_verify.rs`, canonical `dudect` timing checks in `bench_and_dudect` (`48/48` stats) and `forensic_audit` (`40/40` stats), and expanded x86-64 release disassembly verification in `forensic_suite.py` (`11/11` symbols covering both wrapper functions and the outlined 8-way and 16-way 36-round bodies).

### Security

- Gated the `avx512_gfni` backend on runtime and compile-time `avx512vbmi2` support alongside `avx512f`, `avx512bw`, `avx512vl`, and `gfni` across `siv.rs`, `cross_verify.rs`, and `forensic_audit.rs`, ensuring older AVX-512+GFNI CPUs without `avx512vbmi2` cleanly select the standard `avx512` backend instead of executing unsupported `vpshldw` instructions.

### Changed

- Upgraded the `AVX-512 + GFNI` SIMD kernel (`simd_avx512_gfni.rs`) without altering the frozen `v0.5` cipher specification: replaced blend chains with merge-masked `vgf2p8affineqb` in `ShiftZ` (`6 -> 3` ops/plane) and `avx512vbmi2` `vpshldw` rotations in `ShiftY` (`10 -> 3` ops/plane) and `permute_word` (`20 -> 9` ops/plane), switched tweak injection to masked 32-bit XOR (freeing a ZMM register), replaced scalar SWAR pack/unpack and CTR counter loops with pure AVX-512 vector transposes, fused CTR XOR and interleaved TDM `(L, R)` loads directly in ZMM registers, and added 2-way interleaved 16-block CTR/TDM pipelines.
- Boosted Zen 4 (`Ryzen 7 7800X3D`, `avx512_gfni`) CPU throughput substantially while keeping all 36 rounds and `v0.5` reference vectors bit-identical: `1T CTR 64 KiB` `257.81 -> 422.34 MiB/s` (`+63.8%`, `9.48 cyc/B`; `1T CTR 4 MiB` `450.62 MiB/s`), `1T SIV-256 64 KiB` `116.07 / 117.45 -> 210.87 / 214.22 MiB/s` (`+81.7% / +82.4%`), `1T Wide-256 4 KiB` `56.17 / 55.92 -> 76.37 / 77.13 MiB/s` (`+36.0% / +37.9%`), `16T CTR 4 MiB` `2,207.18 -> 3,415.34 MiB/s` (`+54.7%`), and `16T SIV-256 4 MiB` `759.84 / 781.50 -> 1,096.52 / 1,118.92 MiB/s` (`+44.3% / +43.2%`).

## [0.9.3] - 2026-12-03

### Security

- Fixed a DirectX 12 FXC shader compilation error (`error X3017: cannot convert from 'uint[8]' to 'uint'`) in `aether256-gpu/src/aether256.wgsl` by replacing local `array<u32, 8>` values with a `Block8` (`vec4<u32>` pair) struct, and wrapped `AetherGpuContext` shader/pipeline creation in `wgpu` validation and internal error scopes so `AetherHybridEngine::new()` never panics on unsupported or broken GPU drivers and always degrades gracefully to CPU.
- Eliminated duplicate partial-CTR CPU fallback logic in `aether256-gpu/src/lib.rs`: `AetherGpuContext`, `AetherHybridEngine`, and `ctr_crypt_with_resumable_fallback` now share a single chunked driver and single resumable fallback handler, verified both in CPU simulation and via live GPU fault injection through `AetherHybridEngine` (`test_forensic_gpu_live_hybrid_fault_injection`).

### Changed

- Hardened `forensic_suite.py` after auditing the test harness itself: enforced strict per-symbol x86-64 disassembly branch and DSE contracts (`0` conditional jumps on block/SIMD kernels, `<= 3` on `ct_eq`, missing symbols now `FAIL`), implemented a strict 5-state CI taxonomy (`PASS`, `SKIP`, `WARN`, `FAIL`, `ERROR`) with non-zero exit codes on `WARN` (`2`) and `FAIL`/`ERROR` (`1`), split GPU tests into a dedicated pillar with explicit `SKIP` reporting on headless hosts, removed the hardcoded user scratch path in favor of a portable `--report` option, and added `python forensic_suite.py --self-test` to test the suite's own decision logic.
- Added a prominent experimental cryptographic status notice to `README.md` clarifying that Aether-256 (`v0.5` frozen spec) is an unstandardized research design without independent third-party cryptanalysis or formal mode proofs, and tightened statistical test descriptions across `forensic_suite.py`, `forensic_audit.rs`, and `README.md` to state exact sample scopes (`NIST SP 800-22-based statistical test subset`, 1 MiB/stream and 128 KiB sub-windows, sampled 4,096-pair BIC, 1-nibble integral probe, 24-pair weak-key probe).
- Added live multi-API GPU verification (`test_forensic_gpu_multi_api_parity`), confirming bit-exact `SIV-TV1` and `64 KiB + 13 B` CTR/SIV parity on both **Vulkan** and **DirectX 12** (`AMD Radeon RX 7900 XTX`), with all `25/25` Rust workspace tests and `9/9` forensic pillars passing (`PASS=9, SKIP=0, WARN=0, FAIL=0, ERROR=0`).

## [0.9.2] - 2026-12-02

### Added

- Added an 8-pillar forensic adversarial assurance suite (`forensic_suite.py`, `aether256-rs/src/bin/forensic_audit.rs`, `aether256-rs/tests/forensic_wycheproof.rs`, and `aether256-rs/aether256-gpu/tests/forensic_gpu.rs`) that exercises reduced-round integral and SAC convergence (`R=1..12`), full 256x256 SAC/BIC matrices, weak-key/fixed-point/2-cycle/complementarity probes, 10-test NIST SP 800-22 randomness across 16 MiB of worst-case all-zero-key streams, x86-64 release disassembly inspection, expanded multi-mode `dudect` timing checks (9 targets / 36 Welch t-statistics), Wycheproof protocol and 16-thread worker-pool chaos testing, 39 C99 FFI NULL/overflow/64-byte guard-canary checks, live GPU fault injection, strict workspace linting, and unified cross-oracle parity.
- Verified `state.rs` unaligned 64-bit volatile zeroization (`test_forensic_zeroization_unaligned_and_ct_eq`) and the `parallel.rs` multi-threaded worker-pool lifecycle (`test_hardening_stream_finish_and_pool_shutdown`) under Miri with `-Zmiri-tree-borrows`, confirming zero Undefined Behavior, zero data races, and zero memory leaks.

### Security

- Reduced the public `unsafe` API surface of `aether256` by restricting 15 internal AVX2, AVX-512, and AVX-512+GFNI round primitives from `pub unsafe fn` to `pub(crate) unsafe fn`, and documented explicit `# Safety` contracts on the remaining public SIMD verification entry points.

### Changed

- Resolved all 27 `cargo clippy --workspace --all-targets -- -D warnings` lints across `no_std`, `alloc`, `std`, C99 FFI, and GPU crates, including refactoring `aether256-gpu` tag computation to group round keys cleanly and replacing indexed loops and redundant test allocations.
- Achieved 8/8 `PASS` (0 `WARN`, 0 `FAIL`) on `forensic_suite.py`: 52/52 NIST SP 800-22 p-values (`min_p = 0.0300`), 8/8 x86-64 release assembly symbols free of variable-time division/gather/SIMD branches with DSE-safe zeroization, 36/36 expanded `dudect` stats (`max|t| = 2.10 < 4.5`), 23/23 Rust workspace tests, 39/39 C99 FFI canary checks, 0 strict clippy warnings, and 0 guardrail violations across 49 files.

## [0.9.1] - 2026-12-02

### Security

- Fixed a P0 data-corruption and plaintext-exposure bug in `aether256-gpu`: when a multi-chunk GPU CTR call fails after earlier chunks were already written back into the buffer, `AetherGpuContext::ctr_crypt_in_place_with_rks` now returns `GpuError::PartialCtr { processed_bytes, .. }` and `AetherHybridEngine::ctr_crypt_in_place` resumes strictly at `&mut buf[processed_bytes..]` with the exact block counter via `ctr_crypt_in_place_from_block_with_backend` instead of double-XORing already processed data.
- Fixed a P1 potential deadlock in `aether256::parallel` when OS thread creation fails during worker pool startup by counting only successfully spawned threads and shrinking dispatch slots accordingly, and added a race-safe `shutdown_pool()` / `aether256_thread_pool_shutdown()` teardown for dynamically unloaded DLLs (`FreeLibrary` / `dlclose`).
- Added explicit streaming completion verification (`finish()` in Rust and Python; `aether256_siv_stream_enc_finish` / `aether256_siv_stream_dec_finish` returning `AETHER256_ERR_STREAM_NOT_FINISHED = -5` in C99 FFI) plus a `u64::MAX` non-final overflow guard so callers cannot miss silent truncation after a valid non-final chunk.
- Hardened temporary memory hygiene across `aether256-gpu` and `aether256-ffi`: zeroized CPU staging/padding buffers and stack `KernelUniforms` containing round keys on all success and error paths, ensured `clear_vram_buffers()` runs on every error path and waits synchronously on the GPU queue, and wiped temporary FFI staging buffers in streaming and wide-block encryptors.

### Changed

- Entered pre-v1.0 feature freeze (no new cipher modes or backends) and clarified documentation across `README.md`, `wide.rs`, `aether256.h`, and `aether256.py` that `Aether-Wide-256` is an unauthenticated HCTR2-inspired custom construction with STPRP as its design goal and that GPU VRAM clearing is best-effort defense-in-depth.
- Added dedicated P0/P1 regression tests across Rust (`cross_verify.rs`, `gpu_parity.rs`), Python (`verify_core.py`), and C99 FFI (`verify_ffi.py`); re-verified `40/40` `dudect` PASS (`max|t| = 1.51 < 4.5`) and zero regression on Zen 4 CPU (`690.34 / 710.66 MiB/s` 16T SIV-256) and RX 7900 XTX (`1,000.69 / 1,153.01 MiB/s` E2E 64 MiB SIV-256).

## [0.9.0] - 2026-12-02

### Added

- Added a strictly optional, vendor-neutral GPU compute crate (`aether256-gpu`) built on `wgpu` and pure standard 32-bit WGSL shaders (`aether256.wgsl`) that run across Vulkan, DirectX 12, and Metal (AMD, NVIDIA, Intel, and Apple Silicon) with zero vendor-specific extensions. Core `aether256` (`no_std`/`alloc`/`std`) and `aether256-ffi` remain 100% zero-dependency via Cargo `default-members`.
- Implemented `AetherGpuContext` (single-upload / single-download GPU `CTR` and full `Aether-SIV-256` with VRAM-resident ping-pong TDM tree reduction and tag verification before plaintext readback) and `AetherHybridEngine`, which never requires a GPU and automatically routes payloads below `16 MiB` (or headless hosts) to the multi-threaded CPU engine.
- Added GPU-to-CPU bit-exact parity tests (`tests/gpu_parity.rs` covering frozen `SIV-TV1`, tamper rejection, and `(ad_len, pt_len)` boundaries up to `4 MiB + 13 B`) and a `bench_gpu` comparison harness.
- Benchmarked on AMD Radeon RX 7900 XTX (Vulkan) vs Ryzen 7 7800X3D (16T `avx512_gfni`): `23.06 GiB/s` pure VRAM CTR (`11.81x` over 16T CPU) and `964.55 / 1,127.66 MiB/s` end-to-end 64 MiB `Aether-SIV-256` over PCIe (`1.20x / 1.43x` over 16T CPU).

## [0.8.1] - 2026-12-02

### Changed

- Replaced padded input buffering in `Aether-SIV-256` and `Aether-Wide-256` with zero-copy leaf hashing directly over `(ad, pt)` slices, eliminating the full-message temporary heap copy and volatile wipe on every encryption and decryption call.
- Replaced per-level TDM tree heap allocations with a two-buffer ping-pong reduction wiped once at completion, and upgraded volatile memory zeroization to 64-bit word-sized stores (8x fewer volatile writes).
- Fused source copying into the parallel CTR XOR workers for `Aether-SIV-256` so output buffers are populated directly across CPU cores without a separate single-threaded `memcpy` pass.
- Boosted Zen 4 16-thread `avx512_gfni` throughput to `2,008.47 MiB/s` CTR 4 MiB (`1.99 wall cyc/B`), `674.12 / 648.26 MiB/s` SIV-256 4 MiB (`+60.3%` over v0.8.0), and `453.49 / 445.40 MiB/s` Wide-256 256x4 KiB batches (`+25.4%` over v0.8.0), with all frozen test vectors bit-identical and `40/40` `dudect` PASS (`max|t| = 2.52 < 4.5`).

## [0.8.0] - 2026-12-02

### Added

- Added zero-dependency multi-threaded CPU execution (`aether256::parallel`) backed by a lazily initialized persistent scoped worker pool using only Rust `std::sync` and `std::thread`, with transparent single-threaded passthrough on `no_std` and `alloc`-only targets and runtime thread control via `set_max_threads`, `max_threads`, and `active_threads`.
- Parallelized bulk `CTR` keystream encryption, `Aether-SIV-256` TDM binary-tree leaf and node compression, and large `Aether-Wide-256` buffers across all available CPU cores with SIMD-aligned chunk boundaries and deadlock-free inline fallback for nested or concurrent callers.
- Added in-place wide-block encryption (`AetherWide256::encrypt_in_place` / `decrypt_in_place`) and multi-threaded batch sector processing (`encrypt_sectors` / `decrypt_sectors`) so storage and disk workloads can process hundreds of 512 B or 4 KiB sectors in parallel.
- Extended the C99 FFI (`include/aether256.h` and `aether256-ffi`) with `aether256_get_threads`, `aether256_set_threads`, `aether256_wide_ctx_encrypt_sectors`, and `aether256_wide_ctx_decrypt_sectors`.
- Verified bit-exact parity across 1T, 4T, and 16T execution and concurrent callers in `cross_verify.rs` and `verify_ffi.py`, achieving `1,650.09 MiB/s` CTR 4 MiB (`7.38x` over 1T), `420.57 / 412.64 MiB/s` SIV-256 4 MiB (`4.18x` over 1T), and `361.65 / 359.77 MiB/s` Wide-256 256x4 KiB batches (`6.88x` over 1T) on Zen 4 while keeping `40/40` `dudect` Welch t-statistics passing (`max|t| = 1.87 < 4.5`).

## [0.7.0] - 2026-12-02

### Added

- Added chunked, constant-RAM `Aether-SIV-256` streaming AEAD (`AetherSivStreamEncryptor` and `AetherSivStreamDecryptor`) in Rust (`alloc`/`std`), Python, and C99 FFI. Streaming derives a domain-separated subkey (`dom_id = 6`) and chains every chunk through its 64-bit sequence counter, final-chunk flag, and previous 32-byte authentication tag, blocking reordering, truncation, and cross-stream splicing without buffering full files in RAM.
- Added length-preserving `Aether-Wide-256` (`AetherWide256`), a 3-pass HCTR2-style wide-block tweakable cipher (STPRP) for messages of 32 bytes or longer (such as 512 B or 4 KiB disk sectors). It reuses Aether-256's parallel SIMD TDM binary-tree hash and XCTR with strictly disjoint domain keys (`dom_id = 7..12`) so any 1-bit plaintext or tweak change flips ~50% of the entire sector without needing a separate polynomial multiplier.
- Extended `include/aether256.h` and `aether256-ffi` with opaque streaming and wide-block context handles (`Aether256StreamEncCtx`, `Aether256StreamDecCtx`, `Aether256WideCtx`), error codes (`AETHER256_ERR_INPUT_TOO_SHORT`, `AETHER256_ERR_STREAM_FINISHED`), and automatic plaintext zeroization on decryption failure.
- Added cross-language test vectors (`SIV-STREAM-TV1`, `WIDE-TV1`), full-sector avalanche and tamper tests across all four SIMD backends, Python <-> C-FFI parity checks, and a 4 KiB `Aether-Wide-256` Zen 4 benchmark (`46.12 / 54.91 MiB/s` on `avx512_gfni`, `6.63x` over scalar; `40/40` `dudect` PASS with `max|t| = 1.77 < 4.5`).

## [0.6.0] - 2026-12-02

### Added

- Added a constant-time 8-way `AVX-512 + GFNI` SIMD backend (`avx512_gfni`) using `vgf2p8affineqb` to replace the nibble lookup network in the tweak permutation and the bit-shift network in `ShiftZ` while hoisting all loop constants into ZMM registers.
- Wired `avx512_gfni` as the top-priority runtime and compile-time backend in `Backend::Auto`, `ResolvedBackend`, `AetherSiv256`, and the C99 FFI (`aether256_backend_name()`), delivering `220.64 MiB/s` CTR (`+37.5%` over plain AVX-512) and `99.10 / 96.24 MiB/s` Aether-SIV-256 (`+27.7%` over plain AVX-512) on Zen 4.
- Extended the cross-backend verification suite and canonical `dudect` audit to cover `avx512_gfni`, confirming bit-exact parity with all frozen v0.5 test vectors and `40/40` passing Welch t-statistics (`max|t| = 1.84 < 4.5`).
- Added a comprehensive project `README.md` with executive summary, Rust/C99/Python quickstart examples, Zen 4 benchmark tables, and workspace architecture overview.

## [0.5.2] - 2026-12-02

### Changed

- Split `aether256-rs` into a two-crate Cargo workspace separating the pure `#![no_std]` Rust library (`aether256`, `rlib`) from the C99 FFI crate (`aether256-ffi`, `cdylib` and `staticlib` producing `aether256_ffi.dll` and `aether256_ffi.lib`), so standard `cargo check --no-default-features` and `cargo check --no-default-features --features alloc` pass natively without `--crate-type` workarounds or output filename collisions.
- Updated `verify_ffi.py` to discover `aether256_ffi.dll` automatically while keeping legacy `aether256.dll` fallback paths.

## [0.5.1] - 2026-12-02

### Security

- Sealed `ResolvedBackend` so callers can no longer construct `Avx2` or `Avx512` variants directly without runtime or compile-time CPU feature verification, eliminating a potential soundness bug in `ctr_crypt_in_place`.
- Fixed stack-copy zeroization bugs in scalar block encryption and decryption so live secret states are wiped directly in place rather than through temporary array copies.
- Added explicit zeroization of SIMD batch buffers and tag-length scratch blocks in Aether-SIV-256 tree compression and FFI output staging buffers.
- Fixed the `dudect` leakage verdict check in `bench_and_dudect` so all four Welch t-statistics (`t_all`, `t_99`, `t_95`, `t_90`) are enforced against `|t| < 4.5` instead of only `t_all`.

### Added

- True `no_std` and `alloc` Cargo feature gates (`default = ["std"]`, `std = ["alloc"]`, `alloc = []`), allowing the scalar block cipher to compile without `std` or an allocator and Aether-SIV-256 to compile with `alloc` only.
- Opaque reusable C-FFI context handles (`Aether256KeyCtx` and `Aether256SivCtx`) with `*_new`, `*_free`, encrypt, and decrypt functions to avoid repeated key schedule expansion in C callers.
- Complete C-FFI memory, aliasing, length, and zeroization contracts in `aether256-rs/include/aether256.h`.
- Backend resolution regression test and C-FFI reusable context tests in `aether256-rs/tests/cross_verify.rs`.
- Apache-2.0 `LICENSE` files at both repository root and crate root.

### Changed

- Updated `verify_ffi.py` to auto-discover `aether256.dll` from `AETHER256_DLL`, the Cargo release directory, or the packaged `bin/` directory, and extended it to verify the reusable C-FFI context API.
- Converted local absolute `file:///` links in `AETHER256_V03_REPORT.md`, `AETHER256_V04_REPORT.md`, `AETHER256_V04_1_REPORT.md`, and `AETHER256_V05_REPORT.md` to portable relative paths.
- Cryptographic specification and all frozen v0.5 test vectors (`TV1..TV5`, `SIV-TV1`) remain bit-identical.

## [0.5.0] - 2026-12-02

### Added

- Finalized Aether-256 v0.5 specification with upgraded tweak schedule (`tap = (0, 60)`), full-rank 256/256 linear step, and minimal nontrivial tweak period `d_min = 366,503,875,925`.
- Zero-dependency Rust crate `aether256-rs` with constant-time scalar bitslice core, 4-way AVX2 and 8-way AVX-512 SIMD backends, Aether-SIV-256 AEAD mode, C99 FFI (`cdylib` + `staticlib`), and `bench_and_dudect` benchmark and Welch t-test harness.
- Cross-language verification suite (`verify_core.py`, `verify_ffi.py`, `cross_verify.rs`) and full technical reports.
