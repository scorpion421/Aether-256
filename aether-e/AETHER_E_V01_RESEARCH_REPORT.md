# Aether-E v0.1: non-separable entangled 256-bit tweakable block cipher (research prototype)

**Date:** 2026-12-02  
**Status:** Experimental research prototype (strictly separate from frozen Aether-256 v0.5.1; not for production use)  
**Artifacts:** [aether_e.py](aether_e.py), [torture_aether_e.py](torture_aether_e.py), [aether_e_rs/src/lib.rs](aether_e_rs/src/lib.rs), [aether_e_rs/src/bin/bench_e.rs](aether_e_rs/src/bin/bench_e.rs)

---

## 1. Motivation and core hypothesis

A systematic survey of symmetric cryptanalysis across SPN (`AES-256`, `Saturnin`), TWEAKEY (`SKINNY`, `Deoxys`, `QARMA`, `CRAFT`), ARX (`ChaCha20`, `Threefish`), degree-2 permutations (`Ascon`, `Keccak`, `Xoodoo`, `Gimli`), and our own `Aether-256 v0.5.1` reveals a unifying structural root cause behind most classical attacks: **separability**.

1. **Separable S-box islands ($S^{\otimes 64}$):** 4-bit S-boxes hit a hard differential uniformity ceiling (`DU = 4`, max probability `2^-2`), allow local 1-nibble boomerang switches (`S o H o S`), and isolate nonlinearity inside 4-bit boundaries.
2. **Separable linear tweak schedules:** In TWEAKEY designs and `Aether-256 v0.5.1`, a linear tweak schedule decoupled from the key lets a related-tweak (`TK1`) attacker cancel state differences deterministically over multiple rounds (reducing `Aether-256 v0.5.1` from `360` SK S-boxes to `150` TK1 S-boxes).
3. **Single-axis diffusion:** Mixing only one axis per round requires 3 full rounds to reach 64/64 diffusion in a `4x4x4` cube, forcing 36 rounds and higher multiplicative depth (`72`).
4. **Data-dependent branching or carries:** ARX modular additions introduce `O(log w)` multiplicative depth (expensive for DOM/HPC2 boolean masking), while lookup tables risk cache-timing leaks.

**Aether-E v0.1** tests whether all four separabilities can be broken simultaneously in a strictly constant-time, zero-LUT, depth-2-per-round architecture inspired by non-factorizable (entangled) multi-partite states.

---

## 2. Mathematical specification

| Parameter | Aether-E v0.1 |
|---|---|
| Block / Key / Tweak width | 256 / 256 / 256 bits |
| State geometry | `4 x 4 x 4` cube over `GF(2^4)`, packed as 4 x `u64` bitslice planes `(p3, p2, p1, p0)` |
| Bit indexing | `i = 16*z + 4*y + x` (`x, y, z in 0..3`), canonical little-endian nibbles |
| Rounds | `R = 24` uniform rounds (`8 * 3` isotropic 3-axis cycles) + `W = 2` key-tweak pre-whitening steps |
| Nonlinear layer (Baustein B) | Depth-2 cross-axis bilinear Feistel `Q2_D o Q1_D` (`8 u64 ANDs = 512 AND gates/round`, deg 4) |
| Linear layer (Baustein C) | 3-phase Dual-Axis involutory Hadamard MDS `H = had(1,2,4,6)` cycling `(XY, YZ, ZX)` + `rotl64(7)` |
| Key-tweak schedule (Baustein A) | 512-bit coupled `(K_r, T_r)` bilinear self+cross Feistel + asymmetric Dual-Axis MDS + LFSR constants |
| Round constants | Maximal-period 16-bit LFSR (`mask = 0xB400`, seed `0xACE1`, period `65535`) |

### 2.1 Baustein B: non-separable depth-2 entangled nonlinear layer

Instead of 64 isolated 4-bit S-boxes, `entangle_nl` applies two involutory depth-1 cross-axis bilinear stages over the four 64-bit bit-planes `(p3, p2, p1, p0)`:

- **Stage 1 (`Q1_D`, depth 1, 4 `u64` ANDs):**
  - `p2 ^= (p0 & rotl64(p1, 7)) ^ (rotl64(p0, 19) & rotl64(p1, 3))`
  - `p3 ^= (rotl64(p0, 5) & rotl64(p1, 26)) ^ (rotl64(p0, 29) & rotl64(p1, 44))`
- **Stage 2 (`Q2_D`, depth 1, 4 `u64` ANDs):**
  - `p0 ^= (p2 & rotl64(p3, 11)) ^ (rotl64(p2, 23) & rotl64(p3, 1))`
  - `p1 ^= (rotl64(p2, 13) & rotl64(p3, 35)) ^ (rotl64(p2, 37) & rotl64(p3, 53))`

Both stages are exact involutions; decryption applies Stage 2 then Stage 1 at the exact same multiplicative depth `2` and gate count `512`. Because Stage 1 produces degree-2 polynomials in `(p2, p3)` and Stage 2 multiplies `(p2, p3)` together, every round reaches **exact algebraic degree 4** (growing as `4 -> 16 -> 64 -> 255` in 4 rounds).

### 2.2 Baustein C: 3-phase Dual-Axis involutory MDS + base-4 carry rotation

Along any axis `s in {X, Y, Z}` (strides `1, 4, 16` in `u64`), the involutory Hadamard MDS matrix `H = had(1, 2, 4, 6)` over `GF(2)[alpha]/(alpha^4 + alpha + 1)` (`H^2 = I_4`, `69/69` regular minors, `B_GF16 = 5`, `B_F2 = 6`) evaluates across all 64 nibbles simultaneously via:

```text
Mix_s(S) = S ^ mul2(sw1_s(S) ^ sw3_s(S)) ^ mul4(sw2_s(S) ^ sw3_s(S))
```

Each round `r` applies two commuting orthogonal MDS axes cycling `r % 3`: `(X, Y) -> (Y, Z) -> (Z, X)`, followed by `rotl64(7)` on all four planes. Because adding `7 mod 64` introduces base-4 carries across `(x, y, z)`, `rotl64(7)` is nonlinear over `Z_4^3`, breaking linear anti-diagonal trail alignment while costing a single `rol` / `vprolq` instruction in software and zero gates in hardware.

### 2.3 Baustein A: 512-bit bilinear self+cross key-tweak entanglement

The key and tweak form a coupled 512-bit state `(K_r, T_r)` initialized with `K = bytes_to_state(key) ^ IV_K` and `T = bytes_to_state(tweak) ^ IV_T`. Using `a0 = k0 ^ t0`, `a1 = k1 ^ t1` (Stage 1) and `b2 = k2 ^ t2`, `b3 = k3 ^ t3` (Stage 2), each step mixes **both** self-nonlinearity (preventing degeneration when `T = 0` or `K = 0`) and bilinear `K * T` cross-terms at zero extra AND gates. Asymmetric linear layers (`Mix_{step%3} + rotl64(7)` on `K` vs `Mix_{(step+1)%3} + rotl64(11)` on `T`) and distinct LFSR constants (`RC_K`, `RC_T`) break `K == T` symmetry. Two pre-whitening steps (`W = 2`) run before extracting `RK[0] = K ^ T`, ensuring a 1-bit tweak difference nonlinearly floods all 256 bits of `K` and `T` before Round 0. Every step is an exact 512/512 bijection.

---

## 3. Verified torture-suite results

All 8 suites in [torture_aether_e.py](torture_aether_e.py) passed with exit code `0`:

1. **Core invertibility, 512-bit rewind, 3D oracle, MDS, LFSR:**
   - `200/200` encrypt/decrypt round-trips exact; `64/64` full 512-bit `(K, T)` backward rewinds to `(K_0, T_0)` exact.
   - `100/100` SWAR bitslice vs independent `[4][4][4]` nibble oracle parity exact (`MixX`, `MixY`, `MixZ`, and full 24-round encryption).
   - `69/69` regular MDS minors, `H^2 = I_4`, `B_F2 = 6`, LFSR period `65535`.
2. **Baustein B bit-level GF(2) differential & linear ranks:**
   - `Q1_D` (Stage 1): `DiffRank(1b=4, 1nib=4, 2b=7, struct=16)` | `LinRank(1b=2 [wt=4], 1nib=2 [wt=4], 2b=3 [wt=6], struct=8 [wt=16])`.
   - `Q2_D` (Stage 2): `DiffRank(1b=4, 1nib=4, 2b=7, struct=16)` | `LinRank(1b=2 [wt=4], 1nib=2 [wt=4], 2b=3 [wt=6], struct=8 [wt=16])`.
   - Localization (`N = 10,000 x 15` nonzero 1-nibble diffs): max `Pr[1 nib -> same 1 nib] = 0.1288` (theory `<= 2^-3 = 0.125`, vs `1.000` for any S-box), max `Pr[single fixed output diff] = 0.0656` (theory `<= 2^-4 = 0.0625`), average active output nibbles = `7.57` (vs `1.00` for S-boxes).
3. **Baustein C 2-round diffusion & HiGHS MILP bounds:**
   - Exhaustive `64 nibbles x 3 phases`: `min 1R = 16/64`, `min 2R = 64/64` (exact full diffusion in 2 rounds).
   - Exact HiGHS MILP (`status = 0` proven optimal): `r0 = 0`: `R=2 -> 8`, `R=3 -> 17`; `r0 = 1`: `R=2 -> 8`, `R=3 -> 12`; `r0 = 2`: `R=2 -> 8`.
   - Sub-additive 24-round Wide-Trail baseline (`8` disjoint `r0 = 0` 3-round blocks): `>= 136` active nibbles.
4. **Baustein A 512-bit key-tweak entanglement & TK1 non-cancellation:**
   - After `W = 2` pre-whitening steps across all 256 single-bit `dT` flips: `K_0*` mean `59.95/64` active nibbles (min `53`), `T_0*` mean `59.86/64` (min `54`), matching ideal random `Bin(64, 15/16)` (`mean = 60.00`).
   - Fixed 1-bit `dT` across 64 distinct random keys: pairwise Hamming distance of `dRK[0]` has `mean = 128.00/256` (`min = 99/256`), compared to `0.00` in linear tweak schedules. Deterministic TK1 cancellation is impossible.
   - Zero-input guard: `T = 0` 1-bit `dK` avalanche `128.89/256`; `K = 0` 1-bit `dT` avalanche `127.28/256`.
5. **Algebraic degree & cube/Moebius tests:**
   - 1-round exact degree-4 cube sum: `27/256` nonzero bits (proves `deg(1R) >= 4`).
   - 2-round 12-bit cube sum (`4096` evals): `135/256` nonzero bits (proves `deg(2R) >= 12`).
   - 3-round and 4-round 8-bit cube tests (`8` random bases): mean Hamming weight `125.1/256` and `124.0/256` (zero low-degree bias).
6. **Invariant subspace, rotational, `K == T`, and fixed-point torture:**
   - Zero closure across all 24 rounds for nibble-constant, `x`/`y`/`z`-constant, plane-parity, all 63 bit-rotations `rotl64(c)`, `K == T` symmetry, and all-zero fixed points.
7. **Statistical avalanche & empirical boomerang audit:**
   - `R = 1`: `PT = 84.30`, `Key = 125.52`, `Tweak = 127.34`.
   - `R = 2`: `PT = 128.70`, `Key = 128.09`, `Tweak = 128.36` (full SAC saturation already at Round 2!).
   - `R = 24`: `PT = 129.25`, `Key = 127.28`, `Tweak = 128.19`.
   - Boomerang quartets (`N = 2000`): `0/2000` hits at 2 rounds and `0/2000` hits at 3 rounds.

---

## 4. Real Zen 4 Rust/SIMD benchmark vs Aether-256 v0.5.1

Compiled with `rustc 1.99.1`, `opt-level = 3, lto = "fat"`, tested on AMD Ryzen 7 7800X3D (Zen 4, calibrated invariant RDTSC `4.200 GHz`). All `aether_e_rs` unit tests (`test_official_v01_vectors` and `test_simd_104_blocks_parity`) passed bit-for-bit against Python.

| Metric | Aether-E v0.1 (full per-block `K*T` on-the-fly) | Aether-256 v0.5.1 (precomputed `RK`, linear tweak) |
|---|---|---|
| Key(/tweak) expansion (Scalar) | `815.7 ns/op` (`3425.7` ref cyc) | `432.3 ns/op` (`1815.6` ref cyc) |
| Single block encrypt (Scalar) | `22.43 MiB/s` (`178.55` cyc/B) | `35.45 MiB/s` (`113.00` cyc/B) |
| CTR 64 KiB (Scalar) | `26.32 MiB/s` (`152.18` cyc/B, `1.00x`) | `34.56 MiB/s` (`115.88` cyc/B, `1.00x`) |
| CTR 64 KiB (4x AVX2) | `91.80 MiB/s` (`43.63` cyc/B, `3.49x`) | `140.83 MiB/s` (`28.44` cyc/B, `4.07x`) |
| CTR 64 KiB (8x AVX-512) | `149.91 MiB/s` (`26.72` cyc/B, `5.70x`) | `163.43 MiB/s` (`24.51` cyc/B, `4.73x`) |

Using native AVX-512 `vprolq` and `vpternlogq` (`0x78`), **Aether-E v0.1 achieves 91.7% of Aether-256 v0.5.1's AVX-512 CTR throughput** despite executing a full 512-bit nonlinear `(K_r, T_r)` entanglement on every single block.

---

## 5. Architecture and DOM/HPC2 masking comparison (256-bit block equivalent)

| Cipher | Rounds | AND/R | Total AND | Depth | DOM `d=1` rnd | DOM `d=2` rnd | Diffusion | Deg 255 | TK1 / Key-Tweak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Aether-E v0.1 (data only)** | 24 | 512 | 12,288 | 48 | 12,288 | 36,864 | 2R | 4R | 512-bit nonlinear `K*T` |
| **Aether-E v0.1 (data + KT)** | 24 | 1,536 | 38,912 | 48 | 38,912 | 116,736 | 2R | 4R | 512-bit nonlinear `K*T` |
| Aether-256 v0.5.1 (data) | 36 | 384 | 13,824 | 72 | 13,824 | 41,472 | 3R | 6R | Linear TK1 (`150` S-box) |
| AES-256 (`2 x 128b` data) | 14 | 1,024 | 14,336 | 56 | 14,336 | 43,008 | 2R | 4R | Related-Key Boomerang |
| Saturnin (16 super-R) | 32 | 384 | 12,288 | 64 | 12,288 | 36,864 | 2R | 6R | Domain-sep only |
| Ascon-p (320b, 12R) | 12 | 320 | 3,840 | 12 | 3,840 | 11,520 | 3R | 8R | Sponge (no tweak) |

---

## 6. Official Aether-E v0.1 reference test vectors

| Vector | Ciphertext (`CT`) |
|---|---|
| `AE-TV1` (all-zero `K, T, PT`) | `1bf04f8e8404558250effc0a5f3130a9f9339484e9976e52ed3e76ffb0445eb8` |
| `AE-TV2` (incremental `K, T, PT`) | `ed441fc75169544cc156e4ec2ec8a32366fe6b2a8bdd46277fac24476e8609a4` |
| `AE-TV3` (1-bit `PT` flip from `AE-TV1`) | `b56ae88c99d68bef17126d9256b7d6c55f28e384c83b628c09d75daa8b404f62` |
| `AE-TV4` (1-bit `K` flip from `AE-TV1`) | `54e352de75bdb2344cc9001148146b488502252566b14c1e9339ff904e4799cb` |
| `AE-TV5` (1-bit `T` flip from `AE-TV1`) | `ac29ec152691ccec8dfbb2b95cf094fbcf941abecd68bad9e16f1b074dc7d66f` |

---

## 7. Honest engineering critique and open research questions

To maintain strict scientific credibility, the following limitations and tradeoffs of **Aether-E v0.1** must be stated explicitly:

1. **On-the-fly key-tweak cost in masked hardware (`38,912` vs `12,288` ANDs):** Breaking linear TK1 separability via a full 512-bit nonlinear `(K_r, T_r)` schedule means the key schedule cannot be precomputed independently of the tweak. In software AVX-512 this overhead is almost completely absorbed (`149.91` vs `163.43 MiB/s`), but in masked hardware where every per-block tweak change must mask `(K_r, T_r)` too, total fresh random bits triple (`38,912` vs `12,288`). A natural v0.2 optimization is a **two-stage schedule** (precomputed base key schedule + lighter depth-1 bilinear tweak entanglement per round).
2. **Bit-level MILP/SAT modeling of non-separable nonlinear layers:** Our HiGHS MILP (`136` active nibbles over 24 rounds) proves the Wide-Trail lower bound of Baustein C under standard 1-to-1 nibble preservation, while Baustein B's bit-level `DiffRank >= 4` / `LinRank >= 2` is proven separately per stage. A unified **bit-level SAT/SMT differential & linear trail search** across `entangle_nl + DualAxisMDS` (e.g., via CaDiCaL or Kissat) is the single most important next step before making formal multi-round security claims.
3. **Shift-0 nibble localization (`2^-3` vs `2^-4`):** Because `Q1_U2` and `Q2_U0` contain one term with shift `0`, a 1-nibble difference in `p2` stays inside nibble 0 with probability `2^-3 = 0.125` (summed over two fixed output values of probability `2^-4` each). Replacing the `0` shift with a nonzero cross-nibble shift in v0.2 would push even summed 1-nibble localization down to `2^-4 = 0.0625`.
4. **No external cryptanalysis or hardware side-channel audit yet:** Like any new symmetric primitive, Aether-E v0.1 is a research prototype requiring independent public cryptanalysis (division property MILP, impossible differentials, integral/MitM, and masked FPGA TVLA evaluation) before any real-world deployment.
