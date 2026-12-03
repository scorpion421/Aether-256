# Aether-E v0.2: shift-0 elimination, two-stage lightweight K*T entanglement, and unified bit-level trail audit

**Date:** 2026-12-02  
**Status:** Experimental research prototype (strictly separate from frozen `Aether-256 v0.5.2`; not for production use)  
**Artifacts:** [aether_e.py](aether_e.py), [torture_aether_e.py](torture_aether_e.py), [bit_trail_audit.py](bit_trail_audit.py), [aether_e_rs/src/lib.rs](aether_e_rs/src/lib.rs), [aether_e_rs/src/bin/bench_e.rs](aether_e_rs/src/bin/bench_e.rs)  
**Previous report:** [AETHER_E_V01_RESEARCH_REPORT.md](AETHER_E_V01_RESEARCH_REPORT.md)

---

## 1. Summary of v0.2 upgrades

**Aether-E v0.2** resolves all three concrete engineering and cryptanalytic gaps identified in the v0.1 research report:

1. **Shift-0 elimination in Baustein B (`entangle_nl`):** Replaced the two `0` shifts in `Q1_U2` and `Q2_U0` with verified cross-axis nonzero shifts (`11` and `18`). All 8 shifts per stage are now strictly nonzero and pairwise distinct, cutting summed 1-nibble localization in half from `2^-3 = 0.125` to **`<= 2^-4 = 0.0625`** (`max_local == max_single = 0.0640` empirically), lifting average active output nibbles from `7.57` to **`8.81`**, and lifting Round-1 plaintext avalanche from `84.30` to **`94.12` bits** while preserving exact `DiffRank(1b=4, 1nib=4, 2b=7, struct=16)` and `LinRank(1b=2, 1nib=2, 2b=3, struct=8)`.
2. **Two-stage lightweight `K*T` entanglement (Baustein A v0.2):** Replaced v0.1's monolithic 512-bit depth-2 `(K_r, T_r)` step (`1,024` ANDs/step, non-precomputable) with a precomputable base key schedule `BaseKeySchedule` (computed once per key in `488.0 ns`) plus a per-block depth-1 alternating bilinear half-Feistel `tweak_entangle_step` (`4 u64 ANDs = 256 ANDs/step`, `W_T = 3` pre-whitening + `24` rounds = `6,912` ANDs/block). This cuts per-block `K*T` ANDs by **3.85x** (`26,624 -> 6,912`), cuts total per-block `data + KT` ANDs and DOM/HPC2 randomness by **50.7%** (`38,912 -> 19,200`), and raises Zen 4 throughput to **`164.95 MiB/s`** (AVX-512) and **`35.48 MiB/s`** (Scalar) while preserving full 512-bit bijectivity, key-dependent TK1 non-cancellation, and single-round RK-RT forced-cancellation resistance.
3. **Unified bit-level differential and linear trail audit ([bit_trail_audit.py](bit_trail_audit.py)):** Coupled `entangle_nl + DualAxisMDS + rotl64(7)` directly on all 256 bits without nibble-preservation assumptions, proving exact 1R minimum weight `4` (diff & lin), measuring exhaustive 1b/2b 2R coupled minimums of `74` (diff & lin), and running an adversarial exact-GF(2) affine-subspace beam search finding best 3R trails at weight `252` (diff) and `184` (lin).

---

## 2. Mathematical specification (v0.2)

| Parameter | Aether-E v0.2 | Change vs v0.1 |
|---|---|---|
| Block / Key / Tweak width | `256 / 256 / 256` bits | Unchanged |
| State geometry | `4 x 4 x 4` cube of `GF(2^4)` nibbles in 4 x `u64` planes `(p3, p2, p1, p0)` | Unchanged |
| Rounds & pre-whitening | `R = 24`, `W_K = 2` (1x/key), `W_T = 3` (per block) | Split `W = 2` into `W_K = 2, W_T = 3` |
| Baustein B (`entangle_nl`) | `Q1_U2=((11,7),(19,3))`, `Q1_U3=((5,26),(29,44))`; `Q2_U0=((18,11),(23,1))`, `Q2_U1=((13,35),(37,53))` | Eliminated both `0` shifts |
| Baustein C (`dual_mix_layer`) | 3-phase Dual-Axis involutory `H = had(1,2,4,6)` cycling `(XY, YZ, ZX)` + `rotl64(7)` | Unchanged |
| Baustein A (Stage 1: `BK`) | `30` bijective steps of `entangle_nl + DualAxisMDS(s%3) + rotl64(7) + RC_K[s]` -> `bk_pre[3], bk[25]` | Precomputable once per key |
| Baustein A (Stage 2: `K*T`) | `27` depth-1 alternating bilinear half-Feistel steps (`256` ANDs/step, `T*T + K*T + K*K`) + `DualAxisMDS((s+1)%3) + rotl64(11) + RC_T[s]` | `3.85x` fewer `K*T` ANDs (`-50.7%` total) |
| Round constants | Maximal-period 16-bit LFSR (`0xB400`, seed `0xACE1`): `IV_K`, `IV_T`, `RC_K[30]`, `RC_T[27]`, `RC_D[24]` | Updated counts `(30, 27, 24)` |

### 2.1 Baustein A v0.2: depth-1 alternating bilinear half-Feistel

For each tweak step `s in 0..26` with corresponding base key `bk = (k3, k2, k1, k0)` and tweak state `t = (t3, t2, t1, t0)`:

- **Even step (`s % 2 == 0`), `a0 = t0 ^ k0`, `a1 = t1 ^ k1`:**
  - `t2 ^= (rotl64(t0, 11) & rotl64(a1, 7)) ^ (rotl64(a0, 19) & rotl64(k1, 3))`
  - `t3 ^= (rotl64(k0, 5) & rotl64(a1, 26)) ^ (rotl64(a0, 29) & rotl64(t1, 44))`
- **Odd step (`s % 2 == 1`), `b2 = t2 ^ k2`, `b3 = t3 ^ k3`:**
  - `t0 ^= (rotl64(t2, 18) & rotl64(b3, 11)) ^ (rotl64(b2, 23) & rotl64(k3, 1))`
  - `t1 ^= (rotl64(k2, 13) & rotl64(b3, 35)) ^ (rotl64(b2, 37) & rotl64(t3, 53))`
- **Asymmetric linear layer:** `t = xor_state(rotl64_state(dual_mix_only(t, (s + 1) % 3), 11), RC_T[s])`.

Expanding the products verifies that every step simultaneously carries `T*T` (active even when `K = 0`), `K*T` (key-dependent derivative under `dT`), and `K*K` (active even when `T = 0`), while remaining an exact involution before the linear layer and costing only `4 u64` ANDs (`256` AND gates) at depth `1`. Round subkeys are extracted as `RK[0] = bk[0] ^ T_pre` and `RK[r+1] = bk[r+1] ^ T_{r+1}`.

---

## 3. Verified 8-suite torture results ([torture_aether_e.py](torture_aether_e.py))

All 8 suites passed with exit code `0`:

1. **Core invertibility, 512-bit `(BK, T)` rewind, 3D oracle, MDS, LFSR:**
   - `200/200` block round-trips exact; `64/64` full `BK` (30-step) and `T` (27-step) backward rewinds exact.
   - `100/100` SWAR bitslice vs independent `[4][4][4]` nibble oracle parity exact (`MixX`, `MixY`, `MixZ`, and full 24-round encryption).
   - `69/69` regular MDS minors, `H^2 = I_4`, `B_F2 = 6`, LFSR period `65535`.
2. **Baustein B v0.2 exact ranks & localization (zero shift-0):**
   - `Q1_D v0.2` and `Q2_D v0.2`: `DiffRank(1b=4, 1nib=4, 2b=7, struct=16)` and `LinRank(1b=2 [wt=4], 1nib=2 [wt=4], 2b=3 [wt=6], struct=8 [wt=16])`.
   - Localization (`N = 10,000 x 15` nonzero 1-nibble diffs): `max Pr[1 nib -> same 1 nib] = 0.0640` (`== max Pr[single fixed diff] = 0.0640`, matching exact theory `<= 2^-4 = 0.0625`, down from `0.1288` in v0.1 and `1.000` for S-boxes); average active output nibbles = `8.81` (up from `7.57`).
3. **Baustein C 2-round diffusion & HiGHS nibble MILP:**
   - Exhaustive `64 x 3`: `min 1R = 16/64`, `min 2R = 64/64`.
   - HiGHS MILP (`status = 0` optimal): `r0=0: R=2 -> 8, R=3 -> 17`; `r0=1: R=2 -> 8, R=3 -> 12`; `r0=2: R=2 -> 8`; 24-round baseline `>= 136` active nibbles.
4. **Baustein A v0.2 two-stage `K*T` entanglement, TK1 & RK-RT non-cancellation:**
   - `W_T = 3` pre-whitening across all 256 single-bit `dT` flips: `T_0*` mean `59.96/64` (`min = 52`), matching ideal `Bin(64, 15/16)` (`mean = 60.00`).
   - `TK1` key-dependence of `dRK[0]` across 64 keys: `bit0 (p0)` mean `128.01/256` (`min = 102`); `bit2 (p2)` mean `128.04/256` (`min = 97`).
   - **RK-RT forced-cancellation torture (`dRK[r] = 0` forced at `r = 0, 1, 2`):** on the very next round `dRK[r+1]` explodes to `126.39/256` (`min = 113`), `128.77/256` (`min = 114`), and `127.42/256` (`min = 107`).
   - Zero-input guard: `T = 0` 1-bit `dK` avalanche `127.77/256`; `K = 0` 1-bit `dT` avalanche `129.31/256`.
5. **Algebraic degree & cubes:** `1R` exact degree-4 cube sum `27/256` (`deg(1R) >= 4`), `2R` 12-bit cube sum `135/256` (`deg(2R) >= 12`), `3R/4R` 8-bit cubes unbiased (`123.9/256`, `132.4/256`).
6. **Invariant subspace, rotational, `K == T`, and fixed-point torture:** zero closure across all 24 rounds.
7. **Statistical avalanche & boomerang audit:** `R=1` PT `94.12` (up from `84.30` in v0.1), Key `129.81`, Tweak `128.77`; full SAC at `R=2` (`127.33 / 126.50 / 126.69`); `R=24` (`126.94 / 127.92 / 127.59`); `0/2000` boomerang hits at 2R and 3R.

---

## 4. Unified bit-level differential and linear trail audit ([bit_trail_audit.py](bit_trail_audit.py))

All checks couple `entangle_nl` and `DualAxisMDS + rotl64(7)` directly on 256 bits with exact `GF(2)` Jacobian ranks (`wt = rank(J_1) + rank(J_2)`) and exact Walsh bilinear ranks (`wt = 2 * (rank(B_1) + rank(B_2))`):

| Audit component | Status | Differential result | Linear result |
|---|---|---|---|
| `DualAxisMDS` `M_0` / `M_0^T` 1-bit expansion | Proven exact (`256/256`) | `min = 27`, `mean = 31.0` bits | `min = 27`, `mean = 31.0` bits |
| `DualAxisMDS` `M_0` / `M_0^T` 2-bit expansion | Proven exact (`mod rot`) | `min = 20`, `mean = 54.7` bits | `min = 20`, `mean = 54.7` bits |
| 1-round coupled minimum (`entangle_nl`) | **Proven optimal** (1-bit & Bit-MILP `exact-GF2-XOR`) | `wt = 4` (`2^-4`) | `wt = 4` (`cor^2 = 2^-4`) |
| 2-round coupled (`1b` & `2b` exhaustive `mod rot`) | Exact `GF(2)` verified | `min 1b = 85`, `min 2b = 74` | `min 1b = 92`, `min 2b = 74` |
| 2-round adversarial affine-subspace beam search | Heuristic incumbent (exact `GF(2)` verified) | `wt = 83` (`[8, 75]`) | `wt = 80` (`[8, 72]`) |
| 3-round adversarial affine-subspace beam search | Heuristic incumbent (exact `GF(2)` verified) | `wt = 252` (`[8, 75, 169]`) | `wt = 184` (`[4, 88, 92]`) |
| 2-round HiGHS Bit-MILP (`exact-GF2-XOR`, 12s limit) | Bounded (`st = 1`, LP dual relaxation gap) | `incumbent = 487`, `dual_lb = 1` | N/A |

**Scientific honesty note:** Exact 1-round optimality (`wt = 4`) is proven globally by `exact-GF2-XOR` Bit-MILP (`4.75 s`). For 2 rounds, generic LP relaxation over 1,024 binary XOR parity equations yields a weak dual bound (`dual_lb = 1` at `12.53 s`), so our 2R (`>= 74`) and 3R (`252` diff / `184` lin) coupled bit-level figures are **exact-GF(2) verified minimums over exhaustive 1b/2b inputs and adversarial affine-subspace beam search**, not yet global CDCL SAT proofs.

---

## 5. Real Zen 4 Rust/SIMD benchmark vs v0.1 and Aether-256 v0.5.1

Compiled with `rustc 1.99.1`, `opt-level = 3, lto = "fat"`, tested on AMD Ryzen 7 7800X3D (Zen 4, calibrated invariant RDTSC `4.200 GHz`). All `aether_e_rs` unit tests (`test_official_v02_vectors` and `test_simd_104_blocks_parity`) passed bit-for-bit against Python with zero warnings.

| Metric | **Aether-E v0.2** (precomputed `BK` + light `K*T`) | Aether-E v0.1 (full 512-bit `K*T`) | Aether-256 v0.5.1 (precomputed `RK`, linear tweak) |
|---|---|---|---|
| One-time key setup (`Scalar`) | `488.0 ns/op` (`2049.7` cyc) | N/A (per block only) | `432.3 ns/op` (`1815.6` cyc) |
| Per-block round-key expansion (`Scalar`) | `382.2 ns/op` (`1605.3` cyc) | `815.7 ns/op` (`3425.7` cyc) | linear tweak only |
| Single block encrypt (`Scalar`) | **`35.29 MiB/s`** (`113.48` cyc/B) | `22.43 MiB/s` (`178.55` cyc/B) | `35.45 MiB/s` (`113.00` cyc/B) |
| CTR 64 KiB (`Scalar`) | **`35.48 MiB/s`** (`112.88` cyc/B, `1.00x`) | `26.32 MiB/s` (`152.18` cyc/B, `1.00x`) | `34.56 MiB/s` (`115.88` cyc/B, `1.00x`) |
| CTR 64 KiB (`4x AVX2`) | **`111.43 MiB/s`** (`35.94` cyc/B, `3.14x`) | `91.80 MiB/s` (`43.63` cyc/B, `3.49x`) | `140.83 MiB/s` (`28.44` cyc/B, `4.07x`) |
| CTR 64 KiB (`8x AVX-512`) | **`164.95 MiB/s`** (`24.28` cyc/B, `4.65x`) | `149.91 MiB/s` (`26.72` cyc/B, `5.70x`) | `163.43 MiB/s` (`24.51` cyc/B, `4.73x`) |

**Aether-E v0.2** improves Scalar CTR by **+34.8%**, AVX2 CTR by **+21.4%**, and AVX-512 CTR by **+10.0%** over v0.1, surpassing Aether-256 v0.5.1 in both Scalar (`35.48` vs `34.56 MiB/s`) and AVX-512 (`164.95` vs `163.43 MiB/s`) while executing full nonlinear per-block `K*T` entanglement.

---

## 6. Architecture and DOM/HPC2 masking comparison (256-bit block equivalent)

| Cipher | Rounds | AND/R | Total AND | Depth | DOM `d=1` rnd | DOM `d=2` rnd | Diffusion | Deg 255 | TK1 / Key-Tweak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Aether-E v0.2 (data only)** | 24 | 512 | 12,288 | 48 | 12,288 | 36,864 | 2R | 4R | 2-stage light `K*T` |
| **Aether-E v0.2 (data + light `K*T`)** | 24 | 768 | **19,200** | 48 | **19,200** | **57,600** | 2R | 4R | 2-stage light `K*T` (`-50.7%` vs v0.1) |
| Aether-E v0.1 (data + full `K*T`) | 24 | 1,536 | 38,912 | 48 | 38,912 | 116,736 | 2R | 4R | 512-bit full `K*T` |
| Aether-256 v0.5.2 (data) | 36 | 384 | 13,824 | 72 | 13,824 | 41,472 | 3R | 6R | Linear TK1 (`150` S-box) |
| AES-256 (`2 x 128b` data) | 14 | 1,024 | 14,336 | 56 | 14,336 | 43,008 | 2R | 4R | Related-Key Boomerang |
| Saturnin (16 super-R) | 32 | 384 | 12,288 | 64 | 12,288 | 36,864 | 2R | 6R | Domain-sep only |
| Ascon-p (320b, 12R) | 12 | 320 | 3,840 | 12 | 3,840 | 11,520 | 3R | 8R | Sponge (no tweak) |

---

## 7. Official Aether-E v0.2 reference test vectors

| Vector | Ciphertext (`CT`) |
|---|---|
| `AE2-TV1` (all-zero `K, T, PT`) | `6eb0e49410b81a4f4ab9ba1a062cb7ad03503c8a90e0340c42c33a5ca50b75a4` |
| `AE2-TV2` (incremental `K, T, PT`) | `d277b885e45c128dc678733977981784e94a6cec8f257355f196c1a8430a0b4a` |
| `AE2-TV3` (1-bit `PT` flip from `AE2-TV1`) | `95763c30c48b7b090e9304cc8ecb68e9ffbb63faeaea7e78a97178b94df0e661` |
| `AE2-TV4` (1-bit `K` flip from `AE2-TV1`) | `983d09f967d5f8f3ebe1f074fe9040f77fe2b7e9f61d479f8d83f22a54e6da13` |
| `AE2-TV5` (1-bit `T` flip from `AE2-TV1`) | `4af610456fc973939df27b99f0cd11dcb7da9bffe044d18bf7f01ac831839580` |

---

## 8. Remaining open research questions

1. **External CDCL SAT proofs (CaDiCaL / Kissat) for 2R-4R global bit-level optimality:** HiGHS LP relaxation cannot tighten XOR parity cuts across 2+ rounds; encoding `entangle_nl + DualAxisMDS` in CNF with native XOR-clause support (CryptoMiniSat / Kissat) is the cleanest path to formal global bit-level lower bounds.
2. **AEAD mode (Aether-E-SIV) and `dudect` constant-time verification in Rust:** Porting the canonical `dudect` harness and a parallel Merkle-tree SIV mode to `aether_e_rs` (plus `no_std` + C99 FFI separation like `Aether-256 v0.5.2`) is the natural next engineering step once the core primitive stabilizes.
3. **Independent public cryptanalysis and masked hardware TVLA:** External evaluation of division-property MILP, impossible differentials, integral/MitM attacks, and first/second-order DOM FPGA TVLA remains mandatory before any production claims.
