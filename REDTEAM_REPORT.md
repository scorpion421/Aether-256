# Aether-256 v1.0.0 red-team cryptanalysis and mode-breaking report

This report documents the offensive red-team cryptanalysis and mode-breaking suite executed directly against the **Aether-256 v1.0.0** specification (`256`-bit block, `256`-bit key, `256`-bit tweak, `36` rounds, 2-round keyed nonlinear `tweak_whiten`, primitive degree-256 cross-plane LFSR tweak `mat=(1,3,8,5)` at nibble 60, and 79 full 4-lane 256-bit round constants), `Aether-SIV-256` (one-shot and streaming AEAD), and `Aether-Wide-256` (length-preserving unauthenticated wide-block cipher). Formal game-hopping mode reductions in the Ideal Tweakable Block Cipher (ITBC) and Ideal Cipher (IC) models are documented separately in [MODE_PROOFS.md](MODE_PROOFS.md).

> [!IMPORTANT]
> **Scope and honesty notice:** This suite was authored and executed internally to stress-test our own cipher, surface reduced-round attack frontiers, and provide reproducible analysis tools for external cryptanalysts. Reduced-round gaps to `R=36` are **empirical observations within the tested attack models**, not proven cryptographic security margins. Neither self-red-teaming nor idealized-primitive mode reductions replace independent third-party cryptanalysis.

## Executive scorecard

Both `python redteam_cryptanalysis.py --self-test` and the full run (`redteam_cryptanalysis.py` + native Rust `redteam_audit`) completed with `HARNESS_STATUS: OK`, `FULL_ROUND_36_AND_MODES: NO_BREAK_OBSERVED_IN_SCOPE`, and `OVERALL_FINDING: REDUCED_ROUND_BREAK_CONFIRMED` (elapsed `277.6s`).

Rather than unit-test `PASS`/`FAIL` badges, each cryptanalytic pillar reports a scientific finding status (`REDUCED_ROUND_BREAK_CONFIRMED`, `NO_BREAK_OBSERVED_IN_SCOPE`, `ATTACK_FOUND`, or `HARNESS_ERROR`).

| Pillar | Attack model and tested scope | Observed break reach / exact result | Status |
| --- | --- | --- | --- |
| Attack 1: Coupled TK2 MILP | Local `4W+R` (`R=4..6`), exact `4W` whitening (`OPT=25`), whitening-free disjoint windows `W=0` (`R=4, 6`), `+5` S-boxes from 2R `tweak_whiten` (`dT != 0`), and monotonic key-budgeted `W=0` `R=6` `data_only` Pareto frontier | Sound zero-double-counting `4W+36R` combined S-box lower bound: **`>= 235` S-boxes** (`6 x 35 + 25`; **`>= 240`** when `dT != 0` via 2R `tweak_whiten`). Monotonic `W=0` `R=6` Pareto `mono_ub = 33` across `n_key <= 48, 64, 96`. Local `4W+R` `data_only`: `R=4` OPT `n_data=4` (`n_key=101` incumbent), `R=6` `inc=18` (`dual_lb=3`, `n_key=307` incumbent) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 2: Local subspaces and separable invariants | Exhaustive over all `65` nontrivial local `GF(2)` subspaces of `GF(2)^4` and all `510` separable column invariants `G(x) = g(x0)^g(x1)^g(x2)^g(x3)` across all `65,536` `MixX` columns + all `79` full 4-lane `v1.0.0` constants | `0/65` local `GF(2)^4` subspaces closed under `MixX` scalars; `0/510` separable invariants preserved (`max|bias| = 0.166748`); global diagonal `U = {(a,a,a,a)}` IS preserved by constant-free `MixX` (broken by asymmetric 4-lane RKs/RCs). All `79/79` 4-lane constants distinct (`40/40` KS RCs distinct, 16-bit LFSR span) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 3: Truncated impossible differentials & dual ZCLA | Exhaustive miss-in-the-middle search (`R=3..8`, both parities, verified forward `ShiftY`/`ShiftZ`) over `1-nibble`, `1-column`, and `1-lane` patterns with explicit `16 x 16` `GF(2)` transpose trace-duality check (`B_{GF(16)}(H^T) = 5`) | Longest found within this truncated model: **`R=6`** (`1-nibble -> 1-nibble`, `4,096` pairs; `0` at `R=7..8`), **`R=5`** (`1-column <-> 1-nibble`), **`R=4`** (`1-lane <-> 1-nibble`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 4: 2-round slide and 40-RC self-similarity | All `40` 4-lane key-schedule RCs (`38` two-round deltas `RC[r]^RC[r+2]`), `GF(2)` rank of `(L^2 - I)`, primitive deg-256 tweak period (`2^256 - 1`), and `RK[r]^RK[r+2]` across 256 keys | `0` zero RC deltas, `38/38` unique; `rank(L^2 - I) = 256/256` (`ker = 0`, rules out fixed tweaks `L^2(T) = T`); RK 2-round HD mean `127.944` bits (`min = 100`) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 5 / Sim 1: Single-key Boomerang quartets | `65,536` real quartets/round with DDT-optimal differentials (`R=2..10, 36`) | Breaks **`R=2..4`** (`full_ret = 3,124..5,903`, `max|z| = 256..41.49`), collapses at `R=5` (`full_ret = 0`, `max|z| = 3.11`; `R=36`: `max|z| = 2.94`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 1b: Related-Key-Tweak (RKT) Boomerang | `32,768` quartets/round (`R=2..8, 36`): multi-tweak random `tw1, tw2 = tw1 ^ dt` vs white-box fixed tweak pair via `inv_tweak_whiten` | Multi-tweak RKT collapses at **`R=4`** (`max|z| = 4.18`); white-box fixed-pair RKT reaches **`R=4`** (`max|z| = 6.47`) and collapses at **`R=5`** (`3.36`; `R=36`: `3.48`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 2: 4-bit differential last-round recovery | Chosen-plaintext recovery of 4 bits (1 nibble) of effective `RK[R]` via fixed `DDT[1][dx]` log-likelihood (`20` keys x `4,096` pairs, `R=2..6`) | `R=2`: `strict_rank1 = 20/20` (`tied = 0/20`); `R=3`: `0/20` (`mean_rank = 15.20/16`, anti-correlates with fixed `DDT[1]` template); `R=4`: `strict_rank1 = 20/20`; `R=5..6`: random (`mean_rank = 8.60 / 9.30`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 2b: Full 256-bit master-key recovery (`R=5`) | 4-round integral (`64` CPs = `4` Lambda-sets, fixed public tweak `T`) + R4 peel + Round-2 MDS column-proportionality recovery of `RK_eff[4]` + `2 x 2` MDS lane completion on un-tweaked lanes `2, 3` (completely agnostic to secret `tweak_whiten`) | **Breaks `R=5` completely in 64 CPs**: recovers **`20/20`** exact 256-bit master keys (`64.00/64` unique nibbles, zero ties). Total collapse at **`R=6`** (`0/20`, `0.00/64` surviving nibbles) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 3: TK2 cancellation (multi-tweak vs white-box Modes A..D, F) | Multi-tweak black-box (`tw1` random, `tw2 = tw1 ^ dt`) vs white-box single-fixed-tweak-pair Modes A..D and **Mode F** (chosen `dP` cancelling R0 + `inv_tweak_whiten` dual-cancelling R1+R2 -> `0/64` R0, `0/64` R1, `2/64` R2 nibbles) | **Multi-tweak black-box collapses at `R=2`** (`max|z| = 3.30`) due to keyed nonlinear `tweak_whiten`. White-box Mode D reaches `R=4` (`66.17`), and **white-box Mode F reaches `R=5`** (`65.34`) before collapsing cleanly at **`R=6`** (`2.88`; `R=36`: `2.83`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 4: Higher-order integrals | Orders `d = 4, 8, 12, 16` (up to full 4-nibble column = `65,536` plaintexts, `R=1..8`) | Balanced (`64/64` zero nibbles) through **`R=4`**, collapses to noise at **`R=5`** (`3..9/64`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 5: `Aether-Wide-256` behavioral probes | `16,384` differential encrypt/decrypt queries, tweak-length ambiguity (`len=32..512`, `tlen=0..32`), `1,024` x 4 KiB sector splices | Diff enc/dec `max|z| <= 4.12`, cross-pass `z = 0.75`, `0` tweak collisions (`min_hd = 0.4205`), `0` preserved 32-byte blocks. Formal unified STPRP reduction in [MODE_PROOFS.md](MODE_PROOFS.md) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 5 / Sim 6: `Aether-SIV-256` & streaming probes | TDM tree splits, `0x80` shifts, internal leaf-digest substitution, `16,384` Gray-code 1-bit nonce-misuse pairs, `16,384` alternative-key decryption probes, `1,024` stream confusion probes | `0` tree/substitution collisions, `0/16,384` nonce-misuse collisions (`ct_xor_hd = 0.50021`), `0/16,384` alt-key accepts, `0/1,024` stream confusion accepts. Formal MRAE/CMT-4/OAE2 reductions in [MODE_PROOFS.md](MODE_PROOFS.md) | `NO_BREAK_OBSERVED_IN_SCOPE` |

## Detailed technical findings and methodological discipline

### 1. Airtight TK2 MILP bounds with keyed tweak whitening

1. **Exact 4-round whitening minimum (`4W`)**: `OPT = 25` active S-boxes (`0.45s`, `SK R=4` with `Shift_1..Shift_4`).
2. **2-round keyed nonlinear tweak whitening (`2TW`)**: Any nonzero tweak difference (`dT != 0`) passes through `SubNibbles -> ShiftY -> MixX -> XOR rk_tw1 -> SubNibbles -> ShiftZ -> MixX` before Round 0, contributing at least **`5` active S-boxes** by the MDS branch number `B_{GF(16)}(H) = 5` and destroying linear multi-tweak differential cancellation across distinct tweaks.
3. **Whitening-free internal windows (`W=0`, `dKS_0 != 0`)**: Each `R`-round window counts `R` data S-box layers and `R - 1` body key-schedule S-box layers (`ks[0..R-2] -> ks[R-1]`), leaving the cross-window step uncounted so disjoint windows share **zero** S-boxes and **zero** whitening rounds:
   - `W=0, R=4 (combined)`: **`OPT = 14`** S-boxes (`n_data = 5`, `n_key = 9`, `4.30s`) -> `9 x 14 + 25 = 151` S-boxes (`>= 156` when `dT != 0`).
   - `W=0, R=6 (combined)`: **`dual_lb = 35`** (`incumbent = 56`, `n_data = 12`, `n_key = 44`, `40.01s`) -> **`6 x 35 + 25 = 235` S-boxes** (`>= 240` when `dT != 0`).
4. **Monotonic key-budgeted `data_only` Pareto frontier (`W=0, R=6`)**: Because enlarging `n_key <= B` relaxes the feasible region, the true Pareto upper bound is non-increasing in `B`. Attack 1 now tracks `monotonic_inc_data_ub` explicitly (`mono_ub = 33` across `n_key <= 48, 64, 96`), eliminating non-monotonic HiGHS timeout artifacts.
5. **Concrete-trail MILP soundness self-test**: `redteam_cryptanalysis.py --self-test` traces a live Mode-D differential pair in `aether256.py` and asserts that 100% of both `W=0` and `4W+R` MILP constraints are satisfied by the real cipher trail.

### 2. Concrete reduced-round attacks on `v1.0.0` (`R=5` 64-CP key recovery and `R=5` white-box TK2)

- **Full 256-bit master-key recovery on 5-round `v1.0.0` Aether-256 (`Sim 2b`)**: Even though `v1.0.0` hides the whitened tweak state `T_0 = tweak_whiten(T, rk_tw0, rk_tw1)` behind secret subkeys, a chosen-plaintext attacker querying just **`4` Lambda-sets (`64` CPs)** under a fixed public tweak `T` can:
  1. Recover all 64 nibbles of `RK_eff[5] = rks[5] ^ mask_inj(T[5])` via 4-round integral balance.
  2. Peel Round 4 (`W3 = inv_ShiftZ(MixX(inv_ShiftY(Sub(C ^ RK_eff[5]))))`) and recover all 64 nibbles of `RK_eff[4]` using exact Round-2 MDS column proportionality (`dX3[x, y, z] = H[x][y] * H[0][y]^-1 * dX3[0, y, z]`).
  3. Extract un-tweaked lanes `x in {2, 3}` of `ks[4]` and `ks[5]`, solve the nonsingular `2 x 2` MDS submatrix `[[4, 6], [6, 4]]` (`det = 11` over `GF(16)`) to complete lanes `0, 1` of `ks[4]`, and invert the bijective key schedule backward to recover **`20/20` exact 256-bit master keys** at `R=5`. At **`R=6`**, the attack collapses completely (`0/20`, `0.00/64` surviving nibbles).
- **TK2 cancellation under `v1.0.0` keyed tweak whitening (`Sim 3`)**:
  - **Multi-tweak black-box TK2 collapses at `R=2`** (`max|z| = 3.30`) because a fixed public tweak difference `dT` produces a different nonlinear whitened difference for every random `tw1`.
  - **White-box fixed-tweak-pair `Mode F`** (assuming full white-box knowledge of `rk_tw0, rk_tw1` to invert `tweak_whiten` for one fixed tweak pair, plus chosen plaintext difference `dP` cancelling Round 0 and simultaneous `R1+R2` dual-cancellation on sparse `ks[1]`) achieves `0/64` active nibbles in Rounds 0 and 1 and `2/64` in Round 2, reaching **`R=5`** (`max|z| = 65.34`) and collapsing cleanly at **`R=6`** (`2.88`; `R=36`: `2.83`).
- **Clarification of `Sim 2` (4-bit differential recovery)**: `S_nb2^{-1}(c_1 ^ k) = S_nb2^{-1}(c_2 ^ k) <=> c_1 = c_2` is identical for all 16 candidates and non-selective; the signal at `R=2, 4` (`strict_rank1 = 20/20`, `tied_rank1 = 0/20`) comes solely from non-uniform `DDT[1][dx]` log-likelihood weighting on nonzero `dx`.

### 3. Algebraic, impossible-differential, slide, and mode checks

- **Local subspaces, separable invariants, and 79 4-lane constants (`Attack 2`)**: Verified `0/65` local `GF(2)` subspaces of `GF(2)^4` closed under `MixX` scalars, `0/510` separable column nonlinear invariants preserved, and `79/79` distinct full 256-bit 4-lane constants (`40` KS + `37` Data + `2` Tweak-Whiten).
- **Impossible differentials & dual ZCLA (`Attack 3`)**: Verified exact forward `_shift_perm()` on all 64 basis nibbles AND explicitly verified via `16 x 16` `GF(2)` matrix transposition (`verify_gf2_transpose_nibble_duality()`) that `(M_H^T)^{-1} = M_H^T` has nibble branch number `B_{GF(16)}(H^T) = 5`, validating identical truncated miss-in-the-middle bounds for ID and ZCLA: max `R=6` (`1-nibble -> 1-nibble`), `R=5` (`1-column <-> 1-nibble`), `R=4` (`1-lane <-> 1-nibble`).
- **Slide & primitive degree-256 tweak period (`Attack 4`)**: Verified `38/38` unique nonzero 2-round deltas across all 40 4-lane KS constants, `rank(L^2 - I) = 256/256`, and maximal `GF(2)` tweak period `2^256 - 1` (checked against all 11 prime factors of `2^256 - 1` in `verify_core.py`).
- **Mode probes (`Sim 5` & `Sim 6`)**: `0` anomalies across `Wide-256` and `SIV-256` / streaming behavioral probes; formal unified ITBC/IC proofs are in [MODE_PROOFS.md](MODE_PROOFS.md).

## Reproducing the results

```powershell
# Verify internal mathematical consistency of the red-team harness
python redteam_cryptanalysis.py --self-test

# Run the complete Python + Rust red-team suite (~4.5 minutes)
python redteam_cryptanalysis.py

# Run only the fast native Rust offensive simulations (~6 seconds)
Set-Location aether256-rs
cargo run --release --bin redteam_audit
```
