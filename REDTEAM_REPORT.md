# Aether-256 v0.5 red-team cryptanalysis and mode-breaking report

This report documents the offensive red-team cryptanalysis and mode-breaking suite executed directly against the frozen **Aether-256 v0.5** specification (`256`-bit block, `256`-bit key, `256`-bit tweak, `36` rounds), `Aether-SIV-256` (one-shot and streaming AEAD), and `Aether-Wide-256` (length-preserving unauthenticated wide-block cipher). Formal game-hopping mode reductions in the Ideal Tweakable Block Cipher (ITBC) and Ideal Cipher (IC) models are documented separately in [MODE_PROOFS.md](MODE_PROOFS.md).

> [!IMPORTANT]
> **Scope and honesty notice:** This suite was authored and executed internally to stress-test our own cipher, surface reduced-round attack frontiers, and provide reproducible analysis tools for external cryptanalysts. Reduced-round gaps to `R=36` are **empirical observations within the tested attack models**, not proven cryptographic security margins. Neither self-red-teaming nor idealized-primitive mode reductions replace independent third-party cryptanalysis.

## Executive scorecard

Both `python redteam_cryptanalysis.py --self-test` and the full run (`redteam_cryptanalysis.py` + native Rust `redteam_audit`) completed with `HARNESS_STATUS: OK`, `FULL_ROUND_36_AND_MODES: NO_BREAK_OBSERVED_IN_SCOPE`, and `OVERALL_FINDING: REDUCED_ROUND_BREAK_CONFIRMED` (elapsed `277.89s`).

Rather than unit-test `PASS`/`FAIL` badges, each cryptanalytic pillar reports a scientific finding status (`REDUCED_ROUND_BREAK_CONFIRMED`, `NO_BREAK_OBSERVED_IN_SCOPE`, `ATTACK_FOUND`, or `HARNESS_ERROR`).

| Pillar | Attack model and tested scope | Observed break reach / exact result | Status |
| --- | --- | --- | --- |
| Attack 1: Coupled TK2 MILP | Local `4W+R` (`R=4..6`), exact `4W` whitening (`OPT=25`), whitening-free disjoint windows `W=0` (`R=4, 6`), and key-budgeted `W=0` `R=6` `data_only` Pareto frontier | Sound zero-double-counting `4W+36R` combined S-box lower bound: **`>= 235` S-boxes** (`6 x 35 + 25` from `W=0` `R=6`; `9 x 14 + 25 = 151` from `W=0` `R=4` OPT). Local `4W+R` `data_only`: `R=4` OPT `n_data=4` (`n_key=101` incumbent), `R=6` `inc=18` (`dual_lb=3`, `n_key=307` incumbent) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 2: Local subspaces and separable invariants | Exhaustive over all `65` nontrivial local `GF(2)` subspaces of `GF(2)^4` and all `510` separable column invariants `G(x) = g(x0)^g(x1)^g(x2)^g(x3)` across all `65,536` `MixX` columns + all `40` key-schedule RCs | `0/65` local `GF(2)^4` subspaces closed under `MixX` scalars; `0/510` separable invariants preserved (`max|bias| = 0.166748`); global diagonal `U = {(a,a,a,a)}` IS preserved by constant-free `MixX` (broken by asymmetric RKs/RCs). All `40/40` RCs distinct, `GF(2)` rank `16/16` | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 3: Truncated impossible differentials & dual ZCLA | Exhaustive miss-in-the-middle search (`R=3..8`, both parities, verified forward `ShiftY`/`ShiftZ`) over `1-nibble`, `1-column`, and `1-lane` patterns (identical for dual ZCLA via `H^T = H`) | Longest found within this truncated model: **`R=6`** (`1-nibble -> 1-nibble`, `4,096` pairs; `0` at `R=7..8`), **`R=5`** (`1-column <-> 1-nibble`), **`R=4`** (`1-lane <-> 1-nibble`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 4: 2-round slide and 40-RC self-similarity | All `40` actual key-schedule RCs (`38` two-round deltas `RC[r]^RC[r+2]`), `GF(2)` rank of `(L^2 - I)`, `RK[r]^RK[r+2]` across 256 keys | `0` zero RC deltas, `38/38` unique; `rank(L^2 - I) = 256/256` (`ker = 0`, rules out fixed tweaks `L^2(T) = T`); RK 2-round HD mean `127.968` bits (`min = 99`) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 5 / Sim 1: Boomerang quartets | `65,536` real quartets/round with DDT-optimal differentials (`R=2..10, 36`) | Breaks **`R=2..4`** (`full_ret = 3,074..5,898`, `max|z| = 256..39.80`), collapses at `R=5` (`full_ret = 0`, `max|z| = 3.38`; `R=36`: `max|z| = 4.30`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 2: 4-bit differential last-round recovery | Chosen-plaintext recovery of 4 bits (1 nibble) of `RK[R]` via fixed `DDT[1][dx]` log-likelihood (`20` keys x `4,096` pairs, `R=2..6`) | `R=2`: `strict_rank1 = 20/20` (`tied = 0/20`); `R=3`: `0/20` (`mean_rank = 15.35/16`, anti-correlates with fixed `DDT[1]` template); `R=4`: `strict_rank1 = 20/20`; `R=5..6`: random (`mean_rank = 8.20 / 8.00`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 2b: Full 256-bit master-key recovery (`R=5`) | 4-round integral balance + partial R5 nibble decryption (`128` CPs/key = `8` Lambda-sets) + exact bijective key-schedule inversion (`R=5, 6`, `20` random keys) | **Breaks `R=5` completely**: recovers **`20/20`** exact 256-bit master keys (`64.00/64` unique nibbles, zero ties). Total collapse at **`R=6`** (`0/20`, `0.00/64` surviving nibbles) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 3: 4-mode TK2 cancellation (known-key-diff) | Mode A (`R0`), Mode B (`R1`), Mode C (simultaneous `R0+R1` via exact `256x256` `GF(2)` solve), Mode D (backward-inverted 1-nibble `dRK_0` + simultaneous `R0+R1` -> verified `0/64` R0 nibbles, `2/64` R1 nibbles) | Modes A/B/C break **`R=2`** (`max|z| = 64.69 / 9.39 / 128.00`, collapse at `R=3`). **Mode D doubles TK2 reach to `R=4`** (`R=2: 128.00`, `R=3: 128.00`, `R=4: 65.09`), collapsing cleanly at **`R=5`** (`2.84`; `R=36`: `2.45`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 4: Higher-order integrals | Orders `d = 4, 8, 12, 16` (up to full 4-nibble column = `65,536` plaintexts, `R=1..8`) | Balanced (`64/64` zero nibbles) through **`R=4`**, collapses to noise at **`R=5`** (`6..10/64`) | `REDUCED_ROUND_BREAK_CONFIRMED` |
| Attack 5 / Sim 5: `Aether-Wide-256` behavioral probes | `16,384` differential encrypt/decrypt queries, tweak-length ambiguity (`len=32..512`, `tlen=0..32`), `1,024` x 4 KiB sector splices | Diff enc/dec `max|z| <= 3.20`, cross-pass `z = 0.28`, `0` tweak collisions (`min_hd = 0.4414`), `0` preserved 32-byte blocks. Formal STPRP reduction in [MODE_PROOFS.md](MODE_PROOFS.md) | `NO_BREAK_OBSERVED_IN_SCOPE` |
| Attack 5 / Sim 6: `Aether-SIV-256` & streaming probes | TDM tree splits, `0x80` shifts, internal leaf-digest substitution, `16,384` Gray-code 1-bit nonce-misuse pairs, `16,384` alternative-key decryption probes, `1,024` stream confusion probes | `0` tree/substitution collisions, `0/16,384` nonce-misuse collisions (`ct_xor_hd = 0.50001`), `0/16,384` alt-key accepts, `0/1,024` stream confusion accepts. Formal MRAE/CMT-4/OAE2 reductions in [MODE_PROOFS.md](MODE_PROOFS.md) | `NO_BREAK_OBSERVED_IN_SCOPE` |

## Detailed technical findings and methodological discipline

### 1. Airtight TK2 MILP bounds without whitening double-counting

Earlier drafts extrapolated the local `4W + 6R` combined MILP bound by multiplying by 6, which erroneously counted the 4 initial key-schedule whitening rounds 24 times instead of 4. In `v0.9.5`, Attack 1 separates the models cleanly:

1. **Exact 4-round whitening minimum (`4W`)**: `OPT = 25` active S-boxes (`0.54s`, `SK R=4` with `Shift_1..Shift_4`).
2. **Whitening-free internal windows (`W=0`, `dKS_0 != 0`)**: Each `R`-round window counts `R` data S-box layers and `R - 1` body key-schedule S-box layers (`ks[0..R-2] -> ks[R-1]`), leaving the cross-window step uncounted so disjoint windows share **zero** S-boxes and **zero** whitening rounds:
   - `W=0, R=4 (combined)`: **`OPT = 14`** S-boxes (`n_data = 5`, `n_key = 9`, `5.16s`) -> `9 x 14 + 25 = 151` S-boxes over `4W + 36R`.
   - `W=0, R=6 (combined)`: **`dual_lb = 35`** (`incumbent = 56`, `n_data = 12`, `n_key = 44`, `40.01s`) -> **`6 x 35 + 25 = 235` S-boxes** over `4W + 36R`.
3. **Local `4W + R` and key-budgeted `data_only` Pareto frontier**:
   - In local `data_only` runs (`R=4` OPT `n_data=4` with incumbent `n_key=101`; `R=6` incumbent `n_data=18`, `dual_lb=3`, incumbent `n_key=307`), `n_key` belongs only to one feasible incumbent and is **not** a lower bound over all solutions. Nominal DDT trail weights are not used to claim key-pair non-existence because deterministic key-schedule rounds are not independent.
   - Under explicit key-schedule budgets on `W=0, R=6` (`20s` solver limit per budget), HiGHS yields `inc_data = 33, dual_lb = 3` at `n_key <= 48` and `inc_data = 241, dual_lb = 3` at `n_key <= 96` (`n_key <= 32` and `<= 64` reached time limit without an incumbent).
4. **Concrete-trail MILP soundness self-test**: `redteam_cryptanalysis.py --self-test` traces a live Mode-D differential pair in `aether256.py` and asserts that 100% of both `W=0` and `4W+R` MILP constraints are satisfied by the real cipher trail.

### 2. Two concrete reduced-round attack upgrades (`R=5` full 256-bit key recovery and `R=4` TK2 cancellation)

- **Full 256-bit master-key recovery on 5-round Aether-256 (`Sim 2b`)**: Because 1 active input nibble remains balanced (`XOR = 0`) across all 64 nibbles entering Round 4's S-box, guessing each of the 64 nibbles of `RK[5] ^ mask_inj(T[5])` independently across `8` Lambda-sets (`128` chosen plaintexts) uniquely identifies all `64/64` nibbles of `RK[5]`. Inverting the bijective key schedule backward 9 steps (`5` round steps + `4` whitening steps) recovers the **exact 256-bit master key `K` on `20/20` random keys** with zero ties. The exact same attack collapses to `0/20` keys (`0.00/64` surviving nibbles) at **`R=6`**.
- **Clarification of `Sim 2` (4-bit differential recovery)**: Because `S_nb2` is a bijection, `S_nb2^{-1}(c_1 ^ k) = S_nb2^{-1}(c_2 ^ k) <=> c_1 = c_2` holds identically for all 16 candidates `k` and is **not** key-selective. The 4-bit signal at `R=2` and `R=4` (`strict_rank1 = 20/20`, `tied_rank1 = 0/20`) comes solely from the non-uniform `DDT[1][dx]` log-likelihood weighting on nonzero `dx`, which also explains why `R=3` anti-correlates (`mean_rank = 15.35/16`) when the fixed `DDT[1]` template diverges from the true 3-round last-round difference distribution.
- **Backward-inverted sparse-`dRK_0` + simultaneous `R0+R1` TK2 cancellation (`Sim 3` Mode D)**: Using the proven `256/256` rank of `dT -> (P(dT), P(L(dT)))`, Mode C cancels lanes 0 and 1 in Rounds 0 and 1 simultaneously for a 1-bit `dK` (strengthening `R=2` to `max|z| = 128.00`, still collapsing at `R=3`). Mode D goes further by exploiting key-schedule bijectivity: it chooses a 1-nibble `dRK_0` in lane 0, inverts the 4 whitening rounds to obtain real master keys `(K_1, K_2)`, and solves for `dT*`, achieving **`0/64` active nibbles in Round 0 across all 4 lanes** and **`2/64` active nibbles in Round 1** (lanes 2 and 3). This doubles empirical TK2 reach to **`R=4`** (`R=2: 128.00`, `R=3: 128.00`, `R=4: 65.09`) before collapsing cleanly at **`R=5`** (`2.84`; `R=36`: `2.45`). All four TK2 modes are known-key-difference stress tests, not unknown-key attacks.

### 3. Exact boundaries of algebraic, impossible-differential, slide, and mode checks

- **Local subspaces & separable invariants (`Attack 2`)**: Exhaustively verified `0/65` local `GF(2)` subspaces of `GF(2)^4` closed under `MixX` scalars and `0/510` separable column nonlinear invariants `G(x) = g(x0)^g(x1)^g(x2)^g(x3)`. Global cross-nibble subspaces (such as the diagonal subspace `U = {(a, a, a, a)}` preserved by `MixX` because every row of `H` sums to `1`, and by the constant-free SPN) lie outside this local scan and are broken in Aether-256 by asymmetric round keys and round constants.
- **Impossible differentials & dual ZCLA (`Attack 3`)**: Fixed `_shift_perm()` to the exact forward direction `(y + x) & 3` / `(z + x) & 3` (verified on all 64 basis nibbles against `aether256.shift_y`/`shift_z`). Because `H^T = H = H^{-1}` and `ShiftY`/`ShiftZ` are orthogonal permutations, the identical truncated miss-in-the-middle bounds hold for both Impossible Differentials and Zero-Correlation Linear Approximations: max `R=6` (`1-nibble -> 1-nibble`), `R=5` (`1-column <-> 1-nibble`), `R=4` (`1-lane <-> 1-nibble`). These are bounds within this truncated model, not general upper bounds on all ID/ZCLA attacks.
- **All 40 key-schedule constants & slide check (`Attack 4`)**: Verified all `40/40` actual key-schedule constants (4 whitening + 36 rounds) are distinct with `GF(2)` rank `16/16` (16-bit LFSR span) and `38/38` unique nonzero 2-round deltas. `ker(L^2 - I) = {0}` rules out nontrivial fixed tweaks satisfying `L^2(T) = T`, and does not by itself exclude related-tweak self-similarity across distinct initial tweaks.
- **Mode probes (`Sim 5` & `Sim 6`)**: `Sim 5` performs differential encrypt/decrypt behavioral probing (not a full adaptive STPRP adversary) and `Sim 6` performs alternative-key decryption acceptance testing (not a targeted CMT-4 collision search). Formal ITBC/IC game-hopping reductions for MRAE, INT-CTXT, CMT-4, streaming OAE2, and Wide-256 STPRP are provided in [MODE_PROOFS.md](MODE_PROOFS.md).

## Reproducing the results

```powershell
# Verify internal mathematical consistency of the red-team harness (shifts, GF(2) solver, KS inversion, MILP trails)
python redteam_cryptanalysis.py --self-test

# Run the complete Python + Rust red-team suite (~4.5 minutes)
python redteam_cryptanalysis.py

# Run only the fast native Rust offensive simulations (~6 seconds)
Set-Location aether256-rs
cargo run --release --bin redteam_audit
```
