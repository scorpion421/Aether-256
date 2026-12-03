# Aether-256 v0.5 red-team cryptanalysis and mode-breaking report

This report documents the offensive red-team cryptanalysis and mode-breaking audit executed directly against the frozen **Aether-256 v0.5** specification (`256`-bit block, `256`-bit key, `256`-bit tweak, `36` rounds), `Aether-SIV-256` (one-shot and streaming AEAD), and `Aether-Wide-256` (length-preserving unauthenticated wide-block cipher).

> [!IMPORTANT]
> **Scope and honesty notice:** This suite was authored and executed internally to stress-test our own cipher, uncover blind spots early, and prepare reproducible audit artifacts for external reviewers. Self-executed red-teaming does **not** replace independent third-party cryptanalysis or formal mode security proofs.

## Executive scorecard

All 5 offensive pillars (`redteam_cryptanalysis.py` + native Rust `redteam_audit.rs`) completed with `OVERALL: PASS` (`exit 0`, elapsed `188.02s`).

| Pillar | Attack target and scope | Measured break boundary / result | Margin to `R=36` |
| --- | --- | --- | --- |
| Attack 1: TK2 (`dK + dT`) MILP | Coupled `RK-RT (data_only)` and `RK-RT (combined)` via HiGHS (`R=4, 5, 6`) | `data_only`: `R=4` OPT `n_data=4` costs `n_key=101` (`2^-202`); `R=6` inc `n_data=17` costs `n_key=296` (`2^-592`, impossible in `2^256`). `combined`: `R=4` OPT `72`, `R=6` `dual_lb=86` | `combined`: `>= 516` S-boxes (`wt >= 1,032` bits over 36 rounds) |
| Attack 2: Invariant subspaces and nonlinear invariants | Exhaustive scan over all `65` nontrivial `GF(16)` subspaces (`dim 1..3`) and all `510` nonlinear invariants of `S_nb2` against all `65,536` `MixX` columns | `S_nb2` alone has `5` `dim-2` coset transitions (`0` at `dim-3`), but `MixX` preserves **`0/65`** subspaces and **`0/510`** nonlinear invariants (`max|bias| = 0.166748`) | `0` surviving subspace or nonlinear invariants |
| Attack 3: Truncated impossible differentials | Exhaustive miss-in-the-middle search over all `64 x 64` 1-nibble pairs (`R=3..8`, even and odd start parities) | Longest truncated impossible differential: **`R=6`** (`4,096` pairs); **`0`** pairs at `R=7` and `R=8` | **30 rounds** margin to `R=36` |
| Attack 4: 2-round slide and self-similarity | `RC[r] ^ RC[r+2]`, `GF(2)` rank of `(L^2 - I)` for v0.5 tweak schedule, `RK[r] ^ RK[r+2]` across 256 keys | `0` zero RC deltas, `34/34` unique, `rank(L^2 - I) = 256/256` (`ker = 0`), RK 2-round HD mean `127.968` bits (`min = 99`) | No 2-round slide subspace exists |
| Attack 5 / Sim 1: Boomerang quartets | `65,536` real quartets/round with DDT-optimal differentials (`R=2..10, 36`) | Breaks `R=2..4` (`full_ret = 3,044..5,867`, `max|z| = 256..42.50`), collapses sharply at **`R=5`** (`full_ret = 0`, `max|z| = 2.70`; `R=36`: `max|z| <= 3.09`) | **31 rounds** empirical margin |
| Attack 5 / Sim 2: Last-round key recovery | Chosen-plaintext attacker (`20` random keys x `4,096` pairs, `R=2..6`) | Recovers `20/20` real subkeys on `R=2..4` (`true_zero_dx = 0/81,920` impossible `dx=0` filter after 3-round full-cube diffusion), collapses to random rank at **`R=5`** (`3/20`, rank `8.20/16` vs random `8.50`) | **31 rounds** empirical margin |
| Attack 5 / Sim 3: Active TK2 lane cancellation | Explicit `dT` canceling `dRK_0` or `dRK_1` in injected lanes 0 and 1 (`16,384` blocks/round) | Detectable at `R=2` (`max|z| = 65.31` / `8.77`), collapses at **`R=3`** (`max|z| <= 2.81`; `R=36`: `<= 3.44`) | **33 rounds** empirical margin |
| Attack 5 / Sim 4: Higher-order integrals | Orders `d = 4, 8, 12, 16` (full 4-nibble column = `65,536` plaintexts, `R=1..8`) | Balanced (`64/64` zero nibbles) through `R=4`, collapses to random noise at **`R=5`** (`6..10/64`) | **31 rounds** empirical margin |
| Attack 5 / Sim 5: `Aether-Wide-256` STPRP CCA | `16,384` adaptive CCA queries (head/tail flips, decryption, cross-pass correlation), tweak-length ambiguity (`len=32..512`, `tlen=0..32`), `1,024` x 4 KiB sector splices | CCA `max|z| <= 3.20`, cross-pass `z = 0.28`, `0` tweak collisions (`min_hd = 0.4414`), `0` preserved 32-byte blocks under splicing/swap | No mode break observed |
| Attack 5 / Sim 6: `Aether-SIV-256` and streaming | TDM tree splits, `0x80` shifts, internal leaf-digest substitution, `16,384` Gray-code 1-bit nonce-misuse pairs, `16,384` foreign keys (CMT-4), `1,024` stream confusion probes | `0` tree/substitution collisions, `0/16,384` nonce-misuse collisions (`ct_xor_hd = 0.50001`), `0/16,384` key-commitment accepts, `0/1,024` stream confusion accepts | No mode break observed |

## Key technical observations for external cryptanalysts

### 1. Why TK2 `data_only` yields `n_data = 4` at `R=4` without breaking the cipher

In the `RK-RT (data_only)` MILP objective, the solver minimizes active data-path S-boxes while paying zero objective penalty for active S-boxes in the key schedule. Because Aether-256 uses a **nonlinear 3D SPN key schedule** (unlike linear TWEAKEY designs such as SKINNY or Deoxys), canceling a 1-nibble or small difference against the linear tweak schedule in rounds 1 to 2 forces **`n_key = 101` active key-schedule S-boxes** at `R=4` (`2^-202` probability) and **`n_key = 296`** at `R=6` (`2^-592` probability). No pair of 256-bit keys can satisfy a `2^-592` differential constraint. Under the realistic `combined` objective (`n_data + n_key`), HiGHS proves `OPT = 72` at `R=4` and `dual_lb = 86` at `R=6` (`>= 516` S-boxes / `>= 1,032` bits across 36 rounds).

### 2. Sharp 4-round diffusion wall confirmed by live key recovery

Three independent reduced-round attacks (real boomerang quartets, higher-order integrals up to degree `d=16`, and real chosen-plaintext last-round key recovery) all break `R=2..4` reliably and collapse abruptly at `R=5`. Notably, the last-round key recovery attack successfully extracts `20/20` secret subkeys on `R=2` and `R=4` at rank `1/16` by exploiting the impossible `dx=0` input difference after 3-round full-cube diffusion (`true_zero_dx = 0/81,920`), confirming that the attack implementation itself is sharp rather than a vacuous sanity test.

### 3. Transparent observation on `ROUND_CONSTANTS` rank

All `36` round constants in `ROUND_CONSTANTS[0..36]` are pairwise distinct (`36/36`), and all `34` two-round deltas `RC[r] ^ RC[r+2]` are nonzero and unique (`34/34`). Because the four bit-planes of each round constant are clocked consecutively from a single 16-bit LFSR, the 36 constants span a `GF(2)` subspace of exact rank **`16/16`**. Since `MixX` preserves `0/65` nontrivial `GF(16)` subspaces and `0/510` nonlinear invariants and the round constants are injected inside the nonlinear key schedule, no invariant subspace survives; we document this rank property transparently for external algebraic analysis.

## Reproducing the results

```powershell
# Run the full Python + Rust red-team suite (MILP + exhaustive algebraic scans + Rust simulations)
python redteam_cryptanalysis.py

# Run only the fast native Rust offensive simulations (~4 seconds)
Set-Location aether256-rs
cargo run --release --bin redteam_audit
```
