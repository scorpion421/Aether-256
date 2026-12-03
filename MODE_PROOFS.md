# Formal security reductions for Aether-SIV-256 and Aether-Wide-256 (ITBC model)

This document presents concrete game-hopping security reductions for `Aether-SIV-256` (one-shot and streaming AEAD) and `Aether-Wide-256` (length-preserving wide-block encryption) in the **Ideal Tweakable Block Cipher (ITBC)** and **Ideal Cipher (IC)** models. Every encoding, subkey derivation, padding rule, and domain-separation constant matches the `Aether-256 v1.0.0` reference implementations in `aether256-rs/src/siv.rs`, `aether256-rs/src/wide.rs`, and `aether256.py`.

> [!IMPORTANT]
> **Scope and peer-review notice:** All theorems below are idealized-primitive reductions conditioned on modeling the underlying `256`-bit tweakable block cipher `E` as an independent uniformly random permutation family (ITBC / IC model). They do **not** prove the security of the concrete 36-round `Aether-256 v1.0.0` block cipher itself, and they have **not** yet undergone independent external referee verification.

## 1. Notation and idealized primitive models

Let `n = 256` bits (`32` bytes) and `N = 2^256`.

- **Tweakable block cipher (`E`)**: `E : {0,1}^n x {0,1}^n x {0,1}^n -> {0,1}^n`, written `E_K^T(X)` for key `K`, tweak `T`, and block `X`, with inverse `D_K^T(Y)`.
- **ITBC model (single/secret key)**: For a uniformly random secret key `K`, the family `{E_K^T}_{T in {0,1}^n}` is replaced by independent uniformly random permutations `{pi^T}_{T in {0,1}^n}` over `{0,1}^n`, incurring distinguishing advantage `Adv_E^{TPRP}(A)` (or `Adv_E^{STPRP}(A)` when decryption queries are allowed).
- **Ideal Cipher (IC) model (multi-key / key-commitment)**: For every `(K, T) in {0,1}^n x {0,1}^n`, `E_K^T` is an independent uniformly random permutation over `{0,1}^n` accessible to the adversary in both forward and inverse directions for arbitrary chosen `(K, T)` pairs up to `q_ic` queries.
- **Tweakable Davies-Meyer compression (`DM`)**: For key `K` and 64-byte input `(L, R) in {0,1}^n x {0,1}^n`, define:
  `DM_K(L, R) = E_K^L(R) XOR R`.
- **Standard security notions**:
  - **MRAE** (Rogaway-Shrimpton nonce-misuse-resistant AEAD): indistinguishability of `(Enc, Dec)` from `(rand, bottom)` under arbitrary nonce reuse, forbidding only trivial repeats of `(N, AD, M)` and replay of valid `(N, AD, C, Tag)`.
  - **INT-CTXT**: infeasibility of forging a fresh valid `(N, AD, C, Tag)` not produced by `Enc`.
  - **CMT-4** (Bellare-Hoang multi-input key commitment): infeasibility of finding `(K, N, AD, M) != (K', N', AD', M')` such that `Enc_K(N, AD, M) = Enc_{K'}(N', AD', M')` (in particular, matching authentication tags `Tag = Tag'`).
  - **OAE2 / Online streaming AEAD**: prefix-preserving chunkwise confidentiality plus integrity against chunk reordering, splicing, cross-stream confusion, and stream truncation (enforced by mandatory `finish()`).
  - **STPRP** (Strong Tweakable Pseudorandom Permutation on variable-length domains `len >= 32` bytes): indistinguishability of `(Enc, Dec)` from a family of length-preserving independent random permutations `{Pi^{T, len}}` under adaptive chosen-plaintext and chosen-ciphertext queries of mixed lengths `len >= 32`.

## 2. Domain-separation matrix and subkey independence

Given a master key `K in {0,1}^n` and a 16-bit domain identifier `d in {1, ..., 12}`, `derive_subkey_raw(K, d)` computes:

- `T_d = le16(d) || 0^{240}`
- `C_d = le16(0xA500 | d) || 0^{240}`
- `K_d = DM_K(T_d, C_d) = E_K^{T_d}(C_d) XOR C_d`

| Mode | Subkey role | `dom_id` (`d`) | Tweak `T_d` (first 2 bytes LE) | Constant `C_d` (first 2 bytes LE) |
| --- | --- | ---: | --- | --- |
| `Aether-SIV-256` | TDM leaf compression (`K_leaf`) | `1` | `01 00` | `01 a5` |
| `Aether-SIV-256` | TDM internal node compression (`K_node`) | `2` | `02 00` | `02 a5` |
| `Aether-SIV-256` | Nonce-bound root finalization (`K_root`) | `3` | `03 00` | `03 a5` |
| `Aether-SIV-256` | CTR encryption (`K_enc`) | `4` | `04 00` | `04 a5` |
| `Aether-SIV-256` | Length-bound final compression (`K_final`) | `5` | `05 00` | `05 a5` |
| `Aether-SIV-256` Streaming | Stream master subkey (`K_stream`) | `6` | `06 00` | `06 a5` |
| `Aether-Wide-256` | TDM leaf compression (`K_w_leaf`) | `7` | `07 00` | `07 a5` |
| `Aether-Wide-256` | TDM internal node compression (`K_w_node`) | `8` | `08 00` | `08 a5` |
| `Aether-Wide-256` | Metadata final compression (`K_w_final`) | `9` | `09 00` | `09 a5` |
| `Aether-Wide-256` | Tweak-bound root finalization (`K_w_root`) | `10` | `0a 00` | `0a a5` |
| `Aether-Wide-256` | Middle tweakable block cipher (`K_w_mid`) | `11` | `0b 00` | `0b a5` |
| `Aether-Wide-256` | Parallel XCTR tail cipher (`K_w_ctr`) | `12` | `0c 00` | `0c a5` |

### Lemma 1 (Subkey independence and multi-key collision bound)

1. **Single-key ITBC independence and key-distinctness**: For a uniform secret key `K`, because all `12` tweaks `T_1, ..., T_12` are pairwise distinct, the `12` derived subkeys `K_1, ..., K_12` are independent uniformly random 256-bit strings in the ITBC model.
   - Pairwise collision among derived subkeys: `C(12, 2) / 2^256 = 66 / 2^256` across all 12 subkeys (`C(5, 2) / 2^256 = 10 / 2^256` for `Aether-SIV-256` subkeys `K_1..K_5`, and `C(6, 2) / 2^256 = 15 / 2^256` for `Aether-Wide-256` subkeys `K_7..K_12`).
   - Collision between any derived subkey and the master key `K` (`K_d = K`): `12 / 2^256` across all 12 subkeys (`5 / 2^256` for `K_1..K_5`, `6 / 2^256` for `K_7..K_12`).
   - Combining both events yields total key-distinctness failure probability `Pr[Bad_Key] <= 78 / 2^256` across all `13` keys `{K, K_1..K_12}` (`<= 15 / 2^256` for `Aether-SIV-256` `{K, K_1..K_5}`, and `<= 21 / 2^256` for `Aether-Wide-256` `{K, K_7..K_12}`).
2. **Ideal-Cipher multi-key collision resistance**: For any adversary making at most `q_total` queries to `(E, D)` in the IC model (including any verification evaluations), the probability of finding `(K, d) != (K', d')` (including across one-shot `K` vs streaming `K_stream = DM_K(T_6, C_6)`) such that `DM_K(T_d, C_d) = DM_{K'}(T_{d'}, C_{d'})` is at most:
   `Pr[SubkeyColl] <= q_total * (q_total + 1) / (2 * (2^256 - q_total))` (standard Black-Rogaway-Shrimpton Davies-Meyer collision bound in the IC model).

## 3. Tweakable Davies-Meyer binary tree hash (`TDM-Tree`)

Both `Aether-SIV-256` and `Aether-Wide-256` hash a byte stream `X` with auxiliary length/metadata block `M_len` and a 32-byte outer tweak `W_blk` (zero-padded nonce or wide tweak) via four independent subkeys `(K_L, K_N, K_F, K_R)`:

1. **Logical `10*` padding**: Pad `X` to `X_pad = X || 0x80 || 0x00^p` where `p = 63 - (|X| mod 64)`, yielding `m = floor(|X| / 64) + 1 >= 1` 64-byte leaves `(L_0, R_0), ..., (L_{m-1}, R_{m-1})`.
2. **Leaf layer**: Compute `h_i^{(0)} = DM_{K_L}(L_i, R_i)` for `i = 0, ..., m - 1`.
3. **Binary ping-pong tree reduction**: While level width `w > 1`, pair adjacent nodes `(h_{2j}, h_{2j+1})` into `DM_{K_N}(h_{2j}, h_{2j+1})`, promoting an unpaired final odd node unchanged to the next level, until a single 32-byte root `R_tree` remains.
4. **Length/metadata binding**: `H_final = DM_{K_F}(R_tree, M_len)`, where:
   - In `Aether-SIV-256`: `X = AD || PT`, `M_len = le64(|AD|) || le64(|PT|) || le64(|N|) || 0^{64}`, `W_blk = N || 0^{32 - |N|}`.
   - In `Aether-Wide-256`: `X = Tail`, `M_len = le64(|Tail|) || le64(|T|) || 0^{128}`, `W_blk = T || 0^{32 - |T|}`.
5. **Outer tweak/nonce finalization**: `Tag_or_Mask = DM_{K_R}(W_blk, H_final)`.

### Lemma 2 (Fixed-topology injectivity and collision resistance of `TDM-Tree`)

Suppose two distinct mode inputs `(X, M_len, W_blk) != (X', M'_len, W'_blk)` are hashed under independent subkeys `(K_L, K_N, K_F, K_R)`.

- **Case A (`W_blk != W'_blk` or `M_len != M'_len`)**: Either `W_blk != W'_blk` directly separates the outer call `DM_{K_R}`, or `M_len != M'_len` separates the input to `DM_{K_F}`. In `Aether-SIV-256`, `M_len` encodes `(|AD|, |PT|, |N|)`, which uniquely determines: (i) the split boundary between `AD` and `PT`, (ii) the exact byte length `|N|` separating `N = ""` from `N = 0x00`, and (iii) the exact leaf count `m = floor((|AD| + |PT|) / 64) + 1`. In `Aether-Wide-256`, `M_len` encodes `(|Tail|, |T|)`, uniquely determining `|T|` (separating `T = ""` from `T = 0x00`), `|Tail|` (separating `|Tail| = 0` from any `|Tail| > 0`), and leaf count `m = floor(|Tail| / 64) + 1`.
- **Case B (`W_blk = W'_blk` and `M_len = M'_len`, hence `X != X'` with `|X| = |X'|`)**: Because `m` is uniquely fixed by `M_len`, both trees have the **exact same leaf count `m`, tree height, and odd-node promotion topology** at every level. Because `10*` padding is injective on equal-length strings, the leaf vectors differ at some index `i`. Walking from leaf `i` to the root `R_tree`, there must exist a first compression call (either a leaf call under `K_L` or an internal node call under `K_N`) where distinct 64-byte inputs produce an identical 32-byte digest.

Because `K_L, K_N, K_F, K_R` are pairwise distinct (Lemma 1), leaf digests cannot collide with internal nodes, length blocks, or outer tags across domains. In the ITBC model (or IC model with `sigma_H` total compression evaluations), the probability of ANY collision in `TDM-Tree` is bounded by:

`Pr[TreeColl] <= sigma_H * (sigma_H + 1) / (2 * (2^256 - sigma_H))` (for `sigma_H << 2^128`, `<= sigma_H^2 / (2 * 2^256)`).

### Lemma 3 (`epsilon`-AXU property of `TDM-Tree` in the ITBC model)

For any two distinct inputs `I != I'` of byte lengths at most `L_max` (with at most `m_max = floor(L_max / 64) + 1` leaves and at most `2 * m_max` internal+leaf compressions per input) and any fixed `Delta in {0,1}^256`:

`Pr[TDM-Tree(I) XOR TDM-Tree(I') = Delta] <= (2 * m_max + 2) / (2^256 - 1)`.

**Proof sketch**:
1. Let `E_inner` be the event that `(W_blk, H_final) = (W'_blk, H'_final)`. If `W_blk != W'_blk`, `Pr[E_inner] = 0`. Otherwise, by Lemma 2, `I != I'` forces at least one compression call among the `<= 2 * m_max + 1` steps in `(K_L, K_N, K_F)` to see distinct 64-byte inputs. At the highest such level, the probability that `DM(A, B) = DM(A', B')` is at most `1 / (2^256 - 1)` (if `A = A'`, `E^A(B) XOR E^A(B') = B XOR B'` holds with probability `1 / (2^256 - 1)`; if `A != A'`, independent permutations collide with probability `1 / 2^256`). By a union bound over the path from the differing leaf to `H_final`, `Pr[E_inner] <= (2 * m_max + 1) / (2^256 - 1)`.
2. Conditioned on `not E_inner`, the outer call `DM_{K_R}` receives two distinct inputs `(W_blk, H_final) != (W'_blk, H'_final)` under an independent uniform permutation family `E_{K_R}`:
   - If `W_blk != W'_blk`, `E_{K_R}^{W_blk}(H_final)` and `E_{K_R}^{W'_blk}(H'_final)` are independent uniform 256-bit strings, so their XOR equals `Delta XOR H_final XOR H'_final` with probability **exactly `1 / 2^256`**.
   - If `W_blk = W'_blk` and `H_final != H'_final`, `E_{K_R}^{W_blk}(H_final) XOR E_{K_R}^{W_blk}(H'_final)` is uniform over `{0,1}^256 \ {0}`, hitting `Delta XOR H_final XOR H'_final` with probability at most **`1 / (2^256 - 1)`** (and `0` when `Delta = H_final XOR H'_final`).
3. Summing both events yields `Pr[TDM-Tree(I) XOR TDM-Tree(I') = Delta] <= (2 * m_max + 2) / (2^256 - 1)`. QED.

## 4. Security reductions for `Aether-SIV-256`

### Theorem 1 (MRAE and INT-CTXT security of `Aether-SIV-256` in the ITBC model)

Let `A` be any MRAE adversary making `q_e` encryption queries and `q_d` decryption queries (`q = q_e + q_d`) totaling `sigma_H` TDM compression calls across both encryption and decryption queries and `sigma_C` CTR block calls. Replacing `E` with an ideal TBC family across the master key `K` (subkey derivation) and the `5` mode subkeys `K_1..K_5` incurs at most `6 * Adv_E^{TPRP}` via a standard 6-step hybrid argument. In the ITBC model:

`Adv_{Aether-SIV-256}^{MRAE}(A) <= (15 + (sigma_H^2 + sigma_C^2 + q^2 + q_e^2) / 2) / 2^256 + q_d / (2^256 - q_e)`.

**Game-hopping outline**:
- **Game 0 -> Game 1 (Subkey separation)**: By Lemma 1, replace `K_1..K_5` with five independent uniform 256-bit keys disjoint from `K` (`Pr[Bad_Key] <= 15 / 2^256`).
- **Game 1 -> Game 2 (TDM-Tree as a PRF)**: Conditioned on no inner collision in `(K_1, K_2, K_5)` across all `sigma_H` compressions from both `q_e` encryption and `q_d` decryption queries (probability `<= sigma_H^2 / (2 * 2^256)` by Lemma 2), every fresh triple `(N, AD, PT)` produces a distinct input `(N_pad, H_final)` to `DM_{K_3}`. For `K_3`, `DM_{K_3}(W, X) = pi_3^W(X) XOR X` is indistinguishable from a uniform random function `F(N, AD, PT)` up to the permutation-to-PRF switching bound `<= q^2 / (2 * 2^256)` across all `q = q_e + q_d` tag evaluations.
- **Game 2 -> Game 3 (Tag-keyed Tweakable CTR confidentiality)**: Each encryption query receives a uniform tag `V = F(N, AD, PT)`. Distinct encryption queries collide on `V` with probability at most `q_e^2 / (2 * 2^256)`. Conditioned on distinct `V_a != V_b`, CTR block `i` of query `a` computes `pi_4^{V_a XOR le256(i)}(V_a)` under independent key `K_4`. Even if `V_a XOR le256(i) = V_b XOR le256(j)` for some `(a, i) != (b, j)`, the plaintexts `V_a != V_b` are distinct inputs to the same permutation `pi_4^T`, incurring at most the PRP-to-PRF switching bound `<= sigma_C^2 / (2 * 2^256)` over all `sigma_C` keystream blocks. Thus all ciphertexts are indistinguishable from uniform random strings.
- **Game 3 -> Game 4 (INT-CTXT forgery rejection)**: For any decryption query `(N, AD, C, Tag)` not equal to a prior encryption output, decrypting `C` under `Tag` yields a candidate `PT'`. Either `(N, AD, PT')` is fresh (never queried to `F`), in which case `F(N, AD, PT') = Tag` occurs with probability `1 / 2^256` (or `<= 1 / (2^256 - q_e)`), or `(N, AD, PT')` equals a prior encryption input `(N_a, AD_a, PT_a)` with `Tag != Tag_a` (impossible to accept because `F(N_a, AD_a, PT_a) = Tag_a != Tag`). By a union bound over `q_d` decryption queries, forgery probability is at most `q_d / (2^256 - q_e)`. QED.

### Theorem 2 (CMT-4 key-commitment security of `Aether-SIV-256` in the Ideal Cipher model)

Let `A` be any adversary making at most `q_ic` forward/inverse queries to the Ideal Cipher `(E, D)` and outputting two distinct tuples `(K, N, AD, M) != (K', N', AD', M')`. Let `sigma_eval` denote the total number of Ideal-Cipher calls required by the CMT-4 verifier to evaluate `Enc_K(N, AD, M)` and `Enc_{K'}(N', AD', M')` on the two output tuples (`sigma_eval <= 2 * m_1 + 2 * m_2 + 6`, where `m_1, m_2` are the respective leaf counts), and let `q_total = q_ic + sigma_eval`. Then the probability that `Aether-SIV-256` produces equal tags `Tag = Tag'` is bounded by:

`Adv_{Aether-SIV-256}^{CMT-4}(A) <= 2 * q_total * (q_total + 1) / (2^256 - q_total)`.

**Proof sketch**:
1. Augment `A` with a wrapper `B` that executes `A` (`q_ic` IC queries) and then explicitly evaluates both `Enc_K(N, AD, M)` and `Enc_{K'}(N', AD', M')` (`<= sigma_eval` additional IC queries), making at most `q_total = q_ic + sigma_eval` total queries to `(E, D)`. This ensures every Davies-Meyer compression in the two output transcripts is explicitly queried to the IC oracle.
2. Suppose `(K, N, AD, M) != (K', N', AD', M')` yields `Tag = Tag'`.
3. If `K != K'`, then by Lemma 1(2) the derived root keys `K_3 = DM_K(T_3, C_3)` and `K'_3 = DM_{K'}(T_3, C_3)` collide with probability at most `q_total * (q_total + 1) / (2 * (2^256 - q_total))`. Conditioned on `K_3 != K'_3`, the final tag equations `DM_{K_3}(N_pad, H_final) = DM_{K'_3}(N'_pad, H'_final)` evaluate `DM` under **distinct keys** `K_3 != K'_3`, which is a standard Davies-Meyer collision in the IC model with probability at most `q_total * (q_total + 1) / (2 * (2^256 - q_total))`.
4. If `K = K'`, then `(N, AD, M) != (N', AD', M')`. By Lemma 2, every differing component (including `|N| != |N'|` via `len_block[16..24]` and `AD || M` split via `len_block[0..16]`) forces a Davies-Meyer collision in at least one of `(K_1, K_2, K_5, K_3)` under the IC model, with total collision probability bounded by `q_total * (q_total + 1) / (2 * (2^256 - q_total))`.
5. Summing the bad events gives the stated `O(q_total^2 / 2^256)` CMT-4 bound. QED.

### Theorem 3 (Online streaming AEAD security of `AetherSivStream*`)

`AetherSivStreamEncryptor` / `AetherSivStreamDecryptor` first derives `K_stream = DM_K(T_6, C_6)` (distinct from `K` and one-shot subkeys except with probability `<= 1 / 2^256` per pair by Lemma 1) and invokes `Aether-SIV-256_{K_stream}` on each chunk `i >= 0` with:

- `chunk_nonce_i = base_nonce_pad16 || le64(i) || le32(|base_nonce|) || le32(is_final)` (32 bytes, injective over `(base_nonce, |base_nonce|, i, is_final)` because `|base_nonce| <= 16` is explicitly encoded in bytes `24..28`).
- `chunk_ad_0 = stream_ad`, and `chunk_ad_i = tag_{i-1}` for `i >= 1`.

Let `A` be any OAE2 streaming adversary interacting across `s` streams totaling `Q_e` encrypted chunks, `Q_d` decrypted chunks (`Q = Q_e + Q_d`), `Sigma_H` total TDM compression calls, and `Sigma_C` total CTR block calls. Replacing `E` with an ITBC across `K`, `K_stream`, and the 5 derived stream subkeys incurs `7 * Adv_E^{TPRP}`. In the ITBC model:

`Adv_{AetherSivStream}^{OAE2}(A) <= (16 + (Sigma_H^2 + Sigma_C^2 + Q^2 + Q_e^2) / 2) / 2^256 + Q_d / (2^256 - Q_e)`.

Consequently:
1. **Cross-mode isolation**: One-shot ciphertexts under `K` and streaming chunks under `K_stream` share no keys (`K_stream != K` except with probability `1 / 2^256`, included in the `16 / 2^256` key-separation term alongside `15 / 2^256` for the 5 stream subkeys).
2. **Chunk-0 vs chunk-`i` separation (`stream_ad == prev_tag` confusion)**: Even if an adversary supplies `stream_ad = tag_0` to a fresh stream decryptor, chunk `0` uses `le64(0)` while chunk `1` uses `le64(1)` in `chunk_nonce`, making the nonces strictly disjoint.
3. **Reordering, insertion, deletion, and prefix-divergence**: Every chunk `i >= 1` binds `tag_{i-1}` into `AD`, forming an authenticated hash chain over the entire prefix `(base_nonce, stream_ad, M_0, ..., M_{i-1})`. By Theorem 1 applied to `Aether-SIV-256_{K_stream}`, forging or splicing any chunk succeeds with probability at most the stated `OAE2` bound.
4. **Truncation protection**: Because `is_final in {0, 1}` is bound into `chunk_nonce_i[28..32]`, a non-final chunk (`is_final = 0`) cannot be replayed as final (`is_final = 1`), and requiring `finish()` to return `Ok(())` guarantees that the final authenticated chunk (`is_final = 1`) was verified before accepting the stream.

## 5. STPRP security reduction for `Aether-Wide-256`

Recall `Aether-Wide-256` (`wide.rs`) on input `(T, M_head || M_tail)` with `|T| <= 32`, `|M_head| = 32`, `|M_tail| >= 0`, using independent subkeys `K_7..K_12` (`leaf, node, final, root, mid, ctr`) and `T_blk = T || 0^{32 - |T|}`:

1. `MM = M_head XOR H(T, M_tail)` where `H = TDM-Tree_{K_7, K_8, K_9, K_10}`.
2. `UU = E_{K_11}^{T_blk}(MM)`.
3. `S = MM XOR UU XOR T_blk`.
4. If `|M_tail| > 0`, `C_tail = M_tail XOR XCTR_{K_12}(S, |M_tail|)`, where block `j >= 0` uses keystream `E_{K_12}^{S XOR le256(j)}(S)`.
5. `C_head = UU XOR H(T, C_tail)`.

### Theorem 4 (Unified STPRP security of `Aether-Wide-256` in the ITBC model)

Let `A` be any adaptive chosen-plaintext / chosen-ciphertext STPRP adversary making `q` total encryption/decryption queries of arbitrary mixed lengths `len_i >= 32` (including both `|M_tail| = 0` and `|M_tail| > 0` within the same experiment) of maximum byte length `L_max` (`m_max = floor(L_max / 64) + 1`), totaling `sigma_H` TDM compressions and `sigma_C` XCTR block calls. Replacing `E` with an ideal TBC family across `K` and `K_7..K_12` incurs `7 * Adv_E^{STPRP}`. In the ITBC model:

`Adv_{Aether-Wide-256}^{STPRP}(A) <= (21 + sigma_H^2 / 2 + sigma_C^2 / 2 + 2 * q^2) / 2^256 + q * (q - 1) * (2 * m_max + 2) / (2 * (2^256 - 1))`.

**Unified game-hopping proof (single experiment over all mixed lengths `len >= 32`)**:

- **Game 0 -> Game 1 (Independent subkeys)**: By Lemma 1, replace `K_7..K_12` with six independent uniform 256-bit keys disjoint from `K` (`Pr[Bad_Key] <= 21 / 2^256`).
- **Game 1 -> Game 2 (Lazy sampling of `E_{K_11}` and `XCTR_{K_12}` as uniform random functions)**:
  In a single unified experiment covering all queries `i = 1, ..., q` (both `|M_tail| = 0` and `|M_tail| > 0`):
  - Replace the middle tweakable permutation `E_{K_11}^{T_blk}` (and `D_{K_11}^{T_blk}`) by sampling fresh uniform 256-bit outputs on distinct inputs (incurring at most the PRP-to-PRF switching cost `q * (q - 1) / (2 * 2^256)`).
  - For every query with `|M_tail| > 0`, replace `XCTR_{K_12}(S_i, |M_tail|)` with an independent uniform random stream `R_i` of length `|M_tail|`, provided no two queries with `|M_tail| > 0` share `S_a = S_b`. Conditioned on distinct seeds `S_a != S_b`, every XCTR block `E_{K_12}^{S_a XOR le256(j)}(S_a)` uses plaintext `S_a != S_b`, so even if two queries accidentally hit the same tweak `S_a XOR le256(j) = S_b XOR le256(k)`, they query distinct inputs of the same permutation `pi_{12}^T`, incurring at most the PRP-to-PRF switching cost `sigma_C^2 / (2 * 2^256)`.
- **Game 2 -> Game 3 (Bad collision events across all `q` mixed-length adaptive queries)**:
  Because `K_7..K_10` are completely independent of `K_11, K_12`, we apply the H-coefficient / lazy-sampling transcript argument: sample the ideal outputs `(C_{head,i}, C_{tail,i})` (on encrypt) or `(M_{head,i}, M_{tail,i})` (on decrypt) first as fresh uniform random strings (independent of `H`), then sample `K_7..K_10` afterward to check whether the induced internal variables `(MM_i, UU_i, S_i)` trigger any bad event across any pair `a < b`:
  1. `Bad_Tree`: Any internal TDM-Tree compression collision across all `sigma_H` evaluations under `(K_7, K_8, K_9, K_10)`. By Lemma 2, `Pr[Bad_Tree] <= sigma_H * (sigma_H + 1) / (2 * (2^256 - sigma_H)) <= sigma_H^2 / (2 * 2^256)` (for `sigma_H << 2^128`).
  2. `Bad_Mid`: `T_{blk,a} = T_{blk,b}` and either `MM_a = MM_b` (on encrypt) or `UU_a = UU_b` (on decrypt) for some `a < b`:
     - If `(T_a, M_{tail,a}) = (T_b, M_{tail,b})` (which includes two `|M_tail| = 0` queries with identical `T_a = T_b`), then non-triviality forces `M_{head,a} != M_{head,b}`, so `MM_a != MM_b` deterministically (`Pr = 0`).
     - Otherwise `(T_a, M_{tail,a}) != (T_b, M_{tail,b})` (which covers: (i) two `|M_tail| = 0` queries with `T_a != T_b` even when `T_{blk,a} = T_{blk,b}` such as `T_a = ""` vs `T_b = 0x00`, because `meta[8..16]` encodes `|T|`; (ii) cross-length pairs where `|M_{tail,a}| = 0` and `|M_{tail,b}| > 0`, because `meta[0..8]` encodes `|Tail|`; and (iii) two `|M_tail| > 0` queries with distinct `(T, M_tail)`). Because the adversary's view in the ideal world is completely independent of `H`, Lemma 3 (`epsilon`-AXU of `TDM-Tree`) applies directly to every pair `(a, b)`, yielding `Pr[MM_a = MM_b] <= (2 * m_max + 2) / (2^256 - 1)`.
     - Symmetrically, on decryption queries `UU_a = UU_b` with `T_{blk,a} = T_{blk,b}` obeys the exact same bound. Summing over all `q * (q - 1) / 2` pairs gives `Pr[Bad_Mid] <= q * (q - 1) * (2 * m_max + 2) / (2 * (2^256 - 1))`.
  3. `Bad_S`: `S_a = S_b` among queries with `|M_tail| > 0`. Conditioned on `not Bad_Mid`, `UU_b` (on encrypt) or `MM_b` (on decrypt) is a fresh uniform 256-bit value independent of prior queries, so `S_b = MM_b XOR UU_b XOR T_{blk,b}` collides with any prior `S_a` with probability `1 / 2^256` per pair (`<= q * (q - 1) / (2 * 2^256)` total).
  4. **Short-tail collisions (`|M_tail| = 1..31` bytes) and `|M_tail| = 0` consistency**: Even if an encryption query `b` produces a random tail `C_{tail,b} = C_{tail,a}` with `T_b = T_a`, `H(T_b, C_{tail,b}) = H(T_a, C_{tail,a})` is masked by the fresh uniform output `UU_b = E_{K_11}^{T_{blk,b}}(MM_b)`, so `C_{head,b} = UU_b XOR H(T_a, C_{tail,a})` remains uniform over `{0,1}^256` and never reveals `H`. When `|M_tail| = 0`, `C_tail = M_tail = ""` and `C_head = E_{K_11}^{T_blk}(M_head XOR H(T, "")) XOR H(T, "")`, which is identically masked by `UU_b` without exposing `H`.
- **Game 3 -> Ideal STPRP**: Conditioned on `not (Bad_Key or Bad_Tree or Bad_Mid or Bad_S)`, the real transcript distribution matches the uniform random function distribution identically, and switching from uniform random functions on `{0,1}^{8 * len}` (`len >= 32`, domain size `>= 2^256`) to length-preserving random permutations `{Pi^{T, len}}` costs at most `q * (q - 1) / (2 * 2^256)`. Summing all transition probabilities (`21/2^256 + sigma_H^2/(2*2^256) + sigma_C^2/(2*2^256) + 3*q*(q-1)/(2*2^256) + q*(q-1)*(2*m_max+2)/(2*(2^256-1))`) yields Theorem 4. QED.

## 6. Explicit scope and limitations

1. **Idealized-primitive assumption**: Theorems 1 to 4 assume `Aether-256 v1.0.0` behaves as an Ideal Tweakable Block Cipher (and Ideal Cipher for Theorem 2). Any structural distinguisher or related-key attack on the 36-round block cipher invalidates that premise.
2. **Concrete security vs asymptotic**: All terms scale with `(sigma^2 + q^2) / 2^256`, yielding birthday security at `2^128` blocks/queries. Beyond-birthday security is **not** claimed.
3. **Unrefereed status**: These game-hopping reductions were authored internally to expose every domain-separation and edge-case assumption (`len = 32`, `1`-byte tail, mixed-length queries, `N = ""` vs `0x00`, `T = ""` vs `0x00`, `stream_ad == prev_tag`, verifier query accounting `q_total = q_ic + sigma_eval`) for independent external scrutiny. External cryptographers are explicitly invited to audit and challenge every step.
