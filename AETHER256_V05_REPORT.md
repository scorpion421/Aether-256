# Aether-256 v0.5 und P2: Eingefrorene Spezifikation, Bibliothek in Rust und SIMD sowie Konstantzeitnachweis

Dieser Bericht dokumentiert den Abschluss von zwei Meilensteinen:

1. **Spezifikationsfreeze von Aether-256 v0.5** ([aether256.py](aether256.py)): Minimalinvasiver Wechsel des Rückkopplungstaps im Tweakfahrplan von `(0, 5)` auf den lanekreuzenden Tap `(0, 60)` bei null Zusatzgattern, vollständiger Reproduktion aller Invarianten sowie eingefrorenen Referenzvektoren (`TV1`..`TV5`, `SIV-TV1`).
2. **Produktive native Bibliothek für P2 (`aether256-rs`)** ([lib.rs](aether256-rs/src/lib.rs)): Abhängigkeitsfreie Implementierung in Rust (`no_std`-fähig im Kern) mit Bitpacking nach SWAR, portabler Skalarreferenz, parallelen Kernen für `AVX2` (4 Blöcke) und `AVX-512` (8 Blöcke inklusive `vpternlogq` mit 13 Befehlen für `S_nb2`), parallelem `Aether-SIV-256`, ABI für C ([aether256.h](aether256-rs/include/aether256.h)), Disassemblyprüfung, Durchsatzmessung auf Zen 4 und kanonischem Konstantzeitnachweis über `dudect`.

---

## 1. Spezifikation v0.5 (`tap=(0, 60)`) und mathematische Verifikation

Gegenüber v0.4 ändert `v0.5` exakt ein Bitoffset im Tweakfahrplan: Statt `out[0] ^= out[5]` (innerhalb von Lane `0`) nutzt `tweak_step`, `inv_tweak_step` und `_cube_tweak_step` nun `out[0] ^= out[60]` (`idx(3, 3, 0) = 60` in Lane `3`). Die S-Box (`S_nb2`), die MDS Matrix (`H`), die Konstanten aus dem LFSR, der Schlüsselfahrplan (`RK_r = KS_r` nach vier alternierenden Whiteningrunden), die Rundenanzahl (`DEFAULT_ROUNDS = 36`) und `Aether-SIV-256` bleiben bitidentisch.

### 1.1 Funktions-, Struktur- und Algebraergebnisse

Alle automatisierten Prüfungen aus [verify_core.py](verify_core.py) liefen ohne Abweichung mit Rückgabewert `0` durch:

- **Tweakfahrplan (`tap=(0, 60)`)**: `rank(L) = 256/256`, `dim ker(L^d - I) == 0` für alle `1 <= d <= 256`, `L^4` besitzt `33` Einsen außerhalb der `64 x 64`-Diagonalblöcke (vierfach unabhängige `L^4`-Struktur aufgehoben), zweirundiger Injektionsrang `256/256`, und bei allen 64 Einzelnibbletweaks über `R=36` werden bis zu `2` Lanes gleichzeitig aktiviert (`active_inj_rounds` und `cum_inj` jeweils im Bereich `[18..36]`).
- **Exakte Ordnungen des Krylovminimalpolynoms**: Das Minimalpolynom vom Grad `256` faktorisiert quadratfrei über `GF(2)[t]` in zwei irreduzible Faktoren `[(40, 1), (216, 1)]`:
  - `deg = 40`: exakte Ordnung `d_min = 366503875925 = (2^40 - 1) / 3` (`39` Bit).
  - `deg = 216`: primitiv über `GF(2)` mit exakter Ordnung `2^216 - 1 = 105312291668557186697918027683670432318895095400549111254310977535` (`216` Bit).
- **Orakel und Lawineneffekt**: Bitslicekern und `[4][4][4]`-Nibbleorakel stimmen in `100/100` Zufallstests exakt überein. Ein einzelnes gekipptes Schlüsselbit trifft `16/16` Spalten von `RK[0]`; die mittleren Hammingabstände über 36 Runden betragen `PT = 127.25`, `Key = 128.66` und `Tweak = 125.78` Bit.

### 1.2 Schranken im MILP für `v0.5` ([milp_analysis.py](milp_analysis.py) und [p0_analysis.py](p0_analysis.py))

| Modell | Runden | Parität `p` | Status | Incumbent | Duale Schranke | Trailgewicht / Bemerkung |
| ------ | ------ | ----------- | ------ | --------- | -------------- | ------------------------ |
| `SK` | 4 / 6 / 8 | 0 | OPT | 25 / 60 / 80 | 25 / 60 / 80 | `R=36`: `>= 360` S-Boxen, Gewicht `>= 720` |
| `TK1 (tap05)` | 6 | 0 / 1 | OPT | 25 / 24 | 25 / 24 | `R=36`: `>= 150` (`p=0`), Gewicht `>= 300` |
| `TK1 (tap60)` | 6 | 0 | OPT | 25 | 25 | `6.27 s`, `tw0=1`, `[16, 4, 0, 0, 1, 4]` |
| `TK1 (tap60)` | 6 | 1 | OPT | 24 | 24 | `4.71 s`, `tw0=1`, `[4, 0, 0, 1, 4, 15]` |
| `TK1 (tap60)` | 8 | 0 / 1 | TIMELIM | 73 / 74 | 26 / 25 | `R=36` paritätsbewusst: `>= 150` (Gewicht `>= 300`) |
| `RK-SK (dK!=0, comb)` | 4 / 6 | 0 | OPT | 72 / 96 | 72 / 96 | `w_comb >= 144` (`R=4`) / `>= 192` (`R=6`) |
| `RK-RT (dK!=0, comb)` | 4 | 0 | OPT | 72 | 72 | `n_key=64`, `n_data=8`, `w_comb=144` (`[dK=4, dT=2]`) |
| `RK-RT (dK!=0, comb)` | 6 | 0 | TIMELIM | 277 | 85 | `dlb_wt >= 170` (`25.01 s`) |
| `RK-RT (unconstrained)` | 4 / 6 | 0 | OPT / TIMELIM | 5 / 81 | 5 / 2 | `w_comb = 10` (`R=4`) bzw. `162` (`R=6`, `tw`) |
| `DDT-SK` (`95` Ungl.) | 1 / 2..4 | 0 | OPT / TIMELIM | 2 / `[10, 48, 188]` | 2 / `[2, 2, 2]` | Bitgenau verifiziert über alle `1024` Einträge |
| `DDT-TK1` (`95` Ungl.) | 2 / 3 | 0 | OPT | 0 / 2 | 0 / 2 | Exakt identisch zu trunkiert (`0` / `1` S-Box) |

### 1.3 Eingefrorene offizielle Referenzvektoren von Aether-256 v0.5 (`R=36`)

- `TV1` (nullgesetzte `K, T, PT`): `CT = d3c0a601ef164713a54aadf5f8dd756e77c23b1614eb5501bdf162377cfc9571`
- `TV2` (`K=00..1f`, `T=20..3f`, `PT=40..5f`): `CT = f07db53c1ebc2c47e4d75ffb23a7346aa76fb7171d8a8443e6c5a53108eae3da`
- `TV3` (1 Bit `PT` gekippt ab `TV1`): `CT = 91cad0c57b15ca1d8d71df15509a25114d6d82527e675a9f84e14c9ca87c5c4f`
- `TV4` (1 Bit `Key` gekippt ab `TV1`): `CT = 74d353732564fbdf22b8b0727724ad3af32f610219e5dae3d53a21d5abb12633`
- `TV5` (1 Bit `Tweak` gekippt ab `TV1`): `CT = 4efbcecf80c346ddd7ab00d6a4ecb8f379102997f8a48bfe738e65f88d001bfd`
- `SIV-TV1` (`K=00..1f`, `N=80..9f`, `AD=b"Aether-256-v0.5-AD"`, `PT=b"Deterministic SIV payload for v0.5 reference verification."`):
  - `CT  = 074757dbd680555720d839b543673202f8b42f26334fbb1d7917226e0a32cbc044e06b49d3741d3c24027a2028b8824a419cdd0dcdb7cb156fcd`
  - `TAG = 27ef8930fd52b52bd5503567e08244011120f8f12c9205e94097bfb74b3d8664`

---

## 2. Architektur der nativen Bibliothek `aether256-rs` (P2)

Die Crate in [Cargo.toml](aether256-rs/Cargo.toml) (`rustc 1.99.1`, `0` externe Abhängigkeiten) erzeugt sowohl eine Bibliothek für Rust (`rlib`) als auch `aether256.dll` (`cdylib`) und `aether256.lib` (`staticlib`) samt Header für C ([aether256.h](aether256-rs/include/aether256.h)):

- **Zustandspacking und Konstantzeithelfer** ([state.rs](aether256-rs/src/state.rs)): Zweigfreie Bittransposition nach SWAR (`pack_plane16` / `unpack_plane16`), `ROUND_CONSTANTS[40]` vollständig zur Kompilierzeit erzeugt, flüchtiges Ausnullen sensibler Puffer (`zeroize_bytes` / `zeroize_states`) und zeitkonstanter Tagvergleich (`ct_eq`).
- **Portabler Skalar und Entrollung über zwei Runden** ([scalar.rs](aether256-rs/src/scalar.rs)): Berechnet den Tweakpfad direkt vorwärts ohne Stapelarray und entrollt `encrypt_state_with_rks` in `17` Rundenpaare `(ShiftY + MixX, ShiftZ + MixX)` plus Schlussrunden `34` und `35`, sodass im Rundenkern keinerlei Paritäts- oder Schlussrundenverzweigung mehr stattfindet.
- **Horizontale Kerne für SIMD** ([simd_avx2.rs](aether256-rs/src/simd_avx2.rs), [simd_avx512.rs](aether256-rs/src/simd_avx512.rs)):
  - Rechnen 4 (`__m256i`) bzw. 8 (`__m512i`) unabhängige Blöcke horizontal je Instruktionsstrom.
  - Auf `AVX-512` schrumpft `S_nb2` durch `vpternlogq` (`0xC3`, `0x28`, `0x96`, `0x69`) über `512` parallele S-Boxen auf **13 Instruktionen** ohne explizites `NOT`.
  - `_mul7_all_lanes64` läuft ohne bedingte Sprünge und ohne geheime Speicherindizes als lineare Zerlegung über vier Nibbles per `vpshufb` (`LUT_LO_0..3`, `LUT_HI_0..3`), `mix_x` über `vpshufb` und `vpshufd`.
  - Im CTR Modus wird `tag_v` nur einmal gepackt und bloß Lane `0` mit den gepackten Blockzählern verknüpft.
- **Paralleler Baum für SIV und FFI** ([siv.rs](aether256-rs/src/siv.rs), [ffi.rs](aether256-rs/src/ffi.rs)): Verarbeitet Merkleblätter, innere Baumknoten und Zählerblöcke absteigend in 8er-, 4er- und 1er-Gruppen über automatische Erkennung der CPU und nullt Klartextpuffer bei fehlgeschlagener Authentifizierung sofort wieder aus.

### Funktionale Gegenprüfung (Rust, SIMD und FFI für C)

- `cargo test` (Debug) und `cargo test --release`: `5 passed; 0 failed` (`test_frozen_v05_block_vectors`, `test_frozen_v05_siv_vector_across_backends`, `test_packing_and_key_tweak_invertibility`, `test_simd_primitives_and_1000_blocks_parity` über 1.000 Zufallsblöcke auf `Scalar == AVX2 == AVX-512` sowie `test_siv_boundary_sweep_and_tamper_resistance` über 20 Payloadgrößen bis `4096` Byte).
- [verify_ffi.py](verify_ffi.py) über `aether256.dll` (`active SIMD backend = avx512`): `50/50` Zufallsblöcke sowie `20/20` Nachrichtenlängen in SIV (inklusive Prüfung des Ausnullens bei Manipulationstest) zu `100 %` bitidentisch zu `aether256.py`.

---

## 3. Prüfung des Maschinencodes, Durchsatz auf Zen 4 und Konstantzeitanalyse nach `dudect`

### 3.1 Prüfung des kompilierten Maschinencodes für x86-64

Die Auswertung von `cargo rustc --release --bin bench_and_dudect -- --emit=asm` belegt zweigfreie Kryptographiekerne ohne bedingte `cmov`s und ohne Funktionsaufrufe innerhalb der Rundenschleifen:

| Funktion | Zeilen ASM | Sprünge / `cmov`s | Art der Sprünge | Interne Calls | `vpternlog` | `vpshufb` |
| -------- | ---------- | ------------------ | --------------- | ------------- | ----------- | --------- |
| `bytes_to_state` | 218 | 0 | keine | 0 | 0 | 0 |
| `state_to_bytes` | 334 | 0 | keine | 0 | 0 | 0 |
| `encrypt_state_with_rks` | 2106 | 1 | `jne .LBB11_1` (Schleifenzähler) | 0 | 0 | 0 |
| `encrypt_state_4x` (`AVX2`) | 1468 | 1 | `jne .LBB28_1` (Schleifenzähler) | 0 | 0 | 136 |
| `encrypt_state_8x` (`AVX-512`) | 1187 | 1 | `jne .LBB32_1` (Schleifenzähler) | 0 | 160 | 136 |
| `transpose_4x_store` | 434 | 0 | keine | 0 | 0 | 16 |
| `transpose_8x_store` | 360 | 0 | keine | 0 | 56 | 24 |

### 3.2 Durchsatz auf AMD Ryzen 7 7800X3D (Zen 4, kalibriert 4.200 GHz RDTSC)

| Operation / Puffer | Backend | Durchsatz / Latenz | Referenztakt (`RDTSC`) | Beschleunigung zu Scalar |
| ------------------ | ------- | ------------------ | ---------------------- | ------------------------ |
| `expand_key` | Scalar | `438.1 ns/op` | `1839.8 ref cycles` | `1.00x` |
| `encrypt_block` (32 B) | Scalar | `35.63 MiB/s` | `112.41 ref cyc/B` | `1.00x` |
| `CTR 64 KiB` | Scalar | `35.31 MiB/s` | `113.43 ref cyc/B` | `1.00x` |
| `CTR 64 KiB` | AVX2 (4x) | `138.74 MiB/s` | `28.87 ref cyc/B` | `3.93x` |
| `CTR 64 KiB` | AVX-512 (8x) | `191.69 MiB/s` | `20.89 ref cyc/B` | `5.43x` |
| `SIV-256 64 KiB` (Enc / Dec) | Scalar | `17.22 / 17.34 MiB/s` | `232.54 / 231.03 cyc/B` | `1.00x` |
| `SIV-256 64 KiB` (Enc / Dec) | AVX2 (4x) | `69.90 / 68.49 MiB/s` | `57.30 / 58.48 cyc/B` | `4.06x` |
| `SIV-256 64 KiB` (Enc / Dec) | AVX-512 (8x) | `93.12 / 92.88 MiB/s` | `43.01 / 43.12 cyc/B` | `5.41x` |

### 3.3 Kanonischer Test nach `dudect` (`N = 100096` je Klasse, Batch `512` im Level 2)

Nach Bereinigung des ursprünglichen Messrahmens (ein Vorabtest hatte durch einen datenabhängigen Aufruf des Zufallsgenerators innerhalb der Messschleife asymmetrisches Cacheverhalten ausgelöst) testet [bench_and_dudect.rs](aether256-rs/src/bin/bench_and_dudect.rs) mit vorallokierten, gemischten Batches ohne jede bedingte Verzweigung zwischen `rdtsc_begin` und `rdtsc_end`:

| Profil | Funktion | Mittel `m0 / m1` | Delta `d95` | `t_all` | `t_99` | `t_95` | `t_90` | Ergebnis |
| ------ | -------- | ---------------- | ----------- | ------- | ------ | ------ | ------ | -------- |
| `A (fixed-random vs random)` | `expand_key (Scalar)` | `1879.4 / 1880.8` | `+0.02` | `-1.06` | `+0.12` | `+0.21` | `+0.21` | `PASS` (`|t| < 4.5`) |
| `A (fixed-random vs random)` | `encrypt_1x (Scalar)` | `3712.9 / 3713.2` | `+0.01` | `-0.09` | `-0.10` | `+0.13` | `+0.13` | `PASS` (`|t| < 4.5`) |
| `A (fixed-random vs random)` | `encrypt_4x (AVX2)` | `3514.6 / 3514.4` | `+0.04` | `+0.12` | `+0.38` | `+0.38` | `+0.38` | `PASS` (`|t| < 4.5`) |
| `A (fixed-random vs random)` | `encrypt_8x (AVX-512)` | `5332.6 / 5327.2` | `-0.02` | `+2.21` | `+0.07` | `-0.08` | `+0.24` | `PASS` (`|t| < 4.5`) |
| `B (all-zero vs random)` | `expand_key (Scalar)` | `1893.1 / 1893.8` | `-0.12` | `-0.45` | `-0.18` | `-1.21` | `-1.21` | `PASS` (`|t| < 4.5`) |
| `B (all-zero vs random)` | `encrypt_1x (Scalar)` | `3702.1 / 3712.9` | `-0.05` | `-0.56` | `-1.04` | `-0.53` | `-0.53` | `PASS` (`|t| < 4.5`) |
| `B (all-zero vs random)` | `encrypt_4x (AVX2)` | `3578.1 / 3655.2` | `-0.02` | `-2.04` | `-0.17` | `-0.16` | `-0.02` | `PASS` (`|t| < 4.5`) |
| `B (all-zero vs random)` | `encrypt_8x (AVX-512)` | `5349.2 / 5354.8` | `+0.01` | `-0.24` | `+0.20` | `+0.02` | `-0.47` | `PASS` (`|t| < 4.5`) |

Sämtliche 32 ausgewerteten Welchwerte liegen betragsmäßig bei höchstens `2.21` und unterschreiten den Schwellenwert `4.5` deutlich.

---

## 4. Einordnung: Wann wäre punktuelles Assembly jetzt noch sinnvoll?

Die Messdaten belegen klar, weshalb eine komplette Bibliothek in Assembly nicht lohnt und wo für spätere Feinarbeit die einzige echte Reserve steckt:

1. **Konstantzeit ist bereits ohne Assembly erreicht**: LLVM erzeugt für alle Pfade exakt einen Schleifenzähler (`jne`), null `cmov`s und null datenabhängige Speicherzugriffe; `dudect` bestätigt `|d95| <= 0.12` Takte Unterschied.
2. **`encrypt_state_8x` arbeitet bereits mit `160` `vpternlog`s und nur `25` Stackzugriffen**: Reines Handassembly für die 36 Runden liefert auf Zen 4 erfahrungsgemäß kaum große Sprünge mehr, außer beim Beseitigen der `25` verbliebenen Stackzugriffe und durch direkte Nutzung von `vgf2p8affineqb` (`GFNI`) für `_mul7_all_lanes64` sowie die Bitzusammenführung zwischen Bytes und Zustand.
3. **Der nächste echte Durchsatzhebel liegt algorithmisch in `GFNI` und im Entfall von Bytepacking pro Block**: Eine kombinierte Affintransformation über `vgf2p8affineqb` ersetzt sowohl die Nachschlagetabelle über vier Nibbles in `permute_word_8x` als auch Teile von `bytes_to_state` / `state_to_bytes`, bleibt aber komplett über `core::arch` in Rust umsetzbar.
