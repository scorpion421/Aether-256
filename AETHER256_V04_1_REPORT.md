# Aether-256 v0.4.1: Analytischer Prüfbericht, Paritätsschranken, Bitmodelle und Tweakfahrplanaudit

Version v0.4.1 lässt den kryptographischen Kern von [aether256.py](aether256.py) bitidentisch zu v0.4 und adressiert alle analytischen sowie verifikationstechnischen Punkte aus dem vierten Peer-Review:

1. **Paritätsbewusste Untergrenzen im Modell für TK1** ([milp_analysis.py](milp_analysis.py)): Korrekte Trennung der Rundenparität über dynamische Programmierung (`subadditive_lb_parity`) hebt die beweisbare Schranke über 36 Runden von `144` auf `150` aktive S-Boxen (differenzielles Trailgewicht von `288` auf `300`).
2. **Strukturbeweis und Audit des Tweakfahrplans** ([verify_core.py](verify_core.py), [tweak_tap_audit.py](tweak_tap_audit.py)): Maschinelle Bestätigung von `L^4 = diag(A_0, A_1, A_2, A_3)` bei `tap=(0, 5)`, zweirundigem Injektionsrang `256/256`, erschöpfender Prüfung aller 64 Einzelnibbletweaks über 36 Runden sowie systematischer Scan aller 48 lanekreuzenden Einzelnibbletaps. Dabei identifiziert das Audit `tap=(0, 60)` als abwärtskompatiblen Minimalwechsel für ein mögliches v0.5 ohne Zusatzgatter und ohne Verlust an MILP-Untergrenze.
3. **Vertiefte Analyse P1.1 bis P1.4** ([p1_analysis.py](p1_analysis.py)): Algebraische Basisdualität von `H` unter `T`, vektorisierte Boomeranganalyse über zwei Runden (`S o H o S`), exakte Gleichheitsmodellierung für `COPY` in der Division Property inklusive generischer Boura-Canteaut-Schranken sowie exakte bitgenaue Modellierung der `LAT/WHT` mit 88 Ungleichungen.

---

## 1. Funktionssicherung und unveränderter Kern von v0.4

Der Kern in [aether256.py](aether256.py) (`S_nb2`, Bitsliceschaltung mit 6 AND bei multiplikativer Tiefe 2, direkt bijektiver Schlüsselfahrplan `RK_r = KS_r` mit striktem Wechsel zwischen `Shift_{w+1}` und `Shift_r`, `inv_key_step`, `half_p64_lfsr` und `Aether-SIV-256`) wurde nicht verändert. Ein vollständiger Lauf von [verify_core.py](verify_core.py) bestätigte sämtliche Kerninvarianzen und alle Testvektoren von v0.4 ohne Abweichung:

```text
[OK] S-box S_nb2: bijection, involutory, DU=4, max|LAT|=8, all 15 comp deg=3, BCT beta=6 ({0: 120, 2: 60, 4: 15, 6: 30}), fixed_points=[2, 14], GF(16)[x] monomials=15/16
[OK] MDS matrix H: H^2=I_4, det=1, 69/69 regular minors, 2x2_minors=[2, 3, 4, 5, 6, 7, 8, 9, 14], B_GF16=5, B_F2=6 (96 ones)
[OK] 16-bit LFSR maximal period verified: 65535
[OK] Tweak schedule v0.3/v0.4: branchless _permute_word (100/100), 100/100 invertible, all-1s lanes=4/4, dim ker(L^d-I)=0 (1<=d<=60), L^4 off-block=0 (4 independent lanes), 2R inj rank=256/256, 1-nibble R=36 inj=[18..36]
[OK] Key schedule v0.4: exact bijection K<->RK[36] verified on 32/32 keys (rank=256/256), plane-parity affine invariant broken (4318/4608 planes differ), zero telescoping, strict alternation Shift_{w+1}->Shift_{r}
[OK] Bitslice engine == [4][4][4] nibble oracle on 100/100 random tests
[OK] Diffusion & avalanche: 3 full rounds active nibbles=[4, 16, 64], rounds=1..4 (last MixX omitted)=[1, 4, 16, 64], RK[0] 1-bit key flip hits 16/16 columns, avg Hamming flips PT=127.09, Key=129.34, Tweak=127.66
[OK] Aether-SIV-256: round-trips, FINAL separation, tamper rejections, determinism, nonce-misuse checks passed
```

Die offiziellen Testvektoren aus v0.4 sind damit in v0.4.1 zu 100 % reproduziert:

- `TV1 CT`: `d3c0a601ef164713a54aadf5f8dd756e77c23b1614eb5501bdf162377cfc9571`
- `TV2 CT`: `0fc6fab866c98953fc0b0cd37fa3b39103923434821b25d1c89d0dba45a0e03a`
- `TV3 CT`: `91cad0c57b15ca1d8d71df15509a25114d6d82527e675a9f84e14c9ca87c5c4f`
- `TV4 CT`: `74d353732564fbdf22b8b0727724ad3af32f610219e5dae3d53a21d5abb12633`
- `TV5 CT`: `44fbcecf80c346ddd7ab00d6a4ecb8f379102997f8a48bfe738e65f88d001bfd`
- `SIV-TV1 CT`: `4456e48cc0174e9ad575a2ac0fb272e7fabdb67031bb8044292daf4e87905f6d84bf5c6c93c00bb8c7b3564c7a5700af3883ea7ec13d1a0f6e31`
- `SIV-TV1 TAG`: `69f0f1e941cb7721cd70d9273cc5ceb927ae91066d7ed10c5e04e61bafafca20`

---

## 2. Paritätsbewusste differenzielle Schranke für TK1

In [milp_analysis.py](milp_analysis.py) kombiniert `subadditive_lb()` konservative Minima über beide Rundenparitäten hinweg. Da die Chiffre bei jeder vollständigen Ver- oder Entschlüsselung bei Runde `0` (gerade Startparität `p=0`) beginnt und über eine feste Rundenanzahl `R=36` läuft, verfolgt die neue Funktion `subadditive_lb_parity(target_r, bounds_by_kp, start_parity=0)` die Parität über jeden Blockabschnitt exakt weiter: Ein Segment der Länge `k` ab Parität `p` endet bei Parität `(p + k) mod 2`.

Für `R=6` wurden beide Startparitäten unter `p64_m7_tap05` bis zur Optimalität gelöst:

| Modell | Runden `k` | Startparität `p` | Status | Incumbent | Duale Schranke | Lücke | Laufzeit | Aktive Tweakworte in Runde 0 | Profil aktiver S-Boxen |
| ------ | ---------- | ---------------- | ------ | --------- | -------------- | ----- | -------- | ---------------------------- | ---------------------- |
| TK1 | 6 | 0 | OPT | 25 | 25 | 0 | 5.43 s | 4 | `[0, 0, 4, 16, 2, 3]` |
| TK1 | 6 | 1 | OPT | 24 | 24 | 0 | 8.07 s | 1 | `[4, 0, 0, 1, 4, 15]` |

Weil jeder Block der Länge `k=6` die Parität unverändert lässt (`(0 + 6) mod 2 = 0`), verknüpft die paritätsbewusste Auswertung für `R=36` ausschließlich Sechsrundenblöcke mit Startparität `0`:

| Verfahren | Zerlegung über 36 Runden | Minimale aktive S-Boxen (TK1) | Minimales Trailgewicht (TK1) |
| --------- | ------------------------ | ----------------------------- | ---------------------------- |
| Paritätsagnostisch (`subadditive_lb`) | `6+6+6+6+6+6` über `min(p=0, p=1) = 24` | 144 | 288 |
| Paritätsbewusst (`subadditive_lb_parity`, `p=0`) | `6(p0)+6(p0)+6(p0)+6(p0)+6(p0)+6(p0)` | 150 | 300 |

Für das Einzelschlüsselmodell (`SK`) bleibt die Schranke bei `>= 360` aktiven S-Boxen und einem Trailgewicht von `>= 720` (`6(p0)` sechsfach gestapelt). Im Modell für verwandte Tweaks (`TK1`) schließt die Berichtigung der Paritätsbuchhaltung hingegen die Lücke zwischen dem real existierenden Sechsrundenwert `24` (nur gültig ab ungerader Runde) und dem korrekten Einstieg bei gerader Runde (`25`), was die beweisbare Untergrenze um 6 aktive S-Boxen auf `150` erhöht.

---

## 3. Strukturelle Analyse des Tweakfahrplans und Audit lanekreuzender Taps

### 3.1 Vier unabhängige Lanes unter `L^4` beim aktuellen `tap=(0, 5)`

Die Tweakzustandsmatrix `L` über `GF(2)^{256 x 256}` in v0.4 aktualisiert jeweils ein 64-Bit-Wort `m[k]` durch `half_p64_lfsr` mit `tap=(0, 5)` und rotiert anschließend die vier 64-Bit-Worte zyklisch. Das erweiterte [verify_core.py](verify_core.py) prüft drei Eigenschaften direkt nach:

1. `L^4` besitzt außerhalb der `64 x 64`-Diagonalblöcke exakt null Einsen (`L^4 off-block=0`). Vier Runden des Tweakfahrplans wirken damit algebraisch als vier unabhängige lineare Automorphismen `L^4 = diag(A_0, A_1, A_2, A_3)` ohne Mischung zwischen den vier 64-Bit-Lanes.
2. Dennoch injiziert die alternierende Rundeneinspeisung über zwei aufeinanderfolgende Runden (eine gerade und eine ungerade Runde) zusammen mit vollem binärem Rang `256/256` (`2R inj rank=256/256`).
3. Bei einer erschöpfenden Prüfung aller 64 möglichen Einzelnibbletweaks über `R=36` Runden aktiviert jeder solche Tweak in genau `18` Injektionsrunden jeweils höchstens eine Lane gleichzeitig (`max_simult_lanes == 1`), während die kumulierte Anzahl injizierter Einzelnibbledifferenzen über alle 64 Ausgangsnibbles im Bereich `[18..36]` liegt.

Die Blockdiagonalität von `L^4` erklärt direkt, warum das Minimalpolynom von `L` in vier Paare zerfällt (`[(20, 4), (44, 4)]` mit Minimalgrad `20` und Periode `465`): Jede einzelne Lane hat identische Eigenstruktur mit einem Faktor vom Grad `20` und einem vom Grad `44`, und die 4-fach-Wortrotation wiederholt diese Faktoren mit Multiplizität `4`.

### 3.2 Erschöpfendes Audit aller 48 lanekreuzenden Einzelnibbletaps

Um fundiert zwischen dem Einfrieren von v0.4 (Weg in Richtung P2) und einer gezielten Tapkorrektur in v0.5 abwägen zu können, durchsucht [tweak_tap_audit.py](tweak_tap_audit.py) alle 48 Positionen `src in 16..63` für genau eine lanekreuzende XOR-Rückkopplung `out[0] ^= out[src]` über das gesamte 256-Bit-Register ohne jedes Zusatzgatter im Vergleich zu `tap=(0, 5)`. Von diesen 48 Kandidaten liefern exakt `32` ein zyklisches Minimalpolynom vom Grad `256`, und alle 32 brechen die Blockdiagonalität von `L^4` (`l4_off > 0`).

Die folgende Tabelle zeigt den Vergleich zwischen dem bestehenden Tap `(0, 5)` und den ausgewählten zyklischen Kandidaten mit vollem Krylovgrad `256` und `dim ker(L^d - I) = 0` für `1 <= d <= 60`:

| Tap `(0, src)` | Ziel-Lane | Einsen in `L^4` außerhalb Diagonale | Kleinster Faktorgrad | `R6 (p=0)` | `R6 (p=1)` | `R36` ohne Parität | `R36` mit Parität (`p=0`) | Trailgewicht (`p=0`) | Faktorisierung (Grad, Multiplizität) |
| -------------- | --------- | ----------------------------------- | --------------------- | ---------- | ---------- | ------------------ | ------------------------- | -------------------- | ------------------------------------ |
| `(0, 5)` | 0 | 0 | 20 | 25 | 24 | 144 | 150 | 300 | `[(20, 4), (44, 4)]` |
| `(0, 54)` | 3 | 33 | 104 | 24 | 21 | 126 | 144 | 288 | `[(104, 1), (152, 1)]` |
| `(0, 60)` | 3 | 33 | 40 | 25 | 24 | 144 | 150 | 300 | `[(40, 1), (216, 1)]` |
| `(0, 58)` | 3 | 33 | 36 | 25 | 24 | 144 | 150 | 300 | `[(36, 1), (220, 1)]` |
| `(0, 62)` | 3 | 33 | 32 | 25 | 24 | 144 | 150 | 300 | `[(32, 1), (224, 1)]` |
| `(0, 45)` | 2 | 41 | 12 | 25 | 24 | 144 | 150 | 300 | `[(12, 1), (244, 1)]` |
| `(0, 24)` | 1 | 47 | 12 | 25 | 24 | 144 | 150 | 300 | `[(12, 2), (16, 2), (16, 2), (84, 2)]` |
| `(0, 31)` | 1 | 47 | 12 | 25 | 24 | 144 | 150 | 300 | `[(12, 2), (16, 2), (16, 2), (84, 2)]` |
| `(0, 39)` | 2 | 41 | 12 | 25 | 24 | 144 | 150 | 300 | `[(12, 1), (28, 1), (84, 1), (132, 1)]` |

Zwei Befunde sind für die Designentscheidung zentral:

- **`tap=(0, 54)` zeigt, dass reine Algebra ohne MILP nicht reicht**: Zwar besitzt `(0, 54)` nur zwei irreduzible Faktoren vom Grad `104` und `152` mit den nachgewiesenen exakten Ordnungen `2^104 - 1 = 20282409603651670423947251286015` und `2^152 - 1 = 5708990770823839524233143877797980545530986495`, doch bricht das MILP-Ergebnis über 6 Runden auf `24/21` ein. Dadurch fällt die paritätsbewusste Schranke über 36 Runden auf `144` aktive S-Boxen (Gewicht `288`).
- **`tap=(0, 60)` verbindet beide Welten**: `tap=(0, 60)` bricht die `L^4`-Blockdiagonalität (`33` Einsen außerhalb der Diagonalblöcke), beseitigt jede vierfache Faktorwiederholung zugunsten des quadratfreien Paares `[(40, 1), (216, 1)]`, verdoppelt den minimalen Irreduzibilitätsgrad von `20` auf `40` und erreicht im MILP für TK1 dennoch exakt `25` (`p=0`) bzw. `24` (`p=1`), also unverändert `>= 150` aktive S-Boxen (Gewicht `>= 300`) bei `0` zusätzlichen Gattern.

---

## 4. Erweiterte Kryptoanalyse P1.1 bis P1.4

Alle Untersuchungen in [p1_analysis.py](p1_analysis.py) liefen auf Basis des aktuellen v0.4-Kerns mit Rückgabewert `0` durch.

### 4.1 P1.1: Basisdualität von `H` unter `T` und quadratische `F_2`-Gleichungen

Die Normalbasistransformation `T` überführt die Multiplikationen `w -> c * w` der involutorischen MDS-Matrix `H` über `GF(16)` in lineare Abbildungen über `GF(2)^4`, die als linearisierte Polynome `sum a_k w^(2^k)` geschrieben werden können. Im dualen Koordinatensystem ergeben sich:

| MDS-Koeffizient `c` | Anzahl Frobeniusterme | Frobeniusdarstellung `(Potenz 2^k, Koeffizient)` |
| ------------------- | --------------------- | ------------------------------------------------ |
| `1` | 1 | `[(1, 1)]` |
| `2` | 4 | `[(1, 1), (2, 15), (4, 14), (8, 5)]` |
| `4` | 4 | `[(1, 2), (2, 1), (4, 3), (8, 10)]` |
| `6` | 4 | `[(1, 3), (2, 14), (4, 13), (8, 15)]` |

Während `c=1` in der neuen Basis invariant bleibt (`w -> w`), streuen die Koeffizienten `2`, `4` und `6` in der Normalbasis über alle vier Frobeniuspotenzen. Da alle Komponenten von `S_nb2` den algebraischen Grad `3` besitzen, ist ein direkter algebraischer Gradkollaps nicht zu erwarten; zugleich bestätigt die Auswertung über `GF(2)`, dass `S_raw`, `S_nb2` und NOEKEON `gamma` unter affiner Äquivalenz jeweils exakt `21` quadratische Gleichungen über `F_2` zulassen.

### 4.2 P1.2: Zweirundige Boomeranganalyse auf `E_col = S o H o S`

Über Level-Sets wurden alle exakten Autokorrelationseinträge der Spaltentransformation `S o H o S` für alle Eingangsgewichte `wt_in in {1, 2}` und Ausgangsgewichte `wt_out in {1, 2, 3, 4}` erschöpfend ausgewertet sowie für `wt_in in {3, 4}` (`wt_out=1`) auf einer Stichprobe von 100 Zeilen geprüft:

| Muster `(wt_in, wt_out)` | Abdeckung | NOEKEON `gamma` Max | Wahrscheinlichkeit `gamma` | `S_nb2` (v0.4) Max | Wahrscheinlichkeit `S_nb2` |
| ------------------------ | --------- | ------------------- | -------------------------- | ------------------ | -------------------------- |
| `(1, 1)` | erschöpfend | `32768 / 65536` | `0.500000` (`2^-1.000`) | `10240 / 65536` | `0.156250` (`2^-2.678`) |
| `(1, 2)` | erschöpfend | `6144 / 65536` | `0.093750` (`2^-3.415`) | `2560 / 65536` | `0.039062` (`2^-4.678`) |
| `(1, 3)` | erschöpfend | `2048 / 65536` | `0.031250` (`2^-5.000`) | `912 / 65536` | `0.013916` (`2^-6.167`) |
| `(1, 4)` | erschöpfend | `512 / 65536` | `0.007812` (`2^-7.000`) | `368 / 65536` | `0.005615` (`2^-7.476`) |
| `(2, 1)` | erschöpfend | `6144 / 65536` | `0.093750` (`2^-3.415`) | `2560 / 65536` | `0.039062` (`2^-4.678`) |
| `(2, 2)` | erschöpfend | `1792 / 65536` | `0.027344` (`2^-5.193`) | `896 / 65536` | `0.013672` (`2^-6.193`) |
| `(2, 3)` | erschöpfend | `544 / 65536` | `0.008301` (`2^-6.913`) | `304 / 65536` | `0.004639` (`2^-7.752`) |
| `(2, 4)` | erschöpfend | `320 / 65536` | `0.004883` (`2^-7.678`) | `168 / 65536` | `0.002563` (`2^-8.608`) |
| `(3, 1)` | 100 Zeilen | `768 / 65536` | `0.011719` (`2^-6.415`) | `608 / 65536` | `0.009277` (`2^-6.752`) |
| `(4, 1)` | 100 Zeilen | `128 / 65536` | `0.001953` (`2^-9.000`) | `164 / 65536` | `0.002502` (`2^-8.642`) |

In allen erschöpfend geprüften Kombinationen senkt `S_nb2` den maximalen zweirundigen Boomerangkoeffizienten deutlich gegenüber `gamma`; insbesondere sinkt das Spitzenrisiko bei `(1, 1)` um `1.678` Bit (Faktor `3.2`) von `2^-1.000` (`0x1000 -> 0x1000`) auf `2^-2.678` (`0x1000 -> 0x1000`). Einzig bei der unvollständigen 100-Zeilen-Stichprobe für `(4, 1)` lag der gezogene Maximalwert bei `S_nb2` geringfügig höher (`164` gegenüber `128` bei `2^-8.642`).

### 4.3 P1.3: Exakte `COPY`-Gleichung in der Division Property und Boura-Canteaut-Schranken

Das bitbasierte MILP der Division Property wurde nach Xiang et al. auf die exakte Gleichheitsmodellierung für `COPY` (`sum(t_e) == in_var`) korrigiert (`S_nb2`: `48` minimale Trails, `32` exakte 256-Punkt-Ungleichungen; `gamma`: `46` minimale Trails, `38` exakte Ungleichungen). Zusätzlich liefert die algebraische Theorie nach Boura, Canteaut und De Canniere (FSE 2011) generische obere Gradschranken für `deg(E_r)` bei 4-Bit-S-Boxen vom Grad 3 auf einem 256-Bit-Zustand:

- Naive Schranke `3^r` (`R=1..5`): `[3, 9, 27, 81, 243]`
- Verschärfte Schranke nach Boura-Canteaut (`R=1..8`): `[3, 9, 27, 81, 197, 236, 249, 253]`

Damit ist ein `255-act`-Integralunterscheider (eine aktive Koordinate konstant, 255 aktiv) für alle `R <= 8` mathematisch garantiert balanciert, weil der algebraische Grad erst bei `R=9` `255` erreichen kann.

Die gemessenen MILP-Läufe auf je einem Ausgangsbit pro 64-Bit-Lane (`out[0..3]`, wobei `BAL` bewiesene Balanciertheit über Unlösbarkeit, `UNK` einen gefundenen Teiltrail und `TL(1)` ein Zeitlimit von rund 6 s pro Ausgabebit bedeutet) zeigen:

| Aktivierungsszenario | Runden `R` | NOEKEON `gamma` (`out[0..3]`) | `S_nb2` (v0.4, `out[0..3]`) |
| -------------------- | ---------- | ----------------------------- | --------------------------- |
| `16-act` (4 Nibbles, `deg <= 16`) | 3 | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.08 s`) | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.07 s`) |
| `16-act` (4 Nibbles, `deg <= 16`) | 4 | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.12 s`) | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.14 s`) |
| `32-act` (8 Nibbles, `deg <= 32`) | 4 | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.17 s`) | `['BAL', 'BAL', 'BAL', 'BAL']` (`0.35 s`) |
| `32-act` (8 Nibbles, `deg <= 32`) | 5 | `['TL(1)', 'TL(1)', 'UNK', 'UNK']` (`4.38 s`) | `['UNK', 'UNK', 'UNK', 'UNK']` (`0.90 s`) |
| `128-act` (32 Nibbles) | 5 | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.12 s`) | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.14 s`) |
| `128-act` (32 Nibbles) | 6 | `['UNK', 'UNK', 'UNK', 'UNK']` (`1.08 s`) | `['UNK', 'UNK', 'UNK', 'UNK']` (`0.93 s`) |
| `255-act` (`const={0}`) | 6 | `['TL(1)', 'BAL', 'BAL', 'BAL']` (`5.83 s`) | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.46 s`) |
| `255-act` (`const={0}`) | 7 | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.09 s`) | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.37 s`) |
| `255-act` (`const={0}`) | 8 | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.10 s`) | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.11 s`) |
| `255-act` (`const={0}`) | 9 | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.14 s`) | `['TL(1)', 'TL(1)', 'TL(1)', 'TL(1)']` (`6.13 s`) |

Bei `32-act` bis `R=4` ist auch nach der strengeren `COPY`-Gleichung die volle Balanciertheit aller vier Lanes maschinell bewiesen; bei `255-act` deckt der Satz von Boura-Canteaut den Bereich `R <= 8` unabhängig von Solverzeitlimits vollständig ab, und ab `R=10` bis `R=36` liegen über 26 zusätzliche Runden Sicherheitsabstand.

### 4.4 P1.4: Exakte bitgenaue Modellierung von `LAT/WHT` im Einzelschlüsselmodell

Für die lineare Maskenpropagation über die transponierte Binärmatrix `H_bin^T` wurde zunächst `(H_bin^T)^2 = I_16` sowie die binäre Verzweigungszahl `B_{F_2}(H_bin^T) = 6` direkt verifiziert. Anschließend generierte [p1_analysis.py](p1_analysis.py) `88` Ungleichungen über 10 Bit (4 Eingabemaskenbits, 4 Ausgabemaskenbits, 2 Gewichtsbits) und prüfte sie exakt gegen alle `1024/1024` Einträge der `LAT/WHT` von `S_nb2`.

Mit einem Zeitlimit von `15 s` je Lauf im Einzelschlüsselmodell (`LAT-SK`) ergaben sich folgende Resultate:

| Runden `R` | Status | Incumbent Gewicht | Duale Schranke | Trunkiertes Gewicht | Aktive S-Boxen (Incumbent) | Laufzeit |
| ---------- | ------ | ----------------- | -------------- | ------------------- | -------------------------- | -------- |
| 1 | `OPT` | 2 | 2 | 2 | 1 | `0.08 s` |
| 2 | `TIMELIM(st=1)` | 10 | 4 | 10 | 5 | `15.02 s` |
| 3 | `TIMELIM(st=1)` | 28 | 2 | 18 | 14 | `15.02 s` |
| 4 | `TIMELIM(st=1)` | 290 | 2 | 50 | 85 | `15.02 s` |

Das Ergebnis ist ehrlich zweigeteilt: Für `R=1` bis `R=3` stimmen die gefundenen Gewichtsincumbents (`2`, `10`, `28`) mit `1`, `5` und `14` aktiven S-Boxen exakt zu jeweils minimalem linearem Gewicht `2` je S-Box (`max |LAT| = 8`) überein; bereits ab `R=2` fällt die duale LP-Schranke des Bitmodells innerhalb des Zeitlimits jedoch auf `4` bzw. `2` zurück, und bei `R=4` reicht die Relaxierung nicht mehr für einen engen Incumbent (`290` gegenüber trunkiert `50`). Für die Gesamtzahl von `R=36` Runden bleibt deshalb die Kombination aus dem exakt gelösten trunkierten MILP (`>= 360` aktive S-Boxen) und `max |LAT| = 8` (lineares Trailgewicht `>= 720`) die tragende Begründung, während das bitgenaue Modell als verifizierte 88-Ungleichungsbasis für stärkere CP- oder SAT-Verfahren in P2 dient.

---

## 5. Architekturentscheidung für beide Richtungen (`v0.5` versus `P2`)

Auf Basis der vorliegenden Zahlen aus [verify_core.py](verify_core.py), [milp_analysis.py](milp_analysis.py) und [tweak_tap_audit.py](tweak_tap_audit.py) stehen beide Wege technisch sauber beschrieben zur Wahl:

1. **Richtung 1 (`v0.4` einfrieren und `P2` starten)**:
   Alle veröffentlichten Testvektoren (`TV1`..`TV5`, `SIV-TV1`) bleiben endgültig stabil. Trotz `L^4 off-block=0` bei `tap=(0, 5)` liegt der zweirundige Injektionsrang bei `256/256`, jede Einzelnibbleeingabe injiziert über `R=36` mindestens `18` Runden lang, und die paritätsbewusste `TK1`-Schranke steigt auf `150` aktive S-Boxen (Gewicht `300`). So lässt sich `P2` (Konstantzeitimplementierung in Rust mit SIMD, statistischer Laufzeittest via `dudect`, externe SAT- und CP-Verifikation sowie maskiertes Hardware-RTL) ohne Spezifikationswechsel beginnen.
2. **Richtung 2 (Schmaler Release `v0.5` mit `tap=(0, 60)` vor `P2`)**:
   Eine einzelne Konstantenänderung im Tweakfahrplan (`m[k] ^= (m[k] >> 60) & 1` statt Versatz `5`) benötigt null zusätzliche Gatter, bricht `L^4 = diag` vollständig (`33` Einsen außerhalb der Diagonalblöcke), ersetzt das faktorisierte Paar `[(20, 4), (44, 4)]` durch das quadratfreie Paar `[(40, 1), (216, 1)]` (Verdopplung des kleinsten irreduziblen Faktorgrads auf `40`) und hält dennoch die volle `TK1`-MILP-Schranke von `150` aktiven S-Boxen (Gewicht `300`) stabil. Einziger Preis ist die Neuberechnung der Referenzvektoren mit Tweak ungleich null, bevor `P2` die Implementierung endgültig verankert.
