# Aether-256 v0.4: Formale Spezifikation, algebraische Optimierung und Kryptoanalyse mit MILP

**Status:** Offener kryptographischer Forschungskandidat (Version v0.4, keine produktiv validierte Chiffre)  
**Referenzimplementierung:** [aether256.py](aether256.py)  
**Analysen und Verifikation:** [verify_core.py](verify_core.py), [milp_analysis.py](milp_analysis.py), [p0_analysis.py](p0_analysis.py), [p1_analysis.py](p1_analysis.py)

---

## 1. Kurzfassung, Einordnung und Entwurfsevolution

### 1.1 Zielsetzung und Abgrenzung

**Aether-256** ist eine optimierte, tweakbare 256-Bit-Blockchiffre ($\mathcal{M} = \mathcal{K} = \mathcal{T} = \mathbb{F}_2^{256}$) mit $R = 36$ Runden, konzipiert als dreidimensionales $4 \times 4 \times 4$-SPN in Bitslicedarstellung. Das Design adressiert drei strukturelle Beschränkungen klassischer 128-Bit-Blockchiffren:

1. **Geburtstagsgrenze der Blockgröße**: Die Erweiterung von 128 auf 256 Bit verschiebt die Geburtstagsgrenze der Blockkollisionen von $2^{64}$ auf $2^{128}$ Blöcke und vergrößert damit die Sicherheitsmarge bei sehr großvolumigen Sitzungen oder zufälligen Initialisierungsvektoren erheblich, ohne Kollisionsfragen oberhalb dieser Grenze grundsätzlich aufzuheben.
2. **Algorithmische Konstantzeit und Maskierbarkeit**: Durch Verzicht auf 8-Bit-Nachschlagetabellen zugunsten der involutorischen 4-Bit-S-Box $S_{\mathrm{nb},2}$ in Bitslicedarstellung (multiplikative Tiefe 2, sechs Multiplikationsgatter `AND`) bleibt der Datenpfad algorithmisch frei von geheimnisabhängigen Speicherzugriffen und Verzweigungen.
3. **Natives Tweak- und Schlüsselkonzept**: Anstelle nachgelagerter Betriebsmodi wie XTS integriert die Blockchiffre einen öffentlichen 256-Bit-Tweak über ein partielles Injektionsschema nach dem Prinzip von `SKINNY` (`128` Bit pro Runde in die Lanes $x \in \{0, 1\}$) sowie einen vollständig diffundierenden, bijektiven Schlüsselfahrplan ohne lineare Teleskopsumme und ohne Unterraumdefizit.

Wir stufen **Aether-256 v0.4** ausdrücklich als **kryptographischen Forschungskandidaten** ein, nicht als produktiv einsetzbaren Standard. Alle Sicherheitsaussagen im Kern stützen sich auf algebraisch bewiesene Komponenteneigenschaften, exakte Unterraumspektren sowie reproduzierbare Untergrenzen aus MILP mit `SciPy 1.18.0` (HiGHS, `mip_rel_gap=0.0`).

### 1.2 Einordnung in die Literatur

| Chiffre | Block / Schlüssel / Tweak (Bit) | S-Box | Involutorischer Kern | Diffusionsgeometrie | Tweakinjektion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AES-256` | 128 / 256 / 0 | 8-Bit (Inversion über $\mathbb{F}_{2^8}$) | Nein (`InvMixColumns`) | 2D ($4 \times 4$ Bytes) | Keine |
| `Rijndael-256` | 256 / 256 / 0 | 8-Bit (Inversion über $\mathbb{F}_{2^8}$) | Nein | 2D ($4 \times 8$ Bytes) | Keine |
| `NOEKEON` | 128 / 128 / 0 | 4-Bit ($\gamma$, $\beta = 16$) | Ja (bis auf Konstanten) | Eindimensionales Bitslice mit `Theta` | Keine |
| `SKINNY-128` | 128 / 128..384 / Tweakey | 8-Bit | Nein | 2D ($4 \times 4$ Bytes) | Halber Zustand (Zeilen 0, 1) |
| `Deoxys-BC` | 128 / 128..256 / Tweakey | 8-Bit (AES) | Nein | 2D ($4 \times 4$ Bytes) | Vollzustand nach STK |
| `QARMA-128` | 128 / 256 / 128 | 4-Bit | Reflektorarchitektur | 2D ($4 \times 4$ Bytes) | Tweakfahrplan mit Alphafaktor |
| `PRINCE` | 64 / 128 / 0 | 4-Bit | Reflektion | 2D ($4 \times 4$ Nibbles) | Keine |
| `Saturnin` | 256 / 256 / 0 | 4-Bit (2 S-Boxen) | Nein | 3D ($4 \times 4 \times 4$ Nibbles) | Keine (Superrunden) |
| **Aether-256 v0.4** | **256 / 256 / 256** | **4-Bit ($S_{\mathrm{nb},2}$, $\beta = 6$)** | **Ja ($S_{\mathrm{nb},2}$ und $H$)** | **3D ($4 \times 4 \times 4$ Nibbles)** | **Halber Zustand ($x \in \{0,1\}$)** |

### 1.3 Entwurfsevolution durch quantitative Falsifikation (v0.1 -> v0.2 -> v0.3 -> v0.4)

| Version | Identifizierte Schwäche (Falsifikation) | Konkrete Korrektur | Quantitativer Effekt |
| :--- | :--- | :--- | :--- |
| `v0.1 -> v0.2` | Schlüsselfahrplan ohne `ShiftY`/`ShiftZ` zerfiel in 16 isolierte 16-Bit-Säulen. | 4 volle Vorrunden + volle Rundenfunktion + Feed-Forward im Schlüsselfahrplan. | Flip eines Schlüsselbits trifft 16/16 Säulen in $RK_0$. |
| `v0.1 -> v0.2` | Vollständige Tweakinjektion erlaubte TK1-Auslöschungen (`rotl21 R=8 <= 31`, `affine_3d R=4 = 6`). | Partielle 128-Bit-Tweakinjektion ($x \in \{0, 1\}$) + `half_aff` + Erhöhung auf $R=36$. | TK1-MILP ($R=6$): `23` S-Boxen; $R=36 \ge 138$ (Gewicht $\ge 276$). |
| `v0.1 -> v0.2` | Multiplikatoren $(\alpha^1, \alpha^2, \alpha^4, \alpha^8)$ hatten Exponentensumme $15 \equiv 0 \pmod{15}$ (Periode 4). | Wechsel auf $(\alpha^1, \alpha^2, \alpha^3, \alpha^5)$ mit Summe $11$, $\gcd(11, 15) = 1$. | Periode des Tweaks mit lauter Einsen stieg von 4 auf 60; weniger `mul_alpha`. |
| `v0.2 -> v0.3` | `half_aff` (Zyklen $4 + 5 \times 12$) hatte Ordnung 60 mit 20-Bit-Kern bei $d=5$ (`dim ker(L^5 - I) = 20`). | Ersatz durch `half_p64_lfsr` (64er-Zyklus $m=7$ + Tap über ein Nibble `out[0] ^= out[5]`). | $\dim \ker(L^d - I) = 0$ für $1 \le d \le 464$, $d_{\min} = 465$; TK1 ($R=36$) $\ge 144$ (Gewicht $\ge 288$). |
| `v0.2 -> v0.3` | Linearer Feed-Forward erzeugte Teleskopsumme $\bigoplus_{r=0}^j RK_r = K \oplus KS_j$. | Nichtlinearer Feed-Forward: $RK_0 = KS_0 \oplus \gamma(K)$, $RK_r = KS_r \oplus \gamma(KS_{r-1})$. | Lineare Teleskopsumme für alle $j = 1 \dots 35$ gebrochen. |
| **`v0.3 -> v0.4`** | **Feed-Forward mit identischer S-Box-Ausgabe auf beiden Seiten ($RK_r = (H P_r + I)\gamma(KS_{r-1}) \oplus RC_r$) erzeugte exakt 32-Bit-Rangdefizit (`224/256`); Vorrundenschleife endete auf `ShiftZ` genau wie `r=1`.** | **Direkte bijektive Rundenschlüssel $RK_r = KS_r$ ohne Feed-Forward sowie konsequent alternierende Vorrunden $\text{Shift}_{w+1}$ (`Z, Y, Z, Y` -> `Z, Y, ...`).** | **Voller binärer Rang `256/256`, `0` affine Ebenenparitäten, keine Teleskopsumme, rückwärts berechenbar per `inv_key_step`; `RK-SK R=6` beweist exakt `OPT = 96` (`w >= 192`).** |
| **`v0.3 -> v0.4`** | **NOEKEON $\gamma$ hatte Boomeranguniformität $\beta = 16$ (zwei Schalter mit Wahrscheinlichkeit 1) und zwei Koordinaten vom Grad 2 (`y3`, `y2`).** | **Einsatz von $S_{\mathrm{nb},2}$ (Normalbasiskonjugation der Inversion über $\mathbb{F}_{16}$ mit Verschiebung `2`) und beweisbar optimaler 6-AND-Schaltung bei Tiefe 2.** | **Involution bleibt erhalten; $\beta$ fällt von `16` auf `6` (`0` Schalter mit Wahrsch. 1); Boomerang über 2 Spaltenrunden sinkt von `128/256` (`2^-1.000`) auf `40/256` (`2^-2.678`); alle 15 Komponenten Grad `3`; `15/16` Monome in $\mathbb{F}_{16}[x]$; `0 -> 0` eliminiert.** |

---

## 2. Formale Spezifikation von Aether-256 v0.4

### 2.1 Zustandsdarstellung und kanonische Packung

Ein Eingabeblock $B = (B[0], B[1], \dots, B[31]) \in \{0, \dots, 255\}^{32}$ von 32 Bytes wird in 64 Nibbles $n[0], \dots, n[63] \in \mathbb{F}_2^4$ in Nibbleordnung nach Little Endian zerlegt:

$$n[2i] = B[i] \bmod 16, \qquad n[2i+1] = \left\lfloor \frac{B[i]}{16} \right\rfloor \qquad (0 \le i < 32)$$

Die dreidimensionale Zustandsgeometrie $A[x, y, z]$ mit $(x, y, z) \in \{0, 1, 2, 3\}^3$ korrespondiert über die lineare Indexabbildung

$$\text{idx}(x, y, z) = 16x + 4y + z \in \{0, \dots, 63\}$$

mit vier 64-Bit-Bitsliceregistern $(r_3, r_2, r_1, r_0) \in (\mathbb{F}_2^{64})^4$, sodass Bit $\text{idx}(x, y, z)$ von $r_k$ genau das $k$-te Bit ($k \in \{0, 1, 2, 3\}$, mit $r_3$ als MSB und $r_0$ als LSB) des Nibbles $A[x, y, z]$ trägt. Die vier $x$-Ebenen ($x = 0, 1, 2, 3$) bilden exakt die vier zusammenhängenden 16-Bit-Lanes jedes 64-Bit-Registers. Die Injektionsmaske für partielle Tweakaddition umfasst ausschließlich die Lanes $x \in \{0, 1\}$:

$$\text{INJ\_MASK} = \texttt{0x00000000FFFFFFFF}_{16}$$

### 2.2 Gesamtaufbau (Datenpfad, Schlüsselfahrplan und Tweakfahrplan)

```mermaid
flowchart TD
    K["Master Key K (256 Bit)"] --> KW["4 Alternating Whitening Rounds (Sub + Shift_{w+1} + MixX + RC_init)"]
    KW -->|"KS_0 = RK_0"| ART
    KW --> KS_loop["Round r=1..36 (Sub + Shift_r + MixX + RC_ks)"]
    KS_loop -->|"RK_r = KS_r (direct bijection, rank 256)"| ART

    T0["Public Tweak T_0 (256 Bit)"] --> PT["P_T: 64-cycle affine perm (m=7, c=(1,2,3,5), pi=[2,3,1,0])"]
    PT --> TM["TweakMul: lane-wise (alpha, alpha^2, alpha^3, alpha^5)"]
    TM --> TAP["1-nibble LFSR tap: out[0] ^= out[5]"]
    TAP -->|"T_r"| MASK["Mask lanes x in {0,1} (INJ_MASK)"]

    P["Plaintext P (256 Bit)"] --> ART["AddRoundTweakey: S ^= RK_r ^ (T_r & INJ_MASK)"]
    MASK --> ART
    ART --> SUB["SubNibbles (involutory S_nb2, 6 AND, depth 2)"]
    SUB --> SHF["Shift_r: ShiftY (r even) / ShiftZ (r odd)"]
    SHF -->|"r = 0..34"| MIX["MixX (involutory 4x4 MDS H over GF(2^4))"]
    MIX --> ART
    SHF -->|"r = 35 (last round omits MixX)"| POST["Post-Whitening: S ^= RK_36 ^ (T_36 & INJ_MASK)"]
    POST --> C["Ciphertext C (256 Bit)"]
```

### 2.3 Rundenfunktionen (Verschlüsselung und Entschlüsselung)

Eine vollständige Runde $r \in \{0, \dots, 35\}$ transformiert den Zustand $S$ gemäß:

1. **AddRoundTweakey**:
   $$S \leftarrow S \oplus RK_r \oplus \left(T^{(r)} \mathbin{\&} \text{INJ\_MASK}\right)$$
2. **SubNibbles ($S_{\mathrm{nb},2}$)**: Parallele Anwendung der involutorischen 4-Bit-S-Box $S_{\mathrm{nb},2}$ auf alle 64 Nibbles über eine beweisbar optimale Bitsliceschaltung der multiplikativen Tiefe `2` (mit `6 AND`, `13 XOR`, `2 NOT`, `0` Vorstufen mit `XOR` vor Ebene 1, $M_{64} = 2^{64} - 1$ und $(x_3, x_2, x_1, x_0) = (r_3, r_2, r_1, r_0)$):
   ```text
   x1 ^= M64            // NOT 1
   p0 = x0 & x3         // AND 1 (Tiefe 1)
   p1 = x1 & x2         // AND 2 (Tiefe 1)
   u  = x0 ^ x1         // XOR 1
   v  = x2 ^ x3         // XOR 2
   q0 = p1 & x0         // AND 3 (Tiefe 2)
   q1 = p0 & x1         // AND 4 (Tiefe 2)
   q2 = (p1 ^ x0) & v   // AND 5 (Tiefe 2), XOR 3
   q3 = (p0 ^ u)  & v   // AND 6 (Tiefe 2), XOR 4
   y0 = u ^ p1 ^ q1     // XOR 5, 6
   y1 = x1 ^ p0 ^ q0    // XOR 7, 8
   y2 = y0 ^ x3 ^ p0 ^ q2  // XOR 9, 10, 11
   y3 = y1 ^ x2 ^ q3    // XOR 12, 13
   y1 ^= M64            // NOT 2
   return (y3, y2, y1, y0)
   ```
3. **Alternierende Ebenenverschiebung ($\text{Shift}_r$)**:
   - Für gerade Runden ($r \bmod 2 = 0$), **`ShiftY`**: $(x, y, z) \mapsto (x, (y + x) \bmod 4, z)$, Linksrotation jeder 16-Bit-Lane $x$ um $4x$ Bit.
   - Für ungerade Runden ($r \bmod 2 = 1$), **`ShiftZ`**: $(x, y, z) \mapsto (x, y, (z + x) \bmod 4)$, Linksrotation jedes 4-Bit-Nibbles in Lane $x$ um $x$ Bit.
4. **MixX ($H$)**: Für $r \in \{0, \dots, 34\}$ (in der letzten Runde $r = 35$ weggelassen) wirkt auf jede der 16 Säulen $(y, z)$ entlang $x$ die involutorische $4 \times 4$-MDS-Matrix über $\mathbb{F}_{2^4} = \mathbb{F}_2[\alpha]/(\alpha^4 + \alpha + 1)$:
   $$H = \operatorname{had}(1,\; \alpha,\; \alpha^2,\; \alpha + \alpha^2) = \begin{pmatrix} 1 & 2 & 4 & 6 \\ 2 & 1 & 6 & 4 \\ 4 & 6 & 1 & 2 \\ 6 & 4 & 2 & 1 \end{pmatrix}_{16}$$
5. **Post-Whitening**: Nach Runde 35 folgt $C \leftarrow S \oplus RK_{36} \oplus (T^{(36)} \mathbin{\&} \text{INJ\_MASK})$.

Da $S_{\mathrm{nb},2}^{-1} = S_{\mathrm{nb},2}$ und $H^{-1} = H$ gilt, nutzt die **Entschlüsselung** identische Schaltungen für `SubNibbles` und `MixX` in umgekehrter Rundenreihenfolge ($r = 35 \dots 0$) mit `InvShiftY` und `InvShiftZ`.

### 2.4 Rundenkonstanten und bijektiver Schlüsselfahrplan (v0.4)

Die Rundenkonstanten entstammen unverändert dem maximalperiodischen 16-Bit-LFSR nach Galois ($x^{16} + x^{14} + x^{13} + x^{11} + 1$, Maske $\texttt{0xB400}_{16}$, Startwert $\texttt{0x0001}_{16}$, Periode `65.535`), das ausschließlich Lane $x = 0$ jeder Konstante $RC_i$ speist.

#### Diagnose des Rangdefizits in v0.3 und Korrektur in v0.4

In v0.3 war $KS_r = H P_r(\gamma(KS_{r-1})) \oplus RC_r$ mit dem Feed-Forward $RK_r = KS_r \oplus \gamma(KS_{r-1})$ gekoppelt, woraus direkt $RK_r = (H P_r + I)\gamma(KS_{r-1}) \oplus RC_r$ folgte. Da jede Spaltensumme von $H$ eins ist und `ShiftY` bzw. `ShiftZ` die jeweiligen Ebenen erhalten, wiesen $(H \cdot \mathrm{ShiftY} + I)$ und $(H \cdot \mathrm{ShiftZ} + I)$ exakt den binären Rang **`224/256`** (Kerndimension **`32`**) auf. Jeder Rundenschlüssel $RK_r$ ($r \ge 1$) lag damit zwangsläufig in einem bekannten 224-Bit-affinen Unterraum ($\bigoplus_{x,y} RK_r[x,y,z] = \bigoplus_{x,y} RC_r[x,y,z]$ für gerade $r$). Zudem endeten die Vorrunden von v0.3 bei $w = 3$ auf `ShiftZ`, sodass beim Übergang auf $r = 1$ (`ShiftZ`) zweimal hintereinander entlang derselben $z$-Achse geschoben wurde.

**Aether-256 v0.4** behebt beide Mängel gleichzeitig durch zwei präzise Anpassungen:

1. **Strikte Alternanz der Vorrunden ($\text{Shift}_{w+1}$)**:
   $$S^{(0)} = K, \qquad S^{(w+1)} = \operatorname{MixX}(\operatorname{Shift}_{w+1}(S_{\mathrm{nb},2}(S^{(w)}))) \oplus RC_{\text{init}}[w] \qquad (w = 0, 1, 2, 3)$$
   Damit durchlaufen alle `40` Runden des Schlüsselfahrplans (`Z, Y, Z, Y` in der Vorrunde, danach `Z, Y, Z, ...` für $r = 1 \dots 36$) ausnahmslos alternierende Achsen und besitzen in jeder Runde $r \ge 0$ die entgegengesetzte Achsparität zu Datenrunde $r$ (`Shift_0 = ShiftY`).
2. **Direkte bijektive Rundenschlüssel ($RK_r = KS_r$)**:
   $$RK_0 = KS_0 = S^{(4)}, \qquad RK_r = KS_r = \operatorname{MixX}(\operatorname{Shift}_r(S_{\mathrm{nb},2}(KS_{r-1}))) \oplus RC_{\text{ks}}[r] \qquad (r = 1, \dots, 36)$$

**Konsequenzen**:
- **Voller 256-Bit-Rang**: Die lineare Abbildung $H \cdot \mathrm{Shift}_r$ hat für beide Paritäten den exakten Rang **`256/256`** (Kerndimension `0`). Die in v0.3 vorhandenen Ebenenparitäten entfallen vollständig (verifiziert über `4318/4608` abweichende Ebenen über 32 zufällige Schlüssel).
- **Keine lineare Teleskopsumme**: $\bigoplus_{i=0}^j RK_i \neq K \oplus RK_j$ für alle $j = 1 \dots 35$.
- **Rückwärtsberechnung ohne Speicherung aller Schlüssel (`inv_key_step`)**: Durch Kenntnis von $RK_{36}$ lassen sich sämtliche Vorrundenschlüssel rückwärts über $KS_{r-1} = S_{\mathrm{nb},2}(\operatorname{Shift}_r^{-1}(H(RK_r \oplus RC_r)))$ direkt bei der Entschlüsselung berechnen (verifiziert für alle `36` Runden und `4` Vorrunden bis zurück zu $K$ auf `32/32` Zufallsschlüsseln).
- **Bewusste Abwägung zur Invertierbarkeit**: Wie bei `AES-128`, `SKINNY` und `Saturnin` erlaubt ein vollständig kompromittierter einzelner Rundenschlüssel $RK_r$ die Umkehrung des Schlüsselfahrplans zu $K$. Gegenüber einem skalierten Feed-Forward $KS_r \oplus \alpha \cdot S(KS_{r-1})$ (der zwar Rang `256/256` hätte, aber wegen Bijektivität von $(H P_r + \alpha I)$ ebenfalls aus einem $RK_r$ invertierbar bleibt) vermeidet die direkte Wahl $RK_r = KS_r$ unnötige Komplexität und vergrößert gleichzeitig die bewiesene Related-Key-MILP-Schranke im Modell `RK-SK R=6`.

### 2.5 Tweakfahrplan `half_p64_lfsr` (v0.3/v0.4 unverändert)

Unverändert gegenüber v0.3 transformiert $T^{(r+1)} = L(T^{(r)}) = \operatorname{Tap}(\operatorname{TweakMul}(P_T(T^{(r)})))$ den 256-Bit-Tweak linear über $\mathbb{F}_2^{256}$ mittels der verzweigungsfreien 64er-Zykluspermutation $P_T$ ($x' = \pi(x) = (2,3,1,0)[x]$, $u' = (7u + c_x) \bmod 16$ mit $c=(1,2,3,5)$), der Multiplikation mit $(\alpha, \alpha^2, \alpha^3, \alpha^5)$ und dem dreieckigen Tap `out[0] ^= out[5]`.

---

## 3. Algebraische und kryptographische Analyse der Kernbausteine

### 3.1 S-Box $S_{\mathrm{nb},2}$: Normalbasiskonjugation, Optimalität, ANF und Tabellen (P1.1)

Anstatt die rohe Inversion $S_{\mathrm{raw}}(x) = x^{-1}$ über $\mathbb{F}_2[\alpha]/(\alpha^4 + \alpha + 1)$ zu verwenden (die ein einziges Monom $x^{14}$ über $\mathbb{F}_{16}[x]$ und den Nullfixpunkt $0 \mapsto 0$ besitzt), wählt v0.4 die **normalbasiskonjugierte und verschobene Inversion** über die Turmfeldnormalbasis $\mathcal{B} = \{\omega\alpha, \omega^2\alpha, \omega, \omega^2\} = \{12, 14, 6, 7\}$ von $\mathbb{F}_{(2^2)^2}$ (mit $\omega = \alpha^5 = 6$):

$$S_{\mathrm{nb},2}(u) = \bigl(T^{-1} \circ S_{\mathrm{raw}} \circ T\bigr)(u \oplus 2) \oplus 2$$

| $x$ | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` | `A` | `B` | `C` | `D` | `E` | `F` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $S_{\mathrm{nb},2}(x)$ | `D` | `8` | `2` | `7` | `C` | `F` | `A` | `3` | `1` | `B` | `6` | `9` | `4` | `0` | `E` | `5` |

#### Vergleich der Kandidaten für die S-Box (NOEKEON $\gamma$, $S_{\mathrm{raw}}$ und $S_{\mathrm{nb},2}$)

| Eigenschaft | NOEKEON $\gamma$ (v0.3) | Rohe Inversion $S_{\mathrm{raw}}$ | **$S_{\mathrm{nb},2}$ (v0.4)** |
| :--- | :--- | :--- | :--- |
| Bijektiv & involutorisch | Ja | Ja | **Ja** |
| Differentielle Uniformität ($\mathrm{DU}$) | `4` | `4` | **`4`** |
| Maximaler Walshwert ($\max \|\mathrm{WHT}\|$) | `8` | `8` | **`8`** |
| Algebraischer Grad aller 15 Komponenten | min `2`, max `3` (`y3, y2` Grad `2`) | **alle 15 Grad `3`** | **alle 15 Grad `3`** |
| Boomeranguniformität ($\beta$) | `16` | **`6`** | **`6`** |
| Boomerangschalter mit Wahrsch. `1` | `2` | **`0`** | **`0`** |
| Max. lokale Boomerangwahrscheinlichkeit (1 Runde) | `100 %` | **`37,5 %`** | **`37,5 %`** |
| Fixpunkte (Minimum über $\mathrm{GL}(4,2)$ = `2`) | `4` (`{2, 4, 9, D}`) | `2` (`{0, 1}`, Nullfixpunkt!) | **`2` (`{2, E}`, kein `0 -> 0`)** |
| Besetzte Monome über $\mathbb{F}_{16}[x]$ | dicht | `1/16` ($x^{14}$ allein) | **`15/16` (theoretisches Max.)** |
| Bitslicekosten (Tiefe 2) | `4 AND`, Tiefe `2` | erfordert Basistransformation | **`6 AND`, `13 XOR`, `2 NOT`, Tiefe `2` (0 Basis-XOR)** |

#### Bewiesene Klassifikations- und Optimalitätsergebnisse (P1.1)

1. **Minimale Fixpunktanzahl über ganz $\mathrm{GL}(4,2)$**: Eine erschöpfende Prüfung aller `20.160` regulären $4\times 4$-Binärmatrizen $M \in \mathrm{GL}(4,2)$ und aller 16 Konstanten $d$ für Involutionen $M \cdot S_{\mathrm{raw}}(u) \oplus d$ liefert ausschließlich `15` Involutionen mit **2 Fixpunkten** und `3` mit **6 Fixpunkten**. Null Fixpunkte sind in der gesamten affinen Äquivalenzklasse der Inversion über $\mathbb{F}_{16}$ mathematisch ausgeschlossen; $S_{\mathrm{nb},2}$ erreicht das globale Minimum `2` und bricht die Fixierung auf `0` und `F` ($S_{\mathrm{nb},2}(0) = \texttt{0xD}$, $S_{\mathrm{nb},2}(\texttt{0xF}) = \texttt{0x5}$). Gleichzeitig wurde über alle `20.160` linearen involutorischen Konjugierten $A^{-1} \circ S_{\mathrm{raw}} \circ A$ geprüft, dass keine Konjugierte die Verzweigungszahl $\mathcal{B}_d = 3$ oder $\mathcal{B}_l = 3$ erreicht (`0` Treffer).
2. **Zerstörung des einzigen invarianten 2D-Unterraums durch `MixX`**: Die einzige zweidimensionale affine Nebenklasse, die unter $S_{\mathrm{nb},2}$ invariant bleibt, ist $C = \{2, 6, 10, 14\}$. Da die Koeffizienten $\{1, 2, 4, 6\}$ von $H$ den Unterraum $V = \{0, 4, 8, 12\}$ aus seiner Lage drehen, umfasst die Nibble-0-Projektion von $H(C^4)$ bereits nach einer einzigen Anwendung von `MixX` alle **`16/16`** Werte von $\mathbb{F}_{16}$. Zudem wird hier ausdrücklich festgehalten, dass Rundenschlüssel Fixpunktinvarianten der S-Box nicht automatisch vollständig brechen; entscheidend ist die Kopplung mit der nicht invarianten Diffusionsschicht `H` und asymmetrischen Konstanten.
3. **Unbedingter Optimalitätsbeweis für `6 AND` bei multiplikativer Tiefe 2**: Aus der exakten ANF von $S_{\mathrm{nb},2}$ (verifiziert über die Möbiustransformation)
   $$
   \begin{aligned}
   y_3 &= 1 \oplus x_1 \oplus x_1 x_2 \oplus x_0 x_1 x_2 \oplus x_3 \oplus x_0 x_3 \oplus x_1 x_3 \oplus x_0 x_2 x_3 & (\deg = 3) \\
   y_2 &= 1 \oplus x_0 \oplus x_1 \oplus x_0 x_2 \oplus x_3 \oplus x_0 x_3 \oplus x_0 x_1 x_3 \oplus x_2 x_3 \oplus x_1 x_2 x_3 & (\deg = 3) \\
   y_1 &= x_1 \oplus x_0 x_2 \oplus x_0 x_1 x_2 \oplus x_0 x_3 & (\deg = 3) \\
   y_0 &= 1 \oplus x_0 \oplus x_1 \oplus x_2 \oplus x_1 x_2 \oplus x_0 x_3 \oplus x_0 x_1 x_3 & (\deg = 3)
   \end{aligned}
   $$
   ergibt sich unmittelbar, dass die kubischen Terme von $(y_1,\; y_0,\; y_3 \oplus y_1,\; y_2 \oplus y_0)$ exakt die vier Basisvektoren $(x_0 x_1 x_2,\; x_0 x_1 x_3,\; x_0 x_2 x_3,\; x_1 x_2 x_3)$ über $\mathbb{F}_2$ aufspannen (**kubischer Rang = 4**). Bei multiplikativer Tiefe `2` erzeugt jedes Gatter der Ebene 1 höchstens eine Form vom Grad `2`. Mit nur einem `AND` in Ebene 1 ($p_0 = L_a L_b$) spannt die Menge $\{p_0 L_c : L_c \in (\mathbb{F}_2^4)^*\}$ im Quotienten $(\mathbb{F}_2^4)^* / \langle L_a, L_b \rangle$ höchstens einen **2-dimensionalen** kubischen Teilraum auf und kann den 4-dimensionalen kubischen Raum von $S_{\mathrm{nb},2}$ nicht erreichen. Daher sind **mindestens `2` Gatter in Ebene 1** und **mindestens `4` Gatter in Ebene 2** zwingend erforderlich. Schaltung #3 erreicht exakt diese untere Schranke (`2 + 4 = 6 AND`) bei `13 XOR` und `2 NOT`.

#### Exakte Tabellen von $S_{\mathrm{nb},2}$ (DDT, LAT und BCT)

- **DDT**: $\mathrm{DU} = 4$, $\mathcal{B}_d = 2$, nichttriviales Histogramm `{0: 120, 2: 90, 4: 15}`.
- **LAT (`WHT`)**: $\max |\mathrm{WHT}| = 8$, $\mathcal{B}_l = 2$, nichttriviales Histogramm `{0: 75, 4: 120, 8: 30}`.
- **BCT**: $\beta(S_{\mathrm{nb},2}) = 6$, nichttriviales Histogramm `{0: 120, 2: 60, 4: 15, 6: 30}`.

```text
S_nb2 DDT(dx, dy) [16x16]:
  0:  16   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  1:   0   0   0   2   2   4   0   0   0   2   2   2   0   0   0   2
  2:   0   0   2   0   0   2   2   2   0   0   2   0   2   0   0   4
  3:   0   2   0   0   0   2   0   0   2   0   4   0   0   2   2   2
  4:   0   2   0   0   2   2   0   2   4   0   0   2   2   0   0   0
  5:   0   4   2   2   2   0   0   2   0   0   0   0   0   2   0   2
  6:   0   0   2   0   0   0   0   2   2   2   0   2   0   0   4   2
  7:   0   0   2   0   2   2   2   0   0   0   0   2   0   4   2   0
  8:   0   0   0   2   4   0   2   0   2   0   0   0   2   0   2   2
  9:   0   2   0   0   0   0   2   0   0   2   0   4   2   2   0   2
  A:   0   2   2   4   0   0   0   0   0   0   2   2   2   0   2   0
  B:   0   2   0   0   2   0   2   2   0   4   2   0   0   0   2   0
  C:   0   0   2   0   2   0   0   0   2   2   2   0   4   2   0   0
  D:   0   0   0   2   0   2   0   4   0   2   0   0   2   2   2   0
  E:   0   0   0   2   0   0   4   2   2   0   2   2   0   2   0   0
  F:   0   2   4   2   0   2   2   0   2   2   0   0   0   0   0   0

S_nb2 WHT(a, b) [16x16]:
  0:  16   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  1:   0   8   0  -8  -4  -4  -4  -4   0   0   0   0   4  -4   4  -4
  2:   0   0   8   8   0   0   0   0  -4   4   4  -4   4  -4   4  -4
  3:   0  -8   8   0  -4  -4  -4  -4   4  -4  -4   4   0   0   0   0
  4:   0  -4   0  -4   4   0   4   0   0   4  -8  -4  -4   0   4  -8
  5:   0  -4   0  -4   0   4   0   4   8   4   0  -4   8  -4   0   4
  6:   0  -4   0  -4   4   0  -4   8  -4  -8   4   0   0  -4   0  -4
  7:   0  -4   0  -4   0   4   8  -4  -4   0   4   8   4   0   4   0
  8:   0   0  -4   4   0   8  -4  -4  -4  -4  -8   0   4  -4   0   0
  9:   0   0   4  -4   4   4  -8   0  -4   4   0   0   0   8   4   4
  A:   0   0   4  -4  -8   0   4   4  -8   0  -4  -4   0   0  -4   4
  B:   0   0  -4   4  -4  -4   0   8   0   0  -4   4   4   4   8   0
  C:   0   4   4   0  -4   8   0   4   4   0   0   4   0   4  -4  -8
  D:   0  -4  -4   0   0  -4  -4   0  -4   8   0   4   4   0  -8  -4
  E:   0   4   4   0   4   0   0   4   0   4  -4   8  -4  -8   0   4
  F:   0  -4  -4   0  -8   4  -4   0   0   4   4   0  -8  -4   4   0

S_nb2 BCT(Delta_i, Delta_o) [16x16]:
  0:  16  16  16  16  16  16  16  16  16  16  16  16  16  16  16  16
  1:  16   0   0   2   2   4   0   0   0   2   6   2   0   0   0   6
  2:  16   0   2   0   0   6   2   2   0   0   6   0   2   0   0   4
  3:  16   2   0   0   0   6   0   0   2   0   4   0   0   2   2   6
  4:  16   2   0   0   6   2   0   2   4   0   0   2   6   0   0   0
  5:  16   4   6   6   2   0   0   2   0   0   0   0   0   2   0   2
  6:  16   0   2   0   0   0   0   6   2   6   0   2   0   0   4   2
  7:  16   0   2   0   2   2   6   0   0   0   0   6   0   4   2   0
  8:  16   0   0   2   4   0   2   0   6   0   0   0   6   0   2   2
  9:  16   2   0   0   0   0   6   0   0   2   0   4   2   6   0   2
  A:  16   6   6   4   0   0   0   0   0   0   2   2   2   0   2   0
  B:  16   2   0   0   2   0   2   6   0   4   2   0   0   0   6   0
  C:  16   0   2   0   6   0   0   0   6   2   2   0   4   2   0   0
  D:  16   0   0   2   0   2   0   4   0   6   0   0   2   2   6   0
  E:  16   0   0   2   0   0   4   2   2   0   2   6   0   6   0   0
  F:  16   6   4   6   0   2   2   0   2   2   0   0   0   0   0   0
```

### 3.2 MDS-Matrix $H$ über $\mathbb{F}_{2^4}$ und $\mathbb{F}_2^{16}$

Sei $H = \operatorname{had}(c_0, c_1, c_2, c_3)$ mit $(c_0, c_1, c_2, c_3) = (1, \alpha, \alpha^2, \alpha + \alpha^2)$ über $\mathbb{F}_2[\alpha]/(\alpha^4 + \alpha + 1)$:

1. **Involution**: Aus der Hadamardstruktur über Charakteristik 2 gilt $H^2 = \left(\sum_{i=0}^3 c_i\right)^2 I_4$. Mit $1 + \alpha + \alpha^2 + (\alpha + \alpha^2) = 1$ folgt **$H^2 = I_4$** und **$\det(H) = 1$**.
2. **MDS-Eigenschaft (alle `69` nichtleeren quadratischen Untermatrizen regulär)**:
   - Alle `16` Einträge ($1 \times 1$-Minoren) liegen in $\{1, \alpha, \alpha^2, \alpha + \alpha^2\} \neq 0$.
   - Die `36` Determinanten aller $2 \times 2$-Untermatrizen verteilen sich auf exakt **neun** verschiedene Nichtnullwerte in $\mathbb{F}_{2^4}$:
     - **Hauptminoren ($r = c$)** der Form $c_i^2 + c_j^2$: Elemente **`{2, 5, 6}`** ($\alpha,\; \alpha^2 + 1,\; \alpha^2 + \alpha$).
     - **Nebendiagonalpaare** mit zwei gleichen Diagonaleinträgen ($c_i c_j + c_k^2$): Elemente **`{3, 4, 7}`** ($\alpha + 1,\; \alpha^2,\; \alpha^2 + \alpha + 1$).
     - **Gemischte $2 \times 2$-Kreuzdeterminanten**: $c_0 c_2 + c_1 c_3 = \alpha^3 = \mathbf{8}$, $c_0 c_1 + c_2 c_3 = \alpha^3 + 1 = \mathbf{9}$ und $c_0 c_3 + c_1 c_2 = \alpha^3 + \alpha^2 + \alpha = \mathbf{14}$.
     Die vollständige verifizierte Determinantenmenge aller `36` $2 \times 2$-Minoren ist damit **`{2, 3, 4, 5, 6, 7, 8, 9, 14}`**.
   - Wegen $H^{-1} = H$ stimmt jeder der `16` $3 \times 3$-Minoren in Charakteristik 2 mit dem entsprechenden Eintrag von $\operatorname{adj}(H) = H$ überein und ist ebenfalls ungleich `0`.
   - Die Gesamtzahl nichtleerer quadratischer Untermatrizen beträgt $\sum_{k=1}^4 \binom{4}{k}^2 = 16 + 36 + 16 + 1 = \mathbf{69}$, alle regulär; die Verzweigungszahl beträgt **$\mathcal{B}_{\mathbb{F}_{2^4}}(H) = 5$**.
3. **Bitebene ($\mathbb{F}_2^{16}$)**: Als $16 \times 16$-Binärmatrix besitzt $H$ genau **`96` Einsen** und eine erschöpfend über alle $2^{16} - 1$ Nichtnullvektoren verifizierte binäre Verzweigungszahl **$\mathcal{B}_{\mathbb{F}_2}(H) = 6$**.

### 3.3 Dreidimensionale Diffusion und Wide-Trail-Satz (Fixed-Tweak)

Da $S_{\mathrm{nb},2}$ weiterhin eine Bijektion über $\mathbb{F}_2^4$ ist, gelten Satz 1 (Volldiffusion `[4, 16, 64]` nach 3 vollen Runden bzw. `[1, 4, 16, 64]` für `rounds=1..4` ohne abschließendes `MixX`) und der Wide-Trail-Beweis über 4 Runden ($S_0 + S_1 + S_2 + S_3 \ge 25$) im Modell fester Tweaks unverändert fort.

### 3.4 Spektralanalyse des Tweakfahrplans $L \in \text{GL}_{256}(\mathbb{F}_2)$ (P0.1)

Die vollständige Spektralanalyse von $L$ bleibt gegenüber v0.3 identisch: Das Minimalpolynom vom Grad 256 stimmt mit dem charakteristischen Polynom überein ($\mu_L(t) = \chi_L(t) = f_{20}(t)^4 \cdot f_{44}(t)^4$, $\operatorname{ord}(f_{20}) = 465$, $\operatorname{ord}(f_{44}) = 30{,}705$, $\operatorname{ord}(L) = 3{,}807{,}420$, $\dim \ker(L^d - I) = 0$ für alle $1 \le d \le 464$).

**Wichtige Präzisierung**: Das Fehlen kurzer Perioden ($1 \le d \le 464$) bedeutet ausdrücklich **nicht**, dass $L$ keine invarianten Unterräume besitzt. Im Gegenteil beweist die Polynomfaktorisierung $\chi_L(t) = f_{20}(t)^4 \cdot f_{44}(t)^4$ die Existenz nichttrivialer $L$-invarianter Unterräume der Dimensionen **`80`** ($\ker(f_{20}(L)^4)$) und **`176`** ($\ker(f_{44}(L)^4)$). Beseitigt ist gegenüber v0.2 gezielt das kurze periodische Unterraumdefizit kleiner Zyklen wie $d = 5$ (`dim = 20` in v0.2 vs. `0` in v0.3/v0.4).

---

## 4. Quantitative Kryptoanalyse: MILP, Related-Key, Boomerang und Division Property

### 4.1 Truncated-Differential-MILP im Modell SK und TK1

Weil $S_{\mathrm{nb},2}$ identische Nibblebijektivität und identische differentielle Uniformität ($\mathrm{DU} = 4$) besitzt wie $\gamma$, gelten alle Truncated-Differential-Untergrenzen aus [milp_analysis.py](milp_analysis.py) unverändert auch für v0.4:

| Modell / Kandidat | $R=3$ | $R=4$ | $R=5$ | $R=6$ ($p=0 / p=1$) | $R=8$ ($p=0 / p=1$) | Subadditiv $R=36$ | Trailgewicht $R=36$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SK` (Fixed-Tweak) | `9` (`OPT`) | `25` (`OPT`) | `41` (`OPT`) | `60` (`OPT`, 0.40s) | `80` (`OPT`, 2.47s) | **$\ge 360$** (`6x60`) | **$\ge 720$** |
| `v0.2 half_aff` | `1 / 1` | `5 / 5` | `9 / 9` | `23 / 23` (`OPT`) | `dlb = 23 / 23` | $\ge 138$ | $\ge 276$ |
| **`v0.3/v0.4 p64_m7_tap05`** | `1 / 1` | `5 / 5` | `9 / 9` | **`25 / 24` (`OPT`)** | `dlb = 26 / 25` (`inc=46/98`) | **$\ge 144$** (`6x24`) | **$\ge 288$** |

### 4.2 Gekoppeltes MILP für Related-Key und Related-Tweak (P0.2)

In [p0_analysis.py](p0_analysis.py) modelliert `solve_rk_rt_milp` nun den direkten bijektiven Schlüsselfahrplan von v0.4 (`RK_r = KS_r`, Vorrunden mit `Shift_{w+1}`) inklusive konservativer Wide-Trail-Fensterschnitte im Schlüsselpfad (nur wenn $\Delta K \neq 0$ erzwungen wird). Um zu berücksichtigen, dass der Schlüsselfahrplan bei einem festen Schlüsselpaar nur einmal durchlaufen wird und sich nicht direkt wie Datenpfadwahrscheinlichkeiten multipliziert, werden **$n_{\text{key}} / w_{\text{key}}$**, **$n_{\text{data}} / w_{\text{data}}$** und **$w_{\text{combined}}$** strikt getrennt ausgewiesen und zusätzlich Läufe mit reiner Datenpfadoptimierung (`data_only`) durchgeführt:

| Szenario | $R$ | Zielfunktion | Status | Duale Untergrenze (`dlb_wt`) | $n_{\text{key}}$ ($w_{\text{key}}$) | $n_{\text{data}}$ ($w_{\text{data}}$) | $w_{\text{combined}}$ (`[dK, dT]`) | Laufzeit |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `RK-SK (dK != 0)` | 4 | `combined` | **`OPT`** | **`72`** (`>= 144`) | `64` (`128`) | `8` (`16`) | `144` (`[4, 0]`) | 5.17s |
| `RK-RT (dK != 0)` | 4 | `combined` | **`OPT`** | **`72`** (`>= 144`) | `64` (`128`) | `8` (`16`) | `144` (`[4, 2]`) | 15.62s |
| `RK-RT (free)` | 4 | `combined` | **`OPT`** | `5` (`>= 10`) | `0` (`0`) | `5` (`10`) | `10` (`[0, 3]`) | 4.16s |
| `RK-SK (dK != 0)` | 4 | `data_only` | **`OPT`** | **`8`** (`>= 16` Data) | `76` (`152`) | `8` (`16`) | `168` (`[16, 0]`) | 15.12s |
| `RK-RT (dK != 0)` | 4 | `data_only` | `TIMELIM` | `1` (`>= 2` Data) | `212` (`424`) | `9` (`18`) | `442` (`[10, 47]`) | 25.01s |
| `RK-SK (dK != 0)` | 6 | `combined` | **`OPT`** | **`96`** (`>= 192`) | `84` (`168`) | `12` (`24`) | `192` (`[4, 0]`) | 17.86s |
| `RK-RT (dK != 0)` | 6 | `combined` | `TIMELIM` | **`86`** (`>= 172`) | `84` (`168`) | `12` (`24`) | `192` (`[4, 0]`) | 25.01s |
| `RK-RT (free)` | 6 | `combined` | `TIMELIM` | `2` (`>= 4`) | `0` (`0`) | `25` (`50`) | `50` (`[0, 4]`) | 25.01s |

**Interpretation**: Selbst bei vollständig kostenloser Schlüsseldifferenz (`data_only`) erzwingt `RK-SK R=4` optimal mindestens `8` aktive S-Boxen im Datenpfad ($w_{\text{data}} \ge 16$). Im kombinierten Modell schließt v0.4 für `RK-SK R=6` die Dualitätslücke komplett (`OPT = 96`, `dlb_wt >= 192`, gegenüber `dual_lb = 23` in v0.3) und hebt auch die Untergrenze für `RK-RT R=6` von `21` auf `86` (`dlb_wt >= 172`). Kombiniertes Trailgewicht bleibt dennoch eine strukturelle Kennzahl des Modells und darf nicht unbesehen mit der tatsächlichen Angriffskomplexität über viele Datenblöcke gleichgesetzt werden.

### 4.3 Exaktes bitweises DDT-MILP für $S_{\mathrm{nb},2}$ (P0.3)

Für $S_{\mathrm{nb},2}$ wurden **95** exakte lineare Ungleichungen auf den 10-Bit-Tupeln $(\Delta x, \Delta y, p_0, p_1)$ erzeugt und über alle `1.024` Vektoren erschöpfend verifiziert:

| Lauf | $R$ | Status | Incumbent (Gewicht) | Duale Untergrenze | Aktive S-Boxen | Untergrenze (Truncated) | Laufzeit |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `DDT-SK` | 1 | `OPT` | **`2`** | **`2`** | 1 | 2 | 0.08s |
| `DDT-SK` | 2 | `TIMELIM` | `10` | `2` | 5 | 10 | 20.01s |
| `DDT-SK` | 3 | `TIMELIM` | `48` | `2` | 22 | 18 | 20.03s |
| `DDT-SK` | 4 | `TIMELIM` | `188` | `2` | 85 | 50 | 20.03s |
| `DDT-TK1` | 2 | `OPT` | **`0`** | **`0`** | 0 | 0 | 0.23s |
| `DDT-TK1` | 3 | `OPT` | **`2`** | **`2`** | 1 | 2 | 1.18s |

**Wesentlicher Vorbehalt**: Auch für $S_{\mathrm{nb},2}$ findet `DDT-TK1 R=3` optimal einen Bittrail über 3 Runden vom Gewicht `2` (in `1.18s`). Ein bitgenau zulässiger differentieller Trail ist allerdings noch kein Nachweis dafür, dass tatsächlich mindestens ein konkretes Klartextpaar existiert, das sämtliche Rundenbedingungen dieses Trails gemeinsam erfüllt; für größere Rundenanzahlen ($R \ge 4$) bleibt aufgrund der schwachen LP-Relaxation der Paritätsvariablen `2*d` der Einsatz dedizierter Löser für SAT und SMT notwendig.

### 4.4 Vergleichende Boomerang- und Sandwichanalyse über 2 Runden (P1.2)

In [p1_analysis.py](p1_analysis.py) wurden sowohl die BCT über eine Runde als auch die exakte Sandwichwahrscheinlichkeit über eine Spalte ($S \to H \to S$) über alle `65.536` möglichen 16-Bit-Spalteneingaben erschöpfend bestimmt:

| Kandidat | 1R BCT ($\beta$) | Max. Schalter in 1 Runde ($-\log_2 p$) | Schalter $p = 1$ | Exakte Spaltenschaltung über 2 Runden ($S \to H \to S$, 65.536 Spalten) | Aufschlüsselung nach Eintrag $a \in H$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| NOEKEON $\gamma$ (v0.3) | `16` | `1.0000` (`0.000` Bit) | `2` | **`128/256` = `0.50000` (`2^-1.000`)** | $a=1: 128$, $a=4: 48$, $a=2: 32$, $a=6: 16$ |
| Rohe Inversion $S_{\mathrm{raw}}$ | `6` | `0.3750` (`1.415` Bit) | `0` | **`40/256` = `0.15625` (`2^-2.678`)** | $a=1: 40$, $a=6: 32$, $a=2: 0$, $a=4: 0$ |
| **$S_{\mathrm{nb},2}$ (v0.4)** | **`6`** | **`0.3750` (`1.415` Bit)** | **`0`** | **`40/256` = `0.15625` (`2^-2.678`)** | $a=1: 40$, $a=4: 24$, $a=2: 16$, $a=6: 16$ |

**Ergebnis**: Der Wechsel auf $S_{\mathrm{nb},2}$ eliminiert beide deterministischen Schalter vollständig und senkt das exakte Maximum über eine volle Spalte ($S \to H \to S$) um den Faktor **`3.2x`** (`+1.678` Bit pro Spaltenschalter) gegenüber v0.3, bei weiterhin homogener Unterstützung aller vier MDS-Einträge (`16..40/256`, keine degenerierten Nullübergänge).

### 4.5 Bitbasierte Division Property (P1.3)

Ebenfalls in [p1_analysis.py](p1_analysis.py) wurden die minimalen Übergangsmengen der bitbasierten Division Property (nach Xiang et al., ASIACRYPT 2016) sowie erschöpfend auf `256/256` Vektoren verifizierte lineare Ungleichungen für $\gamma$ (`46` minimale Trails, `38` Ungleichungen) und $S_{\mathrm{nb},2}$ (`48` minimale Trails, `32` Ungleichungen) konstruiert:

- **Kompression von Gewicht 3 nach Gewicht 1**: Bei $\gamma$ erreichen nur `2` der `4` Eingabemuster vom Hamming-Gewicht `3` (`1101`, `1110`) ein Ausgabebit vom Gewicht `1`, während `0111` und `1011` wegen der Ausgänge vom Grad `2` ($y_3, y_2$) blockiert sind. Bei **$S_{\mathrm{nb},2}$** erreichen aufgrund des vollen Grades `3` aller 15 Komponenten sämtliche `4/4` Eingänge vom Gewicht `3` ein Ausgangsbit vom Gewicht `1` (`0111 -> {0010, 1000}`, `1011 -> {0001, 0100}`, `1101 -> {1000}`, `1110 -> {0100}`).
- **Auswertung per MILP im Machbarkeitsmodus (Nibble 0, Bits `0..3`)**:
  - **1 aktives Nibble (4 aktive Bits, 252 konstant)**: Sowohl $\gamma$ als auch $S_{\mathrm{nb},2}$ bleiben bei $R = 2$ und $R = 3$ auf allen getesteten Ausgangsbits `BAL` (`<= 0.09s`).
  - **255 aktive Bits (1 konstantes Bit `{0}`)**: Sowohl $\gamma$ als auch $S_{\mathrm{nb},2}$ liefern bei $R = 4$ und $R = 5$ exakt `BAL` auf allen vier getesteten Bits (`0.32s` bzw. `3.72s` für $S_{\mathrm{nb},2}$). Für höhere Runden ($R \ge 6$ im Sättigungsbereich von 255 Bit) werden in P1 noch gezielte Läufe mit SAT ergänzt, um den genauen Übergangspunkt zum Integraldifferentiator zu bestimmen.

---

## 5. Authentifizierte Verschlüsselung: Aether-SIV-256

**Aether-SIV-256** in [aether256.py](aether256.py) bleibt konzeptionell unverändert (5 domänengetrennte Unterschlüssel `LEAF=1`, `NODE=2`, `ROOT=3`, `ENC=4`, `FINAL=5` per tweakbarer Kompression nach Davies und Meyer, binärer Merklebaum mit $10^*$-Padding auf 64-Byte-Blätter, abschließende Kompression des Längenblocks unter `FINAL`, Bindung der Nonce unter `ROOT`, Verschlüsselung per Tweakzähler unter `ENC` und Prüfung per `hmac.compare_digest`), nutzt in v0.4 jedoch intern den gehärteten Kern `S_nb2` und den vollrangigen Schlüsselfahrplan.

**Sicherheitsabgrenzung**: Sowohl die **Resistenz bei wiederholter Nonce (MRAE)** als auch die **Schlüsselbindung nach CMT-4** werden ausdrücklich als **Designziele** geführt. Ein formaler spielbasierter Reduktionsbeweis im Modell einer idealen tweakbaren Blockchiffre (einschließlich unbalancierter Baumhöhen bei ungerader Knotenzahl) ist Gegenstand der offenen P2-Arbeit.

---

## 6. Implementierungs-, Seitenkanal- und Hardwarebewertung

- **Konstantzeitverhalten in Software**: Alle Kernoperationen bleiben algorithmisch frei von geheimnisabhängigen Speicherzugriffen und Kontrollflussverzweigungen. CPython dient ausschließlich als funktionale Referenz; Produktivaussagen erfordern native Implementierungen in C oder Rust inklusive Analyse per `dudect`.
- **AND-Bilanz in Hardware pro 256 Bit Nutzdaten**:

| Metrik (pro 256 Bit Datenblock) | Aether-256 v0.3 ($\gamma$) | **Aether-256 v0.4 ($S_{\mathrm{nb},2}$)** | AES-256 (2 Blöcke, $R=14$) |
| :--- | ---: | ---: | ---: |
| S-Boxen pro Block ($R=36$ bzw. $14$) | `2.304` | `2.304` | `448` |
| `AND`-Gatter pro S-Box | `4` | **`6`** (bewiesenes Minimum bei Tiefe 2) | ca. `32` (Boyar-Peralta) |
| **Unmaskierte `AND`-Gatter gesamt** | `9.216` | **`13.824`** | ca. `14.336` |
| Multiplikative Tiefe der S-Box | `2` | **`2`** (halbe Tiefe vs. AES) | `4` |

Auch mit der stärkeren S-Box $S_{\mathrm{nb},2}$ bleibt die Gesamtzahl unmaskierter `AND`-Gatter pro 256 Bit leicht unterhalb von zwei Blöcken `AES-256` (`13.824` vs. ca. `14.336`) und behält dabei die entscheidende **multiplikative Tiefe `2`** (gegenüber `4` bei AES) sowie die **exakte Involution** für gemeinsame Ver- und Entschlüsselungspfade in Hardware.

---

## 7. Automatisierte Verifikation und offizielle Referenzvektoren von v0.4

Alle Skripte ([verify_core.py](verify_core.py), [milp_analysis.py](milp_analysis.py), [p0_analysis.py](p0_analysis.py), [p1_analysis.py](p1_analysis.py)) wurden nach dem finalen Edit ausgeführt und mit Exit-Code **`0`** bestanden:

| Prüfpunkt | Verifiziertes Ergebnis |
| :--- | :--- |
| S-Box $S_{\mathrm{nb},2}$ | Bijektiv, involutorisch, `DU = 4`, `max|LAT| = 8`, alle 15 Komponenten `deg = 3`, BCT $\beta = 6$ (`{0:120, 2:60, 4:15, 6:30}`), Fixpunkte `[2, 14]`, `15/16` Monome in $\mathbb{F}_{16}[x]$ |
| MDS-Matrix $H$ | $H^2 = I_4$, $\det(H) = 1$, `69/69` reguläre Minoren, `2x2`-Werte `[2, 3, 4, 5, 6, 7, 8, 9, 14]`, $\mathcal{B}_{\mathbb{F}_{2^4}} = 5$, $\mathcal{B}_{\mathbb{F}_2} = 6$ (`96` Einsen) |
| Rundenkonstanten-LFSR | Maximale Periode `65535` verifiziert |
| Tweakfahrplan | Verzweigungsfreies `_permute_word` (`100/100`), Invertierbarkeit (`100/100`), Lanes beim Tweak mit lauter Einsen `4/4`, $\dim \ker(L^d - I) = 0$ ($1 \le d \le 256$ bzw. `464`) |
| Schlüsselfahrplan v0.4 | Exakte Bijektion $K \leftrightarrow RK_{36}$ per `inv_key_step` auf `32/32` Zufallsschlüsseln (`rank = 256/256`), Ebenenparitäten gebrochen (`4318/4608` Ebenen abweichend), keine Teleskopsumme, strikte Alternanz `Shift_{w+1} -> Shift_r` |
| Bitslice vs. Nibbleorakel | Bitgenaue Übereinstimmung auf `100/100` zufälligen `(K, T, PT)`-Tripeln (Ver- und Entschlüsselung) |
| Diffusion & Lawineneffekt | 3 volle Runden `[4, 16, 64]`, `rounds=1..4` `[1, 4, 16, 64]`; Flip eines Schlüsselbits trifft `16/16` Säulen in $RK_0$; Hamming-Mittel (`32` Versuche): `PT=127.09`, `Key=129.34`, `Tweak=127.66` |
| Aether-SIV-256 | Roundtripprüfungen, Schlüsseltrennung durch `FINAL`, Manipulationserkennung an Tag/AD/Nonce/CT, Determinismus |

### Offizielle Referenzvektoren von v0.4 ($R = 36$)

```text
TV1 (all-zero):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = d3c0a601ef164713a54aadf5f8dd756e77c23b1614eb5501bdf162377cfc9571

TV2 (incremental):
  K  = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
  T  = 202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f
  PT = 404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f
  CT = 0fc6fab866c98953fc0b0cd37fa3b39103923434821b25d1c89d0dba45a0e03a

TV3 (1-bit PT flip from TV1):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0100000000000000000000000000000000000000000000000000000000000000
  CT = 91cad0c57b15ca1d8d71df15509a25114d6d82527e675a9f84e14c9ca87c5c4f

TV4 (1-bit Key flip from TV1):
  K  = 0100000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = 74d353732564fbdf22b8b0727724ad3af32f610219e5dae3d53a21d5abb12633

TV5 (1-bit Tweak flip from TV1):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0100000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = 44fbcecf80c346ddd7ab00d6a4ecb8f379102997f8a48bfe738e65f88d001bfd

SIV-TV1 (Aether-SIV-256):
  K   = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
  N   = 808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f
  AD  = 4165746865722d3235362d76302e342d4144
  PT  = 44657465726d696e697374696320534956207061796c6f616420666f722076302e34207265666572656e636520766572696669636174696f6e2e
  CT  = 4456e48cc0174e9ad575a2ac0fb272e7fabdb67031bb8044292daf4e87905f6d84bf5c6c93c00bb8c7b3564c7a5700af3883ea7ec13d1a0f6e31
  TAG = 69f0f1e941cb7721cd70d9273cc5ceb927ae91066d7ed10c5e04e61bafafca20
```

---

## 8. Offene Forschungsfragen und Roadmap (P1 / P2)

| Priorität | Arbeitspaket | Konkretes technisches Ziel |
| :--- | :--- | :--- |
| **P1** | **Externe Löser für SAT und SMT ($R \ge 4$)** | Einsatz von CaDiCaL/Kissat/Z3 für bitgenaue DDT-Trails, gekoppelte RK-RT-Trails und Sättigungsübergänge der Division Property ($R \ge 6$), inklusive Prüfung realisierbarer Eingabepaare. |
| **P1** | **Mehrrundenmodell für Boomerang und lineare Hüllen** | Erweiterung der in v0.4 abgeschlossenen BCT-Analyse (1R/2R) auf gekoppelte obere und untere 3D-Trails sowie exakte lineare Hüllen über MILP und SAT auf Basis der `WHT`. |
| **P1** | **Tiefe 3 vs. Tiefe 2 (Maskierungskosten)** | Prüfung einer 5-AND-Variante von $S_{\mathrm{nb},2}$ bei Tiefe 3 für flächenoptimierte Entwürfe gegen die vorliegende Schaltung der Tiefe 2 mit 6 `AND` für DOM-Maskierung. |
| **P2** | **Sicherheitsreduktion von Aether-SIV-256** | Spielbasierter Beweis für AEAD, MRAE und CMT-4 von Aether-SIV-256 im idealen TBC-Modell inklusive unbalancierter Baumhöhen. |
| **P2** | **Implementierung in Rust und Synthese auf RTL-Ebene** | Konstantzeitfähige Implementierung in Rust mit SIMD (`AVX2`, `AVX-512`, `NEON`) und Prüfung über `dudect`, Durchsatzvergleich gegen AES-NI sowie DOM- und TI-Synthese. |
