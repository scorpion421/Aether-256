# Aether-256 v0.3: Formale Spezifikation, algebraische Analyse und MILP-basierte Kryptoanalyse

**Status:** Offener kryptographischer Forschungskandidat (Version v0.3, keine produktiv validierte Chiffre)  
**Referenzimplementierung:** [aether256.py](aether256.py)  
**MILP- und P0-Analysen:** [milp_analysis.py](milp_analysis.py), [p0_analysis.py](p0_analysis.py)  
**Verifikationssuite:** [verify_core.py](verify_core.py)

---

## 1. Kurzfassung, Einordnung und Entwurfsevolution

### 1.1 Zielsetzung und Abgrenzung

**Aether-256** ist eine optimierte, tweakbare 256-Bit-Blockchiffre ($\mathcal{M} = \mathcal{K} = \mathcal{T} = \mathbb{F}_2^{256}$) mit $R = 36$ Runden, konzipiert als dreidimensionales $4 \times 4 \times 4$-SPN in Bitslicededarstellung. Das Design adressiert drei strukturelle Beschränkungen klassischer 128-Bit-Blockchiffren:

1. **Geburtstagsgrenze der Blockgröße**: Die Erweiterung von 128 auf 256 Bit vergrößert die Blockkollisionsschranke von $2^{64}$ auf $2^{128}$ Blöcke und verhindert damit Sättigungs- und Kollisionsprobleme bei großvolumigen Sitzungen oder zufälligen Initialisierungsvektoren.
2. **Algorithmische Konstantzeit und Maskierbarkeit**: Durch Verzicht auf 8-Bit-Nachschlagetabellen zugunsten der involutorischen 4-Bit-S-Box $\gamma$ in Bitslicededarstellung (Tiefe 2, 4 `AND`-Gatter) bleibt der Datenpfad algorithmisch frei von geheimnisabhängigen Speicherzugriffen und Verzweigungen.
3. **Natives Tweak- und Schlüsselkonzept**: Anstelle nachgelagerter Betriebsmodi wie XTS integriert die Blockchiffre einen öffentlichen 256-Bit-Tweak über ein partielles `SKINNY`-artiges Injektionsschema (`128` Bit pro Runde in die Lanes $x \in \{0, 1\}$) und einen nichtlinearen, vollständig diffundierenden Schlüsselfahrplan.

Wir stufen **Aether-256 v0.3** ausdrücklich als **kryptographischen Forschungskandidaten** ein, nicht als produktiv einsetzbaren Standard. Alle Sicherheitsaussagen im Kern beziehen sich ausschließlich auf algebraisch bewiesene Komponenteneigenschaften, exakte Unterraumspektren sowie reproduzierbare Untergrenzen aus MILP mit `SciPy 1.18.0` (HiGHS, `mip_rel_gap=0.0`).

### 1.2 Einordnung in die Literatur

| Chiffre | Block / Schlüssel / Tweak (Bit) | S-Box | Involutorischer Kern | Diffusionsgeometrie | Tweakinjektion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AES-256` | 128 / 256 / 0 | 8-Bit ($\mathbb{F}_{2^8}$-Inv.) | Nein (`InvMixColumns`) | 2D ($4 \times 4$ Bytes) | Keine |
| `Rijndael-256` | 256 / 256 / 0 | 8-Bit ($\mathbb{F}_{2^8}$-Inv.) | Nein | 2D ($4 \times 8$ Bytes) | Keine |
| `NOEKEON` | 128 / 128 / 0 | 4-Bit ($\gamma$) | Ja (bis auf Konstanten) | Eindimensionales Bitslice + `Theta` | Keine |
| `SKINNY-128` | 128 / 128..384 / Tweakey | 8-Bit | Nein | 2D ($4 \times 4$ Bytes) | Halber Zustand (Zeilen 0, 1) |
| `Deoxys-BC` | 128 / 128..256 / Tweakey | 8-Bit (AES) | Nein | 2D ($4 \times 4$ Bytes) | Vollzustand + STK |
| `QARMA-128` | 128 / 256 / 128 | 4-Bit | Reflektorarchitektur | 2D ($4 \times 4$ Bytes) | Tweakfahrplan mit Alphafaktor |
| `PRINCE` | 64 / 128 / 0 | 4-Bit | $\alpha$-Reflektion | 2D ($4 \times 4$ Nibbles) | Keine |
| `Saturnin` | 256 / 256 / 0 | 4-Bit (2 S-Boxen) | Nein | 3D ($4 \times 4 \times 4$ Nibbles) | Keine (Superrunden) |
| **Aether-256 v0.3** | **256 / 256 / 256** | **4-Bit ($\gamma$)** | **Ja ($\gamma$ und $H$)** | **3D ($4 \times 4 \times 4$ Nibbles)** | **Halber Zustand ($x \in \{0,1\}$)** |

### 1.3 Entwurfsevolution durch quantitative Falsifikation (v0.1 -> v0.2 -> v0.3)

| Version | Identifizierte Schwäche (Falsifikation) | Konkrete Korrektur | Quantitativer Effekt |
| :--- | :--- | :--- | :--- |
| `v0.1 -> v0.2` | Schlüsselfahrplan ohne `ShiftY`/`ShiftZ` zerfiel in 16 isolierte 16-Bit-Säulen. | 4 volle Vorrunden + volle Rundenfunktion + Feed-Forward im Schlüsselfahrplan. | Flip eines Schlüsselbits trifft 16/16 Säulen in $RK_0$. |
| `v0.1 -> v0.2` | Vollständige Tweakinjektion erlaubte TK1-Auslöschungen (`rotl21 R=8 <= 31`, `affine_3d R=4 = 6`). | Partielle 128-Bit-Tweakinjektion ($x \in \{0, 1\}$) + `half_aff` + Erhöhung auf $R=36$. | TK1-MILP ($R=6$): `23` S-Boxen; $R=36 \ge 138$ (Gewicht $\ge 276$). |
| `v0.1 -> v0.2` | Multiplikatoren $(\alpha^1, \alpha^2, \alpha^4, \alpha^8)$ hatten Exponentensumme $15 \equiv 0 \pmod{15}$ (Periode 4). | Wechsel auf $(\alpha^1, \alpha^2, \alpha^3, \alpha^5)$ mit Summe $11$, $\gcd(11, 15) = 1$. | Periode des Tweaks mit lauter Einsen stieg von 4 auf 60; weniger `mul_alpha`. |
| `v0.2 -> v0.3` | `half_aff` (Zyklen $4 + 5 \times 12$) hatte Ordnung 60 mit 20-Bit-Kern bei $d=5$ (`dim ker(L^5 - I) = 20`). | Ersatz durch `half_p64_lfsr` (64er-Zyklus $m=7$ + Tap über ein Nibble `out[0] ^= out[5]`). | $\dim \ker(L^d - I) = 0$ für $1 \le d \le 464$; TK1 ($R=36$) $\ge 144$ (Gewicht $\ge 288$). |
| `v0.2 -> v0.3` | Linearer Feed-Forward erzeugte Teleskopsumme $\bigoplus_{r=0}^j RK_r = K \oplus KS_j$. | Nichtlinearer Feed-Forward: $RK_0 = KS_0 \oplus \gamma(K)$, $RK_r = KS_r \oplus \gamma(KS_{r-1})$. | Lineare Teleskopsumme für alle $j = 1 \dots 35$ gebrochen. |
| `v0.2 -> v0.3` | Verzweigung `if (w >> src) & 1` in `_permute_word`; `NODE`-Key für Längenblock; `CMT-4` als Behauptung. | Verzweigungsfreies `_mul7_all_lanes64` + Rotationen; separater `FINAL`-Key; `CMT-4` als Designziel. | Konstanter Kontrollfluss im Bitslicekern; strikte Domänentrennung im Baum. |

---

## 2. Formale Spezifikation von Aether-256 v0.3

### 2.1 Zustandsdarstellung und kanonische Packung

Ein Eingabeblock $B = (B[0], B[1], \dots, B[31]) \in \{0, \dots, 255\}^{32}$ von 32 Bytes wird in 64 Nibbles $n[0], \dots, n[63] \in \mathbb{F}_2^4$ in Nibbleordnung nach Little Endian zerlegt:

$$n[2i] = B[i] \bmod 16, \qquad n[2i+1] = \left\lfloor \frac{B[i]}{16} \right\rfloor \qquad (0 \le i < 32)$$

Die dreidimensionale Zustandsgeometrie $A[x, y, z]$ mit $(x, y, z) \in \{0, 1, 2, 3\}^3$ korrespondiert über die lineare Indexabbildung

$$\text{idx}(x, y, z) = 16x + 4y + z \in \{0, \dots, 63\}$$

mit vier 64-Bit-Bitsliceregistern $(r_3, r_2, r_1, r_0) \in (\mathbb{F}_2^{64})^4$, sodass Bit $\text{idx}(x, y, z)$ von $r_k$ genau das $k$-te Bit ($k \in \{0, 1, 2, 3\}$) des Nibbles $A[x, y, z]$ trägt:

$$A[x, y, z] = \sum_{k=0}^{3} \left(\frac{r_k \gg \text{idx}(x, y, z)}{1} \bmod 2\right) 2^k$$

Die vier $x$-Ebenen ($x = 0, 1, 2, 3$) bilden dadurch exakt die vier zusammenhängenden 16-Bit-Lanes jedes 64-Bit-Registers. Die Injektionsmaske für partielle Tweakaddition umfasst ausschließlich die Lanes $x \in \{0, 1\}$:

$$\text{INJ\_MASK} = \texttt{0x00000000FFFFFFFF}_{16}$$

### 2.2 Gesamtaufbau (Datenpfad, Schlüsselfahrplan und Tweakfahrplan)

```mermaid
flowchart TD
    K["Master Key K (256 Bit)"] --> KW["4 Full Whitening Rounds (Sub + Shift + MixX + RC_init)"]
    KW --> KS0["KS_0"]
    K -->|"SubNibbles(K)"| RK0["RK_0 = KS_0 XOR Sub(K)"]
    KS0 -->|"Round r=1..36 (Sub + Shift + MixX + RC_ks)"| KSr["KS_r"]
    KS0 -->|"SubNibbles(KS_r-1)"| RKr["RK_r = KS_r XOR Sub(KS_r-1)"]
    KSr --> RKr

    T0["Public Tweak T_0 (256 Bit)"] --> PT["P_T: 64-cycle affine perm (m=7, c=(1,2,3,5), pi=[2,3,1,0])"]
    PT --> TM["TweakMul: lane-wise (alpha, alpha^2, alpha^3, alpha^5)"]
    TM --> TAP["1-nibble LFSR tap: out[0] ^= out[5]"]
    TAP -->|"T_r"| MASK["Mask lanes x in {0,1} (INJ_MASK)"]

    P["Plaintext P (256 Bit)"] --> ART["AddRoundTweakey: S ^= RK_r ^ (T_r & INJ_MASK)"]
    RK0 --> ART
    RKr --> ART
    MASK --> ART
    ART --> SUB["SubNibbles (involutory NOEKEON gamma, depth 2)"]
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
2. **SubNibbles ($\gamma$)**: Parallele Anwendung der involutorischen 4-Bit-S-Box $\gamma$ auf alle 64 Nibbles über sechs Bitsliceoperationen (mit $M_{64} = 2^{64} - 1$):
   ```text
   r1 ^= (r3 ^ M64) & (r2 ^ M64)
   r0 ^= r2 & r1
   swap(r3, r0)
   r2 ^= r0 ^ r1 ^ r3
   r1 ^= (r3 ^ M64) & (r2 ^ M64)
   r0 ^= r2 & r1
   ```
3. **Alternierende Ebenenverschiebung ($\text{Shift}_r$)**:
   - Für gerade Runden ($r \bmod 2 = 0$), **`ShiftY`**: $(x, y, z) \mapsto (x, (y + x) \bmod 4, z)$, realisiert als Linksrotation jeder 16-Bit-Lane $x$ um $4x$ Bit.
   - Für ungerade Runden ($r \bmod 2 = 1$), **`ShiftZ`**: $(x, y, z) \mapsto (x, y, (z + x) \bmod 4)$, realisiert als Linksrotation jedes 4-Bit-Nibbles in Lane $x$ um $x$ Bit.
4. **MixX ($H$)**: Für $r \in \{0, \dots, 34\}$ (in der letzten Runde $r = 35$ weggelassen) wirkt auf jede der 16 Säulen $(y, z)$ entlang $x$ die involutorische $4 \times 4$-MDS-Matrix über $\mathbb{F}_{2^4} = \mathbb{F}_2[\alpha]/(\alpha^4 + \alpha + 1)$:
   $$H = \operatorname{had}(1,\; \alpha,\; \alpha^2,\; \alpha + \alpha^2) = \begin{pmatrix} 1 & 2 & 4 & 6 \\ 2 & 1 & 6 & 4 \\ 4 & 6 & 1 & 2 \\ 6 & 4 & 2 & 1 \end{pmatrix}_{16}$$
   In Bitslice reduziert sich `MixX` auf `a = mul_alpha(r)`, `b = mul_alpha(a)`, `c = a ^ b` und für jedes Register $k \in \{0,1,2,3\}$:
   $$\text{out}_k = r_k \oplus \operatorname{swap16}(a_k) \oplus \operatorname{rot32}(b_k) \oplus \operatorname{swap16}(\operatorname{rot32}(c_k))$$
5. **Post-Whitening**: Nach Runde 35 folgt $C \leftarrow S \oplus RK_{36} \oplus (T^{(36)} \mathbin{\&} \text{INJ\_MASK})$.

Da $\gamma^{-1} = \gamma$ und $H^{-1} = H$ gilt, nutzt die **Entschlüsselung** identische Schaltungen für $\gamma$ und `MixX` in umgekehrter Rundenreihenfolge ($r = 35 \dots 0$) mit `InvShiftY` und `InvShiftZ`.

### 2.4 Rundenkonstanten und nicht-teleskopierender Schlüsselfahrplan (v0.3)

Die Rundenkonstanten entstammen einem maximalperiodischen Galois-LFSR über 16 Bit mit primitivem Polynom $x^{16} + x^{14} + x^{13} + x^{11} + 1$ (Rückkopplungsmaske $\texttt{0xB400}_{16}$, Startwert $\texttt{0x0001}_{16}$, Periode $2^{16} - 1 = 65{,}535$). Pro Konstante $RC_i$ speisen vier aufeinanderfolgende LFSR-Zustände ausschließlich Lane $x = 0$ von $(r_0, r_1, r_2, r_3)$, während $x \in \{1, 2, 3\}$ Null bleiben.

Die Schlüsselentwicklung aus dem 256-Bit-Masterkey $K$ umfasst 4 volle Vorrunden ($w = 0, 1, 2, 3$):

$$S^{(0)} = K, \qquad S^{(w+1)} = \operatorname{MixX}(\operatorname{Shift}_w(\gamma(S^{(w)}))) \oplus RC_{\text{init}}[w]$$

Daraus entstehen $KS_0 = S^{(4)}$ sowie für $r = 1, \dots, 36$:

$$KS_r = \operatorname{MixX}(\operatorname{Shift}_r(\gamma(KS_{r-1}))) \oplus RC_{\text{ks}}[r]$$

$$RK_0 = KS_0 \oplus \gamma(K), \qquad RK_r = KS_r \oplus \gamma(KS_{r-1})$$

Durch die nichtlineare Anwendung von $\gamma$ im Feed-Forward bricht die in v0.2 vorhandene lineare Teleskopsumme $\bigoplus_{r=0}^j RK_r = K \oplus KS_j$ vollständig zusammen.

### 2.5 Tweakfahrplan `half_p64_lfsr` (v0.3)

Jede Runde transformiert den 256-Bit-Tweakzustand $T^{(r)}$ linear über $\mathbb{F}_2^{256}$ mittels $T^{(r+1)} = L(T^{(r)}) = \operatorname{Tap}(\operatorname{TweakMul}(P_T(T^{(r)})))$:

1. **Verzweigungsfreie 64er-Zykluspermutation $P_T$**:
   Mit $\pi = (2, 3, 1, 0)$, $u = 4y + z \in \{0, \dots, 15\}$ und $c = (1, 2, 3, 5)$ gilt:
   $$(x', u') = (\pi(x),\; (7u + c_x) \bmod 16)$$
   Da $7^2 = 49 \equiv 1 \pmod{16}$ eine Involution modulo 16 ist, berechnet `_mul7_all_lanes64` die Abbildung $u \mapsto 7u \bmod 16$ für alle vier 16-Bit-Lanes parallel und verzweigungsfrei mittels fester Masken und Shifts (`0, +/-2, +/-4, +/-6, +/-8, +/-12`), gefolgt von Linksrotationen der Lanes um $(1, 2, 3, 5)$ und Neuanordnung der Lanes gemäß $\pi$.
2. **Heterogene Multiplikation pro Lane (`TweakMul`)**:
   Multiplikation der Nibbles in Ziellane $x' \in \{0, 1, 2, 3\}$ über $\mathbb{F}_{2^4}$ mit $(\alpha^1, \alpha^2, \alpha^3, \alpha^5) \leftrightarrow (2, 4, 8, 6)_{10}$. Die Exponentensumme entlang des 4er-Zyklus $\pi$ beträgt $1 + 2 + 3 + 5 = 11$ mit $\gcd(11, 15) = 1$.
3. **Dreieckiger Tap auf ein Nibble (`Tap`)**:
   $$\text{out}[0] \leftarrow \text{out}[0] \oplus \text{out}[5]$$
   Im Bitslice entspricht dies exakt einer einzigen Anweisung pro Register: `m[k] ^= (m[k] >> 5) & 1`.

Die exakte Rücktransformation `inv_tweak_step` wendet `Tap` erneut an, invertiert `TweakMul` über $(\alpha^{14}, \alpha^{13}, \alpha^{12}, \alpha^{10})$ und wendet $P_T^{-1}$ verzweigungsfrei an.

---

## 3. Algebraische und kryptographische Analyse der Kernbausteine

### 3.1 S-Box $\gamma$: ANF, DDT, LAT und Boomerang Connectivity Table (BCT)

Die Bitsliceschaltung $\gamma$ realisiert die folgende involutorische 4-Bit-Permutation:

| $x$ | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` | `A` | `B` | `C` | `D` | `E` | `F` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\gamma(x)$ | `7` | `A` | `2` | `C` | `4` | `8` | `F` | `0` | `5` | `9` | `1` | `E` | `3` | `D` | `B` | `6` |

Ihre vier Fixpunkte sind `{2, 4, 9, D}` (in Daten- und Schlüsselrunden durch asymmetrische Injektion von `RK_r` gebrochen).

#### Algebraische Normalform (ANF)

In den Eingabevariablen $(x_3, x_2, x_1, x_0)$ ($x_3$ MSB, $x_0$ LSB) ergeben sich über die Möbiustransformation exakt die folgenden Koordinatenfunktionen:

$$
\begin{aligned}
y_3 &= x_0 \oplus x_2 x_1 & (\deg = 2) \\
y_2 &= 1 \oplus x_0 \oplus x_1 \oplus x_2 x_1 \oplus x_3 x_2 & (\deg = 2) \\
y_1 &= 1 \oplus x_1 x_0 \oplus x_2 \oplus x_2 x_1 \oplus x_3 \oplus x_3 x_2 x_0 \oplus x_3 x_2 x_1 & (\deg = 3) \\
y_0 &= 1 \oplus x_0 \oplus x_1 \oplus x_1 x_0 \oplus x_2 \oplus x_2 x_0 \oplus x_3 x_0 \oplus x_3 x_1 \oplus x_3 x_2 \oplus x_3 x_2 x_0 & (\deg = 3)
\end{aligned}
$$

**Analytischer Befund zur ANF**: Während der globale algebraische Grad maximal für eine 4-Bit-Bijektion ist ($\deg(\gamma) = 3$), besitzen die beiden oberen Ausgangsbits $y_3$ und $y_2$ lediglich den **algebraischen Grad 2**. Für Integralanalysen und die Division Property (P1) bedeutet dies, dass einzelne Monome nach $r$ Runden langsamer auf maximalen Grad anwachsen können als bei S-Boxen mit vier Koordinaten vom Grad 3; dies muss bei der Modellierung der Division Property explizit geprüft werden.

#### Exakte Tabellen: DDT, LAT und BCT

- **Difference Distribution Table (DDT)**: Differentielle Uniformität $\text{DU}(\gamma) = 4$, differentielle Verzweigungszahl $\mathcal{B}_d(\gamma) = 2$, Histogramm nichttrivialer Einträge: `{0: 129, 2: 72, 4: 24}`.
- **Linear Approximation Table (LAT, unnormierte Transformation nach Walsh und Hadamard)**: $\max_{\alpha \neq 0, \beta \neq 0} |\text{WHT}(\alpha, \beta)| = 8$ (maximale Korrelation $2^{-1}$, quadrierte Korrelation $2^{-2}$), lineare Verzweigungszahl $\mathcal{B}_l(\gamma) = 2$, Histogramm nichttrivialer $|\text{WHT}|$-Werte: `{0: 93, 4: 96, 8: 36}`.
- **Boomerang Connectivity Table (BCT, Cid et al., EUROCRYPT 2018)**: Boomeranguniformität **$\beta(\gamma) = 16$**, Histogramm nichttrivialer BCT-Werte: `{0: 103, 2: 72, 4: 32, 8: 16, 16: 2}`.

```text
DDT(dx, dy) [16x16, hex]:
0: 16  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
1:  0  0  0  0  0  0  0  0  0  0  0  0  4  4  4  4
2:  0  0  0  0  2  2  2  2  4  0  0  4  0  0  0  0
3:  0  0  0  0  2  2  2  2  4  0  0  4  0  0  0  0
4:  0  0  2  2  2  0  2  0  2  0  2  0  2  2  0  0
5:  0  0  2  2  0  2  0  2  2  0  2  0  0  0  2  2
6:  0  0  2  2  2  0  2  0  2  0  2  0  0  0  2  2
7:  0  0  2  2  0  2  0  2  2  0  2  0  2  2  0  0
8:  0  0  4  4  2  2  2  2  0  0  0  0  0  0  0  0
9:  0  0  0  0  0  0  0  0  0  4  0  4  2  2  2  2
A:  0  0  0  0  2  2  2  2  0  0  0  0  2  2  2  2
B:  0  0  4  4  0  0  0  0  0  4  0  4  0  0  0  0
C:  0  4  0  0  2  0  0  2  0  2  2  0  0  0  4  0
D:  0  4  0  0  2  0  0  2  0  2  2  0  0  4  0  0
E:  0  4  0  0  0  2  2  0  0  2  2  0  4  0  0  0
F:  0  4  0  0  0  2  2  0  0  2  2  0  0  0  0  4

LAT / WHT(a, b) [16x16, hex]:
0: 16  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
1:  0 -8 -4  4  0  0 -4 -4  8  0  4 -4  0  0 -4 -4
2:  0 -4  4  0  0  4 -4  0  0 -4 -4  8 -8 -4 -4  0
3:  0  4  0  4 -8 -4  0  4  8 -4  0  4  0  4  0  4
4:  0  0  0 -8  0  0  0 -8  0 -8  0  0  0  8  0  0
5:  0  0  4 -4  0  8  4  4  8  0 -4 -4  0  0  4 -4
6:  0 -4 -4  0  0  4  4  0  0  4  4  0 -8  4  4  8
7:  0 -4  0  4 -8  4  0  4 -8 -4  0 -4  0  4  0 -4
8:  0  8  0  8  0  8  0 -8  0  0  0  0  0  0  0  0
9:  0  0 -4 -4 -8  0  4 -4  0  8 -4  4  0  0 -4 -4
A:  0  4 -4  0  0 -4  4  0  0 -4  4  0 -8 -4  4 -8
B:  0 -4  8  4  0 -4  0 -4  0  4  0  4  0  4  8 -4
C:  0  0 -8  0  0  0 -8  0  0  0 -8  0  0  0  8  0
D:  0  0 -4  4  8  0  4  4  0  0 -4  4  0  8 -4 -4
E:  0 -4 -4  0  0  4  4  0  0 -4  4  8  8 -4  4  0
F:  0 -4  0  4  0 -4  8 -4  0 -4 -8 -4  0 -4  0  4

BCT(Delta_i, Delta_o) [16x16, hex]:
0: 16 16 16 16 16 16 16 16 16 16 16 16 16 16 16 16
1: 16 16  0  0  0  0  0  0  0  0  0  0  8  8  8  8
2: 16  0  4  4  2  2  2  2  4  4  0  8  0  0  0  0
3: 16  0  4  4  2  2  2  2  4  4  0  8  0  0  0  0
4: 16  0  2  2  2  0  2  0  2  0  2  0  2  2  0  0
5: 16  0  2  2  0  2  0  2  2  0  2  0  0  0  2  2
6: 16  0  2  2  2  0  2  0  2  0  2  0  0  0  2  2
7: 16  0  2  2  0  2  0  2  2  0  2  0  2  2  0  0
8: 16  0  4  4  2  2  2  2  4  4  0  8  0  0  0  0
9: 16  0  4  4  0  0  0  0  4  4  0  8  2  2  2  2
A: 16  0  0  0  2  2  2  2  0  0  0  0  2  2  2  2
B: 16  0  8  8  0  0  0  0  8  8  0 16  0  0  0  0
C: 16  8  0  0  2  0  0  2  0  2  2  0  4  4  4  4
D: 16  8  0  0  2  0  0  2  0  2  2  0  4  4  4  4
E: 16  8  0  0  0  2  2  0  0  2  2  0  4  4  4  4
F: 16  8  0  0  0  2  2  0  0  2  2  0  4  4  4  4
```

**Kritische Bewertung der BCT (Befund für P1)**: Als quadratisch-ähnliche involutorische 4-Bit-S-Box besitzt $\gamma$ zwei **Boomerangschalter mit Wahrscheinlichkeit 1** bei $(\Delta_i, \Delta_o) = (\texttt{0x1}, \texttt{0x1})$ und $(\texttt{0xB}, \texttt{0xB})$ ($\beta(\gamma) = 16$) sowie 16 Übergänge mit $\text{BCT} = 8$. Eine gezielte Boomerang- sowie Rectangleanalyse über mehrere Runden (inklusive Tweakinjektion) ist daher ein vorrangiger Punkt für P1; sollte dies im mittleren Schaltbereich die effektive Sicherheitsmarge zu stark drücken, stellt der Austausch gegen eine nicht-involutorische 4-Bit-S-Box mit $\beta \le 6$ (z. B. aus den Klassen nach Cid et al.) für v0.4 eine direkte Gegenmaßnahme dar, allerdings unter Verlust der exakt gemeinsamen Hardwareinvolution der S-Box.

### 3.2 MDS-Matrix $H$ über $\mathbb{F}_{2^4}$ und $\mathbb{F}_2^{16}$

Sei $H = \operatorname{had}(c_0, c_1, c_2, c_3)$ mit $(c_0, c_1, c_2, c_3) = (1, \alpha, \alpha^2, \alpha + \alpha^2)$ über $\mathbb{F}_2[\alpha]/(\alpha^4 + \alpha + 1)$:

1. **Involution**: Weil $H$ eine Hadamardmatrix über Charakteristik 2 ist, gilt $H^2 = \left(\sum_{i=0}^3 c_i^2\right) I_4 = \left(\sum_{i=0}^3 c_i\right)^2 I_4$. Aus $1 + \alpha + \alpha^2 + (\alpha + \alpha^2) = 1$ folgt sofort **$H^2 = I_4$** und **$\det(H) = 1$**.
2. **MDS-Eigenschaft (alle 69 nichtleeren Untermatrizen regulär)**:
   - Alle 16 Einträge ($1 \times 1$-Minoren) liegen in $\{1, \alpha, \alpha^2, \alpha + \alpha^2\} \neq 0$.
   - Durch die Hadamardsymmetrie reduzieren sich sämtliche 36 $2 \times 2$-Minoren bis auf das Quadrat von Einträgen auf die drei gemischten Kreuzdeterminanten:
     $$\begin{aligned}
     1^2 + \alpha(\alpha^2) &= \alpha^3 + 1 \neq 0, \\
     c_0 c_3 + c_1 c_2 &= (\alpha+\alpha^2) + \alpha^3 = \alpha^3 + \alpha^2 + \alpha \neq 0, \\
     c_0 c_2 + c_1 c_3 &= \alpha^2 + \alpha(\alpha + \alpha^2) = \alpha^3 \neq 0.
     \end{aligned}$$
   - Wegen $H^{-1} = H$ stimmt jeder der 16 $3 \times 3$-Minoren bis auf sein Vorzeichen (das in Charakteristik 2 identisch $+1$ ist) mit dem entsprechenden Eintrag von $\operatorname{adj}(H) = \det(H) H^{-1} = H$ überein und ist damit ebenfalls ungleich 0.
   - Die Gesamtzahl nichtleerer quadratischer Untermatrizen beträgt $\sum_{k=1}^4 \binom{4}{k}^2 = 16 + 36 + 16 + 1 = \mathbf{69}$, und alle 69 sind regulär. Die Nibble-Verzweigungszahl über $\mathbb{F}_{2^4}$ beträgt damit exakt **$\mathcal{B}_{\mathbb{F}_{2^4}}(H) = 5$**.
3. **Bitebene ($\mathbb{F}_2^{16}$)**: Als $16 \times 16$-Binärmatrix besitzt $H$ die Zeilen-Hamming-Gewichte `[5, 7, 7, 5]` (viermal wiederholt, insgesamt **96 Einsen**). Eine erschöpfende Prüfung aller $2^{16} - 1$ Nichtnullvektoren über $\mathbb{F}_2^{16}$ liefert exakt die bitweise Verzweigungszahl **$\mathcal{B}_{\mathbb{F}_2}(H) = 6$**.

### 3.3 Dreidimensionale Diffusion und Wide-Trail-Satz (Fixed-Tweak)

**Satz 1 (Volldiffusion in 3 Runden)**: Nach exakt drei vollen Runden ($\gamma \to \text{Shift}_r \to \text{MixX}$ für $r = 0, 1, 2$) hängt jedes Ausgabenibble nichtlinear von jedem Eingabenibble ab (`1 -> 4 -> 16 -> 64` aktive Nibbles vorwärts wie rückwärts). Wird in einem $r$-Runden-Ausschnitt `MixX` in der letzten Runde weggelassen (`encrypt_block(..., rounds=1..4)`), ergibt sich die Folge `[1, 4, 16, 64]`.

**Satz 2 (Wide-Trail-Schranke über 4 Runden im Fixed-Tweak-Modell)**: Sei $(S_0, S_1, S_2, S_3)$ die Anzahl aktiver Nibbles zu Beginn der Runden $0, 1, 2, 3$ eines beliebigen nichttrivialen Trails im Fixed-Tweak-Modell. Dann gilt:

$$\sum_{r=0}^{3} S_r \ge 25$$

*Beweis*: Da alle Rundenoperationen bijektiv sind, existiert mindestens eine aktive Säule in $\text{MixX}_1$ (Runde 1) mit $a \ge 1$ aktiven Eingangs- und $b \ge 1$ aktiven Ausgangsnibbles. Aus $\mathcal{B}_{\mathbb{F}_{2^4}}(H) = 5$ folgt $a + b \ge 5$. Rückwärts durch `ShiftZ` (Runde 1) verteilen sich die $a$ Nibbles derselben $(y, z)$-Säule aufgrund ihrer $a$ verschiedenen $x$-Koordinaten $(x_1, \dots, x_a)$ auf $a$ paarweise verschiedene $z$-Koordinaten $(z + x_i) \bmod 4$ und treffen damit mindestens $C_0 \ge a$ verschiedene Säulen von $\text{MixX}_0$; jede dieser Säulen trägt mindestens 5 aktive Nibbles zu $S_0 + S_1$ bei, sodass $S_0 + S_1 \ge 5a$. Analog verteilt `ShiftY` (Runde 2) die $b$ Nibbles derselben Ausgangssäule von $\text{MixX}_1$ auf $b$ verschiedene $y$-Koordinaten $(y + x_j) \bmod 4$ und aktiviert mindestens $C_2 \ge b$ Säulen von $\text{MixX}_2$, was $S_2 + S_3 \ge 5b$ erzwingt. Addition liefert $S_0 + S_1 + S_2 + S_3 \ge 5(a + b) \ge 25$. $\blacksquare$

### 3.4 Spektralanalyse des Tweakfahrplans $L \in \text{GL}_{256}(\mathbb{F}_2)$ (P0.1)

In v0.2 zerfiel die Permutation `half_aff` in einen 4er-Zyklus und fünf 12er-Zyklen; wegen $\gcd(12, 15) = 3$ fiel der akkumulierte Multiplikator $(\alpha^{11})^3 = \alpha^3$ auf Ordnung 5 ab, was für $L_{\text{v0.2}}$ eine Matrixordnung von lediglich $60$ und $\dim \ker(L_{\text{v0.2}}^5 - I) = 20$ zur Folge hatte.

Für die Matrix $L \in \text{GL}_{256}(\mathbb{F}_2)$ von `half_p64_lfsr` (`tap=(0,5)`) in v0.3 liefert der Krylovalgorithmus auf dem ersten Basisvektor $e_0$ bereits ein Minimalpolynom vom vollen Grad 256 (die Matrix $L$ ist damit **zyklisch**, d. h. $\mu_L(t) = \chi_L(t)$). Die exakte Faktorisierung über $\mathbb{F}_2[t]$ ergibt:

$$\chi_L(t) = \mu_L(t) = f_{20}(t)^4 \cdot f_{44}(t)^4$$

mit den beiden irreduziblen Faktoren:
- $f_{20}(t)$ (`0x141e49`, Grad 20, Vielfachheit 4): exakte Ordnung $\operatorname{ord}(f_{20}) = 465 = 3 \cdot 5 \cdot 31$; Jordanblockordnung von $f_{20}(t)^4$ ist $4 \cdot 465 = 1{,}860$.
- $f_{44}(t)$ (`0x154042058889`, Grad 44, Vielfachheit 4): exakte Ordnung $\operatorname{ord}(f_{44}) = 30{,}705 = 3 \cdot 5 \cdot 23 \cdot 89$; Jordanblockordnung von $f_{44}(t)^4$ ist $4 \cdot 30{,}705 = 122{,}820$.

Daraus folgen unmittelbar:
1. **Keine kurzen invarianten Unterräume**: Für **alle** $1 \le d \le 464$ gilt $\dim_{\mathbb{F}_2} \ker(L^d - I) = 0$. Die kleinste nichttriviale Tweakperiode über alle $2^{256} - 1$ Nichtnulltweaks beträgt exakt **$d_{\min} = 465$** (Faktor $12{,}9\times$ über $R = 36$, dort $\dim \ker(L^{465} - I) = 20$).
2. **Globale Matrixordnung**: $\operatorname{ord}(L) = \operatorname{lcm}(1{,}860,\; 122{,}820) = \mathbf{3{,}807{,}420} = 2^2 \cdot 3 \cdot 5 \cdot 23 \cdot 31 \cdot 89$.

| Teiler $d$ | $\dim \ker(L_{\text{v0.2}}^d - I)$ | $\dim \ker(L_{\text{v0.3}}^d - I)$ |
| :--- | ---: | ---: |
| 1, 2, 3, 4, 6, 12 | 0 | 0 |
| 5 | 20 | **0** |
| 10 | 40 | **0** |
| 15 | 64 | **0** |
| 20 | 80 | **0** |
| 30 | 128 | **0** |
| 60 | 256 | **0** |
| 61 .. 256 (geprüft) / 464 (algebraisch) | (Ordnung 60) | **0** |

---

## 4. Quantitative MILP-Kryptoanalyse (`SciPy 1.18.0` / HiGHS)

Alle Läufe wurden reproduzierbar mit `SciPy 1.18.0` (HiGHS) und expliziter Toleranz `mip_rel_gap=0.0` durchgeführt. Dabei werden **differentielles Trailgewicht** ($w_{\text{diff}} \ge 2 \cdot N_{\text{aktiv}}$ für $\gamma$ mit $\text{DU} = 4$) und Untergrenzen für S-Boxen strikt unterschieden; ohne Unabhängigkeitsannahmen nach Markov für den deterministischen Schlüsselfahrplan ist das Trailgewicht die saubere Kenngröße.

### 4.1 Truncated-Differential-MILP (SK und TK1)

Im TK1-Modell nutzt [milp_analysis.py](milp_analysis.py):
- Variablenelimination auf den nicht-injizierten Lanes $x \in \{2, 3\}$ (`y_out = x[r+1, j]` direkt ohne XOR-Slack),
- drei Standardungleichungen für XOR auf injizierten Lanes $x \in \{0, 1\}$ sowie für den LFSR-Tap `out[0] ^= out[5]` pro Runde,
- konservative subadditive Fensterschnitte aus bereits bewiesenen kürzeren Fensteruntergrenzen für beide Rundenparitäten $p \in \{0, 1\}$.

| Modell / Kandidat | $R=3$ | $R=4$ | $R=5$ | $R=6$ ($p=0 / p=1$) | $R=8$ ($p=0 / p=1$) | Subadditiv $R=36$ | Trailgewicht $R=36$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SK` (Fixed-Tweak) | `9` (`OPT`) | `25` (`OPT`) | `41` (`OPT`) | `60` (`OPT`, 0.41s) | `80` (`OPT`, 2.51s) | **$\ge 360$** (`6x60`) | **$\ge 720$** |
| `v0.1 rotl21` (Vollzustand) | `3` (`OPT`) | `7` (`OPT`) | `14` (`OPT`) | `inc=20, dlb=9` | `inc=31, dlb=2` | - | - |
| `v0.2 affine_3d` (Vollzustand) | `3` (`OPT`) | `6` (`OPT`) | `17` (`OPT`) | `inc=67, dlb=1` | `inc=94, dlb=2` | - | - |
| `v0.2 half_aff` (128-Bit-Inj.) | `1 / 1` (`OPT`) | `5 / 5` (`OPT`) | `9 / 9` (`OPT`) | `23 / 23` (`OPT`) | `dlb=23 / 23` (`inc=98/77`) | $\ge 138$ (`6x23`) | $\ge 276$ |
| `v0.3 p64_m7_notap` | `1 / 1` (`OPT`) | `5 / 5` (`OPT`) | `9 / 9` (`OPT`) | `25 / 24` (`OPT`) | `dlb=26 / 25` (`inc=105/87`) | $\ge 144$ (`6x24`) | $\ge 288$ |
| **`v0.3 p64_m7_tap05`** | `1 / 1` (`OPT`) | `5 / 5` (`OPT`) | `9 / 9` (`OPT`) | **`25 / 24` (`OPT`, gap=0)** | `dlb=26 / 25` (`inc=46/98`) | **$\ge 144$** (`6x24`) | **$\ge 288$** |

Bei $R=6$ liegen die optimalen Profile im TK1-Modell von `p64_m7_tap05` bei `[0, 0, 4, 16, 2, 3]` ($p=0$, 4.04s, `tw0=4`) und `[4, 0, 0, 1, 4, 15]` ($p=1$, 6.74s, `tw0=1`). Über 36 Runden steigt das bewiesene Trailgewicht im TK1-Modell damit von `276` (v0.2) auf **`288`** (+32 über der 256-Bit-Schwelle).

### 4.2 Gekoppeltes MILP für Related-Key und Related-Tweak (P0.2)

In [p0_analysis.py](p0_analysis.py) koppelt `solve_rk_rt_milp` den Datenpfad von v0.3, alle 4 Vorrunden (`kw[0..3]`), die Rundenschlüsselerzeugung (`ks[0..R-2]`), den nichtlinearen Feed-Forward (`rk[r] = ks[r] ^ ks[r-1]` ohne Doppelzählung von `SubNibbles`) und den Tweakfahrplan `half_p64_lfsr` gemeinsam:

| Szenario | $R$ | Status | Incumbent | Duale Untergrenze | Aufschlüsselung (`data`, `ks`, `dK`, `dT`) | Bewiesenes Trailgewicht | Laufzeit |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| `RK-RT (unconstrained)` | 4 | `OPT` | `5` | `5` | `data=5, ks=0, dK=0, dT=1` | $\ge 10$ | 2.80s |
| `RK-SK (Delta K != 0, T=0)` | 4 | `TIMELIM` | `111` | `48` | `data=13, ks=98, dK=18, dT=0` | $\ge 96$ | 30.24s |
| `RK-RT (Delta K != 0, T free)` | 4 | `TIMELIM` | `54` | `19` | `data=5, ks=49, dK=4, dT=5` | $\ge 38$ | 30.01s |
| `RK-SK (Delta K != 0, T=0)` | 6 | `TIMELIM` | `733` | `23` | `data=336, ks=397, dK=16, dT=0` | $\ge 46$ | 30.37s |
| `RK-RT (Delta K != 0, T free)` | 6 | `TIMELIM` | `611` | `21` | `data=336, ks=275, dK=16, dT=64` | $\ge 42$ | 31.58s |
| `RK-RT (unconstrained)` | 6 | `TIMELIM` | `205` | `1` | `data=205, ks=0, dK=0, dT=0` | $\ge 2$ | 30.01s |

Interpretation: Für $R=4$ beweist das Modell optimal, dass selbst bei völlig freier Schlüssel- und Tweakdifferenz der günstigste Trail weiterhin reine Tweakdifferenz ohne Schlüsseldifferenz nutzt ($\Delta K = 0$, 5 aktive S-Boxen). Sobald $\Delta K \neq 0$ erzwungen wird, erzwingen die 4 Vorrunden einen hohen Schlüsselmehraufwand (`dual_lb = 48` bei `RK-SK`, `19` bei `RK-RT`). Bei $R=6$ öffnet die gekoppelte lineare Programmierrelaxation noch eine große Dualitätslücke, sodass dort dedizierte SAT- und SMT-Löser erforderlich sind.

### 4.3 Exaktes bitweises DDT-MILP (P0.3)

Für die 10-Bit-Tupel $(\Delta x_3\dots\Delta x_0,\; \Delta y_3\dots\Delta y_0,\; p_0, p_1)$ der DDT von $\gamma$ (Gewicht $2 p_0 + p_1 \in \{0, 2, 3\}$) wurden über gierige Würfelverallgemeinerung und Mengenüberdeckung exakt **50 lineare Ungleichungen** erzeugt und **erschöpfend über alle $2^{10} = 1{,}024$ Vektoren verifiziert** (0 falsch positive, 0 falsch negative). Zusammen mit exakten Paritätsgleichungen über $\mathbb{F}_2$ für `MixX` und `TweakMul` (`sum(in) - out - 2*d == 0`) ergaben sich:

| Lauf | $R$ | Status | Incumbent des Trailgewichts | Duale Untergrenze | Aktive S-Boxen (Inc.) | Untergrenze (Truncated) | Laufzeit |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `DDT-SK` | 1 | `OPT` | **`2`** | **`2`** | 1 | 2 | 0.04s |
| `DDT-SK` | 2 | `TIMELIM` | `12` | `1` | 5 | 10 | 30.01s |
| `DDT-SK` | 3 | `TIMELIM` | `43` | `3` | 19 | 18 | 30.03s |
| `DDT-SK` | 4 | `TIMELIM` | `223` | `4` | 86 | 50 | 30.03s |
| `DDT-TK1` | 2 | `OPT` | **`0`** | **`0`** | 0 | 0 | 0.10s |
| `DDT-TK1` | 3 | `OPT` | **`2`** | **`2`** | 1 | 2 | 0.79s |

Wesentlicher Befund: Der Lauf `DDT-TK1 R=3` beweist mit `wt = 2` (`OPT` in 0.79s), dass das verkürzte Minimum im TK1-Modell über 3 Runden (`1` S-Box) nicht nur ein Artefakt der Relaxation auf Trunkierungsebene ist, sondern ein auf Bitebene mit echter Arithmetik von `TweakMul` und `MixX` realisierbarer Trail über 3 Runden mit Gewicht 2 existiert. Für `DDT-SK R >= 2` kollabiert die lineare Programmierrelaxation der ganzzahligen Paritätsvariablen `2*d`, was den erwarteten Bedarf an SAT/SMT-Verfahren (z. B. CaDiCaL/Kissat) ab $R \ge 4$ klar belegt.

---

## 5. Authentifizierte Verschlüsselung: Aether-SIV-256

**Aether-SIV-256** in [aether256.py](aether256.py) bildet einen deterministischen AEAD-Modus nach SIV ohne separaten Polynommultiplizierer (`GHASH`/`Poly1305`):

1. **Domänentrennung (5 Unterschlüssel)**: Aus dem Masterschlüssel $K$ entstehen per tweakbarer Funktion nach Davies-Meyer fünf getrennte Schlüssel $K_{\text{dom}}$ für $\text{dom} \in \{\texttt{LEAF}=1, \texttt{NODE}=2, \texttt{ROOT}=3, \texttt{ENC}=4, \texttt{FINAL}=5\}$:
   $$K_{\text{dom}} = E_K^{\text{dom}}(C_{\text{dom}}) \oplus C_{\text{dom}}, \qquad C_{\text{dom}} = \text{le256}(\texttt{0xA500} \mid \text{dom})$$
2. **Binärer Merklebaum**: $(AD \parallel M)$ wird mit $10^*$-Padding auf ein Vielfaches von 64 Bytes (mindestens 64 Bytes) gebracht, in Blattpaare $(L_i, R_i)$ zu je 64 Bytes zerlegt und über $f_K(L, R) = E_K^L(R) \oplus R$ mit $K_{\text{LEAF}}$ bzw. $K_{\text{NODE}}$ zu einem 256-Bit-Wurzelwert $H_{\text{root}}$ gefaltet (ungerade Endknoten werden auf die nächste Ebene befördert).
3. **Finalisierung und Bindung der Nonce**:
   $$\text{len\_block} = \text{u64le}(|AD|) \parallel \text{u64le}(|M|) \parallel \text{u64le}(|N|) \parallel 0^{64}$$
   $$H_{\text{final}} = f_{K_{\text{FINAL}}}(H_{\text{root}}, \text{len\_block}), \qquad V = f_{K_{\text{ROOT}}}(\text{pad}(N), H_{\text{final}})$$
4. **Schlüsselstrom im Countermodus mit Tweak**: Die Verschlüsselung von $M = P_0 \parallel \dots \parallel P_{m-1}$ erfolgt unter $K_{\text{ENC}}$ mittels $C_i = P_i \oplus E_{K_{\text{ENC}}}^{V \oplus \text{u256le}(i)}(V)$. Die Entschlüsselung prüft `hmac.compare_digest(tag, expected_tag)` vor Freigabe des Klartexts.

**Sicherheitsabgrenzung**: Durch Baumhashing ohne XOR-Summen vermeidet die Konstruktion Wagners $k$-Tree-Angriff gegen mehrblockige XOR-PMAC-Designs, und wiederholte Nonces brechen lediglich Gleichheitsinformation identischer $(K, N, AD, M)$-Tupel. Die volle **Schlüsselbindung nach CMT-4** wird derzeit explizit als **Designziel** geführt, da ein formaler Reduktionsbeweis im idealen TBC-Modell (einschließlich unbalancierter Baumhöhen bei ungerader Knotenzahl) noch aussteht. Für längenerhaltende Sektorverschlüsselung ohne Authentifizierungstag ist weiterhin eine eigenständige Konstruktion in drei Durchläufen (z. B. nach dem Schema von `HCTR2`) erforderlich.

---

## 6. Implementierungs-, Seitenkanal- und Hardwarebewertung

- **Konstantzeitverhalten in Software**: Seit v0.3 sind alle Operationen des Blockchiffrenkerns (inklusive `_permute_word` und `_inv_permute_word`) algorithmisch frei von geheimnisabhängigen Speicherzugriffen und Kontrollflussverzweigungen. Dennoch ist **CPython aufgrund dynamischer Bigintallokation grundsätzlich nicht konstantzeitfähig**; eine produktive Konstantzeitbewertung erfordert eine native Implementierung in C oder Rust samt Disassemblierungsprüfung und Prüfung mit `dudect`.
- **AND-Bilanz in Hardware pro 256 Bit Nutzdaten**:

| Metrik (pro 256 Bit Datenblock) | Aether-256 v0.3 ($R=36$) | AES-256 (2 Blöcke, $R=14$) |
| :--- | ---: | ---: |
| S-Boxen gesamt | $36 \times 64 = 2{,}304$ | $2 \times 14 \times 16 = 448$ |
| `AND`-Gatter pro S-Box | 4 | ca. 32 (Boyar-Peralta) |
| **Unmaskierte `AND`-Gatter gesamt** | **9.216** | **ca. 14.336** |
| Multiplikative Tiefe der S-Box | 2 | 4 |

Der reine Vorteil bei unmaskierten `AND`-Gattern liegt somit bei Faktor **$1{,}56\times$** (nicht $5\times$). Relevante Einsparungen bei höherer Maskierungsordnung (z. B. DOM- oder Schwellenwertimplementierungen durch halbierte Tiefe der S-Box, weniger Registerstufen gegen Glitches und geringeren Zufallsbedarf) sowie die tatsächliche Fläche gemeinsamer Ver- und Entschlüsselungspipelines müssen durch konkrete Synthese auf RTL-Ebene belegt werden.

---

## 7. Automatisierte Verifikation und offizielle Referenzvektoren von v0.3

Sämtliche Prüfungen in [verify_core.py](verify_core.py) wurden nach dem finalen Edit ausgeführt und mit Exit-Code `0` bestanden:

| Prüfpunkt | Verifiziertes Ergebnis |
| :--- | :--- |
| S-Box $\gamma$ | Bijektiv, involutorisch, `DU = 4`, `max|LAT| = 8`, `deg = 3`, Fixpunkte `[2, 4, 9, 13]` |
| MDS-Matrix $H$ | $H^2 = I_4$, $\det(H) = 1$, **69/69** nichtleere Minoren regulär, $\mathcal{B}_{\mathbb{F}_{2^4}} = 5$, $\mathcal{B}_{\mathbb{F}_2} = 6$ |
| Rundenkonstanten-LFSR | Maximale Periode `65535` verifiziert |
| Tweakfahrplan v0.3 | Verzweigungsfreies `_permute_word` (100/100), Invertierbarkeit (100/100), Lanes beim Tweak mit lauter Einsen `4/4`, $\dim \ker(L^d - I) = 0$ ($1 \le d \le 60$ bzw. $256$) |
| Schlüsselfahrplan v0.3 | Nichtlineares Feed-Forward bricht Teleskopsumme für alle $j = 1 \dots 35$ |
| Bitslice vs. Nibbleorakel | Bitgenaue Übereinstimmung auf **100/100** zufälligen `(K, T, PT)`-Tripeln (Ver- und Entschlüsselung) |
| Diffusion & Lawineneffekt | 3 volle Runden `[4, 16, 64]`, `rounds=1..4` `[1, 4, 16, 64]`; Flip eines Schlüsselbits trifft 16/16 Säulen in $RK_0$; Hamming-Mittel (`32` Versuche): `PT=128.16`, `Key=129.91`, `Tweak=129.94` |
| Aether-SIV-256 | Roundtripprüfungen, Schlüsseltrennung durch `FINAL`, Manipulationserkennung an Tag/AD/Nonce/CT, Determinismus |

### Reproduzierbare Referenzvektoren von v0.3 ($R = 36$)

```text
TV1 (all-zero):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = b03b0285e05c30aa118786618be7219ba34de262a194bdafc9197e8950c6faf2

TV2 (incremental):
  K  = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
  T  = 202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f
  PT = 404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f
  CT = 35ec6890656367196e678346184f9bcf7bf89012aa50fe9e44e5ae4e4e75ceb2

TV3 (1-bit PT flip from TV1):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0100000000000000000000000000000000000000000000000000000000000000
  CT = b72d9306f14d5cd5df35ce3a94701b3b9ff70c7c9044cd467933d82034b7d83b

TV4 (1-bit Key flip from TV1):
  K  = 0100000000000000000000000000000000000000000000000000000000000000
  T  = 0000000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = f46056a355ea5180a00fd2be735f73422b536e6bc7c5ff6df90924e3c7f012b9

TV5 (1-bit Tweak flip from TV1):
  K  = 0000000000000000000000000000000000000000000000000000000000000000
  T  = 0100000000000000000000000000000000000000000000000000000000000000
  PT = 0000000000000000000000000000000000000000000000000000000000000000
  CT = b4fa11f581246bc9064ec783b11b5811d28e352ebbd812593c95726b826c4149

SIV-TV1 (Aether-SIV-256):
  K   = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
  N   = 808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f
  AD  = 4165746865722d3235362d76302e332d4144
  PT  = 44657465726d696e697374696320534956207061796c6f616420666f722076302e33207265666572656e636520766572696669636174696f6e2e
  CT  = 4d9490a2b18f76016d79daf6bab026bb682ad820ab1fbd782005abdcdec6435aaa2f46b5a499321086557662cc0695d37a8b656f4ffc045d31ad
  TAG = 4a6be66a32c18f318eb50f993cdae574e83bbdd1ad4a5ae438bdab16691d4702
```

---

## 8. Offene Forschungsfragen und Roadmap (P1 / P2 / v0.4)

| Priorität | Arbeitspaket | Konkretes technisches Ziel |
| :--- | :--- | :--- |
| **P1** | **Boomerang- und Rectangleanalyse** | Bewertung der zwei $\beta(\gamma)=16$-Schalter `(0x1,0x1)` und `(0xB,0xB)` über gekoppelte obere und untere Trails im TK1-Modell; Entscheidung über einen möglichen Austausch gegen eine S-Box mit $\beta \le 6$ in v0.4. |
| **P1** | **Lineare Hüllen & Division Property** | LAT-basierte MILP/SAT-Schranken sowie bitweise Division Property (MILP) unter expliziter Berücksichtigung der Ausgangsbits $y_3, y_2$ vom Grad 2 bei $\gamma$. |
| **P1** | **SAT- und SMT-Löser für $R \ge 4$** | Einsatz von CaDiCaL/Kissat/Z3 für bitgenaue DDT- und gekoppelte Trails im RK-RT-Modell, um die Dualitätslücke der Paritätsvariablen von `MixX` zu schließen. |
| **P1** | **Analyse invarianter Unterräume** | Systematische Prüfung nichtlinearer Invarianten und algebraischer Ausbreitung im 3D-Zustand mit partieller Tweakinjektion. |
| **P2** | **Sicherheitsreduktion von Aether-SIV-256** | Spielbasierter Beweis für AEAD, MRAE und CMT-4 von Aether-SIV-256 im idealen TBC-Modell inklusive unbalancierter Baumknoten. |
| **P2** | **Portierung auf Rust & RTL-Synthese** | Konstantzeitfähige Implementierung mit SIMD (`AVX2`, `AVX-512`, `NEON`) und Audit über `dudect`, Durchsatzvergleich gegen `AES-256-NI` sowie DOM- und TI-Synthese erster und zweiter Ordnung. |
