# Literature review: WP 1.1 (GasFlux v2)

Scope: scattering, shape, rise speed, single-target sizing and echo-integration flux for single
methane-bubble streams seen by a downward-looking EK80 ES38-18DK (LFM 35–45 kHz), with
a_eq = 1–6 mm, 3–13 m depth, T ≈ −1.9 °C, S ≈ 34.7. Notation follows `src/gasflux/types.py`:
χ = major/minor ≥ 1, and E = 1/χ where a source uses minor/major.

**How each item was checked.** Every DOI below was returned by the Undermind index for the paper
named (searched 2026-12-04). How far each claim was read is marked:
**[FT]** = read in full text through Undermind `read_pdfs`;
**[Abs]** = abstract or index record only;
**[2nd]** = formula taken from a named secondary source;
**[UNVERIFIED]** = formula from memory or derived here, not seen in any source. Check it before use.

---

## 1. Backscatter of oblate gas bubbles at ka ≈ 0.1–1.2

**Correction to the method note numbers.** With c_w ≈ 1440 m/s, k = 153–196 m⁻¹ over 35–45 kHz, so ka runs
**0.15–1.2** for a = 1–6 mm, not 0.2–1. Minnaert f₀ (γ = 1.31, P = 1.3–2.3 × 10⁵ Pa) is about
0.6–4.7 kHz. These are my own calculations. They do not change any conclusion.

### 1.1 What the literature offers

| Method | Gas spheroid at ka ~ 1? | Notes |
|---|---|---|
| Spherical modal series (Anderson 1950) [And50] | exact for χ = 1 only | Reference solution for the sphere limit. **[Abs]** |
| Monopole models (Thuraisingham 1997 [Thu97]; Ainslie & Leighton 2009/2011 [Ain09, Ain11]) | no | They assume a pulsating sphere. Seep studies use them: Vel15 uses Thuraisingham **[FT]**; Wei19 uses Ainslie & Leighton and assumes ka ≪ 1 and a spherical bubble **[FT]**. |
| Low-frequency spheroid theory (Strasberg 1953 [Str53]; Ye 1997 [Ye97b]; Spratt et al. 2017 [Spr17]) | no, ka ≪ 1 only | f₀ follows the electrostatic capacitance of the shape. Spratt et al. give closed-form far-field amplitudes for prolate and oblate spheroids. Use as a low-ka check. **[Abs]** |
| T-matrix / EBCM, spherical basis (Waterman 1969 [Wat69], 2009 [Wat09]; Feuillade & Werby 1994 [Feu94]; Feuillade 2012 [Feu12]) | **yes** | Used for air-filled spheroids in water. Wat09 reports a loss of 4–5 significant figures at 2:1 aspect ratio, rising to 22 figures at 40:1. **[Abs]** |
| Spheroidal wave functions (Furusawa 1988 [Fur88]; Kotsis & Roumeliotis 2008 [Kot08]) | yes, in principle | Exact separable solution. The penetrable case couples interior and exterior angle functions. scipy's `obl_*` functions are real-parameter only and not robust; avoid them as the primary method. **[Abs]** |
| BEM (Okumura et al. 2003 [Oku03]; benchmarks in Jech et al. 2015 [Jec15]) | yes | Matches T-matrix and spheroidal results for gas-filled prolate spheroids. Needs surface meshing and singular quadrature, so it is heavier than EBCM for an axisymmetric body. **[Abs]** |
| Method of fundamental solutions (Kondapalli et al. 1990 [Kon90]; Karageorghis & Fairweather 1998 [Kar98]) | yes | Axisymmetric kernels need elliptic integrals (available in scipy). Accuracy depends on where the sources are placed, and there is no closed T-matrix. Good as an independent cross-check. **[Abs]** |
| Kirchhoff / DWBA (review: Stanton & Chu 2000 [Sta00]) | **no** | DWBA needs weak contrast (g, h ≈ 1), but here g ≈ 2×10⁻³ and h ≈ 0.3. Kirchhoff needs ka ≫ 1. **[Abs]** for the review. The applicability statement is standard and not checked against the text. |

**Experimental caution.** Padilla & Weber (2021) [Pad21] measured σ_bs of non-spherical bubbles at
ka = 0.03–4.4. All four analytical models they tested agreed with the data for ka < 0.5. Above
ka ≈ 0.5, no model did better than the others, and σ_bs varied widely with shape, size and
orientation **[Abs]**. The same group's tank study [Pad19] covered radii 0.7–4.5 mm **[Abs]**.
So above ka ≈ 0.5, a single-orientation spheroid prediction carries real spread. That supports
averaging over tilt, and it supports carrying a shape term in the Monte Carlo.

### 1.2 Recommendation: axisymmetric EBCM (Waterman T-matrix) in a spherical basis

Reasons:
1. The body is smooth, convex and axisymmetric, with at most about 4:1 aspect ratio and k·a_major ≲ 1.7.
2. The azimuthal orders m decouple, so each m needs only a small dense solve.
3. It needs only `scipy.special` (spherical_jn, spherical_yn, lpmv) and Gauss–Legendre quadrature.
4. One T-matrix per (size, χ, f) gives every tilt angle by rotation, or simply by re-evaluating
   the incident and scattered directions.
5. It is the method behind the gas-bubble spheroid papers [Feu94, Feu12, Wat09].

**Equations [UNVERIFIED].** These are written out here in the standard Waterman form. They were not
checked against [Wat69] or [Wat09] full text (no PDF). Sign and normalisation errors will show up in
check V1 below. The water has (ρ, c, k); the gas has (ρ₁, c₁, k₁ = ω/c₁).

- Gas properties: ρ₁ = P·M/(R·T), with M = 0.01604 kg mol⁻¹. This gives ρ₁ ≈ 1.3–1.7 kg m⁻³ over 3–13 m,
  so g = ρ₁/ρ ≈ 1.3–1.6 × 10⁻³. Adiabatic c₁ = √(γRT/M) ≈ 429 m/s at 271 K with γ ≈ 1.31, so
  h = c₁/c ≈ 0.30.
- Surface: oblate spheroid with semi-axes a_eq·χ^{1/3} (equatorial) and a_eq·χ^{−2/3} (polar):
  r(ϑ) = [sin²ϑ/A² + cos²ϑ/B²]^{−1/2}. The surface element is n̂ dS = (r² r̂ − r r'(ϑ) ϑ̂) sinϑ dϑ dφ.
- Basis: Rgψ_{mn}(k r) = j_n(kr) Y_{mn}, and ψ_{mn}(k r) = h_n^{(1)}(kr) Y_{mn}.
- Unknowns: the interior field p₁ = Σ c_{mn} Rgψ_{mn}(k₁ r). The boundary conditions are p = p₁ and
  ∂p/∂n = (ρ/ρ₁) ∂p₁/∂n.
- Q matrices, for each m and n, n' = |m|…N:
  Q_{nn'} = ik ∮ [ (ρ/ρ₁) ψ_{−m,n}(k r) ∂_n Rgψ_{mn'}(k₁ r) − Rgψ_{mn'}(k₁ r) ∂_n ψ_{−m,n}(k r) ] dS.
  RgQ is the same expression with ψ replaced by Rgψ.
  Then T = −RgQ · Q⁻¹.
- Scattering: f(k̂_s, k̂_i) = (1/ik) Σ (−i)^{n+1} T … Y_{mn}(k̂_s) Y*_{m'n'}(k̂_i), and σ_bs = |f(−k̂_i, k̂_i)|².
  Fix the normalisation so that the sphere case reproduces Anderson exactly.
- Scaling tip: multiply the whole Q system by g = ρ₁/ρ, so the matrix entries are O(1). This does not change T.
- Truncation: N ≈ k₁·a_major + 4·(k₁·a_major)^{1/3} + 5. Here k₁ = 3.4 k, so N ≈ 12–15.
  Use 2N–4N Gauss–Legendre points on ϑ ∈ [0, π/2], with mirror symmetry for the spheroid.

**Expected accuracy.** Per [Wat09], about 4–5 digits are lost at 2:1. Float64 then still gives about
10 significant digits, which is far finer than the 0.1 dB needed. For χ up to 4 at k·a_major < 2,
expect agreement better than 0.05 dB with a converged reference (my estimate, not from a source).
If convergence stalls at χ > 4, Lim (2017) [Lim17] describes stabilised discrete-source bases for
highly oblate shapes, using sources in the complex plane after Doicu et al. (2000) [Doi00] **[Abs]**.

**Pitfalls**
1. **Gas-cavity (interior) resonances [UNVERIFIED physics, my analysis].** Because ρ ≫ ρ₁, the gas
   behaves almost like a gas in a rigid cavity. Narrow interior modes then appear near
   j_n'(k₁a) = 0: n = 1 at k₁a ≈ 2.08 (ka ≈ 0.62, about 3.6 mm at 40 kHz) and n = 2 at k₁a ≈ 3.34
   (ka ≈ 1.0). Their widths scale with g, so they are very narrow. Near them Q is almost singular,
   and the result rests on the small g-weighted term.
   Actions: sample frequency finely (adaptive) before averaging over the band; keep σ_bs(a) possibly
   non-monotonic for the inverter; check that the same spikes appear in the Anderson series at χ = 1.
2. **High aspect ratio.** Precision loss grows with χ [Wat09]. Monitor the condition number of Q and
   the energy-balance error, and stop or flag at χ > 4.
3. **Low ka.** Near resonance, EBCM includes only radiation damping. Add thermal and viscous damping
   only if ka ≪ 0.1 is ever needed. It is not needed for 35–45 kHz.
4. **Tilt convention.** The minor axis is vertical, and incidence is θ_tilt from that axis. Average
   σ_bs (linear) over the tilt pdf. Use the backscatter direction, not forward scatter.

**Validation checks (all needed before the size model is used)**
- V1 Sphere: χ = 1 against the Anderson (1950) modal series [And50], within 0.01 dB over
  ka = 0.01–2, including the cavity spikes.
- V2 Energy and reciprocity: for a lossless body the optical theorem holds,
  σ_ext = (4π/k) Im f(k̂_i, k̂_i) = σ_s,total. Also check that S = I + 2T is unitary, and that
  f(k̂_s, k̂_i) = f(−k̂_i, −k̂_s).
- V3 Convergence: σ_bs stable to 0.01 dB when N goes to N+4 and the number of quadrature points doubles.
- V4 Low-frequency limit (Strasberg 1953 [Str53], Spratt et al. 2017 [Spr17]): f₀(χ)/f₀(1) = √(C/a_eq).
  For an oblate spheroid the capacitance is C = A·e/arcsin e, with e = √(1−B²/A²).
  This is **[UNVERIFIED]**: standard electrostatics, consistent with the Str53 abstract.
  It gives f₀ shifts of +3.6 % at χ = 2.5 and about +6 % at χ = 3.2. Strasberg calls the shift small [Abs].
- V5 Benchmark: run a prolate gas spheroid against the gas-filled prolate-spheroid benchmark of
  Jech et al. (2015) [Jec15], whose published shapes are for 12–400 kHz.
- V6 Optional: a second independent method, either MFS [Kar98] or BEM [Oku03], at a few points with χ = 3.

## 2. Aspect ratio versus equivalent diameter

d = 2a_eq. Eo = Δρ g d²/σ_s, We = ρ U² d/σ_s, Mo = g μ⁴ Δρ/(ρ² σ_s³).
Cold seawater (μ ≈ 1.9 × 10⁻³ Pa s, σ_s ≈ 0.075 N/m) gives Mo ≈ 3 × 10⁻¹⁰ [my calculation].

| Correlation | Form (E = minor/major unless noted) | Range / system | Status |
|---|---|---|---|
| Wellek et al. 1966 [Wel66] | E = 1/(1 + 0.163 Eo^0.757) | Non-oscillating, contaminated drops; Eo < 40, Mo ≤ 10⁻⁶ (as usually quoted). The abstract gives Re = 6–1354 and 6–8 % deviation. | Formula **[UNVERIFIED]**; range **[Abs]** |
| Legendre et al. 2012 [Leg12] | χ = [1 − (9/64) We (1 + 0.2 Mo^{1/10} We)⁻¹]⁻¹ (χ = major/minor) | Mo from 10⁻¹¹ to 1, single bubbles. Consistent with Moore's theory [Moo65]. Needs U. | **[2nd]** bubble-near-wall study [Est24] that quotes it; scope **[Abs]** |
| Aoyama et al. 2016 [Aoy16] | E = 1/[1 + 0.016 Eo^1.12 Re]^0.388 | Single bubbles in stagnant liquids, wide Mo range | **[UNVERIFIED]** (no PDF or abstract available) |
| Tomiyama et al. 2002 [Tom02] | Terminal U as a function of E and d. Shows E (and so U) depends on the initial shape at release in clean water. | Surface-tension-dominated regime | Concept only, **[UNVERIFIED]** |
| Vakhrushev & Efremov (in Clift et al. 1978 [Cli78]) | E = {0.81 + 0.206 tanh[2(0.8 − log₁₀Ta)]}³, Ta = Re Mo^0.23 | Clean systems | **[UNVERIFIED]** |
| Besagni & Deen 2020; Liu et al. 2021 | E = [1 + 0.45 (Eo Re)]^{−0.08}; E = 1/[1 + 0.0255 (Eo Re)^0.1572], with a floor of 0.5263 | Mixed single-bubble and swarm data; swarm data only | **[2nd]** Kováts & Zähringer 2026 [Kov26b]. Original DOIs not verified. |
| Fan & Tsuchiya 1990 [Fan90] | Book review of shapes and wakes | Not used | **[Abs]** |

**Field data.** Wang et al. (2016) [Wan16] imaged seep bubbles at 890–1190 m depth. They found
lognormal size distributions with median d of 3–4.5 mm, two rise-speed branches (a ~40 % difference
between helical and zig-zag paths), and dissolution consistent with dirty-bubble mass transfer
**[Abs]**. Leifer & Culling (2010) [Lei10c] record major/minor axes but give no aspect-ratio-versus-size
law **[FT]**. I found no seawater-specific χ(d) correlation that I could verify.

**Recommendation.** The video median χ = 2.5 is far above Wellek's contaminated prediction. For
d ≈ 6 mm, Wellek gives Eo ≈ 4.8, E ≈ 0.65, χ ≈ 1.5 [my calculation]. Legendre et al., driven by the
measured rise speed, gives χ ≈ 2.9 for d = 6 mm and U ≈ 0.25 m/s [my calculation]. The video therefore
points to near-clean, deformable interfaces. Recommended procedure:
- **Primary:** Legendre et al. (2012) in **ratio form**, anchored to the video:
  χ(z) = χ_video · χ_L(d(z), U(z)) / χ_L(d_video, U_video), with the measured station U.
  It is the only well-founded law that uses We, which the measured w gives directly, and Mo for cold seawater.
  The law is singular when (9/64)We/(1 + 0.2Mo^{0.1}We) → 1, at We ≈ 7–8. Cap χ at the video upper
  IQR, 3.2, or at 4.
- **Sensitivity:** Wellek (contaminated) in the same ratio form; constant χ = χ_video; and the sphere.
- Because d_eq changes only by a factor of 1.8^{1/3} ≈ 1.22 between 13 and 3 m, the ratio form keeps the
  depth correction small. The video anchor dominates.
- 2-D projection of tilted bubbles biases measured width/height low, though only slightly at ±13°.

## 3. Rise velocity, a = 1–6 mm

| Model | Formula | Validity | Status |
|---|---|---|---|
| Mendelson 1967 [Men67] | U = √(2σ_s/(ρ d) + g d/2) | Inviscid, surface-tension/buoyancy (wave analogy). Applies above r ≈ 0.7 mm in low-viscosity liquids [Abs]. Represents clean bubbles. | Formula **[UNVERIFIED]**, regime **[Abs]** |
| Clift et al. 1978 [Cli78], contaminated ellipsoidal regime (Grace correlation) | H = (4/3) Eo M^−0.149 (μ/μ_w)^−0.14 with μ_w = 0.0009 Pa s; J = 0.94 H^0.757 (2 < H ≤ 59.3) or 3.42 H^0.441 (H > 59.3); Re = M^−0.149 (J − 0.857); U = μ Re/(ρ d) | Ellipsoidal regime: H > 2, Eo < 40, M < 10⁻³. Clean correction: U_clean = U_dirty[1 + Γ/(1+κ)] (Clift Eq. 7-10, Fig. 7.7). Spherical cap: U = 0.711 √(g d Δρ/ρ). | **[2nd]** TAMOC source code, `dbm_phys.f95` (github.com/socolofs/tamoc), which cites Clift pp. 175–176 and 206 |
| Leifer et al. 2000 [Lei00b]; Leifer & Patro 2002 [Lei02] | Clean and dirty parameterisations, with temperature dependence for large clean bubbles | Seawater; used in Vel15 | Formulas **[UNVERIFIED]** (no PDF) |
| Woolf 1993 [Woo93] | Dirty-bubble rise speed | Used in Vel15 | **[UNVERIFIED]** |

Evidence on the size of the effect **[FT]**:
- Veloso et al. (2015) [Vel15] found that the choice of rise model alone changed flow rate by up to 53 %.
- Weidner et al. (2019) [Wei19] *measured* rise speeds of 4–36 cm/s by tracking. The speed rose by about
  20 cm/s per mm below a = 1.5 mm and by only about 1 cm/s per mm above it.

This supports the method note: measure w per station and use the models only for comparison. Report
Mendelson as the clean bound and Clift/Grace dirty as the dirty bound. For a ≥ 1.5 mm the weak
dependence of U on a means a stream-mean w in step 4 causes little covariance bias. Wei19 averages
V·v per bubble for exactly this reason [FT]. Cold water raises μ, so evaluate Mo, M and H at −1.9 °C.

## 4. Single-target detection and size from TS

- **Weidner et al. (2019) [Wei19] [FT]**. EK80 WBT with ES18-11, LFM 16–26 kHz, about 7.5 cm resolution.
  - Acceptance: SNR ≥ 10 dB; ≥ 10 cm separation from other scatterers; tracked over ≥ 3 pings; part of
    a vertical plume.
  - A single bubble gives a smooth, roughly flat TS(f). Interference peaks and nulls flag unresolved
    multiples.
  - TS(f) is beam-compensated by split-beam angle, averaged over pings, and least-squares fitted to a
    spherical model over a = 0.5–9 mm.
  - Ping-to-ping TS variability was ±1.5 dB, about 0.33 mm for a 1.5 mm bubble.
  - No shape correction was applied; the authors flag this as an unquantified bias.
  - Dense plumes cause under-counting. Large bubbles are under-sampled in short records, so flux is
    biased low.
  - Single bubbles could be isolated at about 70 % of seeps.
- **Veloso et al. (2015) [Vel15] [FT]**. EK60 at 38 kHz. No per-target inversion: they used the
  geometric-mean TS of a layer together with a video-derived size distribution. Thresholds were −70 dB
  plus manual cleaning. Faulty split-beam angles occur when multiple targets are present.
- **Jerram et al. (2015) [Jer15] [FT]**. 18 kHz. Split-beam angles assume one target per range sample,
  so multiple plumes corrupt both angles and beam compensation. No size inversion.
- **Weber et al. (2014) [Web14]**. Multibeam plus split-beam mapping, with flux using ROV size data **[Abs]**.
- **Li et al. (2020) [Li20]**. Broadband 3.5–200 kHz inversion for a depth-dependent size distribution,
  with Monte Carlo flux **[Abs]**.
- **Ostrovsky (2003) [Ost03]**. Multiple targets near the bottom biased echo counting low. Echo
  integration was reliable there **[Abs]**.

**Implications for GasFlux.**
1. Number-weighted ⟨V⟩ and ⟨σ_bs⟩ from single targets carry three biases:
   - (a) Small bubbles fall below the SNR threshold, first at off-axis positions. Use a size- and
     angle-dependent detection probability, or restrict to compensation ≤ 3 dB, which is already the rule.
   - (b) Merged pairs inflate σ. Keep the echo-length 0.8–1.8 criterion, and add TS(f) smoothness as in
     Wei19.
   - (c) The shape and orientation spread found by Pad21 above ka ≈ 0.5.
2. Bias (b) shifts ⟨σ⟩ and ⟨V⟩ in the same direction, so it partly cancels in ⟨V⟩/⟨σ⟩. Bias (a) does not.
   Both belong in the Monte Carlo.

## 5. Echo-integration flux equations

- **Linearity**: Foote (1983) [Foo83c] verified that echo energy sums linearly over scatterers **[Abs]**,
  which is the basis of ∫s_v dV = Σσ_bs,i B_i. Definitions follow MacLennan et al. (2002) [Mac02b] **[Abs]**.
- **Veloso et al. (2015) [Vel15] [FT]**, Eqs. 13a–15:
  ṁ = ρ_G Δσ_bs (4π/3D) ∫r³N(r)U(r)dr / ∫N(r)σ_bs(r)dr,
  with D = c_wτ/2. Written compactly, ṁ = ρ_G 10^{TS/10} Ψ.
  This is the same structure as method-note step 3, Q = w Σσ/Δz · ⟨V⟩/⟨σ_bs⟩, when U does not depend on r.
- **Weidner et al. (2019) [Wei19] [FT]**:
  - Eq. 5, direct: Q = (N/z)·⟨(4/3)πa³v⟩
  - Eq. 6, inferred parameters: Q = (N/z)∫(4/3)πa³ρ(a)v(a)da
- **Muyakshin & Sauter (2010) [Muy10]**: a vertical echosounder over a plume. Backscatter cross-section is
  linear in gas flux, with a size-distribution parameterisation and a hydrate-skin correction **[Abs]**.
- **Leblond et al. (2014) [Leb14]**: volumetric flow of bubbles from echosounder data. DOI verified; content
  not read.

The method in the method note is consistent with this literature. The new elements are:
- per-layer ⟨V⟩/⟨σ⟩ from in-beam single targets;
- the stream-angle beam correction;
- the non-spherical σ_bs.

---

## References (DOI verified via Undermind)

- [And50] Anderson 1950, JASA. 10.1121/1.1906621
- [Str53] Strasberg 1953, JASA. 10.1121/1.1907076
- [Wat69] Waterman 1969, JASA. 10.1121/1.1911619
- [Wat09] Waterman 2009, JASA. 10.1121/1.3035839
- [Feu94] Feuillade & Werby 1994, JASA. 10.1121/1.410558
- [Feu12] Feuillade 2012, JASA. 10.1121/1.3658440
- [Ye97b] Ye 1997, JASA. 10.1121/1.418225
- [Spr17] Spratt et al. 2017, JASA. 10.1121/1.4985137
- [Oku03] Okumura et al. 2003, ICES JMS. 10.1016/S1054-3139(03)00060-2
- [Jec15] Jech et al. 2015, JASA. 10.1121/1.4937607
- [Kar98] Karageorghis & Fairweather 1998, JASA. 10.1121/1.423961
- [Kon90] Kondapalli et al. 1990, JASA. DOI not retrieved; cite after checking.
- [Kot08] Kotsis & Roumeliotis 2008, Acoust. Phys. 10.1134/S1063771008020036
- [Fur88] Furusawa 1988, J. Acoust. Soc. Jpn (E). 10.1250/AST.9.13
- [Lim17] Lim 2017, JASA. 10.1121/1.4998730
- [Doi00] Doicu, Eremin & Wriedt 2000, Academic Press. 10.1016/b978-0-12-219740-6.x5000-x
- [Sta00] Stanton & Chu 2000, ICES JMS. 10.1006/JMSC.1999.0517
- [Thu97] Thuraisingham 1997, Ultrasonics. 10.1016/S0041-624X(97)00021-8
- [Ain09] Ainslie & Leighton 2009, JASA. 10.1121/1.3180130
- [Ain11] Ainslie & Leighton 2011, JASA. 10.1121/1.3628321
- [Pad19] Padilla & Weber 2019, JASA (abstract). 10.1121/1.5101204
- [Pad21] Padilla & Weber 2021, JASA. 10.1121/10.0004246
- [Wel66] Wellek, Agrawal & Skelland 1966, AIChE J. 10.1002/AIC.690120506
- [Leg12] Legendre, Zenit & Vélez-Cordero 2012, Phys. Fluids. 10.1063/1.4705527
- [Aoy16] Aoyama et al. 2016, IJMF. 10.1016/J.IJMULTIPHASEFLOW.2015.10.003
- [Tom02] Tomiyama et al. 2002, IJMF. 10.1016/S0301-9322(02)00032-0
- [Moo65] Moore 1965, JFM. 10.1017/S0022112065001660
- [Est24] Wall-bubble study quoting Legendre 2012 (Undermind key Est24). DOI not retrieved; used only as a secondary source.
- [Kov26b] Kováts & Zähringer 2026, Exp. Comput. Multiphase Flow. 10.1007/s42757-025-0274-x
- [Fan90] Fan & Tsuchiya 1990, Butterworth-Heinemann. 10.1016/c2009-0-24002-5
- [Cli78] Clift, Grace & Weber 1978, *Bubbles, Drops, and Particles*, Academic Press. No DOI; index record
  https://www.semanticscholar.org/paper/0f9f6ab31a685e621053a6ebe89a9e00fc29dc96
- [Men67] Mendelson 1967, AIChE J. 10.1002/AIC.690130213
- [Lei00b] Leifer, Patro & Bowyer 2000, JTECH. 10.1175/1520-0426(2000)017<1392:ASOTTV>2.0.CO;2
- [Lei02] Leifer & Patro 2002, Cont. Shelf Res. 10.1016/S0278-4343(02)00065-1
- [Lei10c] Leifer & Culling 2010, Geo-Mar. Lett. (eScholarship copy read; journal DOI not retrieved)
- [Woo93] Woolf 1993, Atmos.-Ocean. 10.1080/07055900.1993.9649484
- [Wan16] Wang et al. 2016, JGR Oceans. 10.1002/2015JC011452
- [Web14] Weber et al. 2014, G-cubed. 10.1002/2014GC005271
- [Jer15] Jerram, Weber & Beaudoin 2015, G-cubed. 10.1002/2014GC005429
- [Vel15] Veloso et al. 2015, L&O Methods. 10.1002/lom3.10024
- [Wei19] Weidner et al. 2019, Cont. Shelf Res. 10.1016/J.CSR.2018.12.005
- [Li20] Li et al. 2020, JGR Oceans. 10.1029/2020jc016360
- [Ost03] Ostrovsky 2003, L&O. 10.4319/lo.2003.48.3.1030
- [Muy10] Muyakshin & Sauter 2010, Oceanology. 10.1134/S0001437010060202
- [Leb14] Leblond, Scalabrin & Berger 2014, Mar. Geophys. Res. 10.1007/s11001-014-9223-y
- [Foo83c] Foote 1983, JASA. 10.1121/1.389583
- [Mac02b] MacLennan, Fernandes & Dalen 2002, ICES JMS. 10.1006/JMSC.2001.1158

**Open items.** Get full texts, either uploaded to the Undermind workspace "Methods Cryo-Seep" or from
the library, for: Wat09, Feu94, Wel66, Aoy16, Leg12, Men67, Lei02, Web14 and Pad21. Then turn the
[UNVERIFIED] formulas above into [FT] before the manuscript cites them.
