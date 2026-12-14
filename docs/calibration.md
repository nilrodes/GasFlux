# EK80 I/O and calibration (work package 2.1)

Code: `src/gasflux/io.py`, `src/gasflux/calibration.py`. Tests: `tests/test_io.py`,
`tests/test_calibration.py`. Diagnostic figures: `outputs/calibration/` (gitignored). The derived
calibration is cached in `<DATA_ROOT>/cache/calibration/system_calibration.json` (with the
full report), echograms in `<DATA_ROOT>/cache/echograms/<station>/<file>/`.

All numbers below were produced on 2026-12-04 from the Zenodo files (10.5281/zenodo.23261427).

## 1. Data inventory

### Transmit power (from the raw files, per ping; constant within each file)

| Station | File (time UTC) | Pings | Power |
|---|---|---|---|
| EK-02 | T102053 (10:20:53-10:25:13) | 2451 | 450 W |
| EK-02 | T102513 (10:25:13-10:25:37) | 221 | **225 W** |
| EK-02 | T102537 (10:25:37-10:32:46) | 4059 | **45 W** |
| EK-02 | T103246 (10:32:46-10:34:01) | 710 | **45 W** |
| EK-02 | T103401 ... T112416 (10:34:01-11:28:35), 8 files | 30 865 | 450 W |
| EK-04 | T124250 (12:42:50-12:48:10) | 2944 | **225 W** |
| EK-04 | T124810 (12:48:10-14:29:31) | 56 107 | 450 W |
| EK-04 | T142948 (14:29:48-14:53:44), **sphere calibration** | 13 326 | 450 W |
| EK-04 | T145409 (14:54:09-14:54:17) | 56 | 450 W |
| EK-06 | T103939, T104132 (10:39:39-12:01:26) | 563 + 24 627 | 450 W |
| EK-07 | T123639 (12:36:39-13:47:48) | 30 371 | 450 W |

So the Zenodo ReadMe is right that EK-02 was switched 450 W -> 45 W -> 450 W, with a short 225 W
file in between. EK-04 also starts with a 225 W file. Everything else is at 450 W (the
transducer maximum). `io.transmit_power_table(station)` reproduces this table;
`load_echograms(..., tx_power_w=450)` selects pings by power. Calibrated Sv/TS include the
power, so the low-power files are usable in principle; see section 6 for a check.

All files: LFM 35-45 kHz, 0.512 ms, slope 0.2232, sample interval 64 us (decimation 32 x 3 of
1.5 MHz), 1048 samples (~48 m), `sample_time_offset` 0, beam type 17 (3 sectors). The raw
headers carry the EK80 default environment (10 degC, 35 PSU, c = 1491.49 m/s) in every file.

### Calibration recording

The sphere recording is in **EK-04 `...-T142948.raw`**: the sphere is in the beam from ping 3902
(14:36:39) to ~8960 (14:45:51); before that the file holds an empty water column, after it the
EK-04 seep. The EK80 software's own hits (XML `TargetHits`, 5000 hits) are from 14:39:08 to
14:45:41 (pings 5283-8909). A second, weaker object hangs 0.3-1.5 m above the sphere on the
same line; EK80 accepted some of its echoes (around 5.8 m, pings ~6200-7200) as sphere hits.

The calibration XML (`CalibrationDataFile-D20260318-T143745.xml`) declares the target
"cryo-seep-cal": diameter 38.1 mm, density 14.95 g/cm^3, c_L 6853 m/s, c_T 4171 m/s, i.e. the
standard **38.1 mm tungsten-carbide (6 % Co) sphere**. `CalibrationResults` is empty, but the
EK80 calibration result was evidently saved to the transceiver: from EK-04 `T145409` (14:54)
onwards the raw files carry a 101-point broadband `FrequencyPar` table (gain 17.3-21.1 dB). The
XML `PreviousModelParameters` (gain 15.3-17.5 dB, widths 19.5-15.2 deg, exact 1/f) are EK80's
transducer-model defaults, not a measurement. EK80 computed both its hits and its reference
curve with c = 1491.49 m/s (its default environment), not with the CTD.

## 2. Pulse compression, power, angles (`io.py`)

* Parsing: `echopype.open_raw` (0.11.1). Replica: echopype's `tapered_chirp` +
  `filter_decimate_chirp` with the file's WBT (159 taps) and PC (57 taps) filters.
* **Trap found (not in the notes):** the pulse duration is stored as float32. Converted to float64
  (0.0005119999987 s) the chirp has 767 instead of 768 samples. Kept as float32 as echopype does;
  this changes tau_eff by 0.2 % and the replica by 0.5 %.
* Matched filter `pc[n] = sum_k x[n+k] conj(y[k]) / ||y||^2` (FFT convolution in float64; echopype
  uses complex64, which explains its +-0.3 dB differences on noise-level samples).
* Power `P = 3 |mean_sector pc|^2 / 8 ((z_er + z_et)/z_er)^2 / z_et`, z_er = 10 800 ohm,
  z_et = 75 ohm (FrequencyPar and XML).
* With the same range convention, gain and environment, my TS/Sv equal echopype's to
  < 2e-4 dB on all strong samples, and the angles to < 6e-4 deg (`test_matches_echopype_on_raw_file`).
* Angles: echopype's 3-sector combination, `electrical / (10 * 40/38)`, **no offsets subtracted**
  (face-normal angles, as `types.py` requires). The offsets (0.15 / 0.34 deg) live only in
  `Echogram.beam`. The signs and magnitudes agree with EK80's own hit angles (correlation
  0.90/0.94, median difference 0.18/0.01 deg over 3343 time-matched hits).
* tau_eff of the replica: 1.4166e-4 s (echopype's value is identical after the float32 fix).
* Sub-sample peaks: at 64 us sampling the compressed peak of a point target can fall between two
  samples, which loses up to 0.76 dB in TS (measured on a synthetic chirp). `io.interpolated_peak`
  (shift to baseband 0, band-limited interpolation) recovers the peak to 0.003 dB and its position
  to 0.01 sample. **The `Echogram.ts_db` samples keep this scalloping**; single-target TS for
  package 2.3 must come from `io.ts_spectra()` (which returns the interpolated `ts_peak_db`) or
  use `interpolated_peak`. Sv (energy) is not affected.
* The acoustic band 35-45 kHz is aliased in the decimated data (it straddles the Nyquist
  frequency; 40 kHz appears at -6875 Hz). `baseband_to_true_frequency` maps FFT bins.

## 3. Range and TVG convention (decision)

**Decision: `r = n * dt * c / 2` and TVG with `r` itself, for TS and Sv, for sphere and data.**
echopype's `r - c*tau/4` (0.184 m) is not used.

Evidence:
1. First principles: the replica passes through the same WBT and PC filters as the data, so the
   filter delays cancel; with `pc[n] = sum_k x[n+k] y*[k]` the compressed peak sits at the
   sample where the echo begins, i.e. at the two-way travel time. A synthetic chirp started at
   sample 50 + k/96 compresses to a peak at 50 + k/96 (+-0.01 sample; `test_compressed_peak_marks_echo_start_and_interpolation`).
   The c*tau/4 shift is the CW logic (centre of a rectangular pulse's sampling volume) and has no
   meaning after compression, where the compressed pulse is centred on the target.
2. Transmit breakthrough: the compressed transmit pulse peaks at sample 0.
3. EK80 itself: my peak ranges equal EK80's hit ranges rescaled by c_CTD / 1491.49 (median
   difference +0.010 m over 3343 hits), so EK80 does not apply a c*tau/4 shift either.
4. Sphere data: fitting the residual of compensated sphere TS against 1/r (near-axis hits,
   C <= 1 dB, 5.9-9.5 m, 1799 hits) gives a TVG-range offset of **+0.02 +- 0.04 m** (block
   bootstrap); echopype's -0.18 m is excluded at about 4 sigma. Other subsets: -0.02 +- 0.09
   (C <= 0.5 dB), -0.10 +- 0.08 (C <= 2), +0.04 +- 0.06 m (C <= 3).

Residual alignment uncertainty: the decimation phase of the WBT relative to the replica is not
documented; +-0.5 sample (+-2.3 cm) is carried in the uncertainty budget.

Effect of echopype's convention relative to ours (c = 1440 m/s, tau = 0.512 ms):

| range | TS, same gain | Sv, same gain | TS, each with its own sphere gain | Sv, each with its own sphere gain |
|---|---|---|---|---|
| 3 m | -1.10 dB | -0.55 dB | -0.66 dB | -0.10 dB |
| 8 m | -0.41 dB | -0.20 dB | +0.04 dB | +0.24 dB |
| 13 m | -0.25 dB | -0.12 dB | +0.20 dB | +0.32 dB |

("own sphere gain": a gain derived from the sphere at its median range, 7.27 m, with the same
convention, which removes the bias at 7.27 m only. The bias then changes sign across the water
column and differs between TS and Sv.)

## 4. Environment

`io.station_environment(station)` builds the CTD profile (`environment.build_environment`) and
honours `salinity_from` in `config/stations.yaml`; a cast with suspect salinity is refused
unless a substitute is given. Sound speed is the harmonic path mean and absorption the mean
(Francois-Garrison, 40 kHz, pH 8) from the transducer (0.82 m) over 15 m.

| Station | CTD | c [m/s] | alpha(40 kHz) [dB/m] |
|---|---|---|---|
| calibration (EK-04) | CTD-06 | 1439.80 (to 8.8 m) | 0.01077 |
| EK-02 | CTD-05 | 1439.53 | 0.01071 |
| EK-04 | CTD-06 | 1439.84 | 0.01077 |
| EK-06 | **T from CTD-07, S from CTD-08** | 1439.78 | 0.01076 |
| EK-07 | CTD-08 | 1439.77 | 0.01076 |

**EK-06:** the CTD-07 conductivity is faulty (16-18 PSU at -1.9 degC, about 1 K below the
freezing point). Decided by Nil (2026-12-04): **salinity from CTD-08, temperature from CTD-07**
(`salinity_from: CTD/CTD/CTD-08`). The manuscript must state this substitution.

## 5. Sphere calibration (`calibration.py`)

### Sphere model
Elastic solid sphere, modal series (Faran 1951, notation of MacLennan 1981). Checks:
* reproduces the EK80 TargetReference curve (c = 1491.49 m/s, rho = 1026.95) to <= 0.016 dB
  (rounding of the XML values) over 35-45 kHz;
* -42.40 dB at 38 kHz (published value for this sphere: -42.4 dB);
* rigid-sphere geometric limit, series convergence (tests).

In situ (CTD-06: c = 1439.8 m/s, rho = 1028.0 kg/m^3) the sphere TS at 40 kHz is **-40.76 dB**,
0.85 dB above the EK80 reference curve (-41.61 dB), because EK80 used c = 1491.49 m/s. The
time-domain reference is the theoretical **matched-filter peak** of the sphere echo,
-40.81 dB (the sphere response weighted by the replica spectrum).

### Hit extraction
`extract_sphere_hits()`: pings 3850-8960 of T142948; the strongest local maximum of compressed
power in 3.5-12 m per ping (the sphere is always stronger than the second object); interpolated
peak; angles power-weighted over the peak +-1 sample; TS(f) from the FFT of the compressed echo
(window 3 samples before, 15 after the peak = EK80's 0.15/0.70 m), divided by the replica
autocorrelation in the same window **shifted by the same sub-sample delay** (without this shift
TS(f) at the band edges depends on the sub-sample position by up to 0.8 dB); path-mean
alpha(f). 4877 hits, 4521 used (angle SD over the main lobe <= 1 deg, rough compensation <= 6 dB).
Hits cover 4.9-11 m and +-10 deg in both planes.

### Results

**Time domain (used for the pulse-compressed Sv/TS echogram):** robust least-squares fit of
`TS0 - TS_theory = 2G - C(al, at)` with the Simrad polynomial:

| | value | block-bootstrap SD |
|---|---|---|
| G | **19.41 dB** | 0.012 |
| beamwidth alongship (one-way -3 dB, 40 kHz) | 16.78 deg | 0.38 |
| beamwidth athwartship | 17.43 deg | 0.31 |
| offset alongship | 0.15 deg | 0.07 |
| offset athwartship | 0.34 deg | 0.07 |
| Psi(40 kHz) = 10 log(bw_al bw_at / 5800) | **-12.97 dB** | 0.09 |

Single-hit residual: robust SD 0.14 dB, RMS 0.31 dB. Residuals are flat within +-0.1 dB up to
3 deg off axis; beyond 5 deg the scatter grows to about +-0.5 dB (limit of the beam polynomial).

**Gain versus frequency** (250 Hz bands, beam fixed to the time-domain fit scaled as 1/f,
hits with compensation <= 3 dB; SE from block medians):

| f | G(f) | SE |
|---|---|---|
| 35.4 kHz | 18.59 | 0.04 |
| 37.1 kHz | 19.48 | 0.02 |
| 39.1 kHz | 18.50 | 0.04 |
| 40.1 kHz | 19.06 | 0.03 |
| 42.1 kHz | 20.11 | 0.02 |
| 44.6 kHz | 20.94 | 0.03 |

G(f) rises from ~18.6 to ~21 dB with a ~1 dB dip near 39 kHz. The shape is the same within
~0.15 dB in every part of the recording (static and moving sphere, 5.8-9.4 m, on and off axis),
so it is a property of the system (transducer response), not interference. EK80's own
FrequencyPar gain shows the same shape (offset by up to ~0.25 dB, from its c = 1491.49 m/s).

**Important:** G(40 kHz) = 19.06 dB is NOT the gain of the compressed time-domain data. The
compressed peak averages over the band, so G_td (19.41 dB) is the right gain for the echogram;
echopype would use the FrequencyPar value at the centre frequency (19.23 dB), i.e. TS and Sv
0.36 dB too high (on top of the range convention). The replica-weighted mean of G(f) is
19.49 dB, 0.08 dB above G_td (expected: amplitude versus power averaging).

### Psi / beamwidth choice
* Raw-file FrequencyPar widths (EK80's fit, per frequency) wobble between 12.8 and 17.2 deg and
  do not follow 1/f; my free per-band fit wobbles similarly (+-1 deg around 1/f) but reduces the
  single-hit scatter only from 0.293 to 0.285 dB (band mean), i.e. the data do not support a beam
  structure beyond 1/f. The XML PreviousModel widths are the nominal model (exactly 1/f).
* **Chosen:** the time-domain fitted widths at 40 kHz, scaled as 1/f for TS(f) compensation, and
  Psi(40 kHz) from the 5800 rule (circular piston; it reproduces the header EBA of -12.5 dB for
  18 deg). Result -12.97 dB, consistent with the nominal 1/f-scaled header value (-12.95 dB).
* Integrating the beam polynomial (`beam.psi_numeric`) gives -12.80 dB instead, 0.17 dB larger.
  This contradicts the statement in `beam.py` that the polynomial integrates to the
  transducer's EBA; the difference is carried as Psi uncertainty (Psi cannot be measured with a
  sphere beyond the main lobe).
* Psi uncertainty: +-0.09 dB (width fit) and +-0.17 dB (pattern model) -> about 0.2 dB.

### FM "Sa correction" (Sv/TS consistency)
For a point target, `sum(s_v) Psi r^2 dr` equals sigma_bs only if the received compressed pulse
has the replica's shape (tau_eff). On the sphere, measured echo energy / (peak power * tau_eff)
= **0.957** (window -3..+15 samples) against 1.000 for the theoretical sphere echo in the same
window. With the nominal tau_eff, Sv-integrated cross-sections would be 0.19 dB (4.3 %) below
peak TS. Because the flux divides an Sv-derived Sigma sigma by a TS-derived <sigma_bs>, this does
not cancel. The echogram therefore uses `tau_compressed_s = 0.957 * tau_eff(replica)`
(Sv + 0.19 dB), analogous to the CW Sa correction. A zero-phase model of the measured G(f)
predicts 0.925 (and 0.907 for a flat-spectrum target); the system phase is unknown, so +-0.1 dB
is assigned.

### Comparison with the other gains
Sphere TS (time domain, on axis) that each gain would give, with this work's processing
(theory -40.81 dB):

| gain source | G | sphere TS | error |
|---|---|---|---|
| raw header (flat) | 16.00 | -33.99 | +6.8 dB |
| XML PreviousModel at 40 kHz | 16.45 | -34.88 | +5.9 dB |
| raw FrequencyPar at 40 kHz (EK80 cal; echopype's default for EK-06/07, while for EK-02/04 it would use the flat 16 dB) | 19.23 | -40.45 | +0.36 dB |
| this work, G(f) at 40 kHz | 19.06 | -39.96 | +0.70 dB |
| **this work, time domain** | **19.41** | -40.81 | 0 |

The EK80 software computed its XML hit TS (TsUncomp) with a gain of about 16.6 dB.

### Uncertainty of the time-domain gain (standard uncertainties, dB in G)

| component | u(G) |
|---|---|
| statistics (block bootstrap, 100-ping blocks) | 0.012 |
| sphere theory: c +-2 m/s | 0.011 |
| sphere material: c_L, c_T +-1 % | 0.002 |
| water density +-1 kg/m^3 | <0.001 |
| range alignment +-2 cm | 0.024 |
| absorption +-10 % | 0.008 |
| beam-model / fit region (C <= 3 vs 9 dB) | 0.005 |
| spread between recording segments | 0.026 |
| **combined (calibration-internal)** | **0.040** |
| not measured: stability 18 -> 19 Mar, temperature, power level (assumed) | 0.10 |
| spectral shape sphere vs bubbles (zero-phase model of G(f)) | 0.05 |
| **total, recommended for the Monte Carlo** | **0.12** |

Propagation: TS and Sv change by 2 u(G) = 0.24 dB (5.7 % in sigma). In Method A the gain enters
Sigma sigma (Sv) and <sigma_bs> (TS) alike and cancels in their ratio; it remains through the
TS -> size inversion, because the flux scales as <V>. Measured on the EK-07 targets
(`scripts/uncertainty.py`): -6.6 / +7.0 % for -/+0.24 dB. Psi CANCELS: Sv contains -Psi and the
echo integral multiplies by the same Psi, so its uncertainty does not enter the flux (corrected
after the independent verification; README, limitations). The Sa-type correction (+-0.1 dB,
2.3 %) enters Sigma sigma only, so it propagates 1:1. Beam widths enter through B(theta_stream)
and the target compensation (+-0.7 % at EK-07).

## 6. Quality gate G3

Split-half validation (even/odd 100-ping blocks; gain and beam fitted on one half, tested on the
other):

| | even -> odd | odd -> even |
|---|---|---|
| time-domain TS, median deviation | +0.011 dB | -0.008 dB |
| time-domain TS, mean deviation | +0.001 dB | -0.038 dB |
| single-hit RMS | 0.22 dB | 0.29 dB |
| TS(f), max abs deviation over 250 Hz bands (35-45 kHz) | 0.12 dB | 0.12 dB |

Per recording segment (full fit), median deviation: -0.09 (5.8 m, 5 deg off axis), -0.01, -0.01,
+0.05, +0.02, +0.04 dB (9.4 m). **G3 passes: the sphere TS is reproduced within 0.2 dB** in the
time domain and in every 250 Hz band. Caveat: the gate tests internal consistency on one
recording; it cannot test stability to the next day (EK-06, EK-07).

### Transmit-power check (EK-02 seabed)
Calibrated seabed area backscatter (Sv integrated +-0.3 m around the seabed peak, 15.3-16.1 m;
median of 300 pings, IQR <= 0.1 dB) across the power changes: 450 W -21.23 dB (end of T102053)
-> 225 W -21.08 -> 45 W -21.04 / -20.99 -> 450 W -21.15 dB (start of T103401). The calibration
holds across a factor 10 in power within ~0.15 dB, the low-power files reading slightly higher.
At EK-04 the 225 W file ends at -11.78 dB and the next (450 W) file starts at -12.32 dB (same
seabed range): 0.5 dB, which may be seabed/position change or a small compression at 450 W. The
calibration is at 450 W, so 450 W data are consistent with it; the 225 W and 45 W files should
carry an extra +-0.3 dB if used. (The seabed range at EK-02 increases by 0.8 m over the hour.)

## 7. Interface

```python
# io.py
SystemCalibration(gain_db, beam, freq_hz, gain_f_db, beamwidth_al_f_deg, beamwidth_at_f_deg,
                  gain_sd_db, sv_correction_db, source, z_et_ohm)
station_environment(station, salinity_from=<stations.yaml>) -> Environment
transmit_power_table(station) -> list[dict]
load_echograms(station, *, cal=None, salinity_from=..., max_range_m=30.0, chunk_pings=2000,
               tx_power_w=None, use_cache=True) -> Iterator[Echogram]
load_echogram(station, ping_index: slice, **kw) -> Echogram
build_cache(station, ..., force=False) -> dict
ts_spectra(station, targets: [(ping_index, range_m)], *, cal=None, search_m=0.1, n_before=3,
           n_after=15, nfft=512) -> TargetSpectra
RawFile(path)  # .compressed(pings, n_sample), .ytx, .tau_eff, .tx, .tx_power
interpolated_peak, target_spectrum, pulse_compress, power_from_pc, mechanical_angles, ...
# calibration.py
sphere_ts(f, c, rho), sphere_form_function(...), parse_calibration_xml(path=None),
extract_sphere_hits(...), derive_calibration(...) -> (SystemCalibration, report),
load_calibration(recompute=False) -> SystemCalibration, load_report() -> dict
```

`Echogram.meta`: `file`, `ping_index` (station-wide), `tau_eff_replica_s`, `k_energy`, `gain_db`,
`calibration`, `environment`, `range_convention`, `ts_note`, `sample_interval_s`.

Cached arrays are read-only memory maps (copy before modifying). Range kept: 0-30 m
(652 samples, dr = 4.6 cm), i.e. the seabed (13-16 m) and its second echo (26-32 m) are
included; note that at EK-02/EK-04 the 27-30 m samples are dominated by the second seabed echo /
reverberation, not noise (their Sv does not change with transmit power).

Runtime and cache size (cache build from raw, this laptop, all files of the station; peak
memory of the process 7.9 GB, 15.3 GB for EK-04 because echopype parses the 1.45 GB file whole):

| Station | raw | build | cache |
|---|---|---|---|
| EK-02 | 1.0 GB, 12 files | 21 s | 400 MB |
| EK-04 | 1.87 GB, 4 files | 39 s | 757 MB |
| EK-06 | 0.65 GB, 2 files | 14 s | 263 MB |
| EK-07 | 0.78 GB, 1 file | 18 s | 317 MB |

Calibration (hit extraction + fits + 200 bootstrap fits): ~30 s. Iterating a cached station is
immediate (memory-mapped).

## 8. Notes on docs/echopype_notes.md (confirmed / refuted on the data)

1. r - c tau/4 for TS and Sv: confirmed in the code; it is a bias for compressed data (section 3).
2. No calibration-XML loader: confirmed; `parse_calibration_xml` added. Note that the XML
   `CalibrationResults` is empty and the PreviousModel table is not a measurement.
3. Scalar absorption / sound-speed recomputation: confirmed (DataArrays per channel are needed);
   not relevant here because the calibration is done in `io.py`.
4. One c and one alpha per ping: kept (path means); alpha(f) is used for TS(f).
5. tau_eff fallback: not triggered; but tau_eff from echopype matches only with the float32
   pulse length (new trap, section 2).
6. add_splitbeam_angle: identical to `io.mechanical_angles` when offsets are 0 (all files have
   zero offsets in the Beam group; files with FrequencyPar have offsets in the Vendor group that
   echopype would subtract).
7. Offsets raise Sv/TS by 2B in echopype: not applicable (own calibration; offsets only in the
   beam pattern).
8. sample_time_offset: 0 in every file; `RawFile` refuses non-zero values.
9. New: echopype uses the gain at the centre frequency for the compressed data; with this
   transducer's G(f) ripple that is 0.17-0.35 dB away from the correct time-domain gain.
