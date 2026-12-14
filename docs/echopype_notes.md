# echopype 0.11.1, EK80 FM/complex data: notes for work package 2.1

Source: work package 2.0 (read-only code inspection; echopype was not run). Line numbers refer to
the installed package. Each item must be confirmed on real data in 2.1.

## Our files (ES38-18DK-Split, WBT Tube)
- Beam type 17 (3 sectors, no centre element). LFM 35-45 kHz, 0.512 ms, 450 W (EK80-02 header).
- Raw header: flat Gain 16 dB, SaCorrection 0, EBA -12.5 dB, beamwidth 18 deg, no broadband table.
- Raw header environment looks like defaults (10 degC, 35 PSU, 100 m, c = 1491.49): always pass CTD values.
- Calibration XML: `CalibrationResults` is EMPTY. Frequency tables are under
  `Common/PreviousModelParameters` (35-45 kHz; gain about 16.45 dB at 40 kHz, beamwidth about 17.1 deg).
  Sphere hits are in `TargetHits`. With echopype defaults Sv/TS would be about 0.9 dB higher than with
  that prior-model gain. The authoritative gain is the one re-derived from the sphere (gate G3).

## Formulas
- Replica: tapered chirp (slope from file), filtered and decimated with WBT and PC coefficients;
  compression normalised by ||tx||^2; compressed peak sits at the echo leading edge.
- Power: n_sectors * |mean sector|^2 / 8 * ((z_er + z_et)/z_er)^2 / z_et.
- Sv: 10log P + 20log r_tvg + 2 alpha r_tvg - 10log(lambda^2 Pt c / (32 pi^2)) - 2G - 10log tau_eff - psi(fc).
  No sa_correction in BB. psi(fc) = psi_file + 20log10(f_nom/fc) = -12.95 dB.
- TS: 10log P + 40log r_tvg + 2 alpha r_tvg - 10log(lambda^2 Pt / (16 pi^2)) - 2G. Uncompensated.
- Angles (type 17): fac1 = arg(fore conj(star)), fac2 = arg(fore conj(port));
  alongship = (fac1+fac2)/sqrt(3) / sens - offset; athwart = (fac2-fac1)/sens - offset;
  sensitivity scaled by fc/f_nom; linear conversion.

## Traps
1. `range.py` L180-199: r_tvg = r - c*tau/4 (about 0.19 m) is applied to Sv AND TS, while `echo_range`
   is unshifted. For pulse-compressed TS this looks like a bias (about -1.1 dB at 3 m, -0.26 dB at 13 m).
   The sphere gain and the data must use the same convention.
2. No loader for the Simrad calibration XML; pass `cal_params` as DataArrays with dims
   (cal_channel_id, cal_frequency). Unknown keys are silently ignored. User values are not
   frequency-scaled.
3. Scalar `sound_absorption` raises; sound speed is recomputed only if T, S, pressure and pH are all given.
4. One sound speed and one absorption (at fc) per channel and ping.
5. If tau_eff fails it falls back to the nominal duration with only a warning: check `tau_effective`.
6. `add_splitbeam_angle`: use `to_disk=False`, load data into memory, same `drop_last_hanning_zero`.
7. Non-zero angle offsets already raise Sv and TS by 2B: do not compensate twice.
8. `sample_time_offset` is ignored in `echo_range`: check absolute range against the sphere.

## From work package 1.3 (environment and beam)
- `add_splitbeam_angle` returns angles with the offsets already subtracted. `types.py` stores
  face-normal angles, so `io.py` must add the offsets back (or compute with zero offsets).
- Beamwidth/offset tables in the raw-file `FrequencyPar` (seen in EK-07) do not follow 1/f:
  integrating them gives Psi 1.4 dB (35 kHz) and 0.7 dB (45 kHz) below the 1/f-scaled value, and
  0.1 dB at 40 kHz. The calibration XML `PreviousModelParameters` widths (19.54 deg at 35 kHz,
  15.20 deg at 45 kHz) are close to 1/f. 2.1 must choose one table and justify it.
- CTD-07 salinity is faulty (see config/stations.yaml, `salinity_from`).
