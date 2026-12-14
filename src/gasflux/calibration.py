"""Sphere calibration of the ES38-18DK / WBT Tube system (work package 2.1).

Contents
--------
* :func:`sphere_form_function` / :func:`sphere_ts` - elastic solid sphere, modal series
  (Faran 1951; MacLennan 1981 notation), verified against the EK80 TargetReference response
  in the calibration XML (computed by EK80 for its own environment).
* :func:`parse_calibration_xml` - PreviousModelParameters, TargetReference, TargetHits.
* :func:`extract_sphere_hits` - sphere echoes from the raw calibration recording
  (EK-04, file ``...-T142948.raw``), with the CTD-06 environment.
* :func:`derive_calibration` - gain (time domain and versus frequency), beamwidths, offsets,
  uncertainty; returns :class:`gasflux.io.SystemCalibration` and a report dict.
* :func:`load_calibration` - cached result used by :mod:`gasflux.io`.

See docs/calibration.md for the decisions and results.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import special

# Calibration sphere declared in the calibration XML (TargetReference "cryo-seep-cal"):
# tungsten carbide (6 % cobalt binder), 38.1 mm.
WC_DIAMETER_M = 0.0381
WC_DENSITY = 14950.0  # kg/m^3 (XML: 14.95 g/cm^3)
WC_C_LONG = 6853.0  # m/s
WC_C_TRANS = 4171.0  # m/s


# ------------------------------------------------------------------------------- sphere


def _sph_jn(n, x, derivative=False):
    return special.spherical_jn(n, x, derivative)


def _sph_yn(n, x, derivative=False):
    return special.spherical_yn(n, x, derivative)


def sphere_form_function(
    f_hz,
    c_water: float,
    rho_water: float,
    a_m: float = WC_DIAMETER_M / 2,
    c_long: float = WC_C_LONG,
    c_trans: float = WC_C_TRANS,
    rho_sphere: float = WC_DENSITY,
    n_max: int | None = None,
):
    """Complex backscattering form function ``f_inf`` of an elastic solid sphere.

    ``sigma_bs = a^2 |f_inf|^2 / 4``. Modal series of Faran (1951) in the notation of
    MacLennan (1981, "The theory of solid spheres as sonar calibration targets", Scottish
    Fisheries Research Report 22)::

        q = ka, q1 = q c/c1, q2 = q c/c2, alpha = 2 (rho1/rho)(c2/c)^2,
        beta = (rho1/rho)(c1/c)^2 - alpha
        A2 = (n^2+n-2) j(q2) + q2^2 j''(q2);  A1 = 2n(n+1) (q1 j'(q1) - j(q1))
        B2 = A2 q1^2 (beta j(q1) - alpha j''(q1)) - A1 alpha (j(q2) - q2 j'(q2))
        B1 = q (A2 q1 j'(q1) - A1 j(q2))
        eta_n = atan(-(B2 j'(q) - B1 j(q)) / (B2 y'(q) - B1 y(q)))
        f_inf = -(2/q) sum (-1)^n (2n+1) sin(eta_n) exp(i eta_n)
    """
    f = np.atleast_1d(np.asarray(f_hz, float))
    q = 2 * np.pi * f * a_m / c_water
    q1 = q * c_water / c_long
    q2 = q * c_water / c_trans
    alpha = 2 * (rho_sphere / rho_water) * (c_trans / c_water) ** 2
    beta = (rho_sphere / rho_water) * (c_long / c_water) ** 2 - alpha
    if n_max is None:
        n_max = int(np.ceil(q.max() + 4 * q.max() ** (1 / 3) + 10))
    total = np.zeros_like(q, dtype=complex)
    for n in range(n_max + 1):
        j_q, dj_q = _sph_jn(n, q), _sph_jn(n, q, True)
        y_q, dy_q = _sph_yn(n, q), _sph_yn(n, q, True)
        j1, dj1 = _sph_jn(n, q1), _sph_jn(n, q1, True)
        j2, dj2 = _sph_jn(n, q2), _sph_jn(n, q2, True)
        ddj1 = (n * (n + 1) / q1**2 - 1) * j1 - 2 / q1 * dj1
        ddj2 = (n * (n + 1) / q2**2 - 1) * j2 - 2 / q2 * dj2
        a2 = (n * n + n - 2) * j2 + q2**2 * ddj2
        a1 = 2 * n * (n + 1) * (q1 * dj1 - j1)
        b2 = a2 * q1**2 * (beta * j1 - alpha * ddj1) - a1 * alpha * (j2 - q2 * dj2)
        b1 = q * (a2 * q1 * dj1 - a1 * j2)
        with np.errstate(invalid="ignore", divide="ignore"):
            eta = np.arctan(-(b2 * dj_q - b1 * j_q) / (b2 * dy_q - b1 * y_q))
        eta = np.where(np.isnan(eta), 0.0, eta)  # 0/0: negligible high-order mode
        total += (-1) ** n * (2 * n + 1) * np.sin(eta) * np.exp(1j * eta)
    out = -2.0 / q * total
    return out if np.ndim(f_hz) else out[0]


def sphere_ts(f_hz, c_water: float, rho_water: float, **kw):
    """Theoretical TS [dB re 1 m^2] of the calibration sphere."""
    a = kw.get("a_m", WC_DIAMETER_M / 2)
    ff = sphere_form_function(f_hz, c_water, rho_water, **kw)
    return 10 * np.log10(a**2 * np.abs(ff) ** 2 / 4)


def sphere_ts_compressed(f_hz, weight, c_water, rho_water, **kw):
    """TS that the matched-filter PEAK of a sphere echo represents [dB].

    ``weight`` is the replica power spectrum |Y_tx(f)|^2 on ``f_hz`` (uniform grid). The peak
    of the compressed echo is ``max_tau |sum H(f) W(f) exp(i 2 pi f tau)| / sum W(f)`` with
    ``H = a f_inf / 2`` (independent of the time-sign convention of ``H``).
    """
    f = np.asarray(f_hz, float)
    w = np.asarray(weight, float)
    a = kw.get("a_m", WC_DIAMETER_M / 2)
    h = a * sphere_form_function(f, c_water, rho_water, **kw) / 2
    df = f[1] - f[0]
    n = 4096
    tau = np.fft.fftfreq(n, df)
    spec = np.zeros(n, complex)
    spec[: len(f)] = h * w
    amp = np.abs(np.fft.ifft(spec)) * n / w.sum()
    del tau
    return float(20 * np.log10(amp.max()))


def compressed_metrics(f_hz, weight, h=None, window=None, n_fft: int = 8192):
    """Peak power and energy of the compressed echo of a target with spectrum ``h``.

    ``weight`` = replica power spectrum |Y_tx(f)|^2 (times any system response) on the
    uniform grid ``f_hz``; ``h`` the target's complex (amplitude) response (default 1).
    Returns ``(peak, energy_over_peak [s])`` where ``energy_over_peak`` is
    ``integral |y|^2 dt / max |y|^2`` (= tau_eff for h = 1 and an ideal system), optionally
    limited to ``window = (t_before, t_after)`` seconds around the peak.
    """
    f = np.asarray(f_hz, float)
    w = np.asarray(weight, float) if np.isrealobj(weight) else np.asarray(weight)
    hh = np.ones_like(f) if h is None else np.asarray(h)
    df = f[1] - f[0]
    spec = np.zeros(n_fft, complex)
    spec[: len(f)] = hh * w
    y = np.fft.ifft(spec) * n_fft * df  # time step 1/(n_fft df)
    dt = 1.0 / (n_fft * df)
    p = np.abs(y) ** 2
    k = int(np.argmax(p))
    if window is not None:
        idx = (np.arange(n_fft) - k + n_fft // 2) % n_fft - n_fft // 2
        sel = (idx * dt >= -window[0]) & (idx * dt <= window[1])
        e = p[sel].sum() * dt
    else:
        e = p.sum() * dt
    return float(p[k]), float(e / p[k])


# ----------------------------------------------------------------------------- sphere hits

CAL_STATION = "EK-04"
CAL_FILE = "Cryo-seep-EK80-04-D20260318-T142948.raw"
CAL_CTD = "CTD/CTD/CTD-06"
# The sphere is in the beam from ping 3902 (14:36:39 UTC) to ~8960 (14:45:51); before that the
# file holds water column without targets and after it the EK-04 seep (bubbles). The EK80
# software's own hits (XML TargetHits) span 14:39:08-14:45:41 (pings 5283-8909).
CAL_PINGS = slice(3850, 8960)


def find_peaks_ping(p_line: np.ndarray, r: np.ndarray, r_min: float, r_max: float,
                    p_min: float):
    """Indices of local maxima of a power line inside ``[r_min, r_max]`` above ``p_min``."""
    from scipy.signal import find_peaks

    sel = np.where((r >= r_min) & (r <= r_max))[0]
    if sel.size < 3:
        return np.array([], int)
    pk, _ = find_peaks(p_line[sel], height=p_min)
    return sel[pk]


def extract_sphere_hits(
    path: str | Path | None = None,
    *,
    ctd: str = CAL_CTD,
    transducer_depth_m: float | None = None,
    r_min: float = 3.5,
    r_max: float = 12.0,
    ts_min_db: float = -50.0,
    nominal_gain_db: float = 19.0,
    min_separation_m: float = 1.0,
    max_neighbour_db: float = 25.0,
    chunk: int = 2000,
    pings: slice | None = CAL_PINGS,
    n_before: int = 3,
    n_after: int = 15,
):
    """Single echoes of the calibration sphere, with time-domain and spectral TS.

    Detection: every local maximum of the compressed power within ``[r_min, r_max]`` whose
    TS (with ``nominal_gain_db``, uncompensated) exceeds ``ts_min_db`` is a candidate. The
    sphere is the strongest candidate of a ping. A hit is ``isolated`` if no other
    candidate stronger than ``TS - max_neighbour_db`` lies within ``min_separation_m``
    (the second object on the line, ~0.3-1.5 m above the sphere, interferes otherwise).

    Returned TS values are computed with gain 0 dB (i.e. ``TS + 2G`` = measured), so that
    the gain follows from ``G = (TS0 + compensation - TS_theory) / 2``.
    """
    from gasflux import environment as env_mod
    from gasflux import io

    if path is None:
        path = io.data_root() / io.station_config(CAL_STATION)["raw_dir"] / CAL_FILE
    if transducer_depth_m is None:
        transducer_depth_m = float(io.station_config(CAL_STATION)["transducer_depth_m"])
    env = env_mod.build_environment(ctd)
    rf = io.RawFile(path)
    tx = rf.tx
    ptx = rf.tx_power
    # path means to a typical sphere depth; range-dependent values are applied per hit below
    c, _ = env_mod.path_means(env, transducer_depth_m, transducer_depth_m + 8.0)
    n_sample = int(np.ceil(r_max / (tx.sample_interval_s * c / 2))) + 25
    r = io.range_axis(n_sample, tx.sample_interval_s, c)
    rho = float(env.at("density", transducer_depth_m + 8.0))

    idx_all = np.arange(rf.n_ping)[pings] if pings is not None else np.arange(rf.n_ping)
    rows = []
    spectra = []
    f_axis = None
    for k0 in range(0, len(idx_all), chunk):
        idx = idx_all[k0 : k0 + chunk]
        pc = rf.compressed(slice(int(idx[0]), int(idx[-1]) + 1), n_sample)
        y = pc.mean(axis=-1)
        p = io.power_from_pc(pc, tx.z_er_ohm)
        al_all, at_all = io.mechanical_angles(pc, tx)
        for j, ip in enumerate(idx):
            ts16 = io.ts_from_power(p[j], np.maximum(r, 1e-3), c, 0.0, ptx[ip], nominal_gain_db)
            cand = find_peaks_ping(ts16, r, r_min, r_max, ts_min_db)
            if cand.size == 0:
                continue
            best = cand[np.argmax(ts16[cand])]
            others = cand[cand != best]
            sep = np.abs(r[others] - r[best]) if others.size else np.array([np.inf])
            close = others[sep < min_separation_m] if others.size else others
            isolated = not np.any(ts16[close] > ts16[best] - max_neighbour_db)
            p_pk, pos = io.interpolated_peak(y[j], best, rf.fs_dec)
            r_pk = pos * tx.sample_interval_s * c / 2
            # path-mean c and alpha to the target depth
            depth = transducer_depth_m + r_pk
            c_t, a_t = env_mod.path_means(env, transducer_depth_m, depth)
            r_pk = pos * tx.sample_interval_s * c_t / 2
            p_w = (
                pc.shape[-1] * p_pk / 8.0
                * ((tx.z_er_ohm + io.Z_ET_DEFAULT) / tx.z_er_ohm) ** 2 / io.Z_ET_DEFAULT
            )
            ts0 = io.ts_from_power(p_w, r_pk, c_t, a_t, ptx[ip], 0.0)
            # angles: power-weighted over the main lobe (peak +-1 sample)
            w = p[j, best - 1 : best + 2]
            al = float(np.sum(w * al_all[j, best - 1 : best + 2]) / w.sum())
            at = float(np.sum(w * at_all[j, best - 1 : best + 2]) / w.sum())
            al_sd = float(np.std(al_all[j, best - 1 : best + 2]))
            at_sd = float(np.std(at_all[j, best - 1 : best + 2]))
            # echo length at -6 dB, in samples (relative to the peak sample value)
            above = p[j, max(best - 6, 0) : best + 7] >= p[j, best] / 4
            # echo energy over the spectral window relative to (peak power * tau_eff):
            # 1 for a point target and an ideal (replica-shaped) system
            e_win = p[j, best - n_before : best + n_after + 1].sum() / rf.fs_dec
            energy_ratio = float(e_win / (p_w * rf.tau_eff))
            try:
                f, spec = io.target_spectrum(y[j], best, rf.ytx, rf.fs_dec, n_before, n_after,
                                               frac=pos - best)
            except ValueError:
                continue
            band = (f >= tx.f_start_hz) & (f <= tx.f_stop_hz)
            if f_axis is None:
                f_axis = f[band]
            a_f = path_absorption(env, f_axis, transducer_depth_m, depth)
            p_f = io.power_spectrum(spec[band], pc.shape[-1], tx.z_er_ohm)
            ts0_f = io.ts_f_from_power(p_f, f_axis, r_pk, c_t, a_f, ptx[ip], 0.0)
            rows.append(
                dict(
                    ping=int(ip), time=rf.ping_time[ip], range_m=r_pk, c=c_t, alpha=a_t,
                    ts0_td=float(ts0), al=al, at=at, al_sd=al_sd, at_sd=at_sd,
                    echo_len=int(above.sum()), isolated=bool(isolated),
                    energy_ratio=energy_ratio,
                    n_cand=int(cand.size), ptx=float(ptx[ip]),
                )
            )
            spectra.append(ts0_f)
    hits = {k: np.array([row[k] for row in rows]) for k in rows[0]} if rows else {}
    meta = dict(
        file=str(Path(path).name), ctd=ctd, c_nominal=c, rho_water=rho,
        tau_eff=rf.tau_eff, fs_dec=rf.fs_dec, replica=rf.ytx,
        transducer_depth_m=transducer_depth_m, nominal_gain_db=nominal_gain_db,
        n_before=n_before, n_after=n_after, env_source=env.source,
    )
    return hits, f_axis, np.array(spectra), meta


def beam_model_db(al, at, gain2_db, bw_al, bw_at, off_al, off_at):
    """``2G - C(al, at)``: uncompensated TS minus target TS for the Simrad beam polynomial."""
    from gasflux import beam as beam_mod
    from gasflux.types import BeamParams

    bp = BeamParams(bw_al, bw_at, off_al, off_at, 0.0, 1.0)
    return gain2_db - beam_mod.compensation_db(bp, al, at)


def fit_beam(ts0_minus_theory, al, at, *, x0=(38.8, 17.0, 17.0, 0.0, 0.0), loss="soft_l1",
             f_scale=0.3):
    """Least-squares fit of ``TS0 - TS_theory = 2G - C(al, at; bw, offsets)``.

    Returns ``dict(gain_db, bw_al, bw_at, off_al, off_at, rms, n, cov)``. ``TS0`` is the TS
    computed with gain 0 dB, so the fitted constant is ``2G``. A robust loss is used because
    a few hits are disturbed by the second object on the line or by bubbles.
    """
    from scipy.optimize import least_squares

    y = np.asarray(ts0_minus_theory, float)
    al = np.asarray(al, float)
    at = np.asarray(at, float)

    def resid(p):
        return beam_model_db(al, at, *p) - y

    sol = least_squares(resid, x0, loss=loss, f_scale=f_scale)
    res = resid(sol.x)
    dof = max(len(y) - len(sol.x), 1)
    s2 = float(np.sum(res**2) / dof)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
    except np.linalg.LinAlgError:
        cov = np.full((5, 5), np.nan)
    return dict(
        gain_db=sol.x[0] / 2, bw_al=sol.x[1], bw_at=sol.x[2], off_al=sol.x[3], off_at=sol.x[4],
        rms=float(np.sqrt(np.mean(res**2))), mad=float(1.4826 * np.median(np.abs(res))),
        n=len(y), cov=cov, residual=res,
    )


def path_absorption(env, f_hz, depth_top: float, depth_bottom: float, n: int = 21):
    """Path-mean Francois-Garrison absorption [dB/m] at each frequency of ``f_hz``."""
    from gasflux import environment as env_mod

    z = np.linspace(depth_top, depth_bottom, n)
    return env_mod.absorption_at(env, np.asarray(f_hz, float)[:, None], z[None, :]).mean(axis=1)


# ----------------------------------------------------------------------------- derivation

PSI_RULE_DEG2 = 5800.0  # Simrad/Bodholt: Psi [sr] ~ bw_al * bw_at [deg^2] / 5800 (circular piston)


def psi_from_beamwidths(bw_al_deg, bw_at_deg):
    """Two-way equivalent beam angle [dB re 1 sr] from one-way -3 dB widths (5800 rule)."""
    return 10 * np.log10(np.asarray(bw_al_deg) * np.asarray(bw_at_deg) / PSI_RULE_DEG2)


def replica_weight(ytx: np.ndarray, fs_dec: float, f_grid) -> np.ndarray:
    """|Y_tx(f)|^2 of the replica on acoustic frequencies ``f_grid`` (0 outside the band)."""
    from gasflux import io

    n = 8192
    spec = np.fft.fft(ytx, n)
    fa = io.baseband_to_true_frequency(np.fft.fftfreq(n, 1 / fs_dec), fs_dec)
    o = np.argsort(fa)
    return np.interp(f_grid, fa[o], np.abs(spec[o]) ** 2, left=0.0, right=0.0)


def select_hits(hits, beam_ref, *, comp_max_db=6.0, max_angle_sd=1.0):
    """Quality mask: angle SD over the main lobe, compensation, finite TS."""
    from gasflux import beam as beam_mod

    comp = beam_mod.compensation_db(beam_ref, hits["al"], hits["at"])
    return (
        (hits["al_sd"] <= max_angle_sd) & (hits["at_sd"] <= max_angle_sd)
        & (comp <= comp_max_db) & np.isfinite(hits["ts0_td"]) & hits["isolated"]
    )


def _blocks(ping, size):
    return (np.asarray(ping) - np.min(ping)) // size


def derive_calibration(
    hits=None, f=None, spectra=None, meta=None, *,
    comp_max_db: float = 6.0, comp_max_f_db: float = 3.0, max_angle_sd: float = 1.0,
    band_hz: float = 250.0, block_pings: int = 100, n_boot: int = 200, seed: int = 1,
    plot_dir: str | Path | None = None,
):
    """Re-derive gain, beamwidths and offsets from the sphere hits.

    Time domain (what the pulse-compressed echogram uses): robust fit of
    ``TS0_peak - TS_theory_peak = 2G - C(al, at)`` over all hits with rough compensation
    <= ``comp_max_db``. ``TS_theory_peak`` is the theoretical matched-filter peak of the
    sphere (:func:`compressed_metrics`), not TS at 40 kHz.

    Frequency domain: per ``band_hz`` band, ``G(f) = median((TS0(f) + C_f - TS_theory(f))/2)``
    over hits with ``C_f <= comp_max_f_db``, using the time-domain beam scaled as 1/f. A free
    beam fit per band is reported for comparison.

    Uncertainty: block bootstrap over ``block_pings``-ping blocks (statistical) plus the
    systematic budget in ``report["uncertainty"]``. Gate G3: split-half validation
    (even/odd blocks) of the time-domain and band TS.
    """
    from gasflux import beam as beam_mod
    from gasflux import io
    from gasflux.types import BeamParams

    if hits is None:
        hits, f, spectra, meta = extract_sphere_hits()
    c, rho = float(meta["c_nominal"]), float(meta["rho_water"])
    f = np.asarray(f, float)
    spectra = np.asarray(spectra, float)

    # --- theory
    f_grid = np.arange(25000.0, 55000.0, 5.0)
    w = replica_weight(meta["replica"], meta["fs_dec"], f_grid)
    h_s = sphere_form_function(f_grid, c, rho) * WC_DIAMETER_M / 4  # a f / 2
    pk_s, eo_s = compressed_metrics(f_grid, w, h_s,
                                    window=(meta["n_before"] / meta["fs_dec"],
                                            meta["n_after"] / meta["fs_dec"]))
    pk_1, eo_1 = compressed_metrics(f_grid, w)
    ts_th_td = float(10 * np.log10(pk_s / pk_1))
    ts_th_40 = float(sphere_ts(io.F_REF_HZ, c, rho))
    ts_th_f = sphere_ts(f, c, rho)

    # --- time-domain fit
    ref = BeamParams(17.1, 17.1, 0.0, 0.0, -12.95, io.F_REF_HZ)
    sel = select_hits(hits, ref, comp_max_db=comp_max_db, max_angle_sd=max_angle_sd)
    y = hits["ts0_td"] - ts_th_td
    fit = fit_beam(y[sel], hits["al"][sel], hits["at"][sel])
    blocks = _blocks(hits["ping"], block_pings)
    ub = np.unique(blocks[sel])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([np.where(sel & (blocks == b))[0] for b in pick])
        fb = fit_beam(y[idx], hits["al"][idx], hits["at"][idx],
                      x0=(2 * fit["gain_db"], fit["bw_al"], fit["bw_at"], fit["off_al"],
                          fit["off_at"]))
        boot.append([fb["gain_db"], fb["bw_al"], fb["bw_at"], fb["off_al"], fb["off_at"]])
    boot = np.array(boot)
    boot_sd = boot.std(axis=0, ddof=1)
    psi_boot = psi_from_beamwidths(boot[:, 1], boot[:, 2])

    beam40 = BeamParams(
        beamwidth_al_deg=float(fit["bw_al"]), beamwidth_at_deg=float(fit["bw_at"]),
        offset_al_deg=float(fit["off_al"]), offset_at_deg=float(fit["off_at"]),
        psi_db=float(psi_from_beamwidths(fit["bw_al"], fit["bw_at"])), f_ref_hz=io.F_REF_HZ,
    )

    # --- energy / peak (FM analogue of the Sa correction)
    er_meas = float(np.median(hits["energy_ratio"][sel]))
    er_theory = eo_s / meta["tau_eff"]
    k_energy = er_meas / er_theory

    # --- frequency dependence
    edges = np.arange(np.ceil(f.min() / band_hz) * band_hz, f.max() + 1, band_hz)
    fc = 0.5 * (edges[:-1] + edges[1:])
    sel_f = select_hits(hits, beam40, comp_max_db=comp_max_db, max_angle_sd=max_angle_sd)
    g_f, g_f_sd, g_f_free, bw_free, off_free, mad_fixed, mad_free, n_f = ([] for _ in range(8))
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (f >= lo) & (f < hi)
        fm = 0.5 * (lo + hi)
        ts_b = 10 * np.log10(np.mean(10 ** (spectra[:, b] / 10), axis=1))
        th_b = 10 * np.log10(np.mean(10 ** (ts_th_f[b] / 10)))
        comp = beam_mod.compensation_db(beam40, hits["al"], hits["at"], fm)
        s = sel_f & (comp <= comp_max_f_db)
        gg = (ts_b + comp - th_b) / 2
        g_f.append(np.median(gg[s]))
        # bootstrap-free SE of a median over blocks: SD of block medians / sqrt(n_blocks)
        bm = np.array([np.median(gg[s & (blocks == k)]) for k in np.unique(blocks[s])])
        g_f_sd.append(bm.std(ddof=1) / np.sqrt(len(bm)))
        n_f.append(int(s.sum()))
        mad_fixed.append(1.4826 * np.median(np.abs(2 * (gg[s] - np.median(gg[s])))))
        s2 = sel_f & (comp <= comp_max_db)
        fr = fit_beam(ts_b[s2] - th_b, hits["al"][s2], hits["at"][s2],
                      x0=(2 * g_f[-1], beam40.beamwidth_al_deg * io.F_REF_HZ / fm,
                          beam40.beamwidth_at_deg * io.F_REF_HZ / fm, 0.0, 0.0))
        g_f_free.append(fr["gain_db"])
        bw_free.append((fr["bw_al"], fr["bw_at"]))
        off_free.append((fr["off_al"], fr["off_at"]))
        mad_free.append(fr["mad"])
    g_f = np.array(g_f)
    bw_free = np.array(bw_free)

    # --- G3: split-half validation (even / odd blocks)
    g3 = {}
    halves = (blocks % 2 == 0, blocks % 2 == 1)
    for name, (a, b) in (("even->odd", halves), ("odd->even", halves[::-1])):
        fa = fit_beam(y[sel & a], hits["al"][sel & a], hits["at"][sel & a])
        ba = BeamParams(fa["bw_al"], fa["bw_at"], fa["off_al"], fa["off_at"], 0.0, io.F_REF_HZ)
        sb = sel & b & (beam_mod.compensation_db(ba, hits["al"], hits["at"]) <= comp_max_f_db)
        ts_cal = (hits["ts0_td"] - 2 * fa["gain_db"]
                  + beam_mod.compensation_db(ba, hits["al"], hits["at"]))
        dev = ts_cal[sb] - ts_th_td
        # band TS with G(f) from half a, tested on half b
        devs_f = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            bb = (f >= lo) & (f < hi)
            fm = 0.5 * (lo + hi)
            ts_b = 10 * np.log10(np.mean(10 ** (spectra[:, bb] / 10), axis=1))
            th_b = 10 * np.log10(np.mean(10 ** (ts_th_f[bb] / 10)))
            comp = beam_mod.compensation_db(beam40, hits["al"], hits["at"], fm)
            sa_ = sel_f & a & (comp <= comp_max_f_db)
            sb_ = sel_f & b & (comp <= comp_max_f_db)
            ga = np.median((ts_b[sa_] + comp[sa_] - th_b) / 2)
            devs_f.append(np.median(ts_b[sb_] + comp[sb_] - 2 * ga) - th_b)
        devs_f = np.array(devs_f)
        g3[name] = dict(
            td_median_dev_db=float(np.median(dev)), td_mean_dev_db=float(np.mean(dev)),
            td_lin_mean_dev_db=float(10 * np.log10(np.mean(10 ** (dev / 10)))),
            td_rms_single_hit_db=float(np.sqrt(np.mean((dev - np.median(dev)) ** 2))),
            n_test=int(sb.sum()), band_max_abs_dev_db=float(np.max(np.abs(devs_f))),
            band_rms_dev_db=float(np.sqrt(np.mean(devs_f**2))),
        )
    # per-segment and per-range residual of the full fit (systematic structure)
    comp_full = beam_mod.compensation_db(beam40, hits["al"], hits["at"])
    resid_all = hits["ts0_td"] - 2 * fit["gain_db"] + comp_full - ts_th_td
    s3 = sel & (comp_full <= comp_max_f_db)
    seg_edges = [3850, 4800, 5850, 6200, 7250, 8000, 8960]
    seg = []
    for lo, hi in zip(seg_edges[:-1], seg_edges[1:]):
        m = s3 & (hits["ping"] >= lo) & (hits["ping"] < hi)
        if m.sum():
            seg.append(dict(pings=(lo, hi), n=int(m.sum()),
                            median_range_m=float(np.median(hits["range_m"][m])),
                            median_dev_db=float(np.median(resid_all[m]))))
    g3_pass = all(abs(v["td_median_dev_db"]) <= 0.2 and v["band_max_abs_dev_db"] <= 0.2
                  for v in g3.values()) and all(abs(s_["median_dev_db"]) <= 0.2 for s_ in seg)

    # --- comparisons
    x = parse_calibration_xml()
    gain_alt = {
        "raw_header_flat": 16.0,
        "xml_previous_model_40k": float(np.interp(io.F_REF_HZ, x.prev_freq_hz, x.prev_gain_db)),
        "this_G_f_at_40k": float(np.interp(io.F_REF_HZ, fc, g_f)),
    }
    fp = frequency_par_table()
    if fp is not None:
        gain_alt["raw_FrequencyPar_40k"] = float(np.interp(io.F_REF_HZ, fp["freq_hz"], fp["gain"]))
    # sphere TS (time domain, on axis) predicted with each alternative gain
    alt_ts = {k: ts_th_td + 2 * (fit["gain_db"] - v) for k, v in gain_alt.items()}

    # gain band-average of G(f) weighted by the compressed-pulse spectrum
    w_fc = replica_weight(meta["replica"], meta["fs_dec"], fc)
    g_wavg = float(5 * np.log10(np.sum(w_fc * 10 ** (2 * g_f / 10)) / np.sum(w_fc)))

    # --- uncertainty budget for the time-domain gain (standard uncertainties, dB in G)
    sens = sphere_sensitivities(f_grid, w, c, rho)
    tvg_range_sd_m = 0.02  # +-0.5 sample alignment of the decimation phase (2.3 cm) / sqrt(3)
    r_med = float(np.median(hits["range_m"][sel]))
    budget = {
        "statistical_block_bootstrap": float(boot_sd[0]),
        "sphere_theory_c_pm2ms": abs(sens["c"]) / 2,
        "sphere_material_pm1pct_cL_cT": abs(sens["material"]) / 2,
        "sphere_density_water_pm1": abs(sens["rho"]) / 2,
        "range_alignment_2cm": 40 * np.log10(1 + tvg_range_sd_m / r_med) / 2,
        "absorption_pm10pct": 0.1 * 2 * float(np.median(hits["alpha"] * hits["range_m"])) / 2,
        "beam_model_comp_max_3_vs_9": float(abs(_fit_gain(y, hits, sel, 3) - _fit_gain(y, hits, sel, 9)) / 2),
        "segment_spread": float(np.std([s_["median_dev_db"] for s_ in seg], ddof=1) / 2),
    }
    total = float(np.sqrt(sum(v**2 for v in budget.values())))
    budget["combined_standard"] = total

    report = dict(
        c_water=c, rho_water=rho, n_hits=int(len(hits["ping"])), n_used_td=int(sel.sum()),
        sphere=dict(diameter_m=WC_DIAMETER_M, material="tungsten carbide (6% Co)",
                    density=WC_DENSITY, c_long=WC_C_LONG, c_trans=WC_C_TRANS),
        ts_theory_40k=ts_th_40, ts_theory_compressed_peak=ts_th_td,
        fit_td={k: (float(v) if np.ndim(v) == 0 else None) for k, v in fit.items()
                if k not in ("cov", "residual")},
        fit_td_boot_sd=dict(zip(["gain_db", "bw_al", "bw_at", "off_al", "off_at"],
                                boot_sd.tolist())),
        psi_db_40k=beam40.psi_db, psi_db_40k_boot_sd=float(psi_boot.std(ddof=1)),
        psi_db_polynomial_integral=float(10 * np.log10(beam_mod.psi_numeric(beam40, max_x=3))),
        psi_db_nominal_1_over_f=float(-12.5 + 20 * np.log10(38000 / io.F_REF_HZ)),
        energy_ratio_measured=er_meas, energy_ratio_theory_sphere=er_theory,
        k_energy=k_energy, sv_correction_db=float(-10 * np.log10(k_energy)),
        gain_weighted_mean_of_G_f=g_wavg,
        gain_alternatives=gain_alt, sphere_ts_with_alternative_gain=alt_ts,
        g3=g3, g3_segments=seg, g3_pass=bool(g3_pass),
        uncertainty_gain_db=budget,
        band=dict(f_hz=fc, gain_db=g_f, gain_se_db=np.array(g_f_sd), n=np.array(n_f),
                  gain_free_db=np.array(g_f_free), bw_free_al=bw_free[:, 0],
                  bw_free_at=bw_free[:, 1], off_free=np.array(off_free),
                  mad_fixed_beam_db=np.array(mad_fixed), mad_free_beam_db=np.array(mad_free)),
        frequency_par=fp, xml_prev=dict(f_hz=x.prev_freq_hz, gain=x.prev_gain_db,
                                         bw_al=x.prev_bw_al_deg, bw_at=x.prev_bw_at_deg),
        meta={k: v for k, v in meta.items() if k != "replica"},
    )
    cal = io.SystemCalibration(
        gain_db=float(fit["gain_db"]), beam=beam40, freq_hz=fc, gain_f_db=g_f,
        beamwidth_al_f_deg=beam40.beamwidth_al_deg * io.F_REF_HZ / fc,
        beamwidth_at_f_deg=beam40.beamwidth_at_deg * io.F_REF_HZ / fc,
        gain_sd_db=total, sv_correction_db=report["sv_correction_db"],
        source=(f"sphere WC38.1 in {meta['file']} pings {CAL_PINGS.start}-{CAL_PINGS.stop}, "
                f"{meta['ctd']} (c={c:.2f} m/s), {int(sel.sum())} hits; gasflux.calibration"),
    )
    if plot_dir is not None:
        plot_calibration(hits, f, spectra, report, cal, Path(plot_dir))
    return cal, report


def _fit_gain(y, hits, sel, comp_max):
    from gasflux import beam as beam_mod
    from gasflux.types import BeamParams

    s = sel & (beam_mod.compensation_db(BeamParams(17.1, 17.1, 0, 0, 0, 1), hits["al"],
                                        hits["at"]) <= comp_max)
    return fit_beam(y[s], hits["al"][s], hits["at"][s])["gain_db"]


def sphere_sensitivities(f_grid, w, c, rho):
    """Change of the theoretical compressed-peak sphere TS [dB] for parameter perturbations."""
    pk1, _ = compressed_metrics(f_grid, w)

    def ts(**kw):
        cc = kw.pop("c", c)
        rr = kw.pop("rho", rho)
        h = sphere_form_function(f_grid, cc, rr, **kw) * WC_DIAMETER_M / 4
        return 10 * np.log10(compressed_metrics(f_grid, w, h)[0] / pk1)

    base = ts()
    mat = max(
        abs(ts(c_long=WC_C_LONG * 1.01) - base), abs(ts(c_long=WC_C_LONG * 0.99) - base),
        abs(ts(c_trans=WC_C_TRANS * 1.01) - base), abs(ts(c_trans=WC_C_TRANS * 0.99) - base),
    )
    return dict(c=ts(c=c + 2.0) - base, rho=ts(rho=rho + 1.0) - base, material=mat)


def frequency_par_table(path: str | Path | None = None):
    """Broadband table (FrequencyPar) written into the raw files after the EK80 calibration.

    Present from EK-04 ``T145409`` onwards (and in EK-06, EK-07); returns None if absent.
    """
    from gasflux import io

    if path is None:
        try:
            path = io.station_files("EK-07")[0]
        except FileNotFoundError:
            return None
    v = io.open_raw(path)["Vendor_specific"]
    if "cal_frequency" not in v.dims:
        return None
    out = {"freq_hz": v["cal_frequency"].values.astype(float)}
    for k in ("gain", "beamwidth_alongship", "beamwidth_athwartship", "angle_offset_alongship",
              "angle_offset_athwartship", "impedance_transducer"):
        out[k] = np.asarray(v[k].values, float).ravel()
    return out


# ------------------------------------------------------------------------------ persistence


def calibration_cache_path() -> Path:
    from gasflux.paths import data_root

    return data_root() / "cache" / "calibration" / "system_calibration.json"


def load_calibration(recompute: bool = False, plot_dir: str | Path | None = None):
    """The sphere-derived :class:`gasflux.io.SystemCalibration` (cached as JSON)."""
    from gasflux import io

    p = calibration_cache_path()
    if p.exists() and not recompute:
        d = json.loads(p.read_text(encoding="utf-8"))
        return io.SystemCalibration.from_json(d["calibration"])
    cal, report = derive_calibration(plot_dir=plot_dir)
    dump_json({"calibration": cal.to_json(), "report": report}, p)
    return cal


def load_report() -> dict:
    p = calibration_cache_path()
    return json.loads(p.read_text(encoding="utf-8"))["report"]


# ---------------------------------------------------------------------------------- plots


def plot_calibration(hits, f, spectra, report, cal, out_dir: Path):
    """Diagnostic figures (outputs/calibration/, gitignored)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gasflux import beam as beam_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    b = report["band"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    ax[0].errorbar(b["f_hz"] / 1e3, b["gain_db"], yerr=2 * np.asarray(b["gain_se_db"]),
                   fmt="o-", ms=3, label="this work: G(f), beam fixed (1/f)")
    ax[0].plot(b["f_hz"] / 1e3, b["gain_free_db"], ".", label="this work: free beam per band")
    fp = report["frequency_par"]
    if fp is not None:
        ax[0].plot(fp["freq_hz"] / 1e3, fp["gain"], "-", lw=1, label="raw FrequencyPar (EK80 cal)")
    xp = report["xml_prev"]
    ax[0].plot(xp["f_hz"] / 1e3, xp["gain"], "--", label="XML PreviousModelParameters")
    ax[0].axhline(16.0, color="grey", ls=":", label="raw header (flat 16 dB)")
    ax[0].axhline(cal.gain_db, color="k", lw=1, label=f"time-domain G = {cal.gain_db:.2f} dB")
    ax[0].set_ylabel("gain [dB]")
    ax[0].legend(fontsize=7)
    ax[1].plot(b["f_hz"] / 1e3, b["bw_free_al"], "o", ms=3, label="free fit, alongship")
    ax[1].plot(b["f_hz"] / 1e3, b["bw_free_at"], "s", ms=3, label="free fit, athwartship")
    ax[1].plot(cal.freq_hz / 1e3, cal.beamwidth_al_f_deg, "-", label="used: al (1/f from td fit)")
    ax[1].plot(cal.freq_hz / 1e3, cal.beamwidth_at_f_deg, "-", label="used: at (1/f from td fit)")
    if fp is not None:
        ax[1].plot(fp["freq_hz"] / 1e3, fp["beamwidth_alongship"], ":", label="FrequencyPar al")
        ax[1].plot(fp["freq_hz"] / 1e3, fp["beamwidth_athwartship"], ":", label="FrequencyPar at")
    ax[1].plot(xp["f_hz"] / 1e3, xp["bw_al"], "--", label="XML previous model")
    ax[1].set_ylabel("one-way -3 dB width [deg]")
    ax[1].legend(fontsize=7)
    ax[2].plot(b["f_hz"] / 1e3, b["mad_fixed_beam_db"], "o-", ms=3, label="fixed 1/f beam")
    ax[2].plot(b["f_hz"] / 1e3, b["mad_free_beam_db"], "s-", ms=3, label="free beam")
    ax[2].set_ylabel("robust SD of single-hit TS [dB]")
    ax[2].set_xlabel("frequency [kHz]")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "gain_beam_vs_frequency.png", dpi=110)
    plt.close(fig)

    # time-domain residuals versus angle, range and time
    comp = beam_mod.compensation_db(cal.beam, hits["al"], hits["at"])
    res = hits["ts0_td"] - 2 * cal.gain_db + comp - report["ts_theory_compressed_peak"]
    ok = comp <= 6
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    off = beam_mod.off_axis_angle_deg(hits["al"], hits["at"], cal.beam.offset_al_deg,
                                      cal.beam.offset_at_deg)
    ax[0, 0].plot(off[ok], res[ok], ".", ms=1)
    ax[0, 0].set_xlabel("angle from beam axis [deg]")
    ax[0, 1].plot(hits["range_m"][ok], res[ok], ".", ms=1)
    ax[0, 1].set_xlabel("range [m]")
    ax[1, 0].plot(hits["ping"][ok], res[ok], ".", ms=1)
    ax[1, 0].set_xlabel("ping")
    sc = ax[1, 1].scatter(hits["al"], hits["at"], c=hits["ts0_td"] - 2 * cal.gain_db, s=2)
    plt.colorbar(sc, ax=ax[1, 1], label="uncompensated TS [dB]")
    ax[1, 1].set_xlabel("alongship [deg]")
    ax[1, 1].set_ylabel("athwartship [deg]")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_ylabel("compensated TS - theory [dB]")
        a.set_ylim(-2, 2)
        a.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "sphere_td_residuals.png", dpi=110)
    plt.close(fig)

    # mean TS(f) of near-axis hits versus theory
    comp_f = beam_mod.compensation_db(cal.beam, hits["al"][:, None], hits["at"][:, None],
                                      f[None, :])
    near = beam_mod.compensation_db(cal.beam, hits["al"], hits["at"]) <= 1.0
    ts_f = spectra[near] + comp_f[near] - 2 * cal.gain_at(f)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(f / 1e3, np.median(ts_f, 0), label=f"measured, median of {near.sum()} hits (C<=1 dB)")
    ax.fill_between(f / 1e3, *np.percentile(ts_f, [10, 90], axis=0), alpha=0.3)
    ax.plot(f / 1e3, sphere_ts(f, report["c_water"], report["rho_water"]), "k--",
            label=f"theory, c={report['c_water']:.1f} m/s")
    ax.plot(f / 1e3, sphere_ts(f, 1491.49, 1026.95), ":", label="theory, EK80 c=1491.5 m/s")
    ax.set_xlabel("frequency [kHz]")
    ax.set_ylabel("TS [dB re 1 m^2]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sphere_ts_f.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- calibration xml


@dataclass
class CalibrationXml:
    prev_freq_hz: np.ndarray
    prev_gain_db: np.ndarray
    prev_bw_al_deg: np.ndarray
    prev_bw_at_deg: np.ndarray
    prev_off_al_deg: np.ndarray
    prev_off_at_deg: np.ndarray
    prev_eba_db: float
    ref_freq_hz: np.ndarray
    ref_ts_db: np.ndarray
    sphere: dict
    environment: dict
    transceiver: dict
    hit_freq_hz: np.ndarray
    hits: dict  # arrays per hit: time, range, ts_comp, ts_uncomp, along, athwart, suspended
    hit_ts_comp_f: np.ndarray  # [n_hit, n_freq]
    hit_ts_uncomp_f: np.ndarray


def _floats(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split(";") if x.strip()])


def parse_calibration_xml(path: str | Path | None = None) -> CalibrationXml:
    """Read the Simrad calibration XML (CalibrationResults is empty in our file)."""
    if path is None:
        from gasflux.paths import data_root, load_stations

        path = data_root() / load_stations()["defaults"]["calibration_xml"]
    s = Path(path).read_text(encoding="utf-8", errors="replace")

    def block(tag, text=s):
        i, j = text.find(f"<{tag}>"), text.find(f"</{tag}>")
        if i < 0 or j < 0:
            raise ValueError(f"no <{tag}> in {path}")
        return text[i:j]

    def val(tag, text):
        m = re.search(rf"<{tag}>([^<]*)</{tag}>", text)
        return m.group(1) if m else None

    prev = block("PreviousModelParameters")
    ref = block("TargetReference")
    env = block("EnvironmentData")
    trx = block("TransceiverSetting")
    hits_txt = s[s.find("<TargetHits>"):]
    hit_blocks = re.findall(r"<HitData>(.*?)</HitData>", hits_txt, flags=re.S)
    hits = {
        "time": np.array([np.datetime64(val("Time", h)[:26]) for h in hit_blocks]),
        "range_m": np.array([float(val("Range", h)) for h in hit_blocks]),
        "ts_comp": np.array([float(val("TsComp", h)) for h in hit_blocks]),
        "ts_uncomp": np.array([float(val("TsUncomp", h)) for h in hit_blocks]),
        "along_deg": np.array([float(val("Along", h)) for h in hit_blocks]),
        "athwart_deg": np.array([float(val("Athwart", h)) for h in hit_blocks]),
        "suspended": np.array([val("IsSuspended", h) == "True" for h in hit_blocks]),
    }
    return CalibrationXml(
        prev_freq_hz=_floats(val("Frequency", prev)),
        prev_gain_db=_floats(val("Gain", prev)),
        prev_bw_al_deg=_floats(val("BeamWidthAlongship", prev)),
        prev_bw_at_deg=_floats(val("BeamWidthAthwartship", prev)),
        prev_off_al_deg=_floats(val("AngleOffsetAlongship", prev)),
        prev_off_at_deg=_floats(val("AngleOffsetAthwartship", prev)),
        prev_eba_db=float(val("EquivalentBeamAngle", prev)),
        ref_freq_hz=_floats(val("Frequency", ref)),
        ref_ts_db=_floats(val("Response", ref)),
        sphere={
            "name": val("Name", ref),
            "diameter_m": float(val("Diameter", ref)) / 1000.0,
            "density": float(val("Density", ref)) * 1000.0,
            "c_long": float(val("LongitudinalSoundSpeed", ref)),
            "c_trans": float(val("TransversalSoundSpeed", ref)),
        },
        environment={
            k: float(val(k, env))
            for k in ("SoundVelocity", "AbsorptionCoefficient", "Temperature", "Salinity", "Acidity")
        },
        transceiver={
            "transmit_power_w": float(val("TransmitPower", trx)),
            "pulse_length_s": float(val("PulseLength", trx)),
            "f_start_hz": float(val("FrequencyStart", trx)),
            "f_end_hz": float(val("FrequencyEnd", trx)),
        },
        hit_freq_hz=_floats(val("Frequency", hits_txt)),
        hits=hits,
        hit_ts_comp_f=np.array([_floats(val("CompensatedFrequencyResponse", h)) for h in hit_blocks]),
        hit_ts_uncomp_f=np.array(
            [_floats(val("UnCompensatedFrequencyResponse", h)) for h in hit_blocks]
        ),
    )


def json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.datetime64):
        return str(o)
    raise TypeError(type(o))


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=json_default), encoding="utf-8")
