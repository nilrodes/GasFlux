"""Synthetic forward model of one bubble stream seen by a static, downward-looking split-beam
broadband echosounder (work package 1.4).

The model is written independently of ``gasflux.beam``, ``gasflux.flux``, ``gasflux.scattering``,
``gasflux.environment`` and ``gasflux.targets`` (it does not import or reuse them), so that errors in
the flux chain and in this forward model are independent. Conventions are those of
``gasflux.types`` (SI units, angles in degrees, two-way beam pattern ``B``, ``sigma_bs`` is the
differential backscattering cross-section).

Physical model
==============

Stream and gas
--------------
* Pure CH4, ideal gas, isothermal water column at ``temperature_c``; hydrostatic pressure
  ``P(z) = P_atm + rho*g*z`` with constant density. Every bubble keeps its moles (no dissolution,
  no surface tension, no gas exchange), so the molar flow is the same at every depth and the in-situ
  volume flow scales as ``1/P(z)`` (x1.77 between 13 and 3 m). Radius: ``a(z) = a0*(P_sb/P(z))**(1/3)``.
* Flow is given as molar flow ``n_dot`` [mol/s] or as in-situ volume flow at the seabed
  ``q_seabed`` [m^3/s] (``n_dot = P_sb*q_seabed/(R*T)``). The bubble release rate is
  ``lambda = n_dot / <n0>`` with ``<n0> = P_sb*<V0>/(R*T)`` and ``<V0>`` the number-weighted mean
  seabed volume of the radius distribution (:class:`RadiusDistribution`).
* Release statistics: ``"regular"`` (constant interval, random phase), ``"poisson"``
  (exponential intervals) or ``"bursty"`` (Poisson burst starts at rate ``lambda/m``, burst size
  ``1 + Poisson(m-1)``, exponential intra-burst intervals of mean ``burst_interval_s``). The mean
  bubble rate is ``lambda`` in all three modes.
* Rise speed: depth-independent, ``w_i = w*(1 + rise_speed_sd_frac*N(0,1))`` per bubble
  (independent of size; factor clipped at >= 0.3; default spread 0, i.e. one ``w``). The number
  density is ``lambda*E[1/w_i]``, so the effective rise speed for flux is the harmonic mean
  ``truth.rise_speed_eff_m_s`` (= ``w`` without spread). Bubbles exist from the seabed up to
  ``top_depth_m``. Release starts one (slowest) rise time before the first ping, so the water
  column is in steady state from ping 0.
* With a single ``w`` the relative positions of the bubbles never change, so the coherent
  interference between overlapping echoes is frozen for each bubble's lifetime: one 300 s
  realisation of a dense stream then deviates by up to +-5 % from the incoherent sum (and a
  ``"regular"`` train is a coherent array with a deterministic bias, ~-16 % for 0.2 m spacing,
  reproduced analytically in the tests). A 5 % rise-speed spread decorrelates the interference
  within ~1.5 s and brings echo integration to within 0.2 % of ``sum sigma_bs B``.
* Stream position: a centre line ``(x(z), y(z))`` [m, alongship/athwartship, relative to the
  transducer] built by :class:`StreamGeometry` (vertical stream at a horizontal offset, a stream at a
  constant split-beam angle, or any ``theta_s(z)``), plus an optional per-bubble Gaussian lateral
  offset (``lateral_sd_m``) and a helical wobble (``wobble_amp_m``, ``wobble_period_s``).
* ``sigma_bs(a_eq, depth)`` is a user callable (vectorised: equal-shaped arrays in, m^2 out). It is
  band- and orientation-averaged and frequency independent within the band. The default
  :func:`placeholder_sigma_bs` (``a^2/4``, geometric limit of a sphere) is ONLY for the tests of this
  module; use :func:`sigma_callable_from_size_model` with a ``gasflux.types.SizeModel`` (chi = 1 or
  2.5 ...) for real experiments.

Acoustics
---------
* Transmit: linear up-sweep ``f_start`` -> ``f_stop`` (35 -> 45 kHz), duration ``pulse_length_s``
  (0.512 ms), complex baseband about the band centre ``f_c``. The EK80 amplitude ramp is modelled
  with the tapered-chirp formula used by echopype for EK80 FM data: a Hann window of
  ``2*floor(slope*N)`` samples split over the two ends. ``taper_slope`` = 0.05 is an ASSUMED value
  for "Fast" ramping; replace it with the ``slope`` stored in the raw file when known (it only
  changes the compressed-pulse shape and ``tau_eff``; calibration is exact for any value).
* Pulse compression: matched filter with the transmit replica, normalised so that the compressed
  autocorrelation ``R(0) = 1``. The compressed echo of scatterer *i* is
  ``A_i * R(t - tau_i) * exp(-j*2*pi*f_c*tau_i)`` with ``tau_i = 2 r_i / c`` and
  ``|A_i|^2 = sigma_bs_i * B_i * r_i^-4 * 10^(-2*alpha*r_i/10)``. All echoes in a ping are summed
  coherently (correct delay and carrier phase), so overlap and interference are realistic.
  Bubble motion during a ping (~20 ms) and Doppler are ignored.
* Calibration (exact by construction):
  ``TS = 10log10|y|^2 + 40log10 r + 2 alpha r`` and
  ``Sv = 10log10|y|^2 + 20log10 r + 2 alpha r - 10log10(Psi * c * tau_eff / 2)``,
  with ``tau_eff = integral |R(t)|^2 dt`` (EK80 definition, ``R(0)=1``). Hence an on-axis point
  scatterer has peak TS = 10log10(sigma_bs) when its range falls on a sample, and
  ``sum_j s_v(r_j) Psi r_j^2 dr = sigma_bs*B`` (the discrete sum equals the integral because the
  complex samples are band-limited and Nyquist-sampled for |R|^2). ``r`` is the sample range; the
  ``(r_j/r_i)^4`` variation across the pulse gives a < 1e-4 relative bias.
* Beam: Simrad two-way pattern, compensation dB = ``6.0206*(x^2 + y^2 - 0.18 x^2 y^2)``,
  ``x = 2(theta_al - offset_al)/bw_al``, ``y = 2(theta_at - offset_at)/bw_at``, B = 10^(-comp/10).
  The polynomial turns over at large angles, so B is set to 0 for ``x^2 + y^2 > 9`` (1.5 beamwidths
  off the axis; there B <= 6e-4). No side lobes. ``Psi`` is the numerical solid-angle integral of
  exactly this B (``integral B dOmega`` with ``dOmega = du dv / sqrt(1-u^2-v^2)``,
  ``u = sin theta_al``, ``v = sin theta_at``) and is stored in ``BeamParams.psi_db``. For 18 deg it
  is -12.4 dB, close to the Simrad rule 10log10(bw_al*bw_at/5800) = -12.5 dB.
  The beam (and sigma_bs) is evaluated at the band centre: no frequency dependence within the band.
* Split-beam angles: the receiver is four quadrants with phase centres at ``(+-d/2, +-d/2)``. Each
  quadrant output is the coherent sum of all echoes with the extra phase
  ``(S/2)*(+-u +- v)`` (``S = k d``, the angle sensitivity in rad/rad, default derived from a
  circular piston: ``S = 157.1/bw_deg``, i.e. 8.7 for 18 deg, 22.4 for 7 deg) plus its own noise.
  ``theta_al = asin(arg(fore * conj(aft)) / S)`` and likewise athwartship. Angles are therefore the
  phase-weighted (≈ intensity-weighted) combination of overlapping echoes, wrap beyond
  ``asin(pi/S)`` and have the correct noise-dependent error
  (std ≈ sqrt(2/SNR)/S rad at high per-sample SNR). Simplification: all quadrants share the full
  two-way amplitude ``A_i`` (only the phase differs); the full-beam sample ``y`` uses ``A_i`` directly.
* Noise: complex white Gaussian noise passed through the same matched filter, independent per
  quadrant (variance ``4*N0`` each); the full-beam noise is the quadrant mean (variance ``N0``).
  ``N0`` is set so that the noise Sv is ``noise_sv_db`` at ``noise_ref_range_m``, i.e.
  ``Sv_noise(r) = noise_sv_db + 20log10(r/r_ref) + 2 alpha (r - r_ref)``. ``noise_sv_db=None``
  switches noise off; then samples without any echo have |y| = 0, stored as Sv/TS from a power
  floor of 1e-30 and NaN angles.
* Not modelled: seabed and surface echoes, transmit pulse/ring-down, near field, side lobes, ping
  rate jitter, sound-speed and absorption profiles (constant ``c`` and ``alpha``), frequency
  dependence of sigma_bs and B within the band, bubble-bubble multiple scattering and shadowing.

Public interface
================
* :class:`SonarConfig`, :class:`BubbleStream`, :class:`StreamGeometry`, :class:`RadiusDistribution`
* :func:`simulate` -> ``(gasflux.types.Echogram, SyntheticTruth)``
* :func:`render_echogram` (arbitrary point scatterers per ping; used for calibration tests)
* :func:`beam_pattern`, :func:`equivalent_beam_angle_sr`, :func:`expected_layer_sigma`
* :func:`placeholder_sigma_bs`, :func:`sigma_callable_from_size_model`

How the flux gate G2 should call this module
============================================
::

    from gasflux import synthetic as syn
    sonar = syn.SonarConfig(noise_sv_db=None)             # noise-free case (+-5 %)
    # sonar = syn.SonarConfig(noise_sv_db=-100.0)         # noisy case (+-15 %), see below
    for chi_model in (size_model_chi1, size_model_chi25):          # SizeModel from scattering.py
        sigma = syn.sigma_callable_from_size_model(chi_model)
        for geom in (syn.StreamGeometry.constant_angle(0, 0),      # on axis
                     syn.StreamGeometry.constant_angle(5, 0)):     # 5 deg off axis (alongship)
            for q in (2e-6 / 60, 50e-6 / 60):     # sparse 2 mL/min, dense 50 mL/min in situ
                stream = syn.BubbleStream(q_seabed_m3_s=q, geometry=geom, release="poisson",
                                          rise_speed_sd_frac=0.05,
                                          radius=syn.RadiusDistribution.lognormal(2.5e-3, 0.3))
                eg, truth = syn.simulate(stream, sonar, n_ping=3000, sigma_bs=sigma,
                                         layers=layers, seed=1)
                # run the flux chain on `eg` with the SAME SizeModel and w = truth.rise_speed_eff_m_s;
                # compare its molar flow per layer with truth.layer_n_flow_mol_s (REALISED).

* Compare with the realised flow ``truth.layer_n_flow_mol_s`` (moles present in the layer, averaged
  over pings, times ``w_eff/dz``), not with the nominal ``truth.n_flow_mol_s``: a sparse 2 mL/min
  stream observed for 300 s contains only ~120 bubbles, and its realised flow scatters by ~10 %
  about the nominal value (Poisson count and radius sampling). Use several seeds or longer runs for
  the nominal comparison.

* Use ``StreamGeometry.vertical(x, y)`` for a vertical stream whose angle changes with depth
  (e.g. ``x = 13*tan(5 deg)``) as an extra case; ``truth.layer_theta_al_deg`` gives the truth.
* ``truth.sigma_b_sum_m2`` (per ping and layer, sum of sigma_bs*B over the bubbles) isolates echo
  integration errors; ``truth.layer_mean_volume_m3`` / ``truth.layer_mean_sigma_m2`` are the true
  number-weighted <V>_z and <sigma_bs>_z to separate sizing errors from integration errors.
* Sparse vs dense (default lognormal radius, median 2.5 mm, sigma_ln 0.3, w = 0.25 m/s):
  2 mL/min gives ~0.6 bubble per 0.5 m layer, 50 mL/min ~16 (strong overlap).
  Bursty streams (``release="bursty"``) test temporal intermittency.
* Noise: with the default sonar and ``noise_sv_db=-100`` (at 1 m), a 2.5 mm bubble with the
  placeholder sigma (TS -58 dB) has a peak per-sample SNR of 22 dB at 12 m range
  (``truth.meta['noise_sv_db_at_10m']`` is reported). Take the real level from the station data
  (passive/noise estimate of ``masks.py``) for the final gate.
* Runtime: 3000 pings take ~1 s (sparse) and ~13 s (dense, ~290 bubbles per ping) on a laptop;
  ``store_observations=False`` saves memory for long dense runs.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtri

from gasflux.constants import G, P_ATM, R_GAS, T0_K, LAYER_THICKNESS_M, MIN_RANGE_M, SEABED_BACKSTEP_M
from gasflux.types import BeamParams, Echogram, LayerGrid, SizeModel

SigmaFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

_POWER_FLOOR = 1e-30
_BEAM_CUTOFF_S2 = 9.0  # B = 0 for x^2 + y^2 > 9 (see module docstring)


# --------------------------------------------------------------------------------------------
# scattering placeholders and adapters
# --------------------------------------------------------------------------------------------
def placeholder_sigma_bs(a_eq_m, depth_m=None):
    """Placeholder ``sigma_bs = a^2/4`` [m^2] (geometric limit of a sphere). Tests only."""
    a = np.asarray(a_eq_m, float)
    return 0.25 * a * a


def sigma_callable_from_size_model(model: SizeModel) -> SigmaFn:
    """Vectorised ``sigma(a_eq, depth)`` from a tabulated ``SizeModel`` (bilinear; NaN outside the
    radius table, depth clamped to the table)."""
    from scipy.interpolate import RegularGridInterpolator

    if len(model.depth_m) == 1:
        tab = np.vstack([model.sigma_bs_m2, model.sigma_bs_m2])
        dep = np.array([model.depth_m[0] - 1.0, model.depth_m[0] + 1.0])
    else:
        tab, dep = model.sigma_bs_m2, model.depth_m
    f = RegularGridInterpolator((dep, model.a_eq_m), tab, bounds_error=False, fill_value=np.nan)

    def sigma(a_eq_m, depth_m):
        a = np.asarray(a_eq_m, float)
        z = np.clip(np.broadcast_to(np.asarray(depth_m, float), a.shape), dep[0], dep[-1])
        return f(np.stack([z.ravel(), a.ravel()], axis=-1)).reshape(a.shape)

    return sigma


# --------------------------------------------------------------------------------------------
# beam
# --------------------------------------------------------------------------------------------
def beam_pattern(theta_al_deg, theta_at_deg, bw_al_deg, bw_at_deg, off_al_deg=0.0, off_at_deg=0.0):
    """Two-way linear beam pattern B (Simrad polynomial, B = 0 beyond 1.5 beamwidths)."""
    x = 2.0 * (np.asarray(theta_al_deg, float) - off_al_deg) / bw_al_deg
    y = 2.0 * (np.asarray(theta_at_deg, float) - off_at_deg) / bw_at_deg
    x2, y2 = x * x, y * y
    comp = 6.0206 * (x2 + y2 - 0.18 * x2 * y2)
    b = 10.0 ** (-comp / 10.0)
    return np.where(x2 + y2 > _BEAM_CUTOFF_S2, 0.0, b)


def equivalent_beam_angle_sr(bw_al_deg, bw_at_deg, off_al_deg=0.0, off_at_deg=0.0, n=1601) -> float:
    """Psi = integral of B over solid angle [sr], trapezoid on the direction-cosine plane."""
    half = np.radians(1.5 * max(bw_al_deg, bw_at_deg) + max(abs(off_al_deg), abs(off_at_deg)) + 0.5)
    lim = min(np.sin(half), 0.999)
    u = np.linspace(-lim, lim, n)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    inside = uu**2 + vv**2 < 0.999
    jac = np.where(inside, 1.0 / np.sqrt(np.clip(1.0 - uu**2 - vv**2, 1e-6, None)), 0.0)
    b = beam_pattern(np.degrees(np.arcsin(uu)), np.degrees(np.arcsin(vv)),
                     bw_al_deg, bw_at_deg, off_al_deg, off_at_deg)
    return float(np.trapezoid(np.trapezoid(b * jac, u, axis=1), u))


# --------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SonarConfig:
    """Transducer, transmit pulse, processing and noise settings."""

    f_start_hz: float = 35e3
    f_stop_hz: float = 45e3
    pulse_length_s: float = 0.512e-3
    taper_slope: float = 0.05  # ASSUMED "Fast" ramp; replace with raw-file 'slope'
    sample_interval_s: float = 2.56e-5  # complex output samples (assumed)
    sound_speed: float = 1440.0
    absorption_db_m: float = 0.0098  # at the band centre
    beamwidth_al_deg: float = 18.0  # ES38-18DK nominal
    beamwidth_at_deg: float = 18.0
    offset_al_deg: float = 0.0
    offset_at_deg: float = 0.0
    angle_sensitivity: float | None = None  # S = k*d [rad/rad]; None -> 157.1/bw (piston)
    transducer_depth_m: float = 1.0
    max_range_m: float | None = None  # None -> seabed range on axis + 1 m
    ping_interval_s: float = 0.1
    noise_sv_db: float | None = None  # Sv of the noise at noise_ref_range_m; None = no noise
    noise_ref_range_m: float = 1.0
    tx_power_w: float = 450.0
    station: str = "SYNTHETIC"
    start_time: str = "2026-01-01T00:00:00"

    @property
    def f_centre_hz(self) -> float:
        return 0.5 * (self.f_start_hz + self.f_stop_hz)

    @property
    def dr(self) -> float:
        return self.sound_speed * self.sample_interval_s / 2.0

    def sensitivity(self, along: bool) -> float:
        if self.angle_sensitivity is not None:
            return float(self.angle_sensitivity)
        return 157.1 / (self.beamwidth_al_deg if along else self.beamwidth_at_deg)

    def psi_sr(self) -> float:
        return _psi_cached(self.beamwidth_al_deg, self.beamwidth_at_deg,
                           self.offset_al_deg, self.offset_at_deg)

    def beam_params(self) -> BeamParams:
        return BeamParams(self.beamwidth_al_deg, self.beamwidth_at_deg, self.offset_al_deg,
                          self.offset_at_deg, float(10 * np.log10(self.psi_sr())), self.f_centre_hz)

    def B(self, theta_al_deg, theta_at_deg):
        return beam_pattern(theta_al_deg, theta_at_deg, self.beamwidth_al_deg,
                            self.beamwidth_at_deg, self.offset_al_deg, self.offset_at_deg)


_PSI_CACHE: dict = {}


def _psi_cached(*key) -> float:
    if key not in _PSI_CACHE:
        _PSI_CACHE[key] = equivalent_beam_angle_sr(*key)
    return _PSI_CACHE[key]


@dataclass
class _Pulse:
    """Transmit replica, compressed autocorrelation R (R(0)=1) and tau_eff."""

    lag_s: np.ndarray
    R: np.ndarray
    tau_eff_s: float
    h: np.ndarray  # matched filter at the output sample interval, unit energy

    @classmethod
    def build(cls, cfg: SonarConfig, oversample: int = 32) -> "_Pulse":
        T = cfg.pulse_length_s
        dt_f = cfg.sample_interval_s / oversample
        s_f = _baseband_chirp(cfg, np.arange(int(round(T / dt_f)) + 1) * dt_f)
        R = np.correlate(s_f, s_f, mode="full") / np.sum(np.abs(s_f) ** 2)
        lag = (np.arange(R.size) - (s_f.size - 1)) * dt_f
        tau_eff = float(np.sum(np.abs(R) ** 2) * dt_f)
        s = _baseband_chirp(cfg, np.arange(int(np.floor(T / cfg.sample_interval_s)) + 1)
                            * cfg.sample_interval_s)
        h = np.conj(s[::-1])
        h = h / np.sqrt(np.sum(np.abs(h) ** 2))
        return cls(lag, R, tau_eff, h)

    def __call__(self, dt):
        return (np.interp(dt, self.lag_s, self.R.real, left=0.0, right=0.0)
                + 1j * np.interp(dt, self.lag_s, self.R.imag, left=0.0, right=0.0))


def _baseband_chirp(cfg: SonarConfig, t):
    T = cfg.pulse_length_s
    k = (cfg.f_stop_hz - cfg.f_start_hz) / T
    f0 = cfg.f_start_hz - cfg.f_centre_hz
    s = np.exp(1j * (2 * np.pi * f0 * t + np.pi * k * t * t))
    n = t.size
    nw = int(2 * np.floor(cfg.taper_slope * n))
    if nw > 1:
        w = np.hanning(nw)
        h = nw // 2
        win = np.concatenate([w[:h], np.ones(n - nw), w[h:]])
        s = s * win
    return s


@dataclass
class RadiusDistribution:
    """Seabed radius distribution (number-weighted). Use the constructors."""

    kind: str
    p1: float = 0.0
    p2: float = 0.0
    values: np.ndarray | None = None

    @classmethod
    def lognormal(cls, median_m: float, sigma_ln: float):
        return cls("lognormal", median_m, sigma_ln)

    @classmethod
    def fixed(cls, a_m: float):
        return cls("fixed", a_m)

    @classmethod
    def uniform(cls, lo_m: float, hi_m: float):
        return cls("uniform", lo_m, hi_m)

    @classmethod
    def empirical(cls, radii_m):
        return cls("empirical", values=np.asarray(radii_m, float))

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.kind == "lognormal":
            return self.p1 * np.exp(self.p2 * rng.standard_normal(n))
        if self.kind == "fixed":
            return np.full(n, self.p1)
        if self.kind == "uniform":
            return rng.uniform(self.p1, self.p2, n)
        return rng.choice(self.values, n, replace=True)

    def quantiles(self, n: int = 20001) -> np.ndarray:
        """Deterministic equal-probability sample, for number-weighted expectations."""
        p = (np.arange(n) + 0.5) / n
        if self.kind == "lognormal":
            return self.p1 * np.exp(self.p2 * ndtri(p))
        if self.kind == "fixed":
            return np.full(1, self.p1)
        if self.kind == "uniform":
            return self.p1 + (self.p2 - self.p1) * p
        return self.values.copy()

    def mean_volume_m3(self) -> float:
        """Exact number-weighted <4/3 pi a^3>."""
        if self.kind == "lognormal":
            m3 = self.p1**3 * np.exp(4.5 * self.p2**2)
        elif self.kind == "fixed":
            m3 = self.p1**3
        elif self.kind == "uniform":
            m3 = (self.p2**4 - self.p1**4) / (4 * (self.p2 - self.p1))
        else:
            m3 = np.mean(self.values**3)
        return float(4.0 / 3.0 * np.pi * m3)


@dataclass
class StreamGeometry:
    """Stream centre line ``xy(z, transducer_depth) -> (x, y)`` [m] (alongship, athwartship)."""

    xy: Callable
    label: str = ""

    @classmethod
    def vertical(cls, x_m: float = 0.0, y_m: float = 0.0):
        def xy(z, d_tx):
            z = np.asarray(z, float)
            return np.full_like(z, x_m), np.full_like(z, y_m)
        return cls(xy, f"vertical x={x_m} m y={y_m} m")

    @classmethod
    def from_angles(cls, theta_fn: Callable):
        """``theta_fn(z) -> (theta_al_deg, theta_at_deg)``, split-beam angles of the centre line."""
        def xy(z, d_tx):
            z = np.asarray(z, float)
            al, at = theta_fn(z)
            u = np.sin(np.radians(np.broadcast_to(al, z.shape)))
            v = np.sin(np.radians(np.broadcast_to(at, z.shape)))
            wc = np.sqrt(1.0 - u * u - v * v)
            h = z - d_tx
            return h * u / wc, h * v / wc
        return cls(xy, "theta_s(z)")

    @classmethod
    def constant_angle(cls, theta_al_deg: float = 0.0, theta_at_deg: float = 0.0):
        g = cls.from_angles(lambda z: (theta_al_deg, theta_at_deg))
        g.label = f"constant angle al={theta_al_deg} at={theta_at_deg} deg"
        return g


@dataclass
class BubbleStream:
    """One bubble stream; give exactly one of ``molar_flow_mol_s`` or ``q_seabed_m3_s``."""

    molar_flow_mol_s: float | None = None
    q_seabed_m3_s: float | None = None  # in-situ volume flow at the seabed
    seabed_depth_m: float = 13.0
    radius: RadiusDistribution = field(default_factory=lambda: RadiusDistribution.lognormal(2.5e-3, 0.3))
    release: str = "poisson"  # regular | poisson | bursty
    burst_mean_size: float = 5.0
    burst_interval_s: float = 0.05
    rise_speed_m_s: float = 0.25
    rise_speed_sd_frac: float = 0.0  # per-bubble Gaussian spread of w (fraction, size independent)
    geometry: StreamGeometry = field(default_factory=StreamGeometry.vertical)
    lateral_sd_m: float = 0.0
    wobble_amp_m: float = 0.0
    wobble_period_s: float = 1.0
    temperature_c: float = 0.0
    density_kg_m3: float = 1027.0
    top_depth_m: float | None = None  # bubbles removed above; None -> transducer depth + 0.5 m

    @property
    def T_k(self) -> float:
        return self.temperature_c + T0_K

    def pressure(self, z):
        return P_ATM + self.density_kg_m3 * G * np.asarray(z, float)

    def n_flow(self) -> float:
        if (self.molar_flow_mol_s is None) == (self.q_seabed_m3_s is None):
            raise ValueError("give exactly one of molar_flow_mol_s and q_seabed_m3_s")
        if self.molar_flow_mol_s is not None:
            return float(self.molar_flow_mol_s)
        return float(self.pressure(self.seabed_depth_m) * self.q_seabed_m3_s / (R_GAS * self.T_k))

    def mean_moles(self) -> float:
        return float(self.pressure(self.seabed_depth_m) * self.radius.mean_volume_m3()
                     / (R_GAS * self.T_k))

    def bubble_rate(self) -> float:
        return self.n_flow() / self.mean_moles()

    _W_CLIP = 0.3  # per-bubble factor 1 + sd*N(0,1) is clipped at >= 0.3

    def inv_w_mean(self) -> float:
        """E[1/w_i] over the per-bubble rise-speed distribution."""
        if self.rise_speed_sd_frac <= 0:
            return 1.0 / self.rise_speed_m_s
        p = (np.arange(20001) + 0.5) / 20001
        f = np.maximum(1.0 + self.rise_speed_sd_frac * ndtri(p), self._W_CLIP)
        return float(np.mean(1.0 / (self.rise_speed_m_s * f)))

    def rise_speed_eff(self) -> float:
        """Effective (harmonic-mean) rise speed: number density = lambda / w_eff."""
        return 1.0 / self.inv_w_mean()

    def radius_at(self, a0, z):
        return np.asarray(a0) * (self.pressure(self.seabed_depth_m) / self.pressure(z)) ** (1 / 3)


# --------------------------------------------------------------------------------------------
# truth
# --------------------------------------------------------------------------------------------
@dataclass
class SyntheticTruth:
    """Known inputs and realised bubble field of one simulation.

    Layer arrays refer to the range layers ``layers`` (edges in range from the transducer); depths
    and angles of a layer are those of the stream centre line at the layer centre range.
    """

    n_flow_mol_s: float  # nominal molar flow
    q_seabed_m3_s: float  # nominal in-situ volume flow at the seabed
    bubble_rate_hz: float
    released_n_flow_mol_s: float  # moles actually released in the simulated span / span
    rise_speed_m_s: float  # nominal w
    rise_speed_eff_m_s: float  # harmonic mean of the per-bubble w (= w without spread)
    psi_sr: float
    depth_grid_m: np.ndarray
    q_insitu_m3_s: np.ndarray  # nominal in-situ volume flow on depth_grid_m
    theta_s_al_deg: np.ndarray  # centre-line angles on depth_grid_m
    theta_s_at_deg: np.ndarray
    layers: LayerGrid
    layer_depth_m: np.ndarray
    layer_dz_m: np.ndarray  # depth thickness of each range layer along the centre line
    layer_theta_al_deg: np.ndarray
    layer_theta_at_deg: np.ndarray
    layer_B: np.ndarray
    layer_q_m3_s: np.ndarray  # nominal in-situ volume flow at layer depth
    layer_mean_volume_m3: np.ndarray  # expected number-weighted <V>_z
    layer_mean_sigma_m2: np.ndarray  # expected number-weighted <sigma_bs>_z
    layer_number_density_per_m: np.ndarray  # expected bubbles per metre of range
    expected_sigma_b_sum_m2: np.ndarray  # expected sum sigma_bs*B in the layer
    count: np.ndarray  # [n_ping, n_layer] realised number of bubbles
    sigma_b_sum_m2: np.ndarray  # [n_ping, n_layer] realised sum sigma_bs*B
    sigma_sum_m2: np.ndarray  # [n_ping, n_layer] realised sum sigma_bs
    moles: np.ndarray  # [n_ping, n_layer]
    layer_n_flow_mol_s: np.ndarray  # realised: mean(moles) * w_eff / dz
    bubbles: dict  # release_time_s, a0_m, moles  (one entry per released bubble)
    observations: dict | None  # per (ping, bubble): ping, bubble, range_m, depth_m, theta_*, a_eq_m, sigma_bs_m2, B
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# rendering of point scatterers
# --------------------------------------------------------------------------------------------
class _Renderer:
    def __init__(self, cfg: SonarConfig, n_range: int, rng: np.random.Generator | None):
        self.cfg = cfg
        self.n = n_range
        self.dr = cfg.dr
        self.r = (np.arange(n_range) + 1) * self.dr
        self.pulse = _Pulse.build(cfg)
        self.psi = cfg.psi_sr()
        self.half = int(np.ceil(cfg.sound_speed * cfg.pulse_length_s / 2 / self.dr)) + 2
        self.Sal, self.Sat = cfg.sensitivity(True), cfg.sensitivity(False)
        self.rng = rng
        a = cfg.absorption_db_m
        self.ts_corr = 40 * np.log10(self.r) + 2 * a * self.r
        self.sv_corr = (20 * np.log10(self.r) + 2 * a * self.r
                        - 10 * np.log10(self.psi * cfg.sound_speed * self.pulse.tau_eff_s / 2))
        if cfg.noise_sv_db is not None:
            rr = cfg.noise_ref_range_m
            self.N0 = 10 ** ((cfg.noise_sv_db - 20 * np.log10(rr) - 2 * a * rr
                              + 10 * np.log10(self.psi * cfg.sound_speed * self.pulse.tau_eff_s / 2)) / 10)
        else:
            self.N0 = None

    def chunk(self, n_p, ping, r, u, v, sigma):
        """Render ``n_p`` pings; pair arrays: local ping index, range, direction cosines, sigma."""
        cfg, n = self.cfg, self.n
        th_al, th_at = np.degrees(np.arcsin(u)), np.degrees(np.arcsin(v))
        B = cfg.B(th_al, th_at)
        amp = (np.sqrt(np.clip(sigma, 0, None) * B) / r**2 * 10 ** (-cfg.absorption_db_m * r / 10)
               * np.exp(-1j * 4 * np.pi * cfg.f_centre_hz * r / cfg.sound_speed))
        keep = amp != 0
        ping, r, u, v, amp = ping[keep], r[keep], u[keep], v[keep], amp[keep]
        off = np.arange(-self.half, self.half + 1)
        j = np.rint(r / self.dr).astype(np.int64)[:, None] - 1 + off[None, :]
        ok = (j >= 0) & (j < n)
        jc = np.clip(j, 0, n - 1)
        dt = 2 * ((jc + 1) * self.dr - r[:, None]) / cfg.sound_speed
        c = amp[:, None] * self.pulse(dt) * ok
        flat = (ping[:, None] * n + jc).ravel()
        size = n_p * n

        def acc(w):
            w = w.ravel()
            return (np.bincount(flat, w.real, size) + 1j * np.bincount(flat, w.imag, size)).reshape(n_p, n)

        y = acc(c)
        q = {}
        for sx in (1, -1):
            for sy in (1, -1):
                ph = np.exp(1j * 0.5 * (sx * self.Sal * u + sy * self.Sat * v))
                q[sx, sy] = acc(c * ph[:, None])
        if self.N0 is not None:
            nq = {k: self._noise(n_p) * np.sqrt(4 * self.N0) for k in q}
            y = y + sum(nq.values()) / 4
            for k in q:
                q[k] = q[k] + nq[k]
        fore, aft = q[1, 1] + q[1, -1], q[-1, 1] + q[-1, -1]
        stbd, port = q[1, 1] + q[-1, 1], q[1, -1] + q[-1, -1]
        p = np.abs(y) ** 2
        zero = p == 0
        lp = 10 * np.log10(np.maximum(p, _POWER_FLOOR))
        al = np.degrees(np.arcsin(np.clip(np.angle(fore * np.conj(aft)) / self.Sal, -1, 1)))
        at = np.degrees(np.arcsin(np.clip(np.angle(stbd * np.conj(port)) / self.Sat, -1, 1)))
        al[zero] = np.nan
        at[zero] = np.nan
        return lp + self.sv_corr, lp + self.ts_corr, al, at, B

    def _noise(self, n_p):
        h = self.pulse.h
        m = self.n + h.size - 1
        w = (self.rng.standard_normal((n_p, m)) + 1j * self.rng.standard_normal((n_p, m))) / np.sqrt(2)
        return fftconvolve(w, h[None, :], mode="valid", axes=1)


def _echogram(cfg: SonarConfig, r, n_ping, sv, ts, al, at, tau_eff, meta) -> Echogram:
    t0 = np.datetime64(cfg.start_time, "ns")
    times = t0 + (np.arange(n_ping) * cfg.ping_interval_s * 1e9).astype("timedelta64[ns]")
    return Echogram(
        station=cfg.station, ping_time=times, range_m=r, sv_db=sv, ts_db=ts,
        theta_al_deg=al, theta_at_deg=at, beam=cfg.beam_params(),
        transducer_depth_m=cfg.transducer_depth_m, sound_speed=cfg.sound_speed,
        absorption_db_m=cfg.absorption_db_m, f_start_hz=cfg.f_start_hz, f_stop_hz=cfg.f_stop_hz,
        pulse_length_s=cfg.pulse_length_s, tau_compressed_s=tau_eff, tx_power_w=cfg.tx_power_w,
        meta=meta,
    )


def render_echogram(cfg: SonarConfig, n_ping: int, ping, range_m, theta_al_deg, theta_at_deg,
                    sigma_bs_m2, max_range_m: float = 15.0, seed: int | None = 0) -> Echogram:
    """Echogram of arbitrary point scatterers (one row per scatterer and ping)."""
    n_range = int(np.ceil(max_range_m / cfg.dr))
    rend = _Renderer(cfg, n_range, np.random.default_rng(seed))
    ping = np.asarray(ping, np.int64)
    u = np.sin(np.radians(np.asarray(theta_al_deg, float)))
    v = np.sin(np.radians(np.asarray(theta_at_deg, float)))
    out = [np.empty((n_ping, n_range)) for _ in range(4)]
    step = 256
    for p0 in range(0, n_ping, step):
        p1 = min(n_ping, p0 + step)
        m = (ping >= p0) & (ping < p1)
        res = rend.chunk(p1 - p0, ping[m] - p0, np.asarray(range_m, float)[m], u[m], v[m],
                         np.asarray(sigma_bs_m2, float)[m])
        for o, x in zip(out, res[:4]):
            o[p0:p1] = x
    return _echogram(cfg, rend.r, n_ping, *out, rend.pulse.tau_eff_s,
                     {"model": "gasflux.synthetic point scatterers"})


# --------------------------------------------------------------------------------------------
# stream simulation
# --------------------------------------------------------------------------------------------
def default_layers(stream: BubbleStream, cfg: SonarConfig) -> LayerGrid:
    r_sb = stream.seabed_depth_m - cfg.transducer_depth_m - SEABED_BACKSTEP_M
    n = int(np.floor((r_sb - MIN_RANGE_M) / LAYER_THICKNESS_M + 1e-9))
    return LayerGrid(MIN_RANGE_M + LAYER_THICKNESS_M * np.arange(n + 1))


def _release_times(stream: BubbleStream, rate: float, t_a: float, t_b: float, rng) -> np.ndarray:
    span = t_b - t_a
    if stream.release == "regular":
        return t_a + (rng.uniform() + np.arange(int(np.ceil(span * rate)) + 1)) / rate
    if stream.release == "poisson":
        n = rng.poisson(rate * span)
        return np.sort(rng.uniform(t_a, t_b, n))
    if stream.release == "bursty":
        m = stream.burst_mean_size
        nb = rng.poisson(rate / m * span)
        if nb == 0:
            return np.empty(0)
        starts = np.sort(rng.uniform(t_a, t_b, nb))
        sizes = 1 + rng.poisson(m - 1, nb)
        idx = np.repeat(np.arange(nb), sizes)
        first = np.r_[0, np.cumsum(sizes)[:-1]]
        within = np.arange(idx.size) - first[idx]
        gaps = rng.exponential(stream.burst_interval_s, idx.size) * (within > 0)
        # cumulative intra-burst offsets
        cs = np.cumsum(gaps)
        offs = cs - cs[first][idx]
        return np.sort(starts[idx] + offs)
    raise ValueError(f"unknown release mode {stream.release!r}")


def _centreline(stream: BubbleStream, cfg: SonarConfig, z):
    x, y = stream.geometry.xy(z, cfg.transducer_depth_m)
    h = np.asarray(z) - cfg.transducer_depth_m
    r = np.sqrt(x * x + y * y + h * h)
    return x, y, r


def _layer_mean_sigma(stream: BubbleStream, sigma_bs: SigmaFn, z):
    """Number-weighted <sigma_bs> at depth(s) z (deterministic quantile average)."""
    a0 = stream.radius.quantiles()
    z = np.atleast_1d(np.asarray(z, float))
    a = stream.radius_at(a0[None, :], z[:, None])
    return np.mean(sigma_bs(a, np.broadcast_to(z[:, None], a.shape)), axis=1)


def expected_layer_sigma(stream: BubbleStream, cfg: SonarConfig, layers: LayerGrid,
                         sigma_bs: SigmaFn = placeholder_sigma_bs, n_quad: int = 41) -> dict:
    """Analytic expectations per range layer for a steady stream (no lateral spread):

    ``E[sum sigma_bs B] = (lambda/w) * integral_{z(r1)}^{z(r2)} <sigma_bs>_z B(theta_s(z)) dz``
    which for constant <sigma>, B equals ``Q_z dz /(w <V>_z) <sigma>_z B``.
    """
    inv_w = stream.inv_w_mean()
    lam = stream.bubble_rate()
    zt = stream.top_depth_m if stream.top_depth_m is not None else cfg.transducer_depth_m + 0.5
    zg = np.linspace(zt, stream.seabed_depth_m, 4001)
    xg, yg, rg = _centreline(stream, cfg, zg)
    if np.any(np.diff(rg) <= 0):
        raise ValueError("stream centre line range must increase with depth")
    z_e = np.interp(layers.edges_m, rg, zg, left=np.nan, right=np.nan)
    out = {k: np.full(layers.n, np.nan) for k in
           ("sigma_b", "dz", "depth", "th_al", "th_at", "B", "mean_sigma", "mean_volume", "q")}
    P_sb = stream.pressure(stream.seabed_depth_m)
    V0 = stream.radius.mean_volume_m3()
    for i in range(layers.n):
        z1, z2 = z_e[i], z_e[i + 1]
        if not (np.isfinite(z1) and np.isfinite(z2)):
            continue
        zq = np.linspace(z1, z2, n_quad)
        x, y, r = _centreline(stream, cfg, zq)
        al, at = np.degrees(np.arcsin(x / r)), np.degrees(np.arcsin(y / r))
        sB = _layer_mean_sigma(stream, sigma_bs, zq) * cfg.B(al, at)
        out["sigma_b"][i] = lam * inv_w * np.trapezoid(sB, zq)
        out["dz"][i] = z2 - z1
        zc = float(np.interp(layers.centres_m[i], rg, zg))
        xc, yc, rc = _centreline(stream, cfg, np.array([zc]))
        out["depth"][i] = zc
        out["th_al"][i] = np.degrees(np.arcsin(xc / rc))[0]
        out["th_at"][i] = np.degrees(np.arcsin(yc / rc))[0]
        out["B"][i] = cfg.B(out["th_al"][i], out["th_at"][i])
        out["mean_sigma"][i] = _layer_mean_sigma(stream, sigma_bs, zc)[0]
        out["mean_volume"][i] = V0 * P_sb / stream.pressure(zc)
        out["q"][i] = stream.n_flow() * R_GAS * stream.T_k / stream.pressure(zc)
    out["density"] = lam * inv_w * out["dz"] / layers.thickness_m
    return out


def simulate(stream: BubbleStream, cfg: SonarConfig, n_ping: int,
             sigma_bs: SigmaFn = placeholder_sigma_bs, layers: LayerGrid | None = None,
             seed: int | None = 0, store_observations: bool = True,
             max_chunk_elements: int = 3_000_000) -> tuple[Echogram, SyntheticTruth]:
    """Simulate ``n_ping`` pings of the stream; returns the calibrated echogram and the truth."""
    rng = np.random.default_rng(seed)
    layers = layers if layers is not None else default_layers(stream, cfg)
    w = stream.rise_speed_m_s
    d_tx = cfg.transducer_depth_m
    z_top = stream.top_depth_m if stream.top_depth_m is not None else d_tx + 0.5
    z_sb = stream.seabed_depth_m
    w_min = w * (max(1.0 - 6 * stream.rise_speed_sd_frac, stream._W_CLIP)
                 if stream.rise_speed_sd_frac > 0 else 1.0)
    life = (z_sb - z_top) / w_min
    lam = stream.bubble_rate()
    n_dot = stream.n_flow()
    T = stream.T_k
    P_sb = stream.pressure(z_sb)

    t_ping = np.arange(n_ping) * cfg.ping_interval_s
    t_a, t_b = -life - 1.0, t_ping[-1]
    t_rel = _release_times(stream, lam, t_a, t_b, rng)
    nb = t_rel.size
    a0 = stream.radius.sample(rng, nb)
    moles = P_sb * (4 / 3 * np.pi * a0**3) / (R_GAS * T)
    dx = rng.normal(0, stream.lateral_sd_m, nb) if stream.lateral_sd_m > 0 else np.zeros(nb)
    dy = rng.normal(0, stream.lateral_sd_m, nb) if stream.lateral_sd_m > 0 else np.zeros(nb)
    wob_ph = rng.uniform(0, 2 * np.pi, nb)
    if stream.rise_speed_sd_frac > 0:
        w_i = w * np.maximum(1.0 + stream.rise_speed_sd_frac * rng.standard_normal(nb), stream._W_CLIP)
    else:
        w_i = np.full(nb, w)

    zc0 = np.array([z_sb])
    r_sb = float(_centreline(stream, cfg, zc0)[2][0])
    max_range = cfg.max_range_m if cfg.max_range_m is not None else max(r_sb, z_sb - d_tx) + 1.0
    n_range = int(np.ceil(max_range / cfg.dr))
    rend = _Renderer(cfg, n_range, rng)

    lo = np.searchsorted(t_rel, t_ping - life, side="right")
    hi = np.searchsorted(t_rel, t_ping, side="right")
    cnt = hi - lo
    K = 2 * rend.half + 1
    sv = np.empty((n_ping, n_range))
    ts = np.empty_like(sv)
    al = np.empty_like(sv)
    at = np.empty_like(sv)
    nL = layers.n
    count = np.zeros((n_ping, nL))
    sB = np.zeros((n_ping, nL))
    sS = np.zeros((n_ping, nL))
    mol = np.zeros((n_ping, nL))
    obs = [] if store_observations else None

    p0 = 0
    while p0 < n_ping:
        p1 = p0 + 1
        tot = cnt[p0]
        while p1 < n_ping and (tot + cnt[p1]) * K * 6 <= max_chunk_elements:
            tot += cnt[p1]
            p1 += 1
        c = cnt[p0:p1]
        pl = np.repeat(np.arange(p1 - p0), c)
        start = np.repeat(lo[p0:p1] - np.r_[0, np.cumsum(c)[:-1]], c)
        bid = np.arange(c.sum()) + start
        age = t_ping[p0:p1][pl] - t_rel[bid]
        z = z_sb - w_i[bid] * age
        alive = z >= z_top
        if not np.all(alive):
            pl, bid, age, z = pl[alive], bid[alive], age[alive], z[alive]
        xc, yc = stream.geometry.xy(z, d_tx)
        ph = 2 * np.pi * age / stream.wobble_period_s + wob_ph[bid]
        x = xc + dx[bid] + stream.wobble_amp_m * np.cos(ph)
        y = yc + dy[bid] + stream.wobble_amp_m * np.sin(ph)
        h = z - d_tx
        r = np.sqrt(x * x + y * y + h * h)
        u, v = x / r, y / r
        a = stream.radius_at(a0[bid], z)
        sig = np.asarray(sigma_bs(a, z), float)
        res = rend.chunk(p1 - p0, pl, r, u, v, sig)
        sv[p0:p1], ts[p0:p1], al[p0:p1], at[p0:p1] = res[:4]
        B = cfg.B(np.degrees(np.arcsin(u)), np.degrees(np.arcsin(v)))
        li = np.searchsorted(layers.edges_m, r, side="right") - 1
        inl = (li >= 0) & (li < nL)
        flat = (pl * nL + li)[inl]
        size = (p1 - p0) * nL
        count[p0:p1] = np.bincount(flat, None, size).reshape(-1, nL)
        sB[p0:p1] = np.bincount(flat, (sig * B)[inl], size).reshape(-1, nL)
        sS[p0:p1] = np.bincount(flat, sig[inl], size).reshape(-1, nL)
        mol[p0:p1] = np.bincount(flat, moles[bid][inl], size).reshape(-1, nL)
        if obs is not None:
            obs.append(dict(ping=(pl + p0).astype(np.int32), bubble=bid.astype(np.int64),
                            range_m=r, depth_m=z, theta_al_deg=np.degrees(np.arcsin(u)),
                            theta_at_deg=np.degrees(np.arcsin(v)), a_eq_m=a, sigma_bs_m2=sig, B=B))
        p0 = p1

    exp = expected_layer_sigma(stream, cfg, layers, sigma_bs)
    zg = np.linspace(z_top, z_sb, 201)
    xg, yg, rg = _centreline(stream, cfg, zg)
    in_win = (t_rel >= t_a) & (t_rel <= t_b)
    span = t_b - t_a
    observations = None
    if obs:
        observations = {k: np.concatenate([o[k] for o in obs]) for k in obs[0]}
    q_sb = n_dot * R_GAS * T / P_sb
    meta = {
        "model": "gasflux.synthetic", "seed": seed, "release": stream.release,
        "geometry": stream.geometry.label, "radius": (stream.radius.kind, stream.radius.p1, stream.radius.p2),
        "rise_speed_m_s": w, "rise_speed_sd_frac": stream.rise_speed_sd_frac, "angle_sensitivity": (rend.Sal, rend.Sat), "taper_slope": cfg.taper_slope,
        "noise_sv_db": cfg.noise_sv_db, "noise_ref_range_m": cfg.noise_ref_range_m,
        "psi_sr": rend.psi, "tau_eff_s": rend.pulse.tau_eff_s,
    }
    if cfg.noise_sv_db is not None:
        rr, a_ = cfg.noise_ref_range_m, cfg.absorption_db_m
        meta["noise_sv_db_at_10m"] = cfg.noise_sv_db + 20 * np.log10(10 / rr) + 2 * a_ * (10 - rr)
    eg = _echogram(cfg, rend.r, n_ping, sv, ts, al, at, rend.pulse.tau_eff_s, dict(meta))
    truth = SyntheticTruth(
        n_flow_mol_s=n_dot, q_seabed_m3_s=q_sb, bubble_rate_hz=lam,
        released_n_flow_mol_s=float(moles[in_win].sum() / span), rise_speed_m_s=w,
        rise_speed_eff_m_s=stream.rise_speed_eff(),
        psi_sr=rend.psi, depth_grid_m=zg, q_insitu_m3_s=n_dot * R_GAS * T / stream.pressure(zg),
        theta_s_al_deg=np.degrees(np.arcsin(xg / rg)), theta_s_at_deg=np.degrees(np.arcsin(yg / rg)),
        layers=layers, layer_depth_m=exp["depth"], layer_dz_m=exp["dz"],
        layer_theta_al_deg=exp["th_al"], layer_theta_at_deg=exp["th_at"], layer_B=exp["B"],
        layer_q_m3_s=exp["q"], layer_mean_volume_m3=exp["mean_volume"],
        layer_mean_sigma_m2=exp["mean_sigma"], layer_number_density_per_m=exp["density"],
        expected_sigma_b_sum_m2=exp["sigma_b"], count=count, sigma_b_sum_m2=sB, sigma_sum_m2=sS,
        moles=mol, layer_n_flow_mol_s=mol.mean(axis=0) * stream.rise_speed_eff() / exp["dz"],
        bubbles={"release_time_s": t_rel, "a0_m": a0, "moles": moles},
        observations=observations, meta=meta,
    )
    return eg, truth
