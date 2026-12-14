"""Acoustic backscatter of single methane bubbles and the TS -> equal-volume-radius model.

Contents
--------
* Gas and water properties (:class:`Medium`, :func:`medium_at`): pure CH4 ideal gas at the
  local ABSOLUTE pressure and the water temperature, ``rho_g = P M / (R T)`` and adiabatic
  ``c_g = sqrt(gamma R T / M)`` (``constants.CH4_GAMMA``); water density and sound speed
  from the :class:`~gasflux.types.Environment`. The Laplace pressure ``2 sigma / a``
  (< 0.1 % of P for a >= 1 mm) is neglected.
* Fluid sphere, Anderson (1950) modal series (:func:`sphere_fbs`, :func:`sigma_bs_sphere`).
* Oblate gas spheroid by the axisymmetric null-field / T-matrix method (EBCM,
  :func:`spheroid_tmatrix`) with an independent cross-check by the method of fundamental
  solutions (:func:`mfs_fbs`).
* Gas-cavity resonances (:func:`cavity_eigenvalues`, :func:`resonance_poles`) and the
  tilt- and band-averaged cross-section (:func:`band_tilt_sigma_bs`).
* Aspect ratio versus size and depth (:class:`AspectRatioModel`, :func:`aspect_ratio`).
* The size model with its inverter (:func:`build_size_model`).

Conventions
-----------
Time dependence ``exp(-i omega t)``; ``h_n = h_n^(1)``. The scattered far field is
``p_s = p_0 F(k_s, k_i) exp(ikr)/r`` and ``sigma_bs = |F(-k_i, k_i)|^2`` (differential
backscattering cross-section, m^2; TS = 10 log10 sigma_bs). Dimensionless amplitudes are
``F / a`` (sphere radius ``a`` or equal-volume radius ``a_eq``) as functions of
``ka = k a`` with ``k`` the WATER wavenumber. ``g = rho_g / rho_w``, ``h = c_g / c_w``.

Sphere (Anderson 1950)
----------------------
``F(theta)/a = -(i/ka) sum_n (2n+1) A_n P_n(cos theta)``, backscatter ``theta = pi``, with
``A_n = -(gh j_n'(x) j_n(x1) - j_n(x) j_n'(x1)) / (gh h_n'(x) j_n(x1) - h_n(x) j_n'(x1))``,
``x = ka``, ``x1 = ka/h`` (the form without division by ``j_n(x1)``, so no artificial
poles). Derived here from the boundary conditions ``p = p1`` and
``(1/rho) dp/dr = (1/rho1) dp1/dr``; the tests check it against the low-ka monopole
(Minnaert resonance) and the geometric limit.

Oblate spheroid (T-matrix, derived here, not copied)
----------------------------------------------------
Semi-axes ``A = a_eq chi^(1/3)`` (equatorial) and ``B = a_eq chi^(-2/3)`` (polar, the
symmetry axis z); surface ``r(theta) = (sin^2/A^2 + cos^2/B^2)^(-1/2)`` and
``n dS = (r^2 e_r - r r_theta e_theta) sin(theta) dtheta dphi``. Orthonormal spherical
harmonics ``Y_nm``; ``Rgpsi = j_n(kr) Y_nm``, ``psi = h_n(kr) Y_nm``. With
``G = ik sum j_n(k r<) h_n(k r>) Y_nm(r) Y_nm*(r')`` the extinction theorem and the
exterior representation give, for incident coefficients ``a`` and scattered ``f``
(``f = T a``) and interior field ``p1 = sum c Rgpsi(k1 r)``::

    Q_{nn'}   = ik oint [ psi~_n(kr) dn Rgpsi_n'(k1 r) - g Rgpsi_n'(k1 r) dn psi~_n(kr) ] dS
    RgQ_{nn'} = same with psi~ -> Rgpsi~,        T = -RgQ Q^-1

(``~`` = conjugated angular part; the equations are multiplied by ``g`` so that both
terms are O(1) when ``g -> 0``). The orders m decouple and ``T^-m = T^m``; mirror symmetry
about the equator decouples n of even and odd parity, so every (m, parity) block is
solved separately. The incident plane wave has ``a_nm = 4 pi i^n Y_nm*(k_i)`` and the
amplitude is ``F = (4 pi/k) sum (-i)^(n+1) i^n' Y_nm(k_s) T^m_nn' Y_n'm*(k_i)``. For
chi = 1 this reduces exactly to Anderson's series (checked to 1e-13 dB in the tests).
Lossless checks: ``S = I + 2T`` unitary, ``T`` symmetric (reciprocity), and the optical
theorem. Truncation ``N = x + 4 x^(1/3) + 6`` with ``x = k1 A`` (minimum 10), Gauss-
Legendre quadrature with ``3N + 24`` nodes on ``[0, pi/2]``. Precision is lost in double
precision above N ~ 28 at chi = 3.5 (the known EBCM ill-conditioning), so N is capped at
26; convergence N -> N+4 is monitored.

Geometry: incidence direction at polar angle ``alpha`` (tilt) from the symmetry axis;
the bubble's minor axis is vertical when ``alpha = 0``; backscatter only.

Gas-cavity resonances
---------------------
Because ``g ~ 1.5e-3`` the gas behaves almost like a gas in a rigid cavity: sharp
resonances occur near the interior NEUMANN eigenvalues ``x1 = k1 a_eq`` of the shape
(sphere: ``j_n'(x1) = 0``; the first at x1 = 2.08, ka = 0.62). In the lossless model they
are 1e-4-1e-3 wide in relative frequency, shifted by ~1e-3 above the Neumann value, and
reach |F|^2 up to 40x the background. They are found from the zeros of the smallest
singular value of the g = 0 part of RgQ (shape only), then the complex-frequency pole is
located on the real axis from the minimum of the smallest singular value of the full Q
block, and a sinh-spaced grid is laid around it for the band integral. Thermal losses in
the gas, ignored here, probably broaden and lower these peaks (order-of-magnitude estimate
in :func:`build_size_model`); the lossless contribution is reported in the diagnostics.

References
----------
Anderson 1950, JASA 22, 426, doi:10.1121/1.1906621; Waterman 1969, doi:10.1121/1.1911619;
Strasberg 1953, doi:10.1121/1.1907076; Legendre, Zenit & Velez-Cordero 2012,
doi:10.1063/1.4705527; Wellek, Agrawal & Skelland 1966, doi:10.1002/aic.690120506;
Sharqawy, Lienhard & Zubair 2010 (seawater properties), doi:10.5004/dwt.2010.1079;
IAPWS 2014 release on the surface tension of ordinary water. See docs/literature.md for
which of these have been checked against the full text.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import optimize
from scipy import special as sp
from scipy.interpolate import CubicSpline

from gasflux.constants import CH4_GAMMA, CH4_MOLAR_MASS, G, R_GAS, T0_K
from gasflux.types import Environment, SizeModel

# Video (EK-07, WP 1.5, 2026-12-04, pending review): chi median 1.8 (IQR 1.47-2.29;
# plausible median 1.7-2.3, high case 2.3); tilt mean 0, SD 15-20 deg (central 17.5).
CHI_VIDEO = 1.8
CHI_VIDEO_HIGH = 2.3
TILT_SD_DEG = 17.5

N_CAP = 22  # double-precision limit of the EBCM truncation (see module docstring)


# =========================================================================== media


@dataclass(frozen=True)
class Medium:
    """Water and gas properties at one depth."""

    rho_water: float  # kg/m^3
    c_water: float  # m/s
    rho_gas: float  # kg/m^3
    c_gas: float  # m/s
    temperature_c: float = float("nan")
    salinity_psu: float = float("nan")
    pressure_pa: float = float("nan")

    @property
    def g(self) -> float:
        return self.rho_gas / self.rho_water

    @property
    def h(self) -> float:
        return self.c_gas / self.c_water

    def k(self, f_hz):
        """Water wavenumber [1/m]."""
        return 2.0 * np.pi * np.asarray(f_hz, float) / self.c_water


def methane_density(pressure_pa, temperature_c):
    """Ideal-gas CH4 density [kg/m^3] at absolute pressure [Pa] and temperature [degC]."""
    return np.asarray(pressure_pa, float) * CH4_MOLAR_MASS / (
        R_GAS * (np.asarray(temperature_c, float) + T0_K)
    )


def methane_sound_speed(temperature_c, gamma: float = CH4_GAMMA):
    """Adiabatic ideal-gas CH4 sound speed [m/s]."""
    return np.sqrt(gamma * R_GAS * (np.asarray(temperature_c, float) + T0_K) / CH4_MOLAR_MASS)


def medium_at(env: Environment, depth_m: float) -> Medium:
    """:class:`Medium` at ``depth_m`` from the profile ``env``."""
    t = float(env.at("temperature_c", depth_m))
    p = float(env.at("pressure_pa", depth_m))
    return Medium(
        rho_water=float(env.at("density", depth_m)),
        c_water=float(env.at("sound_speed", depth_m)),
        rho_gas=float(methane_density(p, t)),
        c_gas=float(methane_sound_speed(t)),
        temperature_c=t,
        salinity_psu=float(env.at("salinity_psu", depth_m)),
        pressure_pa=p,
    )


# ========================================================================== sphere


def anderson_coefficients(ka, g: float, h: float, n_max: int):
    """Modal coefficients ``A_n``, n = 0..n_max; shape ``ka.shape + (n_max + 1,)``."""
    x = np.asarray(ka, float)[..., None]
    x1 = x / h
    n = np.arange(n_max + 1)
    j = sp.spherical_jn(n, x)
    jd = sp.spherical_jn(n, x, derivative=True)
    y = sp.spherical_yn(n, x)
    yd = sp.spherical_yn(n, x, derivative=True)
    j1 = sp.spherical_jn(n, x1)
    j1d = sp.spherical_jn(n, x1, derivative=True)
    gh = g * h
    num = gh * jd * j1 - j * j1d
    den = gh * (jd + 1j * yd) * j1 - (j + 1j * y) * j1d
    return -num / den


def _sphere_nmax(ka_max: float, h: float) -> int:
    x1 = ka_max / h
    return int(x1 + 4.0 * x1 ** (1.0 / 3.0) + 10)


def sphere_far_field(ka, g: float, h: float, cos_theta, n_max: int | None = None):
    """``F(theta)/a`` of a fluid sphere; ``theta`` from the incident direction."""
    ka = np.asarray(ka, float)
    if n_max is None:
        n_max = _sphere_nmax(float(np.max(ka)), h)
    a_n = anderson_coefficients(ka, g, h, n_max)
    n = np.arange(n_max + 1)
    p_n = sp.eval_legendre(n, np.asarray(cos_theta, float)[..., None])
    return (-1j / ka) * np.sum((2 * n + 1) * a_n * p_n, axis=-1)


def sphere_fbs(ka, g: float, h: float, n_max: int | None = None):
    """Backscattering amplitude over radius ``F_bs/a`` (complex) of a fluid sphere."""
    ka = np.asarray(ka, float)
    if n_max is None:
        n_max = _sphere_nmax(float(np.max(ka)), h)
    a_n = anderson_coefficients(ka, g, h, n_max)
    n = np.arange(n_max + 1)
    return (-1j / ka) * np.sum((2 * n + 1) * (-1.0) ** n * a_n, axis=-1)


def sigma_bs_sphere(f_hz, a_m, medium: Medium):
    """Anderson (1950) sigma_bs [m^2] of a CH4 sphere of radius ``a_m``; arguments broadcast."""
    f, a = np.broadcast_arrays(np.asarray(f_hz, float), np.asarray(a_m, float))
    ka = medium.k(f) * a
    return (a**2 * np.abs(sphere_fbs(ka, medium.g, medium.h)) ** 2)[()]


def minnaert_frequency(a_m, medium: Medium):
    """Adiabatic Minnaert frequency [Hz], no surface tension or thermal effects:
    ``f0 = sqrt(3 rho_g c_g^2 / rho_w) / (2 pi a)`` (``rho_g c_g^2 = gamma P``)."""
    return np.sqrt(3.0 * medium.rho_gas * medium.c_gas**2 / medium.rho_water) / (
        2.0 * np.pi * np.asarray(a_m, float)
    )


def monopole_sigma_bs(f_hz, a_m, medium: Medium):
    """Breathing-mode (Minnaert-type) sigma_bs with radiation damping only:
    ``a^2 / ((f0^2/f^2 - 1)^2 + (ka)^2)``."""
    f = np.asarray(f_hz, float)
    a = np.asarray(a_m, float)
    f0 = minnaert_frequency(a, medium)
    ka = medium.k(f) * a
    return a**2 / ((f0**2 / f**2 - 1.0) ** 2 + ka**2)


# ======================================================================= spheroid


def spheroid_semi_axes(a_eq, chi):
    """``(A, B)`` = equatorial and polar semi-axes of an oblate spheroid (chi = A/B)."""
    a_eq = np.asarray(a_eq, float)
    chi = np.asarray(chi, float)
    return a_eq * chi ** (1.0 / 3.0), a_eq * chi ** (-2.0 / 3.0)


def capacitance_ratio(chi):
    """Electrostatic capacitance of the oblate spheroid over a_eq (= 1 for a sphere):
    ``C = A e / arcsin(e)``, ``e = sqrt(1 - B^2/A^2)``."""
    chi = np.atleast_1d(np.asarray(chi, float))
    A, B = spheroid_semi_axes(1.0, chi)
    e = np.sqrt(np.clip(1.0 - (B / A) ** 2, 0.0, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(e > 1e-8, A * e / np.arcsin(np.where(e > 0, e, 1.0)), A)
    return c[()] if c.size > 1 else float(c[0])


def strasberg_frequency_ratio(chi):
    """Strasberg (1953): f0(chi)/f0(sphere of equal volume) = sqrt(C/a_eq)."""
    return np.sqrt(capacitance_ratio(chi))


def truncation_order(ka_max: float, chi: float, h: float) -> int:
    """EBCM truncation N for the largest ``k a_eq`` (see module docstring)."""
    x = ka_max / h * chi ** (1.0 / 3.0)
    return int(min(N_CAP, max(12, np.ceil(x + 2.0 * x ** (1.0 / 3.0) + 5.0))))


def _bessel_with_derivative(kind, n_max: int, x):
    """``z_n(x)`` and ``z_n'(x)`` for n = 0..n_max; output shape ``x.shape[:-1] + (n_max+1,
    x.shape[-1])``. ``x`` has its quadrature axis last."""
    n = np.arange(n_max + 2)
    xx = x[..., None, :]
    nn = n[:, None]
    z = sp.spherical_jn(nn, xx) if kind == "j" else sp.spherical_yn(nn, xx)
    zd = np.empty_like(z[..., : n_max + 1, :])
    zd[..., 0, :] = -z[..., 1, :]
    nd = np.arange(1, n_max + 1)[:, None]
    zd[..., 1:, :] = z[..., :-2, :] - (nd + 1) * z[..., 1:-1, :] / xx
    return z[..., : n_max + 1, :], zd


@lru_cache(maxsize=64)
def _geometry(chi: float, n_max: int, n_quad: int):
    """Quadrature nodes on [0, pi/2] and normalised Legendre functions for each m."""
    t, w = np.polynomial.legendre.leggauss(n_quad)
    theta = 0.25 * np.pi * (t + 1.0)
    w = 0.5 * np.pi * w  # 0.25 pi (interval) x 2 (mirror half)
    A, B = spheroid_semi_axes(1.0, chi)
    s, c = np.sin(theta), np.cos(theta)
    r = (s**2 / A**2 + c**2 / B**2) ** -0.5
    rt = -(r**3) * s * c * (1.0 / A**2 - 1.0 / B**2)
    leg = []
    for m in range(n_max + 1):
        n, p, dp = _norm_legendre(m, n_max, c)
        leg.append((n, p, dp))
    return theta, w * s, r, rt, leg


def _norm_legendre(m: int, n_max: int, x):
    """``Ntilde_nm P_n^m(x)`` and its theta-derivative for n = m..n_max (x = cos theta)."""
    n = np.arange(m, n_max + 1)
    lognorm = 0.5 * (
        np.log((2 * n + 1) / (4.0 * np.pi)) + sp.gammaln(n - m + 1) - sp.gammaln(n + m + 1)
    )
    x = np.asarray(x, float)
    p = sp.lpmv(m, n[:, None], x[None, :])
    pm1 = sp.lpmv(m, n[:, None] - 1, x[None, :]) if m > 0 else np.vstack(
        [np.zeros_like(x)[None, :], sp.lpmv(0, n[1:, None] - 1, x[None, :])]
    )
    if m > 0:
        pm1[0] = 0.0
    s = np.sqrt(np.clip(1.0 - x**2, 1e-300, None))
    dp = (n[:, None] * x * p - (n[:, None] + m) * pm1) / s
    nrm = np.exp(lognorm)[:, None]
    return n, nrm * p, nrm * dp


def _ylm_values(m: int, n_max: int, cos_t):
    """``Ntilde_nm P_n^m(cos_t)``, shape (n_b, len(cos_t))."""
    _, p, _ = _norm_legendre(m, n_max, np.atleast_1d(cos_t))
    return p


def _q_blocks(ka, chi: float, g: float, h: float, n_max: int, n_quad: int, m_list, g_term=True):
    """Q and RgQ for orders ``m_list`` (dict m -> (n, Q, RgQ)), batched over ``ka``."""
    ka = np.atleast_1d(np.asarray(ka, float))
    _, ws, r, rt, leg = _geometry(float(chi), int(n_max), int(n_quad))
    k = ka[:, None]
    k1 = k / h
    kr = k * r
    k1r = k1 * r
    j, jd = _bessel_with_derivative("j", n_max, kr)
    y, yd = _bessel_with_derivative("y", n_max, kr)
    j1, j1d = _bessel_with_derivative("j", n_max, k1r)
    hh = j + 1j * y
    hd = jd + 1j * yd
    r2 = r**2
    out = {}
    for m in m_list:
        n, p, dp = leg[m]
        sl = slice(m, n_max + 1)
        # interior regular functions at k1, normal-derivative form (r^2 d_r - r_theta d_theta)
        i1 = j1[:, sl] * p
        d1 = r2 * k1[:, :, None] * j1d[:, sl] * p - rt * j1[:, sl] * dp
        # exterior outgoing and regular functions at k
        hp = hh[:, sl] * p
        dh = r2 * k[:, :, None] * hd[:, sl] * p - rt * hh[:, sl] * dp
        jp = j[:, sl] * p
        dj = r2 * k[:, :, None] * jd[:, sl] * p - rt * j[:, sl] * dp
        d1t = np.swapaxes(d1 * ws, 1, 2)
        i1t = np.swapaxes(i1 * ws, 1, 2)
        q = hp @ d1t
        rq = jp @ d1t
        if g_term:
            q = q - g * (dh @ i1t)
            rq = rq - g * (dj @ i1t)
        odd = ((n[:, None] + n[None, :]) % 2) == 1
        q[:, odd] = 0.0
        rq[:, odd] = 0.0
        out[m] = (n, q, rq)
    return out


def _solve_t(q, rq):
    """``T = -RgQ Q^-1`` for a stack of square blocks, with row/column equilibration."""
    cs = 1.0 / np.max(np.abs(q), axis=1, keepdims=True)  # column scale, shape (k,1,n)
    rs = 1.0 / np.max(np.abs(q), axis=2, keepdims=True)  # row scale, shape (k,n,1)
    qs = rs * q * cs
    rqs = rq * cs
    # T rs^-1 ... : T = -(rq cs)(rs q cs)^-1 rs
    x = np.linalg.solve(np.swapaxes(qs, 1, 2), np.swapaxes(rqs, 1, 2))
    return -np.swapaxes(x, 1, 2) * np.swapaxes(rs, 1, 2)


@dataclass
class TMatrixSet:
    """T-matrices of one spheroid shape for a batch of ``ka`` (= k a_eq) values.

    ``blocks[m] = (n, T)`` with ``T`` of shape ``(n_ka, len(n), len(n))``.
    """

    ka: np.ndarray
    chi: float
    g: float
    h: float
    n_max: int
    n_quad: int
    blocks: dict

    def _vec(self, m: int, cos_t):
        n, _ = self.blocks[m]
        y = _ylm_values(m, self.n_max, cos_t)  # (n_b, n_dir)
        return n, y

    def fbs(self, alpha_rad):
        """Backscattering amplitude ``F_bs / a_eq``, shape ``(n_ka, n_alpha)``.

        ``alpha`` is the angle between the incident direction and the symmetry axis.
        """
        alpha = np.atleast_1d(np.asarray(alpha_rad, float))
        total = np.zeros((len(self.ka), len(alpha)), complex)
        for m, (n, t) in self.blocks.items():
            v = (1j**n)[:, None] * _ylm_values(m, self.n_max, np.cos(alpha))  # (nb, na)
            term = np.einsum("ia,kij,ja->ka", v, t, v)
            total += (1.0 if m == 0 else 2.0) * term
        return (4.0 * np.pi / self.ka)[:, None] * (-1j) * total

    def far_field(self, theta_s, phi_s, theta_i, phi_i=0.0):
        """Bistatic amplitude ``F(k_s, k_i)/a_eq`` for one pair of directions, shape (n_ka,)."""
        total = np.zeros(len(self.ka), complex)
        for m, (n, t) in self.blocks.items():
            ys = _ylm_values(m, self.n_max, np.cos(theta_s))[:, 0] * (-1j) ** (n + 1)
            yi = _ylm_values(m, self.n_max, np.cos(theta_i))[:, 0] * (1j) ** n
            term = np.einsum("i,kij,j->k", ys, t, yi)
            total += term * (1.0 if m == 0 else 2.0 * np.cos(m * (phi_s - phi_i)))
        return 4.0 * np.pi / self.ka * total

    def scattering_cross_section(self, theta_i):
        """Total scattering cross-section over a_eq^2, from the T-matrix (n_ka,)."""
        total = np.zeros(len(self.ka))
        for m, (n, t) in self.blocks.items():
            yi = _ylm_values(m, self.n_max, np.cos(theta_i))[:, 0] * (1j) ** n
            b = np.einsum("kij,j->ki", t, yi)
            total += (1.0 if m == 0 else 2.0) * np.sum(np.abs(b) ** 2, axis=1)
        return (4.0 * np.pi / self.ka) ** 2 * total

    def extinction_cross_section(self, theta_i):
        """Optical theorem ``(4 pi/k) Im F(k_i, k_i)`` over a_eq^2 (n_ka,)."""
        f = self.far_field(theta_i, 0.0, theta_i, 0.0)
        return 4.0 * np.pi / self.ka * f.imag

    def unitarity_error(self):
        """max over m and ka of ``||(I + 2T)(I + 2T)^H - I||_max``."""
        err = 0.0
        for _, (n, t) in self.blocks.items():
            s = np.eye(len(n))[None] + 2.0 * t
            e = s @ np.conj(np.swapaxes(s, 1, 2)) - np.eye(len(n))[None]
            err = max(err, float(np.max(np.abs(e))))
        return err

    def symmetry_error(self):
        """Reciprocity: max over ka of ``max|T - T^T| / max|T|`` (all m)."""
        scale = np.zeros(len(self.ka))
        asym = np.zeros(len(self.ka))
        for _, (_, t) in self.blocks.items():
            scale = np.maximum(scale, np.max(np.abs(t), axis=(1, 2)))
            asym = np.maximum(asym, np.max(np.abs(t - np.swapaxes(t, 1, 2)), axis=(1, 2)))
        return float(np.max(asym / np.where(scale > 0, scale, 1.0)))


def spheroid_tmatrix(
    ka, chi: float, g: float, h: float, n_max: int | None = None, n_quad: int | None = None,
    m_max: int | None = None,
) -> TMatrixSet:
    """T-matrices of an oblate gas spheroid (EBCM) for an array of ``ka = k a_eq``."""
    ka = np.atleast_1d(np.asarray(ka, float))
    if chi < 1.0:
        raise ValueError("chi must be >= 1 (oblate)")
    if n_max is None:
        n_max = truncation_order(float(ka.max()), chi, h)
    if n_quad is None:
        n_quad = 3 * n_max + 24
    m_top = n_max if m_max is None else min(m_max, n_max)
    blocks = {}
    for m, (n, q, rq) in _q_blocks(ka, chi, g, h, n_max, n_quad, range(m_top + 1)).items():
        t = np.zeros_like(q)
        for parity in (0, 1):
            idx = np.where(n % 2 == parity)[0]
            if len(idx):
                t[:, idx[:, None], idx[None, :]] = _solve_t(
                    q[:, idx[:, None], idx[None, :]], rq[:, idx[:, None], idx[None, :]]
                )
        blocks[m] = (n, t)
    return TMatrixSet(ka, float(chi), g, h, int(n_max), int(n_quad), blocks)


def spheroid_fbs(ka, chi: float, g: float, h: float, alpha_rad=0.0, **kw):
    """``F_bs / a_eq`` (n_ka, n_alpha); chi = 1 uses the Anderson series."""
    ka = np.atleast_1d(np.asarray(ka, float))
    alpha = np.atleast_1d(np.asarray(alpha_rad, float))
    if chi == 1.0:
        return np.repeat(sphere_fbs(ka, g, h)[:, None], len(alpha), axis=1)
    return spheroid_tmatrix(ka, chi, g, h, **kw).fbs(alpha)


def sigma_bs_spheroid(f_hz, a_eq_m: float, chi: float, medium: Medium, tilt_deg=0.0):
    """sigma_bs [m^2] of an oblate CH4 spheroid, shape (n_f, n_tilt) squeezed."""
    ka = medium.k(np.atleast_1d(f_hz)) * a_eq_m
    f = spheroid_fbs(ka, chi, medium.g, medium.h, np.radians(np.atleast_1d(tilt_deg)))
    return np.squeeze(a_eq_m**2 * np.abs(f) ** 2)[()]


# ================================================= method of fundamental solutions


def _confocal_curve(chi: float, scale: float, eta):
    """Points (rho, z) and outward unit normals on a spheroid confocal with the body
    (a_eq = 1); ``scale`` multiplies the spheroidal coordinate xi of the body
    (for chi = 1: concentric sphere of radius ``scale``)."""
    if chi == 1.0:
        return scale * np.sin(eta), scale * np.cos(eta), np.sin(eta), np.cos(eta)
    A, B = spheroid_semi_axes(1.0, chi)
    f = np.sqrt(A**2 - B**2)
    xi = np.arctanh(B / A) * scale
    rho, z = f * np.cosh(xi) * np.sin(eta), f * np.sinh(xi) * np.cos(eta)
    drho, dz = f * np.cosh(xi) * np.cos(eta), -f * np.sinh(xi) * np.sin(eta)
    nn = np.hypot(drho, dz)
    return rho, z, -dz / nn, drho / nn


def _ring_kernels(k, rho, z, nr, nz, rs, zs, n_phi, m_max):
    """Azimuthal Fourier coefficients of the free-space Green's function and of its normal
    derivative at the field points, for ring sources (rs, zs); shape (n_pt, n_src, m+1)."""
    psi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    dz = z[:, None, None] - zs[None, :, None]
    cr = rho[:, None, None] - rs[None, :, None] * np.cos(psi)
    rr = np.sqrt(cr**2 + (rs[None, :, None] * np.sin(psi)) ** 2 + dz**2)
    e = np.exp(1j * k * rr) / (4.0 * np.pi * rr)
    dn = e * (1j * k * rr - 1.0) / rr * (nr[:, None, None] * cr + nz[:, None, None] * dz) / rr
    gm = np.fft.fft(e, axis=-1)[..., : m_max + 1] / n_phi
    dm = np.fft.fft(dn, axis=-1)[..., : m_max + 1] / n_phi
    return gm, dm


def mfs_fbs(
    ka: float, chi: float, g: float, h: float, alpha_rad: float, n_src: int = 90,
    n_col: int | None = None, s_in: float = 0.4, s_out: float = 1.8, n_phi: int = 256,
    m_max: int = 12,
):
    """Backscattering amplitude ``F_bs/a_eq`` by the method of fundamental solutions.

    Independent of the T-matrix code: ring sources inside the body (confocal spheroid at
    ``s_in`` x the body's spheroidal coordinate) radiate the scattered field, ring sources
    outside (``s_out``) the interior field; both boundary conditions are imposed in the
    least-squares sense at ``n_col`` points of the generating curve, per azimuthal order.
    Returns ``(F_bs/a_eq, max relative boundary residual)``.
    """
    n_col = 3 * n_src if n_col is None else n_col
    k, k1 = ka, ka / h
    eta_c = (np.arange(n_col) + 0.5) * np.pi / n_col
    eta_s = (np.arange(n_src) + 0.5) * np.pi / n_src
    rho, z, nr, nz = _confocal_curve(chi, 1.0, eta_c)
    ri, zi, _, _ = _confocal_curve(chi, s_in, eta_s)
    ro, zo, _, _ = _confocal_curve(chi, s_out, eta_s)
    g_out, d_out = _ring_kernels(k, rho, z, nr, nz, ri, zi, n_phi, m_max)
    g_in, d_in = _ring_kernels(k1, rho, z, nr, nz, ro, zo, n_phi, m_max)
    ks = k * np.sin(alpha_rad)
    phase = np.exp(1j * k * z * np.cos(alpha_rad))
    th_s = np.pi - alpha_rad
    total, worst = 0.0 + 0.0j, 0.0
    for m in range(m_max + 1):
        pinc = 1j**m * sp.jv(m, ks * rho) * phase
        dpinc = 1j**m * phase * (nr * ks * sp.jvp(m, ks * rho) + nz * 1j * k * np.cos(alpha_rad)
                                 * sp.jv(m, ks * rho))
        mat = np.block([[g_out[..., m], -g_in[..., m]], [g * d_out[..., m], -d_in[..., m]]])
        rhs = np.concatenate([-pinc, -g * dpinc])
        if np.linalg.norm(rhs) == 0.0:
            continue
        cs = 1.0 / np.linalg.norm(mat, axis=0)
        sol = np.linalg.lstsq(mat * cs, rhs, rcond=None)[0] * cs
        worst = max(worst, float(np.linalg.norm(mat @ sol - rhs) / np.linalg.norm(rhs)))
        c = sol[:n_src]
        fm = np.sum(c * np.exp(1j * m * np.pi) * (-1j) ** m * sp.jv(m, k * ri * np.sin(th_s))
                    * np.exp(-1j * k * zi * np.cos(th_s))) / (4.0 * np.pi)
        total += (1.0 if m == 0 else 2.0) * fm
    return total, worst


# ====================================================================== resonances


def _neumann_measure(x1, chi: float, n_max: int, n_quad: int, m: int, parity: int):
    """Method-of-particular-solutions measure for the interior Neumann problem of one
    (m, parity) block: with ``u_n = j_n(x1 r) Ntilde P_n^m`` sampled on the boundary,
    QR of the stacked [normal derivative; value] matrix and return the smallest singular
    value of the derivative part (in [0, 1]; zero exactly at an eigenvalue)."""
    x1 = np.atleast_1d(np.asarray(x1, float))
    _, ws, r, rt, leg = _geometry(float(chi), int(n_max), int(n_quad))
    n, p, dp = leg[m]
    sel = n % 2 == parity
    n, p, dp = n[sel], p[sel], dp[sel]
    xr = x1[:, None] * r
    j, jd = _bessel_with_derivative("j", int(n.max()), xr)
    j, jd = j[:, n], jd[:, n]
    sq = np.sqrt(ws)
    val = (j * p) * sq  # (k, nb, nq)
    der = (r**2 * x1[:, None, None] * jd * p - rt * j * dp) / np.sqrt(r**4 + r**2 * rt**2) * sq
    stack = np.concatenate([np.swapaxes(der, 1, 2), np.swapaxes(val, 1, 2)], axis=1)
    stack = stack / np.linalg.norm(stack, axis=1, keepdims=True)
    qmat, _ = np.linalg.qr(stack)
    return np.linalg.svd(qmat[:, : len(r)], compute_uv=False)[..., -1]


@lru_cache(maxsize=256)
def cavity_eigenvalues(chi: float, x1_max: float, m_max: int = 3, x1_min: float = 0.5):
    """Interior Neumann eigenvalues ``x1 = k1 a_eq`` of the spheroid (gas in a rigid cavity),
    as a tuple of ``(x1, m, parity)`` (parity = n mod 2 of the block). Scan in steps of
    0.01 with :func:`_neumann_measure`, refine local minima to 1e-11, accept zeros
    (measure < 1e-5). For chi = 1 only m = 0 is searched (modes degenerate in m); the
    tests compare these with the zeros of ``j_n'``."""
    n_max = min(N_CAP, max(12, int(np.ceil(x1_max * chi ** (1 / 3) + 6))))
    n_quad = 3 * n_max + 24
    xs = np.arange(x1_min, x1_max + 0.01, 0.01)
    out = []
    for m in [0] if chi == 1.0 else range(m_max + 1):
        for parity in (0, 1):
            if m + parity > n_max:
                continue
            s = _neumann_measure(xs, chi, n_max, n_quad, m, parity)
            for i in range(1, len(xs) - 1):
                if not (s[i] <= s[i - 1] and s[i] < s[i + 1] and s[i] < 0.05):
                    continue
                res = optimize.minimize_scalar(
                    lambda x, m=m, parity=parity: float(
                        _neumann_measure(x, chi, n_max, n_quad, m, parity)[0]),
                    bounds=(xs[i - 1], xs[i + 1]), method="bounded",
                    options={"xatol": 1e-11},
                )
                if res.fun < 1e-5:
                    out.append((float(res.x), m, parity))
    return tuple(sorted(out))


def _q_smin(ka, chi, g, h, n_max, n_quad, m, parity):
    """Smallest singular value of a Q block with FIXED scales: rows divided by
    max|h_n(kr) Ntilde P_n^m| and columns by max|j_n(k1 r) Ntilde P_n^m| on the surface.
    (Scaling by the matrix entries themselves would hide the near-singularity.)"""
    ka = np.atleast_1d(np.asarray(ka, float))
    n, q, _ = _q_blocks(ka, chi, g, h, n_max, n_quad, [m])[m]
    idx = np.where(n % 2 == parity)[0]
    q = q[:, idx[:, None], idx[None, :]]
    _, _, r, _, leg = _geometry(float(chi), int(n_max), int(n_quad))
    p = leg[m][1][idx]
    nn = n[idx]
    kr = ka[:, None] * r
    hmag = np.abs(sp.spherical_jn(nn[:, None], kr[:, None, :])
                  + 1j * sp.spherical_yn(nn[:, None], kr[:, None, :])) * np.abs(p)
    jmag = np.abs(sp.spherical_jn(nn[:, None], kr[:, None, :] / h)) * np.abs(p)
    rs = 1.0 / np.max(hmag, axis=2)[:, :, None]
    cs = 1.0 / np.max(jmag, axis=2)[:, None, :]
    return np.linalg.svd(rs * q * cs, compute_uv=False)[..., -1]


def resonance_poles(chi: float, g: float, h: float, ka_min: float, ka_max: float,
                    m_max: int = 3):
    """Centre ``c`` and half-width ``w`` (in ka = k a_eq) of the gas-cavity resonances in
    ``[ka_min, ka_max]``, as a list of dicts (c, w, x1, m, parity).

    Near each Neumann eigenvalue the smallest singular value of the equilibrated full Q
    block behaves as ``s sqrt((ka - c)^2 + w^2)`` (pole at ``c - i w``); it is scanned on
    ``ka_r (1 + [-0.4 %, +2 %])``, minimised (Brent), and ``w`` follows from the value at
    the minimum and the slope 0.1 % away.
    """
    poles = []
    eig = cavity_eigenvalues(float(chi), float(round(ka_max / h * 1.02 + 0.05, 2)), m_max)
    for x1, m, parity in eig:
        kr = x1 * h
        if not (ka_min * 0.98 <= kr <= ka_max * 1.02):
            continue
        n_max = truncation_order(kr * 1.03, chi, h)
        n_quad = 3 * n_max + 24
        grid = kr * (1.0 + np.linspace(-0.004, 0.02, 97))
        s = _q_smin(grid, chi, g, h, n_max, n_quad, m, parity)
        i = int(np.argmin(s))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]

        def f(x, m=m, parity=parity, n_max=n_max, n_quad=n_quad):
            return float(_q_smin(x, chi, g, h, n_max, n_quad, m, parity)[0])

        res = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                       options={"xatol": 1e-10 * kr})
        c, gam = float(res.x), float(res.fun)
        d = 1e-3 * c
        s_d = 0.5 * (f(c + d) + f(c - d))
        slope = np.sqrt(max(s_d**2 - gam**2, 1e-300)) / d
        poles.append({"c": c, "w": float(max(gam / slope, 1e-9 * c)), "x1": x1, "m": m,
                      "parity": parity})
    return poles


# ================================================================ tilt and band


def tilt_quadrature(tilt_sd_deg: float, distribution: str = "rayleigh", n: int = 24):
    """Nodes [rad] and weights (sum 1) of the tilt angle ``alpha`` between the bubble's
    symmetry (minor) axis and the vertical incidence direction.

    * ``"rayleigh"`` (default): the axis direction has independent Gaussian horizontal
      components with SD ``tilt_sd_deg`` each, i.e. a projected (video) tilt with SD
      ``tilt_sd_deg`` in any vertical plane; ``alpha`` is Rayleigh distributed.
    * ``"normal"``: ``alpha = |N(0, tilt_sd_deg)|`` (planar tilt).
    * ``"none"`` or SD = 0: ``alpha = 0``.
    The pdf is truncated at ``min(4.5 SD, 90 deg)`` and integrated by Gauss-Legendre.
    """
    if distribution == "none" or tilt_sd_deg <= 0:
        return np.array([0.0]), np.array([1.0])
    sd = np.radians(tilt_sd_deg)
    top = min(4.5 * sd, 0.5 * np.pi)
    t, w = np.polynomial.legendre.leggauss(n)
    a = 0.5 * top * (t + 1.0)
    w = 0.5 * top * w
    if distribution == "rayleigh":
        pdf = a / sd**2 * np.exp(-0.5 * (a / sd) ** 2)
    elif distribution == "normal":
        pdf = np.exp(-0.5 * (a / sd) ** 2)
    else:
        raise ValueError(f"unknown tilt distribution {distribution!r}")
    wt = w * pdf
    return a, wt / wt.sum()


def _f2_tilt(ka, chi, g, h, alphas, weights):
    """Tilt-averaged |F_bs/a_eq|^2 for an array of ka (chunks keep memory bounded)."""
    ka = np.atleast_1d(np.asarray(ka, float))
    if chi == 1.0:
        return np.abs(sphere_fbs(ka, g, h)) ** 2
    n_max = truncation_order(float(ka.max()), chi, h)
    out = np.empty(len(ka))
    for i0 in range(0, len(ka), 256):
        sl = slice(i0, i0 + 256)
        f = spheroid_tmatrix(ka[sl], chi, g, h, n_max=n_max).fbs(alphas)
        out[sl] = np.abs(f) ** 2 @ weights
    return out


@dataclass
class BandCurve:
    """Tilt-averaged |F_bs/a_eq|^2 on a ka grid, with resonances resolved."""

    ka: np.ndarray
    f2: np.ndarray
    is_base: np.ndarray  # True for points of the base grid outside resonance windows
    poles: list
    chi: float

    def band_average(self, ka_lo, ka_hi, smooth: bool = False):
        """Mean of |F/a|^2 over [ka_lo, ka_hi] (exact for the piecewise-linear curve).
        ``smooth=True`` skips the resonance windows (lossless spikes removed)."""
        x = self.ka[self.is_base] if smooth else self.ka
        y = self.f2[self.is_base] if smooth else self.f2
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])

        def prim(v):
            v = np.asarray(v, float)
            i = np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)
            dx = v - x[i]
            slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
            return cum[i] + y[i] * dx + 0.5 * slope * dx**2

        lo, hi = np.asarray(ka_lo, float), np.asarray(ka_hi, float)
        if np.any(lo < x[0] * (1 - 1e-12)) or np.any(hi > x[-1] * (1 + 1e-12)):
            raise ValueError("band outside the computed ka range")
        return (prim(hi) - prim(lo)) / (hi - lo)


def band_curve(chi: float, g: float, h: float, ka_min: float, ka_max: float, alphas, weights,
               d_ka: float = 0.005, resolve: bool = True, n_window: int = 161,
               window_rel: float = 0.02, m_max_res: int = 3) -> BandCurve:
    """Tilt-averaged |F_bs/a_eq|^2 over ``[ka_min, ka_max]``: uniform base grid of step
    ``d_ka`` plus, around every cavity resonance (orders m <= ``m_max_res``), ``n_window``
    points ``c + w sinh(t)`` covering ``c (1 +- window_rel)``. The resolved curve uses all
    points; the smooth (resonance-free) curve only the base points outside the windows."""
    n_base = max(int(np.ceil((ka_max - ka_min) / d_ka)) + 1, 3)
    base = np.linspace(ka_min, ka_max, n_base)
    poles = resonance_poles(chi, g, h, ka_min, ka_max, m_max_res) if resolve else []
    win_pts, inside = [], np.zeros(len(base), bool)
    for p in poles:
        c, w = p["c"], p["w"]
        half = window_rel * c
        t_max = np.arcsinh(half / w)
        pts = c + w * np.sinh(np.linspace(-t_max, t_max, n_window))
        pts = pts[(pts > ka_min) & (pts < ka_max)]
        win_pts.append(pts)
        inside |= np.abs(base - c) < half
    ka = np.concatenate([base] + win_pts)
    is_base = np.concatenate([np.ones(len(base), bool)] + [np.zeros(len(p), bool)
                                                            for p in win_pts])
    order = np.argsort(ka, kind="stable")
    ka, is_base = ka[order], is_base[order]
    keep = np.concatenate([[True], np.diff(ka) > 1e-14 * ka[1:]])
    ka, is_base = ka[keep], is_base[keep]
    f2 = _f2_tilt(ka, chi, g, h, alphas, weights)
    # the smooth (resonance-free) curve: base points outside the windows, plus the ends
    in_window = np.zeros(len(ka), bool)
    for p in poles:
        in_window |= np.abs(ka - p["c"]) < window_rel * p["c"]
    smooth = is_base & ~in_window
    smooth[0] = smooth[-1] = True
    return BandCurve(ka, f2, smooth, poles, float(chi))


def _smooth_average(curve: BandCurve, lo, hi):
    return curve.band_average(lo, hi, smooth=True)


def band_tilt_sigma_bs(a_eq_m, medium: Medium, chi: float, f_start_hz: float = 35e3,
                       f_stop_hz: float = 45e3, tilt_sd_deg: float = TILT_SD_DEG,
                       tilt_distribution: str = "rayleigh", resolve: bool = True, **kw):
    """Band- (linear, uniform in f) and tilt-averaged sigma_bs [m^2] for radii ``a_eq_m``
    at one depth and one aspect ratio."""
    a = np.atleast_1d(np.asarray(a_eq_m, float))
    k1, k2 = medium.k(f_start_hz), medium.k(f_stop_hz)
    alphas, weights = tilt_quadrature(tilt_sd_deg, tilt_distribution)
    curve = band_curve(chi, medium.g, medium.h, k1 * a.min(), k2 * a.max(), alphas, weights,
                       resolve=resolve, **kw)
    return (a**2 * curve.band_average(k1 * a, k2 * a))[()]


# ==================================================================== aspect ratio


def seawater_viscosity(temperature_c, salinity_psu):
    """Dynamic viscosity of sea water [Pa s], Sharqawy et al. (2010) eqs. for
    ``mu_w`` (pure water) and ``mu_sw = mu_w (1 + A S + B S^2)``, S in kg/kg.
    Stated range 0-180 degC, S 0-0.15 kg/kg; at -1.9 degC it is a short extrapolation.
    [Coefficients from memory of the paper: UNVERIFIED against the full text. Pure-water
    value at 0 degC: 1.7915e-3 Pa s, consistent with the IAPWS value 1.792e-3.]"""
    t = np.asarray(temperature_c, float)
    s = np.asarray(salinity_psu, float) / 1000.0
    mu_w = 4.2844e-5 + 1.0 / (0.157 * (t + 64.993) ** 2 - 91.296)
    a = 1.541 + 1.998e-2 * t - 9.52e-5 * t**2
    b = 7.974 - 7.561e-2 * t + 4.724e-4 * t**2
    return (mu_w * (1.0 + a * s + b * s**2))[()]


def seawater_surface_tension(temperature_c, salinity_psu):
    """Surface tension of clean sea water against air [N/m]: IAPWS (2014) pure water,
    ``0.2358 tau^1.256 (1 - 0.625 tau)``, ``tau = 1 - T/647.096``, times the Sharqawy et
    al. (2010) salinity factor ``1 + 3.766e-4 S + 2.347e-6 S t`` (S in g/kg, t in degC).
    [UNVERIFIED against the full texts; natural seep bubbles are likely contaminated, which
    lowers sigma. Only the ratio form is used, where sigma enters weakly.]"""
    t = np.asarray(temperature_c, float)
    s = np.asarray(salinity_psu, float)
    tau = 1.0 - (t + T0_K) / 647.096
    sig_w = 0.2358 * tau**1.256 * (1.0 - 0.625 * tau)
    return (sig_w * (1.0 + 3.766e-4 * s + 2.347e-6 * s * t))[()]


def chi_legendre(d_m, u_m_s, rho_w, mu, sigma):
    """Legendre et al. (2012), chi = [1 - (9/64) We / (1 + 0.2 Mo^0.1 We)]^-1 (as quoted
    by a secondary source, see docs/literature.md). Returns inf beyond the singularity."""
    d, u = np.asarray(d_m, float), np.asarray(u_m_s, float)
    we = rho_w * u**2 * d / sigma
    mo = G * mu**4 * rho_w / (rho_w**2 * sigma**3)  # delta_rho ~ rho_w (gas negligible)
    x = (9.0 / 64.0) * we / (1.0 + 0.2 * mo**0.1 * we)
    with np.errstate(divide="ignore"):
        return np.where(x < 1.0, 1.0 / (1.0 - x), np.inf)[()]


def chi_wellek(d_m, rho_w, sigma):
    """Wellek et al. (1966), chi = 1 + 0.163 Eo^0.757 (UNVERIFIED formula)."""
    eo = rho_w * G * np.asarray(d_m, float) ** 2 / sigma
    return (1.0 + 0.163 * eo**0.757)[()]


@dataclass(frozen=True)
class AspectRatioModel:
    """Aspect ratio chi(a_eq, depth).

    ``law``:
    * ``"legendre"`` (primary): ``chi = chi_video chi_L(d, U) / chi_L(d_ref, U_ref)`` with
      the rise speed ``U`` (station value or a function of size and depth);
    * ``"wellek"``: same ratio form with Wellek et al. (1966);
    * ``"constant"``: ``chi = chi_video``;  ``"sphere"``: ``chi = 1``.
    ``chi_video`` applies at the equal-volume radius ``a_ref_m`` and depth
    ``depth_ref_m`` (the video median; to be supplied from the video re-measurement).
    The result is clipped to ``[chi_min, chi_max]``.
    """

    law: str = "legendre"
    chi_video: float = CHI_VIDEO
    a_ref_m: float | None = None
    depth_ref_m: float | None = None
    chi_max: float = 4.0
    chi_min: float = 1.0


def _rise(rise_speed_m_s, a, depth):
    if callable(rise_speed_m_s):
        return np.asarray(rise_speed_m_s(a, depth), float)
    if rise_speed_m_s is None:
        raise ValueError("the legendre law needs a rise speed")
    return np.full(np.broadcast(np.asarray(a), np.asarray(depth)).shape, float(rise_speed_m_s))


def aspect_ratio(model: AspectRatioModel, a_eq_m, depth_m, env: Environment,
                 rise_speed_m_s=None):
    """chi for radii ``a_eq_m`` at ``depth_m`` (broadcast), see :class:`AspectRatioModel`."""
    a, z = np.broadcast_arrays(np.asarray(a_eq_m, float), np.asarray(depth_m, float))
    if model.law == "sphere":
        return np.ones_like(a)[()]
    if model.law == "constant":
        return np.clip(np.full_like(a, model.chi_video), model.chi_min, model.chi_max)[()]
    if model.a_ref_m is None or model.depth_ref_m is None:
        raise ValueError(f"law {model.law!r} needs a_ref_m and depth_ref_m")

    def law(aa, zz):
        t, s = env.at("temperature_c", zz), env.at("salinity_psu", zz)
        rho, mu, sig = env.at("density", zz), seawater_viscosity(t, s), seawater_surface_tension(t, s)
        if model.law == "legendre":
            return chi_legendre(2.0 * aa, _rise(rise_speed_m_s, aa, zz), rho, mu, sig)
        if model.law == "wellek":
            return chi_wellek(2.0 * aa, rho, sig)
        raise ValueError(f"unknown aspect-ratio law {model.law!r}")

    ref = float(law(np.asarray(model.a_ref_m), np.asarray(model.depth_ref_m)))
    if not np.isfinite(ref):
        raise ValueError("the aspect-ratio law is singular at the reference size")
    chi = model.chi_video * law(a, z) / ref
    return np.clip(chi, model.chi_min, model.chi_max)[()]


# ====================================================================== size model


def isotonic_increasing(y, w=None):
    """Least-squares non-decreasing fit (pool adjacent violators)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, counts = [], [], []
    for yi, wi in zip(y, w, strict=True):
        vals.append(yi)
        wts.append(wi)
        counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wts[-2] += wts[-1]
            counts[-2] += counts[-1]
            vals[-2] = v
            del vals[-1], wts[-1], counts[-1]
    return np.repeat(vals, counts)


def _ambiguous_ranges(a, sigma, fit):
    """Radius intervals where sigma(a) is not monotone (the fit pools several points)."""
    out = []
    blocks = np.concatenate([[0], np.where(np.diff(fit) != 0)[0] + 1, [len(fit)]])
    for i0, i1 in zip(blocks[:-1], blocks[1:], strict=True):
        if i1 - i0 > 1:
            dev = np.max(np.abs(10 * np.log10(sigma[i0:i1] / fit[i0:i1])))
            out.append({"a_lo_m": float(a[i0]), "a_hi_m": float(a[i1 - 1]),
                        "max_dev_db": float(dev)})
    return out


def make_inverter(a_eq_m, depth_m, sigma_bs_m2):
    """Inverter ``(sigma_bs, depth) -> a_eq`` for a table ``sigma_bs_m2[n_depth, n_a]``.

    Non-monotonic sigma_bs(a) is replaced, per tabulated depth, by its least-squares
    non-decreasing fit in log sigma (pool adjacent violators); a flat block maps to the
    mean radius of its points. Between tabulated depths the fitted rows are interpolated
    linearly (stays monotone). Inversion is linear in (log sigma, a) between knots.
    sigma outside ``[fit(a_min), fit(a_max)]`` at that depth, or <= 0, gives NaN.
    The pooled radius ranges are in ``inverter.ambiguity`` (list per depth row).
    """
    a = np.asarray(a_eq_m, float)
    z = np.asarray(depth_m, float)
    s = np.asarray(sigma_bs_m2, float)
    logs = np.log(s)
    fits = np.array([isotonic_increasing(row) for row in logs])
    ambiguity = [_ambiguous_ranges(a, srow, np.exp(frow)) for srow, frow in zip(s, fits, strict=True)]

    def inverter(sigma, depth):
        sig = np.asarray(sigma, float)
        if len(z) == 1:
            row = fits[0]
        else:
            row = np.array([np.interp(depth, z, col) for col in fits.T])
        vals, inv = np.unique(row, return_inverse=True)
        a_knot = np.bincount(inv, weights=a) / np.bincount(inv)
        with np.errstate(divide="ignore", invalid="ignore"):
            ls = np.log(sig)
        out = np.interp(ls, vals, a_knot)
        bad = ~np.isfinite(ls) | (ls < vals[0] - 1e-12) | (ls > vals[-1] + 1e-12)
        out = np.where(bad, np.nan, out)
        return out[()] if np.ndim(out) else float(out)

    inverter.ambiguity = ambiguity
    return inverter


def build_size_model(
    env: Environment,
    depths_m,
    a_eq_m,
    chi: AspectRatioModel | None = None,
    rise_speed_m_s=None,
    tilt_sd_deg: float = TILT_SD_DEG,
    f_start_hz: float = 35e3,
    f_stop_hz: float = 45e3,
    *,
    tilt_distribution: str = "rayleigh",
    chi_step: float = 0.1,
    resolve_resonances: bool = True,
    label: str | None = None,
    d_ka: float = 0.005,
) -> SizeModel:
    """Band- and tilt-averaged sigma_bs(a_eq, depth) and its inverter.

    For each depth, chi(a_eq) follows ``chi`` (default: ``AspectRatioModel("sphere")``).
    The band average (35-45 kHz, linear sigma, uniform weight in f) is computed exactly
    from ``|F(ka)/a_eq|^2`` on a ka grid with the cavity resonances resolved
    (:func:`band_curve`); for a continuous chi(a) the band averages are computed on chi
    nodes spaced <= ``chi_step`` and interpolated in chi with a cubic spline.

    Diagnostics (``model.inverter.diagnostics``): per depth the maximum effect of the
    lossless gas-cavity resonances on the band average [dB], the resonance list, the
    convergence of the T-matrix (N -> N+4) at the largest ka, unitarity and reciprocity
    errors, and the run time. ``model.inverter.ambiguity`` lists the radius ranges where
    sigma(a) is not monotone.
    """
    t0 = time.perf_counter()
    chi = AspectRatioModel(law="sphere") if chi is None else chi
    z = np.atleast_1d(np.asarray(depths_m, float))
    a = np.atleast_1d(np.asarray(a_eq_m, float))
    if np.any(np.diff(z) <= 0) or np.any(np.diff(a) <= 0):
        raise ValueError("depths_m and a_eq_m must increase strictly")
    alphas, weights = tilt_quadrature(tilt_sd_deg, tilt_distribution)
    sigma = np.empty((len(z), len(a)))
    chis = np.empty((len(z), len(a)))
    diag = {"depth": [], "resonance_effect_db": [], "poles": [], "convergence_db": [],
            "unitarity": [], "reciprocity": []}
    for iz, depth in enumerate(z):
        med = medium_at(env, depth)
        k1, k2 = med.k(f_start_hz), med.k(f_stop_hz)
        chi_a = np.atleast_1d(aspect_ratio(chi, a, depth, env, rise_speed_m_s)) * np.ones_like(a)
        chis[iz] = chi_a
        lo, hi = float(chi_a.min()), float(chi_a.max())
        if hi - lo < 1e-9:
            nodes = np.array([lo])
        else:
            nodes = np.linspace(lo, hi, int(np.ceil((hi - lo) / chi_step)) + 1)
        vals = np.empty((len(nodes), len(a)))
        smooth = np.empty((len(nodes), len(a)))
        poles_here = []
        for ic, c in enumerate(nodes):
            c = float(round(c, 12))
            curve = band_curve(c, med.g, med.h, k1 * a.min(), k2 * a.max(), alphas, weights,
                               d_ka=d_ka, resolve=resolve_resonances)
            vals[ic] = curve.band_average(k1 * a, k2 * a)
            smooth[ic] = _smooth_average(curve, k1 * a, k2 * a)
            poles_here.append((c, curve.poles))
        if len(nodes) == 1:
            f2 = vals[0]
            f2s = smooth[0]
        elif len(nodes) < 4:
            f2 = np.array([np.interp(chi_a[i], nodes, vals[:, i]) for i in range(len(a))])
            f2s = np.array([np.interp(chi_a[i], nodes, smooth[:, i]) for i in range(len(a))])
        else:
            f2 = np.array([CubicSpline(nodes, vals[:, i])(chi_a[i]) for i in range(len(a))])
            f2s = np.array([CubicSpline(nodes, smooth[:, i])(chi_a[i]) for i in range(len(a))])
        sigma[iz] = a**2 * f2
        # monitors at the largest chi and ka
        c_top, ka_top = float(nodes[-1]), float(k2 * a.max())
        if c_top > 1.0:
            n0 = truncation_order(ka_top, c_top, med.h)
            ta = spheroid_tmatrix([ka_top], c_top, med.g, med.h, n_max=n0)
            tb = spheroid_tmatrix([ka_top], c_top, med.g, med.h, n_max=min(n0 + 4, N_CAP + 4))
            fa, fb = np.abs(ta.fbs(alphas)) ** 2 @ weights, np.abs(tb.fbs(alphas)) ** 2 @ weights
            conv = float(np.abs(10 * np.log10(fa / fb))[0])
            uni, rec = ta.unitarity_error(), ta.symmetry_error()
        else:
            conv, uni, rec = 0.0, 0.0, 0.0
        if conv > 0.01:
            warnings.warn(f"T-matrix convergence {conv:.3f} dB at chi={c_top:.2f}, "
                          f"ka={ka_top:.2f}", RuntimeWarning, stacklevel=2)
        diag["depth"].append(float(depth))
        diag["resonance_effect_db"].append(float(np.max(np.abs(10 * np.log10(f2 / f2s)))))
        diag["poles"].append(poles_here)
        diag["convergence_db"].append(conv)
        diag["unitarity"].append(uni)
        diag["reciprocity"].append(rec)
    inverter = make_inverter(a, z, sigma)
    diag["runtime_s"] = time.perf_counter() - t0
    inverter.diagnostics = diag
    if label is None:
        label = (f"CH4 {chi.law} chi_video={chi.chi_video:g} tilt {tilt_distribution} "
                 f"{tilt_sd_deg:g} deg, {f_start_hz/1e3:g}-{f_stop_hz/1e3:g} kHz")
    return SizeModel(a_eq_m=a, depth_m=z, sigma_bs_m2=sigma, chi=chis, label=label,
                     inverter=inverter)
