"""Tests of gasflux.scattering (WP 1.2).

No external reference values are used: every check is either an analytic limit derived in
the test (monopole/Minnaert, geometric, Strasberg capacitance, zeros of j_n'), a physical
identity (unitarity, optical theorem, reciprocity), a convergence study, or the agreement
of two independent numerical methods (T-matrix vs. Anderson series, T-matrix vs. method of
fundamental solutions).
"""
import time

import numpy as np
import pytest
from scipy import optimize
from scipy import special as sp

from gasflux import scattering as S
from gasflux.constants import CH4_GAMMA
from gasflux.environment import francois_garrison, hydrostatic_pressure, mackenzie
from gasflux.types import Environment

G_REF, H_REF = 1.5e-3, 0.297  # typical g = rho_gas/rho_w, h = c_gas/c_w at 3-13 m


def db(x, y):
    return 10.0 * np.log10(np.asarray(x) / np.asarray(y))


@pytest.fixture(scope="module")
def env():
    z = np.arange(0.0, 20.01, 0.1)
    t = np.full_like(z, -1.9)
    s = np.full_like(z, 34.7)
    p, rho = hydrostatic_pressure(z, t, s)
    c = mackenzie(t, s, z)
    return Environment(z, t, s, c, rho, p, francois_garrison(40e3, t, s, z, c), 40e3, "test")


# ------------------------------------------------------------------------ media


def test_medium_ideal_gas(env):
    m = S.medium_at(env, 8.0)
    # adiabatic ideal gas: rho_g c_g^2 = gamma P exactly
    assert m.rho_gas * m.c_gas**2 == pytest.approx(CH4_GAMMA * m.pressure_pa, rel=1e-12)
    assert 1.0e-3 < m.g < 2.0e-3 and 0.28 < m.h < 0.31
    assert S.medium_at(env, 13.0).g > S.medium_at(env, 3.0).g


# ----------------------------------------------------------------------- sphere


def test_anderson_low_ka_matches_monopole(env):
    """Low ka: full Anderson series vs a^2/((f0/f)^2-1)^2 + (ka)^2) with the adiabatic
    Minnaert f0 (no surface tension/thermal terms, as in the series)."""
    m = S.medium_at(env, 8.0)
    a = 1e-3
    f0 = S.minnaert_frequency(a, m)
    f = f0 * np.geomspace(0.3, 3.0, 2001)
    assert np.max(m.k(f) * a) < 0.06
    full = S.sigma_bs_sphere(f, a, m)
    mono = S.monopole_sigma_bs(f, a, m)
    assert np.max(np.abs(db(full, mono))) < 0.15
    # resonance frequency of the series agrees with Minnaert
    res = optimize.minimize_scalar(lambda x: -S.sigma_bs_sphere(x, a, m),
                                   bounds=(0.9 * f0, 1.1 * f0), method="bounded",
                                   options={"xatol": 1e-3})
    assert res.x / f0 == pytest.approx(1.0, abs=2e-3)


def test_anderson_geometric_limit():
    """ka >> 1: sigma_bs -> a^2/4. Pressure-release limit (g -> 0) averaged over a ka
    window, and the gas sphere (its cavity spikes average in)."""
    ka = np.linspace(30.0, 45.0, 1501)
    f2 = np.abs(S.sphere_fbs(ka, 1e-9, H_REF)) ** 2
    assert abs(db(f2.mean(), 0.25)) < 0.3
    f2g = np.abs(S.sphere_fbs(ka, G_REF, H_REF)) ** 2
    assert abs(db(np.median(f2g), 0.25)) < 1.0


def test_anderson_large_n_is_converged():
    ka = np.array([0.1, 0.6, 1.5])
    f1 = S.sphere_fbs(ka, G_REF, H_REF)
    f2 = S.sphere_fbs(ka, G_REF, H_REF, n_max=60)
    np.testing.assert_allclose(f1, f2, rtol=1e-12)


# --------------------------------------------------------------------- T-matrix


def test_tmatrix_chi1_equals_anderson_including_resonances():
    """chi = 1: T-matrix vs Anderson over ka 0.05-1.5, with dense points around every
    gas-cavity resonance in the range."""
    ka = np.linspace(0.05, 1.5, 300)
    for p in S.resonance_poles(1.0, G_REF, H_REF, 0.05, 1.5):
        ka = np.concatenate([ka, p["c"] + p["w"] * np.linspace(-20, 20, 41)])
    ka = np.sort(ka)
    t = S.spheroid_tmatrix(ka, 1.0, G_REF, H_REF)
    f_t = t.fbs([0.0, 0.4])
    f_a = S.sphere_fbs(ka, G_REF, H_REF)
    for i in range(2):
        assert np.max(np.abs(db(np.abs(f_t[:, i]) ** 2, np.abs(f_a) ** 2))) < 1e-6
    assert np.max(np.abs(f_t[:, 0] - f_a) / np.abs(f_a)) < 1e-8  # phase too


@pytest.mark.parametrize("chi", [1.0, 2.5, 3.5])
def test_tmatrix_energy_and_reciprocity(chi):
    ka = np.array([0.15, 0.5, 1.0, 1.6])
    t = S.spheroid_tmatrix(ka, chi, G_REF, H_REF)
    tol = {1.0: 1e-12, 2.5: 1e-9, 3.5: 1e-6}[chi]
    assert t.unitarity_error() < tol
    assert t.symmetry_error() < max(tol, 1e-9)
    th = 0.4
    np.testing.assert_allclose(t.extinction_cross_section(th), t.scattering_cross_section(th),
                               rtol=tol)
    f1 = t.far_field(2.0, 1.0, 0.7, 0.2)
    f2 = t.far_field(np.pi - 0.7, 0.2 + np.pi, np.pi - 2.0, 1.0 + np.pi)
    assert np.max(np.abs(f1 - f2) / np.abs(f1)) < tol


@pytest.mark.parametrize("chi", [1.5, 2.5, 3.5, 4.0])
def test_tmatrix_convergence_truncation_and_quadrature(chi):
    """sigma_bs stable to 0.01 dB for N -> N+4 and for doubled quadrature (alpha = 0
    and 30 deg)."""
    ka = np.array([0.1, 0.3, 0.6, 1.0, 1.4, 1.7])
    alpha = np.radians([0.0, 30.0])
    n0 = S.truncation_order(ka.max(), chi, H_REF)
    base = np.abs(S.spheroid_tmatrix(ka, chi, G_REF, H_REF, n_max=n0).fbs(alpha)) ** 2
    more_n = np.abs(S.spheroid_tmatrix(ka, chi, G_REF, H_REF, n_max=n0 + 4).fbs(alpha)) ** 2
    more_q = np.abs(S.spheroid_tmatrix(ka, chi, G_REF, H_REF, n_max=n0,
                                       n_quad=2 * (3 * n0 + 24)).fbs(alpha)) ** 2
    assert np.max(np.abs(db(base, more_n))) < 0.01
    assert np.max(np.abs(db(base, more_q))) < 1e-6


def test_strasberg_resonance_shift():
    """Low-frequency breathing resonance of the spheroid vs the sphere of equal volume:
    f0(chi)/f0(1) = sqrt(C/a_eq) (electrostatic capacitance)."""
    def peak(chi):
        x0 = np.sqrt(3 * G_REF) * H_REF  # sphere resonance ka (Minnaert)

        def neg(x):
            return -float(np.abs(S.spheroid_fbs([x], chi, G_REF, H_REF, 0.0)[0, 0]) ** 2)

        return optimize.minimize_scalar(neg, bounds=(0.85 * x0, 1.25 * x0), method="bounded",
                                        options={"xatol": 1e-9}).x

    p1 = peak(1.0)
    for chi in (1.8, 2.5, 3.5):
        ratio = peak(chi) / p1
        assert ratio == pytest.approx(S.strasberg_frequency_ratio(chi), abs=1.5e-3)
        assert ratio > 1.0


@pytest.mark.slow
@pytest.mark.parametrize("chi", [1.0, 2.5, 3.5])
def test_tmatrix_against_method_of_fundamental_solutions(chi):
    """Independent second method (MFS with ring sources on confocal spheroids)."""
    for ka in (0.15, 0.6, 1.2):
        for alpha in (0.0, 0.4):
            f_t = S.spheroid_fbs([ka], chi, G_REF, H_REF, alpha)[0, 0]
            f_m, resid = S.mfs_fbs(ka, chi, G_REF, H_REF, alpha)
            assert resid < 1e-9
            assert abs(f_m - f_t) / abs(f_t) < 1e-5  # amplitude and phase; < 1e-4 dB


# ------------------------------------------------------------------- resonances


def test_cavity_eigenvalues_sphere_are_zeros_of_jn_prime():
    eig = S.cavity_eigenvalues(1.0, 6.0)
    ref = []
    for n in range(8):
        xs = np.linspace(0.5, 6.0, 5501)
        v = sp.spherical_jn(n, xs, derivative=True)
        for i in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
            ref.append(optimize.brentq(lambda x: sp.spherical_jn(n, x, derivative=True),
                                       xs[i], xs[i + 1]))
    np.testing.assert_allclose([e[0] for e in eig], sorted(ref), atol=1e-7)


def test_resonance_pole_is_where_the_series_peaks():
    """Pole centre and width from the Q-matrix vs the Anderson series near n = 1."""
    (p,) = [q for q in S.resonance_poles(1.0, G_REF, H_REF, 0.5, 0.7)]
    ka = p["c"] + p["w"] * np.linspace(-30, 30, 6001)
    f2 = np.abs(S.sphere_fbs(ka, G_REF, H_REF)) ** 2
    assert abs(ka[np.argmax(f2)] - p["c"]) < 3 * p["w"]
    assert 1e-5 < p["w"] / p["c"] < 1e-3


@pytest.mark.parametrize("chi", [1.0, 2.5])
def test_band_average_resolves_resonances(env, chi):
    m = S.medium_at(env, 8.0)
    a = np.array([1, 2, 3, 3.6, 4, 6]) * 1e-3
    s1 = S.band_tilt_sigma_bs(a, m, chi)
    s2 = S.band_tilt_sigma_bs(a, m, chi, d_ka=0.0025, n_window=321, window_rel=0.03)
    assert np.max(np.abs(db(s1, s2))) < 0.005


def test_band_average_of_constant_curve():
    c = S.BandCurve(np.linspace(0.1, 2.0, 50), np.full(50, 3.0), np.ones(50, bool), [], 1.0)
    np.testing.assert_allclose(c.band_average([0.2, 0.33], [0.5, 1.7]), 3.0)
    x = np.linspace(0.1, 2.0, 50)
    c = S.BandCurve(x, x.copy(), np.ones(50, bool), [], 1.0)  # linear: exact
    np.testing.assert_allclose(c.band_average(0.3, 0.71), 0.505, rtol=1e-12)


def test_tilt_quadrature():
    a, w = S.tilt_quadrature(15.0, "rayleigh")
    assert w.sum() == pytest.approx(1.0)
    assert np.sum(w * a) == pytest.approx(np.radians(15.0) * np.sqrt(np.pi / 2), rel=1e-3)
    a, w = S.tilt_quadrature(15.0, "normal")
    assert np.sum(w * a) == pytest.approx(np.radians(15.0) * np.sqrt(2 / np.pi), rel=1e-3)
    assert S.tilt_quadrature(0.0)[0].tolist() == [0.0]


# ----------------------------------------------------------------- aspect ratio


def test_aspect_ratio_laws(env):
    a = np.array([1.0, 2.0, 3.0, 5.0]) * 1e-3
    leg = S.AspectRatioModel("legendre", 1.8, a_ref_m=3e-3, depth_ref_m=13.0)
    chi = S.aspect_ratio(leg, a, 13.0, env, 0.25)
    assert chi[2] == pytest.approx(1.8)
    assert np.all(np.diff(chi) > 0)  # We grows with d at fixed U
    capped = S.aspect_ratio(S.AspectRatioModel("legendre", 3.8, 1e-3, 13.0, chi_max=4.0),
                            a, 13.0, env, 0.25)
    assert capped.max() == 4.0
    wel = S.aspect_ratio(S.AspectRatioModel("wellek", 1.8, 3e-3, 13.0), a, 13.0, env)
    assert wel[2] == pytest.approx(1.8) and np.all(np.diff(wel) > 0)
    assert np.all(S.aspect_ratio(S.AspectRatioModel("sphere"), a, 5.0, env) == 1.0)
    assert np.all(S.aspect_ratio(S.AspectRatioModel("constant", 2.3), a, 5.0, env) == 2.3)
    # callable rise speed
    chi_c = S.aspect_ratio(leg, a, 13.0, env, lambda aa, zz: 0.25 + 0 * aa)
    np.testing.assert_allclose(chi_c, chi)


def test_cold_seawater_properties():
    mu0 = S.seawater_viscosity(0.0, 0.0)
    assert mu0 == pytest.approx(1.79e-3, rel=0.01)  # pure water at 0 degC
    mu = S.seawater_viscosity(-1.9, 34.7)
    assert 1.8e-3 < mu < 2.2e-3
    sig = S.seawater_surface_tension(-1.9, 34.7)
    assert 0.074 < sig < 0.079


# --------------------------------------------------------------------- inverter


def test_isotonic_and_inverter():
    a = np.linspace(1e-3, 6e-3, 51)
    s = (a / 1e-3) ** 2 * 1e-6
    s[20:25] = s[20:25][::-1]  # a local non-monotonic dip
    inv = S.make_inverter(a, np.array([5.0, 10.0]), np.vstack([s, 2 * s]))
    assert len(inv.ambiguity[0]) == 1
    amb = inv.ambiguity[0][0]
    assert amb["a_lo_m"] <= a[20] and amb["a_hi_m"] >= a[24]
    # monotone part round-trips
    np.testing.assert_allclose(inv(s[:15], 5.0), a[:15], rtol=1e-9)
    np.testing.assert_allclose(inv(2 * s[30:], 10.0), a[30:], rtol=1e-9)
    # outside the table -> NaN
    out = inv(np.array([0.5 * s[0], 2 * s[-1], -1.0, np.nan]), 5.0)
    assert np.all(np.isnan(out))
    # speed
    x = np.exp(np.random.default_rng(1).uniform(np.log(1.5 * s[0]), np.log(1.4 * s[-1]), 1_000_000))
    t0 = time.perf_counter()
    r = inv(x, 7.5)
    assert time.perf_counter() - t0 < 1.0
    assert np.all(np.isfinite(r))
    assert np.all(np.diff(inv(np.sort(x[:1000]), 7.5)) >= 0)


def test_build_size_model_sphere(env):
    a = np.arange(0.5, 7.0001, 0.1) * 1e-3
    m = S.build_size_model(env, [3.0, 13.0], a, S.AspectRatioModel("sphere"))
    assert m.sigma_bs_m2.shape == (2, len(a)) and np.all(m.chi == 1.0)
    # band average of the sphere at 3 mm vs a direct average over 101 frequencies
    med = S.medium_at(env, 3.0)
    f = np.linspace(35e3, 45e3, 2001)
    direct = np.mean(S.sigma_bs_sphere(f, 2.0e-3, med))
    assert db(m.sigma_bs(2.0e-3, 3.0), direct) == pytest.approx(0.0, abs=0.01)
    back = m.radius(m.sigma_bs(np.array([1e-3, 2e-3, 3e-3]), 3.0), 3.0)
    np.testing.assert_allclose(back, [1e-3, 2e-3, 3e-3], rtol=1e-6)
    d = m.inverter.diagnostics
    assert set(d) >= {"resonance_effect_db", "poles", "convergence_db", "runtime_s"}


@pytest.mark.slow
def test_build_size_model_spheroid_chi_interpolation(env):
    """Spline interpolation over chi nodes vs a direct computation at the node midpoints."""
    a = np.arange(1.0, 6.0001, 0.25) * 1e-3
    model = S.AspectRatioModel("legendre", 1.8, a_ref_m=2.5e-3, depth_ref_m=13.0)
    m = S.build_size_model(env, [8.0], a, model, rise_speed_m_s=0.25, chi_step=0.25)
    med = S.medium_at(env, 8.0)
    for i in (2, 9, 17):
        direct = S.band_tilt_sigma_bs(a[i], med, float(m.chi[0, i]))
        assert abs(db(m.sigma_bs_m2[0, i], direct)) < 0.02
    assert max(m.inverter.diagnostics["convergence_db"]) < 0.01
