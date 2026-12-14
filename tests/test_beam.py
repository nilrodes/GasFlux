from types import SimpleNamespace

import numpy as np
import pytest

from gasflux import beam as bm
from gasflux.types import BeamParams

# ES38-18DK nominal values as written in this survey's EK80 files (38 kHz)
NOMINAL = BeamParams(18.0, 18.0, 0.0, 0.0, -12.5, 38000.0)
SKEW = BeamParams(16.0, 17.5, 0.3, -0.4, -13.0, 40000.0)


def test_on_axis_is_one():
    assert bm.two_way(NOMINAL, 0.0, 0.0) == 1.0
    assert bm.two_way(SKEW, 0.3, -0.4) == 1.0  # the axis sits at the offsets
    assert bm.compensation_db(SKEW, 0.3, -0.4) == 0.0
    assert bm.two_way(SKEW, 0.0, 0.0) < 1.0


def test_half_beamwidth_is_one_way_minus_3_db():
    for al, at in ((0.3 + 8.0, -0.4), (0.3 - 8.0, -0.4), (0.3, -0.4 + 8.75), (0.3, -0.4 - 8.75)):
        b2 = bm.two_way(SKEW, al, at)
        assert b2 == pytest.approx(0.25, rel=1e-5)
        assert np.sqrt(b2) == pytest.approx(0.5, rel=1e-5)  # one-way power
        assert bm.compensation_db(SKEW, al, at) == pytest.approx(6.0206)


def test_symmetry():
    a = np.linspace(-12.0, 12.0, 25)
    al, at = np.meshgrid(a, a)
    b = bm.two_way(NOMINAL, al, at)
    np.testing.assert_allclose(b, bm.two_way(NOMINAL, -al, at))
    np.testing.assert_allclose(b, bm.two_way(NOMINAL, al, -at))
    np.testing.assert_allclose(b, bm.two_way(NOMINAL, at, al))
    np.testing.assert_allclose(
        bm.two_way(SKEW, 0.3 + al, -0.4 + at), bm.two_way(SKEW, 0.3 - al, -0.4 - at)
    )


def test_polynomial_in_main_lobe_and_bounded_outside():
    rng = np.random.default_rng(1)
    al, at = rng.uniform(-21.0, 21.0, (2, 2000))  # |x| < 2.34
    x2, y2 = (al / 9.0) ** 2, (at / 9.0) ** 2
    np.testing.assert_allclose(
        bm.compensation_db(NOMINAL, al, at), 6.0206 * (x2 + y2 - 0.18 * x2 * y2), atol=1e-10
    )
    far_al, far_at = rng.uniform(-89.0, 89.0, (2, 5000))
    b = bm.two_way(NOMINAL, far_al, far_at)
    assert np.all((b >= 0) & (b <= 1))
    diagonal = np.linspace(0.0, 80.0, 800)
    assert np.all(np.diff(bm.compensation_db(NOMINAL, diagonal, diagonal)) > 0)


def test_matches_echopype_gain_compensation():
    ek = pytest.importorskip("echopype.calibrate.calibrate_ek")
    xr = pytest.importorskip("xarray")
    keys = {
        "angle_offset_alongship": SKEW.offset_al_deg,
        "angle_offset_athwartship": SKEW.offset_at_deg,
        "beamwidth_alongship": SKEW.beamwidth_al_deg,
        "beamwidth_athwartship": SKEW.beamwidth_at_deg,
    }
    fake = SimpleNamespace(cal_params={k: xr.DataArray([v]) for k, v in keys.items()})
    one_way_db = float(ek.CalibrateEK80._get_B_theta_phi_m(fake)[0])
    assert 2.0 * one_way_db == pytest.approx(bm.compensation_db(SKEW, 0.0, 0.0))


def test_frequency_scaling():
    assert bm.psi_db(NOMINAL) == -12.5
    assert bm.psi_db(NOMINAL, 40000.0) == pytest.approx(-12.5 + 20 * np.log10(38 / 40))
    assert bm.psi_db(NOMINAL, 40000.0) == pytest.approx(-12.95, abs=0.01)
    assert bm.psi_linear(NOMINAL) == pytest.approx(10 ** -1.25)
    bw_al, bw_at = bm.beamwidths(NOMINAL, 40000.0)
    assert bw_al == bw_at == pytest.approx(18.0 * 38 / 40)
    scaled = bm.beam_at(NOMINAL, 40000.0)
    assert scaled.f_ref_hz == 40000.0 and scaled.beamwidth_al_deg == pytest.approx(bw_al)
    assert bm.two_way(scaled, 5.0, 3.0) == pytest.approx(bm.two_way(NOMINAL, 5.0, 3.0, 40000.0))
    assert bm.two_way(NOMINAL, 5.0 * 38 / 40, 0.0, 40000.0) == pytest.approx(
        bm.two_way(NOMINAL, 5.0, 0.0)
    )
    f = np.array([35000.0, 40000.0, 45000.0])
    assert np.all(np.diff(bm.two_way(NOMINAL, 7.0, 0.0, f)) < 0)
    assert np.all(np.diff(bm.psi_db(NOMINAL, f)) < 0)


def test_psi_numeric():
    # the transducer value (-12.5 dB at 38 kHz for 18 deg) from an independent integral
    value = 10 * np.log10(bm.psi_numeric(NOMINAL))
    assert value == pytest.approx(-12.5, abs=0.15)
    # converged quadrature
    assert bm.psi_numeric(NOMINAL, n_theta=400, n_phi=720) == pytest.approx(
        bm.psi_numeric(NOMINAL), rel=1e-8
    )
    # solid angle scales as beamwidth squared
    shift = 10 * np.log10(bm.psi_numeric(NOMINAL, 45000.0)) - value
    assert shift == pytest.approx(20 * np.log10(38 / 45), abs=0.02)


def test_psi_numeric_narrow_gaussian_limit():
    # Along one axis the pattern is Gaussian; for a narrow beam without the cross term the
    # integral would be pi bw^2 / (8 ln 2). The cross term only adds to the wings, by a few %.
    narrow = BeamParams(2.0, 2.0, 0.0, 0.0, 0.0, 38000.0)
    gaussian = np.pi * np.radians(2.0) ** 2 / (8 * np.log(2))
    assert 1.0 < bm.psi_numeric(narrow) / gaussian < 1.05


def test_off_axis_angle_and_depth():
    assert bm.off_axis_angle_deg(5.0, 0.0) == pytest.approx(5.0)
    assert bm.off_axis_angle_deg(0.0, -7.0) == pytest.approx(7.0)
    both = bm.off_axis_angle_deg(3.0, 4.0)
    assert np.sin(np.radians(both)) ** 2 == pytest.approx(
        np.sin(np.radians(3.0)) ** 2 + np.sin(np.radians(4.0)) ** 2
    )
    assert both == pytest.approx(5.0, abs=0.01)
    assert bm.off_axis_angle_deg(0.3, -0.4, 0.3, -0.4) == 0.0
    assert bm.depth_from_range(10.0, 0.0, 0.0, 0.82) == pytest.approx(10.82)
    assert bm.depth_from_range(10.0, 60.0, 0.0, 0.82) == pytest.approx(5.82)
    out = bm.depth_from_range(np.array([5.0, 10.0]), np.zeros(2), np.zeros(2), 0.82)
    np.testing.assert_allclose(out, [5.82, 10.82])
