import warnings

import numpy as np
import pytest

from gasflux import environment as env_mod
from gasflux.constants import G, P_ATM
from gasflux.paths import data_root
from gasflux.types import Environment

HEADER = (
    "Date/Time,Depth,Pressure,Temperature,Conductivity,Salinity,Sound Velocity,"
    "Density,Chlorophyll A\n"
    " ,m,dBar,DegC,mS/cm,PSU,Ms-1,kg/M3,ug/l\n"
)


def write_cast(path, samples):
    """samples: (depth, temperature, salinity); the other columns are plausible fillers."""
    rows = [
        f"2026/03/18 11:35:{i:02d}.000,{z:.3f},{1.01 * z:.3f},{t:.3f},27.0,{s:.3f},"
        f"{env_mod.mackenzie(t, s, z) + 0.17:.3f},1027.8,0.06"
        for i, (z, t, s) in enumerate(samples)
    ]
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return path


GOOD = [
    (-0.1, -5.0, 0.0),  # in air
    (0.5, -1.88, 34.60),
    (1.0, -1.89, 34.65),
    (2.0, -1.89, 30.90),  # spike
    (4.0, -1.90, 34.70),
    (3.9, -1.90, 34.70),  # not monotonic
    (8.0, -1.90, 34.72),
    (12.0, -1.91, 34.75),
    (12.1, -1.91, 20.00),  # bottom contact
    (6.0, -1.90, 34.72),  # upcast
]
ICED = [(z, -1.90, s) for z, s in [(0.5, 16.2), (3.0, 16.8), (8.0, 17.4), (15.0, 17.7)]]


# ------------------------------------------------------------- published check values


def test_mackenzie_check_values():
    # Mackenzie (1981), doi:10.1121/1.386920: customary check value T=25, S=35, D=1000 m
    assert env_mod.mackenzie(25.0, 35.0, 1000.0) == pytest.approx(1550.744, abs=5e-4)
    # MathWorks documentation of underwaterSoundSpeed (Mackenzie): 11 degC, 35, 1000 m
    assert env_mod.mackenzie(11.0, 35.0, 1000.0) == pytest.approx(1509.8, abs=0.05)


def test_mackenzie_range():
    assert env_mod.mackenzie_in_range(-1.9, 34.7, 15.0)
    assert not env_mod.mackenzie_in_range(-1.9, 17.0, 15.0)
    np.testing.assert_array_equal(
        env_mod.mackenzie_in_range(np.array([-2.5, 0.0]), 35.0, 10.0), [False, True]
    )


def test_francois_garrison_matches_ek80_software():
    # Value written by the Simrad EK80 software into this survey's files: the raw
    # <Environment> datagram (Temperature 10, Salinity 35, Depth 100, Acidity 8,
    # SoundSpeed 1491.4925468618) and CalibrationDataFile-D20260318-T143745.xml
    # (AbsorptionCoefficient 0.010842 dB/m). The frequency is the band centre, 40 kHz.
    alpha = env_mod.francois_garrison(40000.0, 10.0, 35.0, 100.0, 1491.4925468618, pH=8.0)
    assert alpha == pytest.approx(0.010842, abs=5e-7)


def test_francois_garrison_matches_echopype():
    # independent implementation of the same 1982 equations (not a published table)
    uwa = pytest.importorskip("echopype.utils.uwa")
    for f in (12e3, 35e3, 45e3, 200e3):
        for t, s, d in ((-1.9, 34.7, 10.0), (5.0, 33.0, 200.0), (15.0, 35.0, 1000.0)):
            other = uwa.calc_absorption(
                f, temperature=t, salinity=s, pressure=d, pH=8.0, sound_speed=1470.0,
                formula_source="FG",
            )
            mine = env_mod.francois_garrison(f, t, s, d, 1470.0, pH=8.0)
            assert mine == pytest.approx(float(other), rel=1e-10)


def test_francois_garrison_behaviour():
    f = np.linspace(35e3, 45e3, 11)
    alpha = env_mod.francois_garrison(f, -1.9, 34.7, 10.0, 1440.0)
    assert np.all(np.diff(alpha) > 0)
    low, high = (env_mod.francois_garrison(40e3, -1.9, 34.7, 10.0, 1440.0, pH=p)
                 for p in (7.8, 8.2))
    assert 0 < (high - low) / low < 0.01  # pH hardly matters at 40 kHz
    t = np.array([19.999, 20.001])  # the two pure-water polynomials join at 20 degC
    pair = env_mod.francois_garrison(500e3, t, 35.0, 0.0, 1520.0)
    assert pair[1] == pytest.approx(pair[0], rel=1e-3)


def test_eos80_check_values():
    # UNESCO Tech. Pap. Mar. Sci. 44 (1983), check values (temperatures there are IPTS-68)
    t90 = lambda t68: t68 / 1.00024  # noqa: E731
    assert env_mod.density_eos80(0.0, t90(5.0), 0.0) == pytest.approx(999.96675, abs=1e-5)
    assert env_mod.density_eos80(35.0, t90(5.0), 0.0) == pytest.approx(1027.67547, abs=1e-5)
    assert env_mod.density_eos80(35.0, t90(25.0), 1e4) == pytest.approx(1062.53817, abs=1e-5)


def test_freezing_point_check_value():
    # UNESCO Tech. Pap. Mar. Sci. 44 (1983): S=40, p=500 dbar
    assert env_mod.freezing_point(40.0, 500.0) == pytest.approx(-2.588567, abs=1e-6)


def test_hydrostatic_pressure():
    z = np.linspace(0.0, 20.0, 201)
    p, rho = env_mod.hydrostatic_pressure(z, np.full_like(z, -1.9), np.full_like(z, 34.7))
    assert p[0] == P_ATM
    assert np.all(np.diff(p) > 0) and np.all(np.diff(rho) > 0)
    mean_rho = 0.5 * (rho[0] + rho[-1])
    assert p[-1] - P_ATM == pytest.approx(mean_rho * G * 20.0, rel=1e-6)
    with pytest.raises(ValueError):
        env_mod.hydrostatic_pressure(z + 1.0, z, z)


# ----------------------------------------------------------------------- synthetic CSV


def test_load_and_qc(tmp_path):
    folder = tmp_path / "CTD-99"
    folder.mkdir()
    write_cast(folder / "x_thinned.csv", GOOD)
    raw = env_mod.load_ctd(folder)  # a directory is accepted
    assert len(raw) == len(GOOD)
    assert raw.attrs["units"]["Depth"] == "m"
    cast = env_mod.qc_ctd(raw)
    np.testing.assert_allclose(cast["Depth"], [0.5, 1.0, 4.0, 8.0, 12.0])
    assert cast.attrs["n_not_in_water"] == 1
    assert cast.attrs["n_spike"] == 2
    assert not cast.attrs["salinity_suspect"]
    comparison = env_mod.compare_sound_speed(cast)
    assert comparison["mean_diff_m_s"] == pytest.approx(-0.17, abs=1e-3)
    assert comparison["fraction_in_valid_range"] == 1.0


def test_build_environment(tmp_path):
    path = write_cast(tmp_path / "a_thinned.csv", GOOD)
    with warnings.catch_warnings():
        warnings.simplefilter("error", env_mod.SuspectSalinityWarning)
        e = env_mod.build_environment(path, f_ref_hz=40000.0, extend_m=3.0)
    assert isinstance(e, Environment)
    assert e.depth_m[0] == 0.0 and e.depth_m[-1] == pytest.approx(15.0)
    assert np.all(np.diff(e.depth_m) > 0)
    for name in ("temperature_c", "salinity_psu", "sound_speed", "density", "pressure_pa",
                 "absorption_db_m"):
        assert getattr(e, name).shape == e.depth_m.shape
        assert np.all(np.isfinite(getattr(e, name)))
    assert e.at("temperature_c", 6.0) == pytest.approx(-1.90)
    assert e.at("salinity_psu", 14.0) == pytest.approx(34.75)  # held below the cast
    np.testing.assert_allclose(
        e.sound_speed, env_mod.mackenzie(e.temperature_c, e.salinity_psu, e.depth_m)
    )
    np.testing.assert_allclose(
        e.absorption_db_m,
        env_mod.francois_garrison(
            40000.0, e.temperature_c, e.salinity_psu, e.depth_m, e.sound_speed
        ),
    )
    assert e.pressure_pa[0] == P_ATM
    assert e.at("pressure_pa", 10.0) == pytest.approx(P_ATM + 1027.9 * G * 10.0, rel=1e-4)
    assert e.f_ref_hz == 40000.0
    assert env_mod.absorption_at(e, 40000.0, 5.0) == pytest.approx(
        float(e.at("absorption_db_m", 5.0)), rel=1e-6
    )


def test_suspect_salinity_and_substitution(tmp_path):
    iced = write_cast(tmp_path / "iced_thinned.csv", ICED)
    good = write_cast(tmp_path / "good_thinned.csv", GOOD)
    with pytest.warns(env_mod.SuspectSalinityWarning):
        e = env_mod.build_environment(iced)
    assert "SUSPECT" in e.source
    assert e.at("salinity_psu", 8.0) == pytest.approx(17.4)  # not silently replaced
    fixed = env_mod.build_environment(iced, salinity_from=good)
    assert "SUBSTITUTED" in fixed.source
    assert fixed.at("salinity_psu", 8.0) == pytest.approx(34.72)
    assert fixed.at("sound_speed", 8.0) > e.at("sound_speed", 8.0) + 20.0
    with pytest.raises(ValueError):
        env_mod.build_environment(good, salinity_from=iced)


def test_path_means():
    z = np.array([0.0, 10.0, 10.000001, 20.0])
    c = np.array([1400.0, 1400.0, 1500.0, 1500.0])
    alpha = np.array([0.008, 0.008, 0.012, 0.012])
    e = Environment(z, z, z, c, z, z, alpha, 40000.0)
    c_h, a = env_mod.path_means(e, 0.0, 20.0)
    assert c_h == pytest.approx(20.0 / (10.0 / 1400.0 + 10.0 / 1500.0), abs=0.05)
    assert a == pytest.approx(0.010, abs=2e-5)
    assert env_mod.path_means(e, 20.0, 0.0) == (c_h, a)
    assert env_mod.path_means(e, 5.0, 5.0) == (1400.0, 0.008)


# ------------------------------------------------------------------------- survey data


def _survey_cast(number):
    try:
        folder = data_root() / "CTD" / "CTD" / f"CTD-{number:02d}"
    except FileNotFoundError:
        pytest.skip("DATA_ROOT not configured")
    if not folder.is_dir():
        pytest.skip(f"{folder} not present")
    return folder


@pytest.mark.data
@pytest.mark.parametrize("number", [5, 6, 8])
def test_survey_casts(number):
    folder = _survey_cast(number)
    with warnings.catch_warnings():
        warnings.simplefilter("error", env_mod.SuspectSalinityWarning)
        e = env_mod.build_environment(folder)
    cast = env_mod.qc_ctd(env_mod.load_ctd(folder))
    assert 34.3 < cast["Salinity"].min() and cast["Salinity"].max() < 35.0
    assert -2.0 < cast["Temperature"].min() and cast["Temperature"].max() < -1.8
    assert env_mod.compare_sound_speed(cast)["max_abs_diff_m_s"] < 0.3
    assert 1439.0 < e.at("sound_speed", 10.0) < 1441.0
    assert 0.0105 < e.at("absorption_db_m", 10.0) < 0.0110
    # own EOS-80 density against the CTD column
    own = env_mod.density_eos80(cast["Salinity"], cast["Temperature"], cast["Pressure"])
    np.testing.assert_allclose(own, cast["Density"], atol=0.01)


@pytest.mark.data
def test_survey_cast_07_is_flagged():
    folder = _survey_cast(7)
    with pytest.warns(env_mod.SuspectSalinityWarning):
        env_mod.build_environment(folder)
    e = env_mod.build_environment(folder, salinity_from=_survey_cast(8))
    assert 34.6 < e.at("salinity_psu", 10.0) < 34.8
