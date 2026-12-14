"""Calibration: sphere model, beam fit, compressed-pulse metrics (no raw data needed),
plus data tests on the EK-04 sphere recording (marked ``data``)."""
import numpy as np
import pytest

from gasflux import calibration as cal
from gasflux import io
from gasflux.types import BeamParams

# EK80 TargetReference "cryo-seep-cal" (calibration XML), computed by EK80 for its own
# environment c = 1491.49 m/s (T = 10 degC, S = 35): frequency [Hz] -> TS [dB], 0.01 dB rounding
EK80_REFERENCE = {35000.0: -41.49, 37502.0: -42.43, 38003.0: -42.41, 40005.0: -41.61,
                  42507.0: -40.20, 45000.0: -39.52}
RHO_10C_35PSU = 1026.95


def test_wc_sphere_matches_ek80_reference():
    f = np.array(list(EK80_REFERENCE))
    ts = cal.sphere_ts(f, 1491.49, RHO_10C_35PSU)
    assert np.max(np.abs(ts - np.array(list(EK80_REFERENCE.values())))) < 0.02


def test_wc_sphere_published_value_38khz():
    # 38.1 mm WC (6 % Co) at 38 kHz: -42.4 dB (Foote 1983; MacLennan 1981), c ~ 1490 m/s
    assert cal.sphere_ts(38000.0, 1490.0, 1026.0) == pytest.approx(-42.4, abs=0.05)


def test_sphere_series_converged():
    f = np.array([35e3, 40e3, 45e3])
    a = cal.sphere_ts(f, 1440.0, 1028.0)
    b = cal.sphere_ts(f, 1440.0, 1028.0, n_max=60)
    assert np.max(np.abs(a - b)) < 1e-6


def test_rigid_sphere_geometric_limit():
    # very stiff, very dense sphere at ka ~ 40-60: |f_inf|^2 averages to 1 (sigma_bs = a^2/4)
    a = 0.02
    f = np.linspace(40, 60, 400) * 1500.0 / (2 * np.pi * a)
    ff = cal.sphere_form_function(f, 1500.0, 1000.0, a_m=a, c_long=1e6, c_trans=6e5,
                                  rho_sphere=1e7)
    assert np.mean(np.abs(ff) ** 2) == pytest.approx(1.0, abs=0.05)


def test_in_situ_sound_speed_shifts_reference():
    # the reference curve depends on c: at 40 kHz the Arctic water (1440 m/s) value is
    # ~0.85 dB above the EK80 default (1491.49 m/s) value
    d = cal.sphere_ts(40000.0, 1440.0, 1028.0) - cal.sphere_ts(40000.0, 1491.49, 1026.95)
    assert 0.7 < d < 1.0


def test_psi_rule_matches_header():
    # header: 18 deg, EBA -12.5 dB at 38 kHz
    assert cal.psi_from_beamwidths(18.0, 18.0) == pytest.approx(-12.5, abs=0.05)


def test_compressed_metrics_flat_spectrum():
    f = np.arange(30000.0, 50000.0, 10.0)
    w = ((f >= 35000) & (f <= 45000)).astype(float)
    peak, eo = cal.compressed_metrics(f, w)
    assert eo == pytest.approx(1.0 / 10000.0, rel=0.01)  # tau_eff of a rectangular band
    # a target with constant amplitude response h0 has peak h0^2 and the same duration
    peak2, eo2 = cal.compressed_metrics(f, w, h=np.full(f.size, 0.1))
    assert peak2 / peak == pytest.approx(0.01, rel=1e-9)
    assert eo2 == pytest.approx(eo, rel=1e-9)


def test_fit_beam_recovers_parameters():
    rng = np.random.default_rng(3)
    al = rng.uniform(-8, 8, 3000)
    at = rng.uniform(-8, 8, 3000)
    true = (2 * 19.4, 16.8, 17.4, 0.15, 0.34)
    y = cal.beam_model_db(al, at, *true) + rng.normal(0, 0.2, al.size)
    keep = cal.beam_model_db(al, at, 0, *true[1:]) > -6
    fit = cal.fit_beam(y[keep], al[keep], at[keep])
    assert fit["gain_db"] == pytest.approx(19.4, abs=0.02)
    assert fit["bw_al"] == pytest.approx(16.8, abs=0.2)
    assert fit["bw_at"] == pytest.approx(17.4, abs=0.2)
    assert fit["off_al"] == pytest.approx(0.15, abs=0.05)
    assert fit["off_at"] == pytest.approx(0.34, abs=0.05)


def test_system_calibration_json_roundtrip():
    c = io.SystemCalibration(
        gain_db=19.4, beam=BeamParams(16.8, 17.4, 0.15, 0.34, -12.97, 40000.0),
        freq_hz=np.array([35e3, 45e3]), gain_f_db=np.array([18.6, 21.0]),
        beamwidth_al_f_deg=np.array([19.2, 14.9]), beamwidth_at_f_deg=np.array([19.9, 15.5]),
        sv_correction_db=0.19,
    )
    d = io.SystemCalibration.from_json(c.to_json())
    assert d.key() == c.key()
    assert d.gain_at(40000.0) == pytest.approx(19.8)
    assert c.k_energy == pytest.approx(10 ** (-0.019))


# ---------------------------------------------------------------------------- data tests


def _have_data():
    try:
        from gasflux.paths import data_root, load_stations

        return (data_root() / load_stations()["defaults"]["calibration_xml"]).exists()
    except Exception:
        return False


data = pytest.mark.skipif(not _have_data(), reason="Zenodo data not available")


@pytest.mark.data
@data
def test_xml_sphere_and_settings():
    x = cal.parse_calibration_xml()
    assert x.sphere["diameter_m"] == pytest.approx(0.0381)
    assert x.sphere["density"] == pytest.approx(14950.0)
    assert (x.sphere["c_long"], x.sphere["c_trans"]) == (6853.0, 4171.0)
    assert x.environment["SoundVelocity"] == pytest.approx(1491.49)  # EK80 default, not CTD
    assert x.transceiver["transmit_power_w"] == 450.0
    assert len(x.hits["range_m"]) == 5000
    ts = cal.sphere_ts(x.ref_freq_hz, 1491.49, RHO_10C_35PSU)
    assert np.max(np.abs(ts - x.ref_ts_db)) < 0.02


@pytest.mark.data
@data
def test_calibration_gate_g3():
    c = cal.load_calibration()
    rep = cal.load_report()
    assert rep["g3_pass"]
    for v in rep["g3"].values():
        assert abs(v["td_median_dev_db"]) <= 0.2
        assert v["band_max_abs_dev_db"] <= 0.2
    assert 19.2 < c.gain_db < 19.6
    assert 16.0 < c.beam.beamwidth_al_deg < 18.0 and 16.0 < c.beam.beamwidth_at_deg < 18.5
    assert abs(c.beam.psi_db - (-12.95)) < 0.2
