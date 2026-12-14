"""EK80 I/O: replica, pulse compression, range convention, power, Sv/TS consistency, angles.

Pure tests use a synthetic WBT-like receiver (complex band-pass filters and the same
decimation 32 x 3 as the survey files). Tests marked ``data`` need the Zenodo raw files.
"""
import numpy as np
import pytest
from scipy import signal

from gasflux import io

FS = 1.5e6


def _tx(pulse=0.000512):
    n = np.arange(159)
    wbt = signal.firwin(159, 7000.0, fs=FS) * np.exp(2j * np.pi * 40000.0 * (n - 79) / FS)
    fs1 = FS / 32
    m = np.arange(57)
    shift = np.mod(40000.0 + fs1 / 2, fs1) - fs1 / 2
    pcf = signal.firwin(57, 5600.0, fs=fs1) * np.exp(2j * np.pi * shift * (m - 28) / fs1)
    return io.TxInfo(
        fs_hz=FS, pulse_length_s=pulse, slope=0.223214, f_start_hz=35000.0, f_stop_hz=45000.0,
        sample_interval_s=64e-6, f_nominal_hz=38000.0, z_er_ohm=10800.0, wbt_fil=wbt,
        wbt_decifac=32, pc_fil=pcf, pc_decifac=3, angle_sens_al=10.0, angle_sens_at=10.0,
        beam_type=17,
    )


def _echo(tx, delay_full, n_dec=200, amp=1.0):
    """Received decimated signal of a point echo starting ``delay_full`` full-rate samples
    after transmission (same filter path as the replica)."""
    from echopype.calibrate.ek80_complex import filter_decimate_chirp, tapered_chirp

    y, _ = tapered_chirp(FS, np.array([tx.pulse_length_s], np.float32), np.array([tx.slope]),
                         np.array([tx.f_start_hz]), np.array([tx.f_stop_hz]))
    z = np.zeros(n_dec * 96)
    z[delay_full : delay_full + len(y)] = amp * y
    coeff = dict(wbt_fil=tx.wbt_fil, wbt_decifac=32, pc_fil=tx.pc_fil, pc_decifac=3)
    x, _ = filter_decimate_chirp(coeff, z, FS)
    return x[:n_dec]


def test_replica_length_float32_pulse():
    from echopype.calibrate.ek80_complex import tapered_chirp

    stored = float(np.float32(0.000512))  # 0.0005119999987 as read into float64
    y64, _ = tapered_chirp(FS, np.array([stored]), np.array([0.223214]), np.array([35e3]),
                           np.array([45e3]))
    y32, _ = tapered_chirp(FS, np.array([stored], np.float32), np.array([0.223214]),
                           np.array([35e3]), np.array([45e3]))
    assert (len(y64), len(y32)) == (767, 768)  # the float64 trap
    ytx_a, fs_dec = io.transmit_replica(_tx(pulse=stored))
    ytx_b, _ = io.transmit_replica(_tx(pulse=0.000512))
    assert fs_dec == pytest.approx(15625.0)
    np.testing.assert_allclose(ytx_a, ytx_b)


def test_compressed_peak_marks_echo_start_and_interpolation():
    tx = _tx()
    ytx, fs_dec = io.transmit_replica(tx)
    for frac in (0, 24, 48, 72):
        x = _echo(tx, 96 * 50 + frac)
        pc = io.pulse_compress(x[None, :, None], ytx)[0, :, 0]
        i = int(np.argmax(np.abs(pc)))
        p, pos = io.interpolated_peak(pc, i, fs_dec)
        assert pos == pytest.approx(50 + frac / 96, abs=0.03)  # range = start of the echo
        assert 10 * np.log10(p) == pytest.approx(0.0, abs=0.02)  # normalised peak = 1
    # without interpolation the half-sample case loses several tenths of a dB
    x = _echo(tx, 96 * 50 + 48)
    pc = io.pulse_compress(x[None, :, None], ytx)[0, :, 0]
    assert 10 * np.log10(np.max(np.abs(pc)) ** 2) < -0.3


def test_baseband_frequency_mapping():
    fs = 15625.0
    assert io.baseband_to_true_frequency(3750.0, fs) == pytest.approx(35000.0)
    assert io.baseband_to_true_frequency(-1875.0, fs) == pytest.approx(45000.0)
    assert io.baseband_to_true_frequency(-6875.0, fs) == pytest.approx(40000.0)
    assert io.band_shift_hz(fs) == pytest.approx(-6875.0)


def test_target_spectrum_point_target_is_flat():
    tx = _tx()
    ytx, fs_dec = io.transmit_replica(tx)
    x = _echo(tx, 96 * 60 + 30, amp=0.5)
    y = io.pulse_compress(x[None, :, None], ytx)[0, :, 0]
    i = int(np.argmax(np.abs(y)))
    _, pos = io.interpolated_peak(y, i, fs_dec)
    f, spec = io.target_spectrum(y, i, ytx, fs_dec, frac=pos - i)
    band = (f >= 36000) & (f <= 44000)
    lev = 20 * np.log10(np.abs(spec[band]))
    assert np.max(np.abs(lev - 20 * np.log10(0.5))) < 0.1


def test_sv_integral_of_point_target_equals_sigma():
    """Sum of s_v * Psi * r^2 * dr over a point target's echo = sigma_bs (TS on the peak)."""
    tx = _tx()
    ytx, fs_dec = io.transmit_replica(tx)
    tau = io.tau_effective(ytx, fs_dec)
    c, alpha, ptx, g, psi = 1440.0, 0.0, 450.0, 19.4, -12.97
    x = _echo(tx, 96 * 150 + 40, n_dec=260, amp=1e-3)
    pc = io.pulse_compress(x[None, :, None], ytx)[0]
    pc = np.repeat(pc, 3, axis=1)  # three identical sectors
    p = io.power_from_pc(pc, tx.z_er_ohm)
    r = io.range_axis(len(p), tx.sample_interval_s, c)
    i = int(np.argmax(p))
    pk, pos = io.interpolated_peak(pc[:, 0], i, fs_dec)
    p_pk = 3 * pk / 8 * ((tx.z_er_ohm + 75) / tx.z_er_ohm) ** 2 / 75
    r_pk = pos * tx.sample_interval_s * c / 2
    sigma = 10 ** (io.ts_from_power(p_pk, r_pk, c, alpha, ptx, g) / 10)
    sv = io.sv_from_power(p[1:], r[1:], c, alpha, ptx, g, psi, tau)
    integral = np.sum(10 ** (sv / 10) * 10 ** (psi / 10) * r[1:] ** 2) * (r[1] - r[0])
    assert integral / sigma == pytest.approx(1.0, rel=0.01)


def test_power_formula():
    pc = np.full((1, 1, 3), 2.0 + 0j)
    p = io.power_from_pc(pc, 10800.0, 75.0)
    assert p[0, 0] == pytest.approx(3 * 4.0 / 8 * ((10875 / 10800) ** 2) / 75)


def test_angles_from_sector_phases():
    tx = _tx()
    # electrical phases: fore - star = a, fore - port = b
    a, b = np.radians(20.0), np.radians(-5.0)
    pc = np.array([[[np.exp(-1j * a), np.exp(-1j * b), 1.0 + 0j]]])
    e_al, e_at = io.electrical_angles(pc)
    assert e_al[0, 0] == pytest.approx((20.0 - 5.0) / np.sqrt(3))
    assert e_at[0, 0] == pytest.approx(-25.0)
    al, at = io.mechanical_angles(pc, tx, 40000.0)
    assert al[0, 0] == pytest.approx(e_al[0, 0] / (10.0 * 40 / 38))
    assert at[0, 0] == pytest.approx(-25.0 / (10.0 * 40 / 38))


def test_tvg_range_convention_effect():
    # echopype subtracts c*tau/4 from the TVG range; size of that bias for TS
    c, tau = 1440.0, 0.000512
    d = c * tau / 4
    eff = {r: 40 * np.log10(r / (r - d)) for r in (3.0, 8.0, 13.0)}
    assert eff[3.0] == pytest.approx(1.10, abs=0.01)
    assert eff[8.0] == pytest.approx(0.405, abs=0.005)
    assert eff[13.0] == pytest.approx(0.248, abs=0.005)


# ---------------------------------------------------------------------------- data tests


def _have_data():
    try:
        return len(io.station_files("EK-02")) > 0
    except Exception:
        return False


data = pytest.mark.skipif(not _have_data(), reason="Zenodo data not available")


@pytest.mark.data
@data
def test_matches_echopype_on_raw_file():
    import xarray as xr
    import echopype as ep

    path = [p for p in io.station_files("EK-02") if p.name.endswith("T102513.raw")][0]
    rf = io.RawFile(path)
    ch = rf.ed["Sonar/Beam_group1"]["channel"]
    c, a = 1438.0, 0.0105
    env = {"sound_speed": xr.DataArray([c], coords={"channel": ch}),
           "sound_absorption": xr.DataArray([a], coords={"channel": ch})}
    ts_ep = ep.calibrate.compute_TS(rf.ed, waveform_mode="BB", encode_mode="complex",
                                    env_params=env)["TS"].isel(channel=0).values[:10, :300]
    pc = rf.compressed(slice(0, 10), 300)
    p = io.power_from_pc(pc, rf.tx.z_er_ohm)
    r = io.range_axis(300, rf.tx.sample_interval_s, c) - c * rf.tx.pulse_length_s / 4
    ts = io.ts_from_power(p, np.where(r > 0, r, np.nan), c, a, rf.tx_power[:10, None], 16.0)
    strong = p > np.percentile(p, 90)
    assert np.nanmax(np.abs(ts_ep - ts)[strong]) < 0.005


@pytest.mark.data
@data
def test_transmit_power_per_file():
    rows = {r["file"][-11:-4]: r["power_w"] for r in io.transmit_power_table("EK-02")}
    assert rows["T102513"] == [225.0]
    assert rows["T102537"] == [45.0] and rows["T103246"] == [45.0]
    assert all(v == [450.0] for k, v in rows.items()
               if k not in ("T102513", "T102537", "T103246"))


@pytest.mark.data
@data
def test_sphere_ts_spectrum_via_ts_spectra():
    """A sphere echo in the EK-04 station data is reproduced by ts_spectra()."""
    from gasflux import calibration as cal

    files = io.station_files("EK-04")
    offset = 0
    for p in files:
        if p.name == cal.CAL_FILE:
            break
        offset += io.open_raw(p)["Sonar/Beam_group1"].sizes["ping_time"]
    env = io.station_environment("EK-04")
    out = io.ts_spectra("EK-04", [(offset + 5900, 7.18), (offset + 6000, 7.18)])
    rho = float(env.at("density", 8.0))
    th = cal.sphere_ts(out.freq_hz, out.meta["sound_speed"], rho)
    band = (out.freq_hz > 36500) & (out.freq_hz < 44000)
    dev = np.median(out.ts_f_db[:, band] - th[band], axis=1)
    assert np.all(np.abs(dev) < 0.3)
    assert np.all(np.abs(out.range_m - 7.18) < 0.1)
