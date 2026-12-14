"""Single-target detector and per-layer size statistics (work package 2.3): unit tests.

Synthetic only (gasflux.synthetic.render_echogram); station-like sampling (64 us, taper 0.2232).
"""
import numpy as np
import pytest

from gasflux import beam
from gasflux import scattering as S
from gasflux import synthetic as syn
from gasflux import targets as T
from gasflux.types import LayerGrid, SizeModel, TargetSet

CFG = syn.SonarConfig(sample_interval_s=6.4e-5, taper_slope=0.2232, absorption_db_m=0.0098)
ST = T.DetectionSettings(ts_threshold_db=-75.0, taper_slope=0.2232)


def render(ranges, al=None, at=None, sigma=1e-6, cfg=CFG, ping=None, n_ping=None, seed=0):
    ranges = np.atleast_1d(np.asarray(ranges, float))
    n = ranges.size
    ping = np.arange(n) if ping is None else np.asarray(ping)
    n_ping = n_ping or int(ping.max()) + 1
    al = np.zeros(n) if al is None else np.broadcast_to(al, n)
    at = np.zeros(n) if at is None else np.broadcast_to(at, n)
    return syn.render_echogram(cfg, n_ping, ping, ranges, al, at, np.broadcast_to(sigma, n),
                               max_range_m=13.0, seed=seed)


def simple_model():
    """sigma = a^2/4 (no depth dependence) with the scattering inverter."""
    a = np.geomspace(0.2e-3, 12e-3, 200)
    z = np.array([0.0, 20.0])
    sig = np.vstack([0.25 * a**2] * 2)
    return SizeModel(a, z, sig, np.ones_like(sig), "a^2/4", S.make_inverter(a, z, sig))


def test_pulse_model_nominal_length_and_peak_correction():
    pm = T.PulseModel.build(35e3, 45e3, 0.512e-3, 1440.0, CFG.dr, 0.2232)
    # -6 dB width of a 10 kHz compressed chirp: ~1.2 c/(2B) = 8.6 cm .. 12 cm with taper
    assert 0.08 < pm.nominal_length_m < 0.14
    assert pm.length_sd_m / pm.nominal_length_m < 0.02
    # the raw 3-point parabola misses the peak by up to ~0.2 dB at 64 us
    assert 0.1 < pm.corr_table_db.max() < 0.4


def test_isolated_point_targets_ts_range_and_echo_length():
    rng = np.random.default_rng(1)
    r = rng.uniform(4.0, 11.0, 150)
    eg = render(r)
    raw_loss = np.max(eg.ts_db, axis=1) + 60.0
    assert raw_loss.min() < -0.5  # sample TS scallops (up to ~1 dB below the peak)
    c = T.find_candidates(eg, ST)
    m = c.ts_uncomp_db > -65
    assert m.sum() == r.size
    np.testing.assert_allclose(c.ts_uncomp_db[m], -60.0, atol=0.05)
    np.testing.assert_allclose(np.sort(c.range_m[m]), np.sort(r), atol=0.01)
    np.testing.assert_allclose(c.echo_length_ratio[m], 1.0, atol=0.03)
    assert c.accepted[m].all()


def test_off_axis_compensation_and_limit():
    eg = render([6.0, 6.0, 6.0], al=np.array([0.0, 5.0, 9.0]), sigma=1e-6)
    t = T.detect_targets(eg, ST)
    c = T.find_candidates(eg, ST)
    exp = beam.compensation_db(eg.beam, [0.0, 5.0, 9.0], 0.0)
    np.testing.assert_allclose(c.compensation_db, exp, atol=0.1)
    np.testing.assert_allclose(c.ts_uncomp_db + c.compensation_db, -60.0, atol=0.15)
    # 9 deg off an 18 deg beam is 6 dB of compensation: rejected
    assert c.ok_comp.tolist() == [True, True, False]
    assert len(t) == 2
    np.testing.assert_allclose(t.ts_db, -60.0, atol=0.15)


def test_merged_pairs_are_long_and_close_pairs_inflate():
    # equal pair 0.20 m apart: two separated echoes, both accepted
    # equal pair 0.13 m apart: one long echo, rejected
    # equal pair 0.036 m (two wavelengths/2) apart, in phase: unresolvable, passes the echo-length test (the overlap bias)
    eg = render([6.0, 6.20, 7.0, 7.13, 8.0, 8.036], ping=[0, 0, 1, 1, 2, 2], sigma=1e-6)
    c = T.find_candidates(eg, ST)
    big = c.ts_uncomp_db > -70
    p0 = big & (c.ping_index == 0)
    assert p0.sum() == 2 and c.ok_length[p0].all()
    p1 = big & (c.ping_index == 1)
    assert (~c.ok_length[p1]).any() and c.long_echo[p1].any()
    p2 = big & (c.ping_index == 2)
    assert p2.sum() == 1 and c.ok_length[p2].all()
    assert c.ts_uncomp_db[p2][0] > -60.0 + 3.0  # merged echo reads as one larger target


def test_angle_stability_rejects_noisy_angles():
    eg = render([6.0, 7.0], ping=[0, 1], sigma=1e-6)
    i = np.argmin(np.abs(eg.range_m - 7.0))
    eg.theta_al_deg[1, i - 1:i + 2] = [-2.0, 0.0, 2.0]
    c = T.find_candidates(eg, ST)
    big = c.ts_uncomp_db > -70
    assert c.ok_angle[big & (c.ping_index == 0)].all()
    assert not c.ok_angle[big & (c.ping_index == 1)].any()


def test_isolation_option_rejects_close_neighbours():
    eg = render([6.0, 6.18], ping=[0, 0], sigma=1e-6)
    st = T.DetectionSettings(ts_threshold_db=-75.0, taper_slope=0.2232, min_separation_ratio=2.0)
    c = T.find_candidates(eg, st)
    big = c.ts_uncomp_db > -70
    assert big.sum() == 2 and not c.ok_isolated[big].any()


def test_stream_angle_compensation():
    from gasflux.types import StreamAxis

    eg = render([6.0], al=np.array([4.0]), sigma=1e-6)
    layers = LayerGrid(np.array([5.5, 6.5]))
    axis = StreamAxis(layers, np.full((1, 1), 4.0), np.zeros((1, 1)), np.ones((1, 1), int),
                      np.ones((1, 1), bool))
    st = T.DetectionSettings(ts_threshold_db=-75.0, taper_slope=0.2232, angle_source="stream")
    c = T.find_candidates(eg, st, axis=axis)
    big = c.ts_uncomp_db > -70
    np.testing.assert_allclose(c.compensation_db[big], beam.compensation_db(eg.beam, 4.0, 0.0), atol=1e-9)


def test_noise_estimate_matches_synthetic_noise():
    cfg = syn.SonarConfig(sample_interval_s=6.4e-5, taper_slope=0.2232, noise_sv_db=-99.0)
    eg = syn.render_echogram(cfg, 300, np.array([0]), np.array([6.0]), np.zeros(1), np.zeros(1),
                             np.array([1e-6]), max_range_m=13.0, seed=2)
    nts = T.noise_ts_db(eg)
    r = eg.range_m
    lin = 10 ** ((eg.ts_db[1:, (r > 3) & (r < 12)]) / 10)
    true_mean = 10 * np.log10(np.mean(lin / r[(r > 3) & (r < 12)] ** 4))
    est = np.median(nts[(r > 3) & (r < 12)] - 40 * np.log10(r[(r > 3) & (r < 12)])
                    - 2 * eg.absorption_db_m * r[(r > 3) & (r < 12)])
    assert abs(est - (true_mean - 0.0)) < 1.0


def test_render_line_matches_synthetic_renderer():
    rng = np.random.default_rng(0)
    n = 100
    r1 = rng.uniform(5, 6, n)
    rr = np.r_[r1, r1 + rng.uniform(0, 0.15, n)]
    ping = np.r_[np.arange(n), np.arange(n)]
    sg = np.r_[np.full(n, 1e-6), np.full(n, 5e-7)]
    cfg = syn.SonarConfig(sample_interval_s=6.4e-5, taper_slope=0.2232, absorption_db_m=0.0)
    eg = syn.render_echogram(cfg, n, ping, rr, np.zeros(2 * n), np.zeros(2 * n), sg, max_range_m=7.0)
    pm = T.PulseModel.for_echogram(eg, 0.2232)
    ts = T.render_line(pm, rr, ping, sg, n, eg.range_m[0], eg.range_m.size)
    j = np.searchsorted(eg.range_m, r1)
    pk_a = np.array([eg.ts_db[i, j[i] - 2:j[i] + 4].max() for i in range(n)])
    pk_b = np.array([ts[i, j[i] - 2:j[i] + 4].max() for i in range(n)])
    assert np.ptp(pk_a) > 6  # interference is present...
    np.testing.assert_allclose(pk_b, pk_a, atol=0.2)  # ...and reproduced


def test_ts_f_roughness():
    f = np.linspace(35e3, 45e3, 81)
    smooth = -55 + 0.5 * ((f - 40e3) / 5e3) ** 2
    # two scatterers 0.15 m apart, amplitude ratio 0.5: ripple 9.5 dB p-p
    k = 2 * np.pi * f / 1440.0
    pair = 10 * np.log10(np.abs(1 + 0.5 * np.exp(2j * k * 0.15)) ** 2) - 55
    rough = T.ts_f_roughness_db(f, np.vstack([smooth, pair]))
    assert rough[0] < 0.01 and rough[1] > 6
    assert T.smooth_spectrum(f, np.vstack([smooth, pair])).tolist() == [True, False]


def make_targets(radii, ranges, model, ping=None, comp=0.0):
    sig = model.sigma_bs(radii, 5.0)
    ts = 10 * np.log10(sig)
    n = len(radii)
    z = np.zeros(n)
    return TargetSet("T", np.arange(n) if ping is None else ping, np.asarray(ranges, float),
                     np.asarray(ranges, float) + 1, ts - comp, z, z, np.full(n, comp), ts,
                     np.ones(n), z)


def test_layer_size_stats_exact_means():
    m = simple_model()
    rng = np.random.default_rng(3)
    a = rng.uniform(1e-3, 5e-3, 400)
    r = rng.uniform(3.0, 4.0, 400)
    layers = LayerGrid(np.array([3.0, 3.5, 4.0]))
    st = T.layer_size_stats(make_targets(a, r, m), layers, m, 1.0)
    for k, (lo, hi) in enumerate([(3.0, 3.5), (3.5, 4.0)]):
        s = (r >= lo) & (r < hi)
        assert st.n_targets[k] == s.sum()
        np.testing.assert_allclose(st.mean_volume_m3[k], np.mean(4 / 3 * np.pi * a[s] ** 3), rtol=1e-3)
        np.testing.assert_allclose(st.mean_sigma_bs_m2[k], np.mean(0.25 * a[s] ** 2), rtol=1e-3)
    d = T.layer_diagnostics(make_targets(a, r, m), st, m, 1.0, block_pings=10)
    assert np.all(d["top5_volume_share"] > 0.05) and np.all(d["ratio_rel_se"] < 0.1)


def test_out_of_table_targets_are_dropped():
    m = simple_model()
    t = make_targets(np.array([1e-3, 2e-3]), [3.2, 3.3], m)
    t.ts_db[1] = 10 * np.log10(0.25 * (20e-3) ** 2)  # beyond the table
    st = T.layer_size_stats(t, LayerGrid(np.array([3.0, 3.5])), m, 1.0)
    assert st.n_targets[0] == 1


def test_truncated_lognormal_fit():
    rng = np.random.default_rng(4)
    a = 1.5e-3 * np.exp(0.4 * rng.standard_normal(20000))
    amin = np.full(a.size, 1.4e-3)
    keep = a >= amin
    mu, s, ok = T._lognormal_trunc_fit(a[keep], amin[keep])
    assert ok and abs(np.exp(mu) / 1.5e-3 - 1) < 0.03 and abs(s / 0.4 - 1) < 0.05


# ------------------------------------------------------------------------- raw data
@pytest.mark.data
def test_replica_pulse_and_sphere_echo_length():
    """Nominal echo length from the real replica; the 38.1 mm sphere is a point target."""
    from gasflux import io

    path = [p for p in io.station_files("EK-04") if "T145409" in p.name][0]
    rf = io.RawFile(path)
    n = 0
    for eg in io.load_echograms("EK-04", tx_power_w=450, chunk_pings=2000):
        if "T142948" in eg.meta["file"]:
            n += 1
            if n == 3:  # local pings 4000-5999: sphere in the beam
                break
    pr = T.PulseModel.from_replica(rf.ytx, rf.fs_dec, eg.sound_speed, eg.dr)
    assert 0.12 < pr.nominal_length_m < 0.135
    c = T.find_candidates(eg, T.DetectionSettings(ts_threshold_db=-50.0, max_range_m=11.0), pulse=pr)
    strong = c.ts_uncomp_db > -46
    assert strong.sum() > 1000
    med = np.median(c.echo_length_ratio[strong])
    assert 0.9 < med < 1.0 and c.ok_length[strong].mean() > 0.9
