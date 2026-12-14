"""Rise velocity (work package 2.4): recovery on synthetic streams, geometry, models."""
import numpy as np
import pytest

from gasflux import rise_velocity as rv
from gasflux import synthetic as syn

WINDOW = (3.0, 11.6)
NOISE_DB = -95.0  # Sv of the noise at 1 m


def simulate(q_ml_min, w=0.25, sd=0.0, noise=None, n_ping=1500, seed=1, geometry=None,
             ping=0.1):
    sonar = syn.SonarConfig(noise_sv_db=noise, ping_interval_s=ping)
    stream = syn.BubbleStream(
        q_seabed_m3_s=q_ml_min / 6e7, release="poisson", rise_speed_m_s=w, rise_speed_sd_frac=sd,
        geometry=geometry or syn.StreamGeometry.constant_angle(0, 0))
    return syn.simulate(stream, sonar, n_ping=n_ping, seed=seed)


def realised_speed(eg, truth, window=(3.9, 11.6), ping=0.1):
    """Presence-weighted mean speed of the bubbles actually in the window."""
    o = truth.observations
    age = o["ping"] * ping - truth.bubbles["release_time_s"][o["bubble"]]
    w = (13.0 - o["depth_m"]) / np.maximum(age, 1e-9)
    m = (o["range_m"] > window[0]) & (o["range_m"] < window[1]) & (age > 0.5)
    return float(np.mean(w[m]))


def estimate(eg, window=WINDOW, **settings):
    return rv.range_rate_correlation(eg, [window], rv.CorrelationSettings(**settings)).estimate()


# ------------------------------------------------------------------------ correlation


@pytest.mark.parametrize("noise", [None, NOISE_DB])
@pytest.mark.parametrize("q", [2.0, 50.0])
def test_single_speed_sparse_and_dense(q, noise):
    eg, truth = simulate(q, noise=noise)
    e = estimate(eg)
    assert e.v == pytest.approx(truth.rise_speed_eff_m_s, rel=0.005)
    assert not e.at_edge


@pytest.mark.parametrize("noise", [None, NOISE_DB])
@pytest.mark.parametrize("q,sd", [(2.0, 0.05), (50.0, 0.05), (10.0, 0.15), (50.0, 0.15)])
def test_speed_spread_gives_harmonic_mean(q, sd, noise):
    eg, truth = simulate(q, sd=sd, noise=noise, n_ping=3000)
    e = estimate(eg)
    assert e.v == pytest.approx(truth.rise_speed_eff_m_s, rel=0.02)
    assert e.v == pytest.approx(realised_speed(eg, truth), rel=0.015)
    assert 0 <= e.se < 0.01 * e.v
    if sd >= 0.15:  # clearly below the arithmetic mean of the release speeds
        assert e.v < 0.25


@pytest.mark.parametrize("w", [0.1837, 0.2372, 0.2531, 0.3219])
def test_no_lag_quantisation(w):
    """Speeds between whole-sample shifts per lag are recovered; range rate is continuous."""
    eg, _ = simulate(10.0, w=w, noise=NOISE_DB, n_ping=900, ping=0.107)
    assert estimate(eg).v == pytest.approx(w, rel=0.003)


def test_small_speed_difference_is_resolved():
    a = estimate(simulate(10.0, w=0.2450, n_ping=900)[0]).v
    b = estimate(simulate(10.0, w=0.2480, n_ping=900)[0]).v
    assert b - a == pytest.approx(0.003, abs=0.0005)


@pytest.mark.parametrize("kw", [dict(max_lag_s=0.6), dict(max_lag_s=3.0), dict(compression=1.0),
                                dict(highpass_s=6.0), dict(clip_percentile=98.0)])
def test_settings_do_not_bias(kw):
    eg, truth = simulate(5.0, noise=NOISE_DB, n_ping=1200)
    assert estimate(eg, **kw).v == pytest.approx(truth.rise_speed_eff_m_s, rel=0.01)


def test_short_lag_high_pass_bias():
    """A short running mean biases short lags upwards at low SNR; the block mean does not."""
    stream = syn.BubbleStream(q_seabed_m3_s=3.0 / 6e7, release="poisson",
                              geometry=syn.StreamGeometry.constant_angle(0, 0))
    eg, truth = syn.simulate(stream, syn.SonarConfig(noise_sv_db=-75.0), n_ping=2400, seed=1,
                             store_observations=False)
    w = truth.rise_speed_eff_m_s
    block_mean = estimate(eg, max_lag_s=0.25).v
    high_pass = estimate(eg, max_lag_s=0.25, highpass_s=1.5).v
    assert block_mean == pytest.approx(w, rel=0.02)
    assert high_pass > block_mean + 0.02 * w
    assert estimate(eg, highpass_s=1.5).v == pytest.approx(w, rel=0.005)  # long lags: unaffected


def test_depth_windows_and_blocks():
    eg, truth = simulate(10.0, sd=0.05, noise=NOISE_DB, n_ping=1800)
    res = rv.range_rate_correlation(eg, [WINDOW, (4.0, 7.0), (8.0, 11.0)],
                                    rv.CorrelationSettings(block_s=30.0))
    assert len(res.blocks[0]) == 6
    for i in range(3):
        assert res.estimate(i).v == pytest.approx(truth.rise_speed_eff_m_s, rel=0.02)
    equal = res.estimate(0, weighting="equal")
    assert equal.v == pytest.approx(truth.rise_speed_eff_m_s, rel=0.02)
    with pytest.raises(ValueError):
        res.estimate(0, weighting="none")


def _scatterers(rng, speeds, rate, n_ping, r_bot=12.2, r_top=1.5, ping=0.1):
    """Bubbles released at a Poisson rate on the beam axis, speeds from ``speeds(rng, n)``."""
    total = n_ping * ping
    life = (r_bot - r_top) / 0.1
    n = rng.poisson(rate * (total + life))
    released = rng.uniform(-life, total, n)
    w = speeds(rng, n)
    sigma = 0.25 * (2.5e-3 * np.exp(0.3 * rng.standard_normal(n))) ** 2
    pings, ranges, sig, vel = [], [], [], []
    for i in range(n_ping):
        r = r_bot - w * (i * ping - released)
        m = (released <= i * ping) & (r > r_top)
        pings.append(np.full(m.sum(), i))
        ranges.append(r[m])
        sig.append(sigma[m])
        vel.append(w[m])
    return tuple(map(np.concatenate, (pings, ranges, sig, vel)))


def _render(pings, ranges, sigma, n_ping, seed=0):
    zero = np.zeros(len(ranges))
    cfg = syn.SonarConfig(noise_sv_db=NOISE_DB)
    return syn.render_echogram(cfg, n_ping, pings, ranges, zero, zero, sigma, max_range_m=14.0,
                               seed=seed)


def test_bimodal_speeds_bias_is_bounded_and_seen_by_tracking():
    """Documented limitation: with two well separated speed groups the correlation maximum
    moves towards the dominant group; the time-weighted track mean does not."""
    rng = np.random.default_rng(0)
    p, r, s, w = _scatterers(rng, lambda g, n: np.where(g.random(n) < 0.7, 0.27, 0.18), 0.5, 2400)
    eg = _render(p, r, s, 2400)
    truth = w[(r > 3.9) & (r < 11.6)].mean()
    tracks = rv.track_echoes(eg, WINDOW).estimate()
    assert tracks["v"] == pytest.approx(truth, rel=0.02)
    assert abs(estimate(eg).v / truth - 1.0) < 0.17
    assert estimate(eg).v == pytest.approx(0.27, rel=0.04) or estimate(eg).v > truth


# ------------------------------------------------------------------------ tracking


@pytest.mark.parametrize("noise", [None, NOISE_DB, -85.0])
@pytest.mark.parametrize("sd", [0.0, 0.05])
def test_tracking_sparse(noise, sd):
    eg, truth = simulate(2.0, sd=sd, noise=noise)
    e = rv.track_echoes(eg, WINDOW).estimate()
    assert e["n"] > 30
    assert e["v"] == pytest.approx(realised_speed(eg, truth), rel=0.01)
    assert e["v"] == pytest.approx(truth.rise_speed_eff_m_s, rel=0.02)


def test_tracking_noise_only_gives_no_tracks():
    eg = _render(np.array([], int), np.array([]), np.array([]), 600)
    t = rv.track_echoes(eg, WINDOW)
    assert len(t) == 0
    assert np.isnan(t.estimate()["v"])


def test_track_paths_and_window_selection():
    eg, _ = simulate(2.0, n_ping=900)
    t = rv.track_echoes(eg, WINDOW, keep_paths=True)
    assert len(t.paths) == len(t)
    assert 0 < t.select((4.0, 7.0)).sum() < len(t)


# ------------------------------------------------------------------------ geometry


def test_vertical_speed_conventions():
    assert rv.vertical_speed(0.25, 0.0, 0.0) == pytest.approx(0.25)
    assert rv.vertical_speed(0.25, 10.0, 0.0) == pytest.approx(0.25 / np.cos(np.radians(10)))
    r = np.linspace(3, 12, 400)
    straight = rv.vertical_speed_along_line(0.25, r, np.full(400, 10.0))
    assert straight == pytest.approx(0.25 * np.cos(np.radians(10)))
    vertical = np.degrees(np.arcsin(1.0 / r))  # stream at 1 m horizontal distance
    out = rv.vertical_speed_along_line(0.25, r, vertical)
    assert out[1:-1] == pytest.approx(0.25 / np.cos(np.radians(vertical))[1:-1], rel=1e-4)


@pytest.mark.parametrize("kind", ["vertical", "inclined"])
def test_off_axis_stream_vertical_speed(kind):
    if kind == "vertical":
        geometry = syn.StreamGeometry.vertical(1.2, 0.0)
    else:
        geometry = syn.StreamGeometry.constant_angle(8.0, 0.0)
    w, window = 0.25, (7.0, 10.0)
    eg, _ = simulate(5.0, w=w, noise=NOISE_DB, geometry=geometry)
    rdot = estimate(eg, window).v
    r = np.linspace(window[0], window[1], 61)
    if kind == "vertical":  # range rate = w cos(theta)
        theta = np.degrees(np.arcsin(1.2 / r))
        assert rdot == pytest.approx(w * np.mean(np.cos(np.radians(theta))), rel=0.003)
        assert rv.vertical_speed(rdot, theta.mean(), 0.0) == pytest.approx(w, rel=0.003)
    else:  # straight line through the transducer: range rate = w / cos(theta)
        theta = np.full(r.size, 8.0)
        assert rdot == pytest.approx(w / np.cos(np.radians(8.0)), rel=0.003)
    assert rv.vertical_speed_along_line(rdot, r, theta).mean() == pytest.approx(w, rel=0.003)


def test_stream_off_axis_profile():
    eg, _ = simulate(10.0, noise=NOISE_DB, n_ping=600,
                     geometry=syn.StreamGeometry.constant_angle(6.0, -3.0))
    off = rv.stream_off_axis_profile([eg], np.array([4.0, 7.0, 10.0]))
    assert off == pytest.approx(np.hypot(6.0, 3.0), abs=0.5)


# ------------------------------------------------------------------------ helpers


def test_split_blocks_breaks_at_gaps():
    t = np.concatenate([np.arange(0, 100, 0.1), np.arange(130, 160, 0.1)])
    times = np.datetime64("2026-03-19T00:00:00", "ns") + (t * 1e9).astype("timedelta64[ns]")
    blocks = rv.split_blocks(times, 50.0)
    assert [b.stop - b.start for b in blocks] == pytest.approx([500, 500, 300], abs=2)
    assert blocks[1].stop == 1000


def test_peak_velocity_parabola_and_edges():
    v = np.arange(0.1, 0.4, 0.002)
    vp, edge = rv.peak_velocity(v, -((v - 0.2473) ** 2))
    assert vp == pytest.approx(0.2473, abs=1e-9) and not edge
    assert rv.peak_velocity(v, -v)[1]


def test_pool_without_blocks_is_nan():
    e = rv.pool([])
    assert np.isnan(e.v) and e.n_blocks == 0


# ------------------------------------------------------------------------ models


@pytest.fixture(scope="module")
def cold():
    return rv.seawater_properties(-1.9, 34.0, 2.0e5)


def test_seawater_properties(cold):
    assert cold.density == pytest.approx(1027.4, abs=0.5)
    assert cold.viscosity == pytest.approx(2.03e-3, rel=0.03)
    assert cold.surface_tension == pytest.approx(0.0769, rel=0.01)
    assert 1.0 < cold.gas_density < 2.0
    warm = rv.seawater_properties(20.0, 35.0)
    assert warm.viscosity == pytest.approx(1.08e-3, rel=0.02)  # standard seawater tables
    assert warm.surface_tension == pytest.approx(0.0737, rel=0.01)


def test_mendelson(cold):
    d = 5e-3
    expected = np.sqrt(2 * cold.surface_tension / (cold.density * d) + 9.830 * d / 2)
    assert rv.rise_mendelson(2.5e-3, cold) == pytest.approx(expected)
    assert 0.22 < rv.rise_mendelson(2.5e-3, cold) < 0.25
    assert rv.rise_mendelson(np.array([1e-3, 3e-3]), cold).shape == (2,)


def test_clift_contaminated(cold):
    a = np.linspace(0.8e-3, 8e-3, 400)
    u = rv.rise_clift_contaminated(a, cold)
    assert np.all(np.isfinite(u))
    assert np.max(np.abs(np.diff(u))) < 0.004  # the two branches of J join at H = 59.3
    assert 0.94 * 59.3**0.757 == pytest.approx(3.42 * 59.3**0.441, rel=2e-3)
    assert 0.20 < rv.rise_clift_contaminated(2.5e-3, cold) < 0.28
    assert np.isnan(rv.rise_clift_contaminated(0.1e-3, cold))


# ------------------------------------------------------------------------ station results


def test_station_profile_summary_and_plot(tmp_path):
    eg, truth = simulate(10.0, sd=0.05, noise=NOISE_DB, n_ping=2400)
    windows = [(3.0, 11.6), (3.0, 5.8), (5.8, 8.7), (8.7, 11.6)]
    corr = rv.range_rate_correlation(eg, windows, rv.CorrelationSettings(block_s=20.0))
    est = [corr.estimate(i) for i in range(4)]
    tracks = rv.track_echoes(eg, windows[0])
    res = rv.StationVelocity("SYNTHETIC", 12.1, windows, corr, est, np.full(4, 5.0), tracks,
                             {"variant": est[0].v * 1.001})
    assert all(res.reliable(i) for i in range(4))
    w = truth.rise_speed_eff_m_s
    assert res.range_rate_at(np.array([3.2, 7.0, 11.4])) == pytest.approx(w, rel=0.02)
    assert res.vertical(0) == pytest.approx(est[0].v / np.cos(np.radians(5.0)))
    u = res.uncertainty(0)
    assert u["total"] >= max(u["bootstrap"], u["angle"], u["estimator"])
    assert rv.station_summary(res)["windows"][0]["reliable"]
    out = rv.plot_station(res, tmp_path, dict(fluid=rv.seawater_properties(-1.9, 34.0)))
    assert out.exists()
    # a window without a usable estimate is skipped, its uncertainty is NaN
    res.estimates[1] = rv.pool([])
    assert not res.reliable(1)
    assert np.isnan(res.uncertainty(1)["total"])
    assert res.range_rate_at(3.2) == pytest.approx(res.estimates[2].v)


# ------------------------------------------------------------------------ real data


def _first_chunk(station):
    try:
        return next(iter(rv.station_chunks(station)))
    except (FileNotFoundError, KeyError) as err:
        pytest.skip(f"raw data not available: {err}")


@pytest.mark.data
@pytest.mark.parametrize("station,bottom", [("EK-04", 12.1), ("EK-06", 16.1), ("EK-07", 12.5)])
def test_real_correlation_agrees_with_tracking(station, bottom):
    eg = _first_chunk(station)
    e = estimate(eg, (3.0, bottom))
    t = rv.track_echoes(eg, (3.0, bottom)).estimate()
    assert 0.22 < e.v < 0.28
    assert t["v"] == pytest.approx(e.v, rel=0.05)
