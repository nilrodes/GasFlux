"""Masks: integration window, seabed detection, background estimate, flags (work package 2.2)."""
import numpy as np
import pytest

from gasflux import flux, masks
from gasflux import synthetic as syn
from gasflux.types import LayerGrid

R_BED = 12.0
NOISE_DB = -100.0  # Sv of the synthetic receiver noise at 1 m


def sonar(**kw):
    kw.setdefault("noise_sv_db", NOISE_DB)
    kw.setdefault("sample_interval_s", 64e-6)
    kw.setdefault("max_range_m", 18.0)
    return syn.SonarConfig(**kw)


def noise_only(n_ping=1200, seed=1, **kw):
    e = np.empty(0)
    return syn.render_echogram(sonar(**kw), n_ping, e.astype(int), e, e, e, e, max_range_m=18.0, seed=seed)


def stream_echo(n_ping=900, q_ml_min=50.0, seed=2):
    stream = syn.BubbleStream(q_seabed_m3_s=q_ml_min * 1e-6 / 60, rise_speed_sd_frac=0.05)
    echo, _ = syn.simulate(stream, sonar(), n_ping=n_ping, seed=seed, store_observations=False)
    return echo


def add_sv(echo, rows, r_lo, r_hi, sv_db, seed=None):
    """Add (incoherently) a stationary echo of level ``sv_db`` between two ranges."""
    k = np.flatnonzero((echo.range_m >= r_lo) & (echo.range_m < r_hi))
    shape = np.ones(k.size)
    if seed is not None:  # fixed pattern in range, identical in every ping
        shape = 10 ** (np.random.default_rng(seed).uniform(-0.4, 0.4, k.size))
    sub = np.ix_(rows, k)
    lin = 10 ** (echo.sv_db[sub] / 10) + 10 ** (sv_db / 10) * shape[None, :]
    echo.sv_db[sub] = 10 * np.log10(lin)


def add_seabed(echo, rows=None, r_bed=R_BED, level_db=-12.0, seed=5):
    rows = np.arange(len(echo.ping_time)) if rows is None else rows
    add_sv(echo, rows, r_bed, r_bed + 3.0, level_db, seed)


def test_window_mask():
    r = np.arange(0.0, 15.0, 0.1)
    w = masks.window_mask(r, np.array([12.0, np.nan]))
    assert r[w[0]].min() == pytest.approx(3.0) and r[w[0]].max() == pytest.approx(11.5)
    assert not w[1].any()


def test_seabed_found_below_a_strong_dense_stream():
    echo = stream_echo()
    add_seabed(echo)
    bed = masks.detect_seabed(echo)
    first = echo.range_m[echo.range_m >= R_BED][0]
    np.testing.assert_allclose(bed.range_m, first, atol=echo.dr)
    assert not bed.dropout.any() and not bed.disturbed.any()


def test_seabed_leading_edge_is_the_first_off_axis_return():
    echo = stream_echo(q_ml_min=5.0)
    add_seabed(echo, r_bed=14.0)
    add_seabed(echo, r_bed=R_BED, level_db=-45.0)  # weak first contact, 2 m above the main echo
    add_sv(echo, np.arange(900), R_BED + 1.0, 14.0, -45.0)
    bed = masks.detect_seabed(echo)
    np.testing.assert_allclose(bed.range_m, R_BED, atol=0.1)


def test_seabed_tracks_a_slow_change_and_flags_dropout_and_disturbance():
    echo = noise_only(n_ping=1200)  # 120 s
    first, second = np.arange(600), np.arange(600, 1200)
    lost = np.arange(100, 110)
    moved = np.arange(800, 815)
    add_seabed(echo, np.setdiff1d(first, lost), r_bed=12.0)
    add_seabed(echo, np.setdiff1d(second, moved), r_bed=12.15)
    add_seabed(echo, moved, r_bed=13.0, seed=11)
    bed = masks.detect_seabed(echo)
    assert bed.dropout[lost].all() and bed.dropout.sum() == lost.size
    assert bed.disturbed[moved].all()
    assert bed.range_m[50] == pytest.approx(12.0, abs=0.06)
    assert bed.range_m[1100] == pytest.approx(12.15, abs=0.06)


def test_seabed_line_moves_up_for_a_strong_shallower_echo_but_never_down():
    echo = noise_only(n_ping=600)
    add_seabed(echo)
    add_sv(echo, np.arange(300, 303), 11.2, 11.4, -15.0)
    bed = masks.detect_seabed(echo)
    assert np.all(bed.range_m[300:303] < 11.3)
    assert np.all(bed.range_m <= bed.block_range_m + 1e-9)


def test_no_seabed_gives_nan():
    bed = masks.detect_seabed(noise_only(n_ping=300))
    assert np.isnan(bed.range_m).all() and bed.dropout.all()


def test_background_of_pure_noise_is_recovered():
    echo = noise_only(n_ping=3000)
    n = masks.estimate_noise(echo, block_s=30.0, reference_floor_db=None, ref_zone_m=(8.0, 11.5))
    assert n.floor_norm_db == pytest.approx(NOISE_DB, abs=0.7)
    zone = (n.range_m > 4) & (n.range_m < 12)
    assert n.static[zone].mean() < 0.02
    truth = NOISE_DB + 20 * np.log10(10.0) + 2 * echo.absorption_db_m * 9.0
    assert 10 * np.log10(n.sv_linear(np.array([10.0]))[0]) == pytest.approx(truth, abs=1.0)


def test_background_with_intermittent_stream_and_static_clutter():
    echo = noise_only(n_ping=3600, seed=3)
    stream = stream_echo(n_ping=3600, q_ml_min=20.0, seed=4)
    on = np.arange(3600) >= 1500  # the first 150 s are quiet
    r = np.minimum(echo.range_m.size, stream.range_m.size)
    echo.sv_db[on, :r] = stream.sv_db[on, :r]
    clutter_db = -70.0
    k = int(np.argmin(abs(echo.range_m - 4.0)))
    add_sv(echo, np.arange(3600), echo.range_m[k] - 0.01, echo.range_m[k] + 0.01, clutter_db)
    n = masks.estimate_noise(echo, reference_floor_db=None, ref_zone_m=(8.0, 11.5))
    assert n.floor_norm_db == pytest.approx(NOISE_DB, abs=1.0)
    assert n.static[k]
    assert 10 * np.log10(n.sv_linear(n.range_m)[k]) == pytest.approx(clutter_db, abs=0.7)


def test_permanent_stream_is_reported_as_contaminated():
    echo = stream_echo(n_ping=900)
    n = masks.estimate_noise(echo, reference_floor_db=NOISE_DB, ref_zone_m=(8.0, 11.5))
    assert n.contaminated and n.own_floor_norm_db > NOISE_DB + 20
    assert n.floor_norm_db == NOISE_DB
    assert n.empty_ping_index.size == 0


def test_noise_integral_percentile_matches_simulated_noise():
    echo = noise_only(n_ping=4000, seed=7)
    layers = LayerGrid(np.array([4.0, 4.5, 8.0, 8.5, 11.0, 11.5]))
    r = echo.range_m
    level = 10 ** ((NOISE_DB + 20 * np.log10(r) + 2 * echo.absorption_db_m * (r - 1)) / 10)
    got = np.percentile(masks.layer_integrals(echo, layers, level), 99, axis=0)
    mc = masks.noise_integral_percentile(level, r, layers, echo.beam, sound_speed=echo.sound_speed)
    np.testing.assert_allclose(got[[0, 2, 4]] / mc[[0, 2, 4]], 1.0, atol=0.3)
    # consistent with the flux core
    np.testing.assert_allclose(masks.layer_integrals(echo, layers, level),
                               flux.layer_integral(echo, layers, level), rtol=1e-9)


def test_flags():
    echo = noise_only(n_ping=100)
    assert not masks.ping_flags(echo).any()
    echo.tx_power_w = 225.0
    assert np.all(masks.ping_flags(echo) == masks.FLAG_POWER)
    echo.tx_power_w = 450.0
    echo.station = "EK-04"
    echo.meta["file"] = "Cryo-seep-EK80-04-D20260318-T142948.raw"
    assert np.all(masks.ping_flags(echo) & masks.FLAG_CALIBRATION)
    echo.meta["file"] = "other.raw"
    echo.ping_time = np.datetime64("2026-03-18T14:16:00", "ns") + (echo.ping_time - echo.ping_time[0])
    assert np.all(masks.ping_flags(echo) == masks.FLAG_FOREIGN_OBJECT)
    t = np.arange(200).astype("timedelta64[s]") + np.datetime64("2026-01-01", "ns")
    power = np.where(np.arange(200) < 100, 450.0, 45.0)
    guard = masks.transition_guard(t, power, guard_s=5.0)
    assert guard[95:105].all() and not guard[:94].any() and not guard[106:].any()


def test_interference_pings():
    echo = syn.render_echogram(sonar(), 300, np.empty(0, int), *(np.empty(0),) * 4, max_range_m=32.0)
    echo.sv_db[40:43] += 20.0
    assert np.flatnonzero(masks.interference_pings(echo)).tolist() == [40, 41, 42]


def test_build_station_masks_from_chunks():
    chunks = []
    for i in range(2):
        e = noise_only(n_ping=600, seed=i)
        add_seabed(e)
        e.ping_time = e.ping_time + np.timedelta64(60 * i, "s")
        e.meta["ping_index"] = 600 * i + np.arange(600)
        chunks.append(e)
    chunks[1].tx_power_w = 45.0
    m = masks.build_station_masks(chunks, reference_floor_db=None, noise_kw=dict(ref_zone_m=(8.0, 11.5)))
    assert len(m.ping_index) == 1200
    assert m.exclude[600:].all() and not m.exclude[:500].any() and m.exclude[570:600].all()
    assert m.noise.quiet_ping_index.max() < 600
    assert m.layers().edges_m[-1] == pytest.approx(11.5)
    assert m.at(np.array([5, 700])).tolist() == [5, 700]


# ------------------------------------------------------------------------------- field data

EXPECTED_BED = {"EK-02": (13.2, 13.75), "EK-04": (12.25, 12.9), "EK-06": (16.2, 17.0),
                "EK-07": (12.85, 13.15)}


@pytest.fixture(scope="module")
def station_masks():
    from gasflux import io

    cache = {}

    def get(station):
        if station not in cache:
            try:
                cache[station] = masks.build_station_masks(io.load_echograms(station))
            except FileNotFoundError as err:
                pytest.skip(str(err))
        return cache[station]

    return get


@pytest.mark.data
@pytest.mark.parametrize("station", list(EXPECTED_BED))
def test_data_seabed(station_masks, station):
    m = station_masks(station)
    bed = m.seabed_range_m[~m.exclude]
    lo, hi = EXPECTED_BED[station]
    assert np.isfinite(bed).all()
    assert lo < np.percentile(bed, 0.5) and np.percentile(bed, 99.5) < hi
    assert np.max(np.abs(np.diff(m.seabed_block_range_m[~m.exclude]))) < 0.4 or station == "EK-04"


@pytest.mark.data
def test_data_flags(station_masks):
    ek02 = masks.flag_summary(station_masks("EK-02").flags)
    assert ek02["power"] == 221 + 4059 + 710
    ek04 = masks.flag_summary(station_masks("EK-04").flags)
    assert ek04["power"] == 2944 and ek04["calibration"] == 13326
    assert ek04["foreign_object"] > 3000


@pytest.mark.data
def test_data_background(station_masks):
    quiet = station_masks("EK-06").noise
    assert not quiet.contaminated
    assert quiet.floor_norm_db == pytest.approx(masks.REFERENCE_FLOOR_DB, abs=1.0)
    assert station_masks("EK-07").noise.contaminated
    assert station_masks("EK-02").noise.floor_norm_db == pytest.approx(-100.0, abs=2.0)
