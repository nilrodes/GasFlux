"""Bubble-stream axis from the split-beam angles (work package 2.2).

Errors are expressed in dB of the two-way beam pattern: ``10log10 B(estimate) - 10log10 B_eff``
with ``B_eff = sum sigma_bs B / sum sigma_bs`` of the simulated bubbles. The flux divides by B,
so a positive error is an equal flux underestimate in dB.
"""
import numpy as np
import pytest

from gasflux import beam, flux, masks
from gasflux import stream_axis as sa
from gasflux import synthetic as syn
from gasflux.types import BeamParams, LayerGrid, LayerSizeStats

NOISE_DB = -100.0
BEAM = BeamParams(16.8, 17.4, 0.15, 0.34, -12.97, 40e3)


def sonar(noise=NOISE_DB):
    return syn.SonarConfig(noise_sv_db=noise, beamwidth_al_deg=16.8, beamwidth_at_deg=17.4,
                           offset_al_deg=0.15, offset_at_deg=0.34, angle_sensitivity=10.5,
                           sample_interval_s=64e-6, taper_slope=0.223)


def noise_linear(echo, noise=NOISE_DB):
    r = echo.range_m
    return 10 ** ((noise + 20 * np.log10(r) + 2 * echo.absorption_db_m * (r - 1.0)) / 10)


def simulate(geometry, q_ml_min, lateral_sd=0.0, n_ping=900, noise=NOISE_DB, seed=1):
    stream = syn.BubbleStream(q_seabed_m3_s=q_ml_min * 1e-6 / 60, geometry=geometry,
                              release="poisson", rise_speed_sd_frac=0.05, lateral_sd_m=lateral_sd)
    echo, truth = syn.simulate(stream, sonar(noise), n_ping=n_ping, seed=seed, store_observations=False)
    nl = None if noise is None else noise_linear(echo, noise)
    return echo, truth, nl, stream


def beam_error_db(echo, truth, cells, spread_factor=0.0):
    """Per measured cell and layer: compensation truth minus estimate, in dB of B."""
    ns = int(cells.window_s * 1e9)
    pid = echo.ping_time.astype("datetime64[ns]").astype(np.int64) // ns
    comp = cells.compensation_db(spread_factor)
    out = []
    for k, c in enumerate(cells.cell_id):
        p = pid == c
        s = truth.sigma_sum_m2[p].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b_true = 10 * np.log10(truth.sigma_b_sum_m2[p].sum(axis=0) / s)
        use = (cells.status[k] == sa.MEASURED) & (s > 0)
        out.extend((-comp[k] - b_true)[use])
    return np.array(out)


GEOMETRIES = {
    "on-axis": syn.StreamGeometry.vertical(0.0, 0.0),
    "5deg": syn.StreamGeometry.constant_angle(5.0, 0.0),
    "vertical-offset": syn.StreamGeometry.vertical(0.7, 0.0),
}


@pytest.mark.parametrize("name", list(GEOMETRIES))
@pytest.mark.parametrize("q_ml_min", [2.0, 50.0])
def test_narrow_stream_is_unbiased(name, q_ml_min):
    echo, truth, nl, _ = simulate(GEOMETRIES[name], q_ml_min)
    _, cells = sa.estimate_stream_axis(echo, truth.layers, nl)
    err = beam_error_db(echo, truth, cells)
    assert (cells.status == sa.MEASURED).mean() > 0.9
    assert abs(err.mean()) < 0.08
    assert np.percentile(np.abs(err), 95) < 0.2


@pytest.mark.parametrize("q_ml_min", [2.0, 50.0])
def test_lateral_spread_bias_and_its_bracket(q_ml_min):
    echo, truth, nl, _ = simulate(GEOMETRIES["5deg"], q_ml_min, lateral_sd=0.2, n_ping=1800)
    _, cells = sa.estimate_stream_axis(echo, truth.layers, nl)
    e0, e1, e2 = (beam_error_db(echo, truth, cells, f).mean() for f in (0, 1, 2))
    assert 0.35 < e0 < 1.0  # the plain centroid overestimates B (flux too low)
    assert e2 < e1 < e0
    assert e2 < 0.15 and e1 > -0.15  # f = 1 .. 2 brackets or reaches the truth
    if q_ml_min < 10:
        assert abs(e1) < 0.2
    else:
        assert abs(e2) < 0.2


def test_flux_with_estimated_axis_recovers_the_stream():
    echo, truth, nl, stream = simulate(GEOMETRIES["5deg"], 50.0, n_ping=2000, seed=3)
    layers = truth.layers
    axis, _ = sa.estimate_stream_axis(echo, layers, nl)
    sizes = LayerSizeStats(layers, np.full(layers.n, 100), truth.layer_mean_volume_m3,
                           truth.layer_mean_sigma_m2, [], [])
    z = np.linspace(0.0, 25.0, 251)
    one = np.ones_like(z)
    from gasflux.constants import G, P_ATM
    from gasflux.types import Environment

    env = Environment(z, stream.temperature_c * one, 34.7 * one, 1440.0 * one,
                      stream.density_kg_m3 * one, P_ATM + stream.density_kg_m3 * G * z,
                      0.0098 * one, 40e3)
    res = flux.compute_flux(echo, env, axis, sizes, truth.rise_speed_eff_m_s, stream.seabed_depth_m,
                            noise_sv_linear=nl)
    ratio = flux.layer_profile(res) / truth.layer_n_flow_mol_s
    ratio = ratio[res.valid.any(axis=0)]
    assert ratio.size >= 6
    assert abs(ratio.mean() - 1) < 0.05


def scatterers(clusters, n_ping=300, per_ping=4, seed=0):
    """Echogram of random point scatterers; ``clusters`` = [(al, at, sigma, probability)]."""
    rng = np.random.default_rng(seed)
    ping, r, al, at, s = [], [], [], [], []
    for a, b, sigma, prob in clusters:
        n = rng.binomial(n_ping * per_ping, prob)
        ping.append(rng.integers(0, n_ping, n))
        r.append(rng.uniform(5.0, 6.0, n))
        al.append(a + rng.normal(0, 0.3, n))
        at.append(b + rng.normal(0, 0.3, n))
        s.append(np.full(n, sigma))
    args = [np.concatenate(v) for v in (ping, r, al, at, s)]
    return syn.render_echogram(sonar(None), n_ping, *args, max_range_m=9.0)


LAYERS = LayerGrid(np.array([5.0, 5.5, 6.0]))


def test_interfering_targets_do_not_drag_the_axis():
    echo = scatterers([(2.0, -1.0, 1e-6, 1.0), (-11.0, 6.0, 4e-5, 0.12)])
    _, cells = sa.estimate_stream_axis(echo, LAYERS, None)
    assert np.all(cells.status == sa.MEASURED)
    np.testing.assert_allclose(cells.theta_al_deg, 2.0, atol=0.4)
    np.testing.assert_allclose(cells.theta_at_deg, -1.0, atol=0.4)
    # a plain energy-weighted mean would be pulled by degrees
    k = (echo.range_m >= 5.0) & (echo.range_m < 6.0)
    w = 10 ** (echo.sv_db[:, k] / 10)
    al = echo.theta_al_deg[:, k]
    seen = np.isfinite(al)
    assert np.sum(w[seen] * al[seen]) / w[seen].sum() < 0.5


def test_three_streams_are_reported_as_dispersed_and_not_filled():
    echo = scatterers([(0.0, 9.0, 1e-6, 0.5), (8.0, -5.0, 1e-6, 0.5), (-8.0, -5.0, 1e-6, 0.5)])
    axis, cells = sa.estimate_stream_axis(echo, LAYERS, None)
    assert np.all(cells.status == sa.DISPERSED)
    assert not axis.valid.any()


def test_trimmed_centre_picks_the_dominant_cluster():
    rng = np.random.default_rng(0)
    al = np.r_[rng.normal(3, 1, 600), rng.normal(-12, 1, 400)]
    at = np.r_[rng.normal(1, 1, 600), rng.normal(8, 1, 400)]
    a, b, inl = sa.trimmed_centre(al, at, np.ones(1000))
    assert (a, b) == (pytest.approx(3, abs=0.15), pytest.approx(1, abs=0.15))
    assert inl.sum() == pytest.approx(600, abs=5)


def make_cells(status, al, energy=None):
    status = np.asarray(status, np.int8)[:, None]
    n = len(status)
    al = np.asarray(al, float)[:, None]
    nan = np.where(status == sa.QUIET, np.nan, 1.0)
    energy = np.ones((n, 1)) if energy is None else np.asarray(energy, float)[:, None]
    return sa.AxisCells(
        layers=LayerGrid(np.array([5.0, 5.5])), beam=BEAM, window_s=30.0,
        cell_id=np.arange(100, 100 + n), theta_al_deg=al * nan, theta_at_deg=0 * al * nan,
        status=status, n_selected=np.full((n, 1), 50), n_inlier=np.full((n, 1), 40),
        concentration=np.ones((n, 1)), energy=energy, sd_al_deg=1.0 * nan, sd_at_deg=1.0 * nan)


def cell_times(cells, offsets):
    """Ping times ``offsets`` seconds after the start of the first cell."""
    t0 = int(cells.cell_id[0] * 30e9)
    return (t0 + (np.asarray(offsets) * 1e9).astype(np.int64)).astype("datetime64[ns]")


def test_filling_interpolation_and_validity():
    q, m, d = sa.QUIET, sa.MEASURED, sa.DISPERSED
    cells = make_cells([m, m, q, m, d] + [q] * 20 + [m], [2, 4, 0, 8, 9] + [0] * 20 + [6])
    t = cell_times(cells, [15, 30, 45, 75, 105, 135, 30 * 15 + 15, 5000])
    axis, src = cells.to_axis(t, max_gap_s=90.0)
    np.testing.assert_allclose(axis.theta_al_deg[:4, 0], [2.0, 3.0, 4.0, 6.0])
    assert src[:4, 0].tolist() == [1, 1, 1, 2]
    assert axis.n_samples[:4, 0].tolist() == [40, 40, 40, 0]
    assert axis.valid[:7, 0].tolist() == [True, True, True, True, True, False, True]
    assert src[6, 0] == sa.SRC_PROFILE and not axis.valid[7, 0]  # far gap; outside the record
    strict, _ = cells.to_axis(t, fill="interpolate", max_gap_s=90.0)
    assert not strict.valid[6, 0]
    none, _ = cells.to_axis(t, fill="none", use=np.arange(8) > 0)
    assert none.valid[:5, 0].tolist() == [False, True, True, False, True]


def test_weak_cells_are_treated_as_quiet():
    cells = make_cells([1, 1, 1, 1], [2, 2, -12, 2], energy=[1, 1, 1e-4, 1])
    t = cell_times(cells, [75])
    axis, src = cells.to_axis(t)
    assert src[0, 0] == sa.SRC_INTERPOLATED and axis.theta_al_deg[0, 0] == pytest.approx(2.0)
    axis, src = cells.to_axis(t, weak_energy_fraction=0.0)
    assert src[0, 0] == sa.SRC_MEASURED and axis.theta_al_deg[0, 0] == pytest.approx(-12.0)


def test_effective_angles_reproduce_the_corrected_beam():
    al = np.array([0.15, 4.0, -6.0, np.nan])
    at = np.array([0.34, -2.0, 5.0, 1.0])
    comp = beam.compensation_db(BEAM, al, at) + np.array([0.8, 1.5, 2.0, 1.0])
    a, b = sa.effective_angles(BEAM, al, at, comp)
    np.testing.assert_allclose(beam.compensation_db(BEAM, a, b)[:3], comp[:3], atol=1e-6)
    assert np.isnan(a[3])
    assert sa.spread_excess_db(BEAM, 3.0, 1.0, 0.0, 0.0) == pytest.approx(0.0)
    assert sa.spread_excess_db(BEAM, 0.15, 0.34, 3.0, 3.0, 2.0) > sa.spread_excess_db(BEAM, 0.15, 0.34, 3.0, 3.0)


def test_chunked_accumulation_equals_one_pass_and_respects_seabed():
    echo, truth, nl, _ = simulate(GEOMETRIES["5deg"], 5.0, n_ping=700)
    from dataclasses import replace

    _, whole = sa.estimate_stream_axis(echo, truth.layers, nl)
    est = sa.StreamAxisEstimator(truth.layers, nl)
    for sl in (slice(0, 450), slice(450, 700)):
        est.add(replace(echo, ping_time=echo.ping_time[sl], sv_db=echo.sv_db[sl],
                        theta_al_deg=echo.theta_al_deg[sl], theta_at_deg=echo.theta_at_deg[sl]))
    cells = est.cells()
    np.testing.assert_array_equal(cells.cell_id, whole.cell_id)
    np.testing.assert_allclose(cells.theta_al_deg, whole.theta_al_deg, atol=1e-9)
    np.testing.assert_array_equal(cells.status, whole.status)
    _, cut = sa.estimate_stream_axis(echo, truth.layers, nl, np.full(700, 7.0))
    assert np.all(cut.n_selected[:, truth.layers.edges_m[:-1] >= 6.5] == 0)
    assert cut.n_selected[:, 0].sum() == whole.n_selected[:, 0].sum()


# ------------------------------------------------------------------------------- field data


@pytest.fixture(scope="module")
def station():
    from gasflux import io

    def run(name):
        try:
            m = masks.build_station_masks(io.load_echograms(name))
        except FileNotFoundError as err:
            pytest.skip(str(err))
        return sa.station_stream_axis(io.load_echograms(name), m), m

    return run


@pytest.mark.data
def test_data_ek07_single_stream_inside_the_beam(station):
    cells, _ = station("EK-07")
    z = cells.layers.centres_m
    assert (cells.status == sa.MEASURED).mean() > 0.99
    cov = cells.coverage()
    assert np.all(cov["cells_3dB"][z > 5.0] > 0.99)
    assert np.nanmedian(cells.theta_al_deg[:, 0]) < -6.0  # drifts off axis towards the top


@pytest.mark.data
def test_data_ek04_stream_is_off_axis(station):
    cells, _ = station("EK-04")
    cov = cells.coverage()
    z = cells.layers.centres_m
    assert np.nanmax(cov["cells_3dB"]) < 0.2
    assert np.all(cov["cells_6dB"][z > 9.0] > 0.75)
    assert np.all(cov["cells_6dB"][z < 7.0] < 0.1)
