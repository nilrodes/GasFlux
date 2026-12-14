"""Flux core: analytic unit tests, and gate G2 with ORACLE size statistics and stream axis.

The full G2 (sizes from gasflux.targets, axis from gasflux.stream_axis, chi from
gasflux.scattering) is added once those modules exist.
"""
import numpy as np
import pytest

from gasflux import beam, flux
from gasflux import synthetic as syn
from gasflux.constants import G, P_ATM, R_GAS, STP_PRESSURE_PA, STP_TEMPERATURE_K, T0_K
from gasflux.types import BeamParams, Echogram, Environment, LayerGrid, LayerSizeStats, StreamAxis

BEAM = BeamParams(18.0, 18.0, 0.0, 0.0, -12.5, 40e3)


def make_env(temperature_c=0.0, density=1027.0):
    z = np.linspace(0.0, 25.0, 251)
    one = np.ones_like(z)
    return Environment(z, temperature_c * one, 34.7 * one, 1440.0 * one, density * one,
                       P_ATM + density * G * z, 0.0098 * one, 40e3)


def make_axis(layers, n_ping, al, at=0.0):
    shape = (n_ping, layers.n)
    al = np.broadcast_to(al, shape).astype(float)
    at = np.broadcast_to(at, shape).astype(float)
    return StreamAxis(layers, al, at, np.ones(shape, int), np.ones(shape, bool))


def make_sizes(layers, volume, sigma):
    volume = np.broadcast_to(volume, layers.n).astype(float)
    sigma = np.broadcast_to(sigma, layers.n).astype(float)
    return LayerSizeStats(layers, np.full(layers.n, 100), volume, sigma, [], [])


def uniform_echogram(sv_linear, n_ping=3, dr=0.02, r_max=12.0):
    r = np.arange(1, int(r_max / dr) + 1) * dr
    sv = np.full((n_ping, r.size), 10 * np.log10(sv_linear))
    zero = np.zeros_like(sv)
    return Echogram("T", np.arange(n_ping).astype("datetime64[ns]"), r, sv, sv, zero, zero,
                    BEAM, 1.0, 1440.0, 0.0098, 35e3, 45e3, 0.512e-3, 1e-4, 450.0)


def test_layer_weights_conserve_whole_layers():
    r = np.arange(1, 600) * 0.0184
    layers = LayerGrid(np.array([3.0, 3.5, 4.0]))
    w = flux.layer_weights(r, layers)
    np.testing.assert_allclose(w.sum(axis=0) * 0.0184, [0.5, 0.5], rtol=1e-12)


def test_layer_integral_of_uniform_sv_matches_shell_volume():
    sv = 1e-5
    layers = LayerGrid(np.array([4.0, 4.5, 11.5]))
    got = flux.layer_integral(uniform_echogram(sv), layers)
    psi = 10 ** (BEAM.psi_db / 10)
    exact = sv * psi * np.diff(layers.edges_m**3) / 3
    np.testing.assert_allclose(got[0], exact, rtol=2e-4)


def test_noise_subtraction_and_uncovered_layers():
    echo = uniform_echogram(1e-6, r_max=5.0)
    layers = LayerGrid(np.array([4.0, 4.5, 6.0]))
    out = flux.layer_integral(echo, layers, noise_sv_linear=np.full(echo.range_m.size, 1e-6))
    np.testing.assert_allclose(out[:, 0], 0.0, atol=1e-18)
    assert np.isnan(out[:, 1]).all()


def test_flux_equation_and_gas_conversions():
    echo = uniform_echogram(1e-5)
    layers = LayerGrid(np.array([6.0, 6.5]))
    theta, w, volume, sigma_mean = 4.0, 0.25, 8e-8, 2e-6
    env = make_env()
    res = flux.compute_flux(echo, env, make_axis(layers, 3, theta), make_sizes(layers, volume, sigma_mean),
                            w, seabed_depth_m=13.0)
    integral = flux.layer_integral(echo, layers)[0, 0]
    cos = np.cos(np.radians(theta))
    sigma_sum = integral / beam.two_way(BEAM, theta, 0.0)
    q = w * sigma_sum / (0.5 / cos) * volume / sigma_mean
    p = P_ATM + 1027.0 * G * (1.0 + 6.25 * cos)
    n = p * q / (R_GAS * T0_K)
    np.testing.assert_allclose(res.q_layer_m3_s, q, rtol=1e-12)
    np.testing.assert_allclose(res.n_flow_mol_s, n, rtol=1e-6)
    np.testing.assert_allclose(res.q_seabed_m3_s, n * R_GAS * T0_K / (P_ATM + 1027.0 * G * 13.0), rtol=1e-6)
    np.testing.assert_allclose(res.q_stp_m3_s, n * R_GAS * STP_TEMPERATURE_K / STP_PRESSURE_PA, rtol=1e-6)


def test_rise_speed_per_ping_and_layer():
    echo = uniform_echogram(1e-5)
    layers = LayerGrid(np.array([6.0, 6.5, 7.0]))
    args = (echo, make_env(), make_axis(layers, 3, 4.0), make_sizes(layers, 1e-7, 1e-6))
    scalar = flux.compute_flux(*args, 0.25, 13.0)
    w = 0.25 * np.array([[1.0, 2.0], [3.0, 4.0], [5.0, np.nan]])
    res = flux.compute_flux(*args, w, 13.0)
    np.testing.assert_allclose(res.n_flow_mol_s, scalar.n_flow_mol_s * w / 0.25, rtol=1e-12)
    assert res.valid.sum() == 5


def test_layers_outside_beam_or_below_seabed_are_invalid():
    echo = uniform_echogram(1e-5)
    layers = LayerGrid(np.array([3.0, 3.5, 4.0, 4.5]))
    al = np.array([0.0, 9.0, 0.0])  # 9 deg off an 18 deg beam is -6 dB two-way
    res = flux.compute_flux(echo, make_env(), make_axis(layers, 3, al), make_sizes(layers, 1e-7, 1e-6),
                            0.25, 13.0, seabed_range_m=np.array([20.0, 20.0, 4.6]))
    assert res.valid[0].tolist() == [True, False, True]
    assert res.valid[2].tolist() == [True, False, False]
    assert np.isnan(res.n_flow_mol_s[0, 1])
    relaxed = flux.compute_flux(echo, make_env(), make_axis(layers, 3, al), make_sizes(layers, 1e-7, 1e-6),
                                0.25, 13.0, min_beam_db=-6.1)
    assert relaxed.valid.all()


def test_make_layers():
    g = flux.make_layers(12.1)
    assert g.edges_m[0] == 3.0 and g.edges_m[-1] == 11.5


def test_per_sample_equals_axis_when_all_samples_share_one_angle():
    echo = uniform_echogram(1e-5)
    echo.theta_al_deg = np.full_like(echo.sv_db, 4.0)
    layers = LayerGrid(np.array([6.0, 6.5, 7.0]))
    args = (echo, make_env(), make_axis(layers, 3, 4.0), make_sizes(layers, 1e-7, 1e-6), 0.25, 13.0)
    on_axis = flux.compute_flux(*args)
    per_sample = flux.compute_flux(*args, compensation="sample")
    np.testing.assert_allclose(per_sample.sigma_sum_m2, on_axis.sigma_sum_m2, rtol=1e-12)
    with pytest.raises(ValueError):
        flux.compute_flux(*args, compensation="other")


def test_per_sample_noise_only_averages_to_zero():
    echo = uniform_echogram(1e-6)
    echo.theta_al_deg = np.full_like(echo.sv_db, 12.0)  # wild noise angles
    layers = LayerGrid(np.array([6.0, 6.5]))
    out = flux.layer_sigma_sum_per_sample(echo, layers, np.ones((3, 1)),
                                          noise_sv_linear=np.full(echo.range_m.size, 1e-6))
    np.testing.assert_allclose(out, 0.0, atol=1e-18)


@pytest.mark.parametrize("noise_sv_db", [None, -100.0])
def test_per_sample_recovers_a_broad_stream_better_than_one_axis(noise_sv_db):
    """Laterally spread stream (0.4 m s.d.), dense: one angle per layer reads low."""
    sonar = syn.SonarConfig(noise_sv_db=noise_sv_db)
    stream = syn.BubbleStream(q_seabed_m3_s=50e-6 / 60, geometry=syn.StreamGeometry.vertical(0.0, 0.0),
                              release="poisson", rise_speed_sd_frac=0.05, lateral_sd_m=0.4)
    echo, truth = syn.simulate(stream, sonar, n_ping=2000, seed=1, store_observations=False)
    layers = truth.layers
    noise = None
    if noise_sv_db is not None:
        r = echo.range_m
        noise = 10 ** ((noise_sv_db + 20 * np.log10(r) + 2 * sonar.absorption_db_m * (r - 1.0)) / 10)
    axis_b = np.ones((2000, layers.n))  # true stream centre is on axis
    true_sum = truth.sigma_sum_m2.mean(axis=0)
    per_sample = flux.layer_sigma_sum_per_sample(echo, layers, axis_b, noise).mean(axis=0)
    one_axis = flux.layer_integral(echo, layers, noise).mean(axis=0)
    err_sample = 10 * np.log10(per_sample / true_sum)
    err_axis = 10 * np.log10(one_axis / true_sum)
    assert err_axis.mean() < -1.0
    assert -0.8 < err_sample.mean() < 0.3


# --------------------------------------------------------------------------- gate G2 (oracle)
GEOMETRIES = {
    "on-axis": syn.StreamGeometry.vertical(0.0, 0.0),
    "5deg-constant": syn.StreamGeometry.constant_angle(5.0, 0.0),
    "vertical-offset": syn.StreamGeometry.vertical(0.7, 0.0),  # 3.2 to 13 deg over the window
}


def run_oracle(geometry, q_ml_min, noise_sv_db, n_ping=None, seed=3):
    # A sparse stream needs a longer record: with 200 s (about 80 bubbles) the realised size
    # sample alone scatters the ratio by about 6 % about the expectation.
    n_ping = n_ping or (8000 if q_ml_min < 10 else 2000)
    sonar = syn.SonarConfig(noise_sv_db=noise_sv_db)
    stream = syn.BubbleStream(q_seabed_m3_s=q_ml_min * 1e-6 / 60, geometry=geometry,
                              release="poisson", rise_speed_sd_frac=0.05)
    echo, truth = syn.simulate(stream, sonar, n_ping=n_ping, seed=seed, store_observations=False)
    layers = truth.layers
    noise = None
    if noise_sv_db is not None:
        r = echo.range_m
        noise = 10 ** ((noise_sv_db + 20 * np.log10(r) + 2 * sonar.absorption_db_m * (r - 1.0)) / 10)
    res = flux.compute_flux(
        echo, make_env(stream.temperature_c, stream.density_kg_m3),
        make_axis(layers, n_ping, truth.layer_theta_al_deg[None, :], truth.layer_theta_at_deg[None, :]),
        make_sizes(layers, truth.layer_mean_volume_m3, truth.layer_mean_sigma_m2),
        truth.rise_speed_eff_m_s, stream.seabed_depth_m, noise_sv_linear=noise)
    ratio = flux.layer_profile(res) / truth.layer_n_flow_mol_s
    return ratio[res.valid.any(axis=0)]


@pytest.mark.parametrize("name", list(GEOMETRIES))
@pytest.mark.parametrize("q_ml_min", [2.0, 50.0])
def test_g2_oracle_noise_free(name, q_ml_min):
    ratio = run_oracle(GEOMETRIES[name], q_ml_min, None)
    assert ratio.size >= 6
    assert abs(ratio.mean() - 1) < 0.05
    assert np.all(np.abs(ratio - 1) < 0.10)


@pytest.mark.parametrize("q_ml_min", [2.0, 50.0])
def test_g2_oracle_with_noise(q_ml_min):
    ratio = run_oracle(GEOMETRIES["5deg-constant"], q_ml_min, -100.0)
    assert abs(ratio.mean() - 1) < 0.15
