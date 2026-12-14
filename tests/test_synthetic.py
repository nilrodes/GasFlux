"""Tests of the synthetic forward model against analytic expectations (work package 1.4)."""
import numpy as np
import pytest
from scipy import integrate

from gasflux import synthetic as syn
from gasflux.constants import G, P_ATM, R_GAS
from gasflux.types import Echogram, LayerGrid, SizeModel

CFG = syn.SonarConfig()


def layer_integral(eg: Echogram, edges):
    """sum s_v * Psi * r^2 * dr per ping and range layer [n_ping, n_layer]."""
    psi = 10 ** (eg.beam.psi_db / 10)
    w = 10 ** (eg.sv_db / 10) * psi * eg.range_m**2 * eg.dr
    idx = np.searchsorted(edges, eg.range_m, side="right") - 1
    out = np.zeros((eg.sv_db.shape[0], len(edges) - 1))
    for i in range(len(edges) - 1):
        out[:, i] = w[:, idx == i].sum(axis=1)
    return out


# ---------------------------------------------------------------------------------- beam
def test_beam_pattern_reference_values():
    assert syn.beam_pattern(0, 0, 18, 18) == pytest.approx(1.0)
    assert syn.beam_pattern(9, 0, 18, 18) == pytest.approx(0.25, rel=1e-4)  # half one-way width
    assert syn.beam_pattern(0, 9, 18, 18) == pytest.approx(0.25, rel=1e-4)
    # offsets shift the pattern only
    assert syn.beam_pattern(1, -2, 18, 18, 1, -2) == pytest.approx(1.0)
    th = np.linspace(0, 26, 200)
    for phi in np.radians([0, 20, 45, 70]):
        b = syn.beam_pattern(th * np.cos(phi), th * np.sin(phi), 18, 18)
        assert np.all(np.diff(b) <= 0)
    assert syn.beam_pattern(30, 0, 18, 18) == 0.0


def test_psi_equals_independent_solid_angle_integral():
    for bw_al, bw_at, off in [(18, 18, 0.0), (7, 7, 0.0), (18, 16, 1.0)]:
        psi = syn.equivalent_beam_angle_sr(bw_al, bw_at, off, -off)

        # independent quadrature in polar angles (theta from the face normal, phi azimuth)
        def f(theta, phi):
            st = np.sin(theta)
            al = np.degrees(np.arcsin(st * np.cos(phi)))
            at = np.degrees(np.arcsin(st * np.sin(phi)))
            return syn.beam_pattern(al, at, bw_al, bw_at, off, -off) * st

        tmax = np.radians(1.5 * max(bw_al, bw_at) + 2 * abs(off) + 1)
        ref, _ = integrate.dblquad(f, 0, 2 * np.pi, 0, tmax, epsabs=1e-10, epsrel=1e-7)
        assert psi == pytest.approx(ref, rel=2e-3)
    # BeamParams carries the same value; close to the Simrad rule of thumb
    assert 10 ** (CFG.beam_params().psi_db / 10) == pytest.approx(CFG.psi_sr())
    assert CFG.beam_params().psi_db == pytest.approx(10 * np.log10(18 * 18 / 5800), abs=0.3)


# ---------------------------------------------------------------------------- calibration
@pytest.mark.parametrize("j", [150, 400, 650])
def test_single_target_ts_on_axis(j):
    r = (j + 1) * CFG.dr  # exactly on a sample
    sigma = 2.3e-6
    eg = syn.render_echogram(CFG, 1, [0], [r], [0.0], [0.0], [sigma])
    k = int(np.argmax(eg.ts_db[0]))
    assert k == j
    assert eg.ts_db[0, k] == pytest.approx(10 * np.log10(sigma), abs=0.01)
    assert abs(eg.theta_al_deg[0, k]) < 1e-6 and abs(eg.theta_at_deg[0, k]) < 1e-6


def test_single_target_ts_off_grid_and_off_axis():
    rng = np.random.default_rng(3)
    n = 200
    r = rng.uniform(3, 12, n)
    al = rng.uniform(-8, 8, n)
    at = rng.uniform(-8, 8, n)
    sig = 10 ** rng.uniform(-6, -4, n)
    eg = syn.render_echogram(CFG, n, np.arange(n), r, al, at, sig)
    k = np.argmax(eg.ts_db, axis=1)
    peak = eg.ts_db[np.arange(n), k]
    expect = 10 * np.log10(sig * CFG.B(al, at))
    err = peak - expect
    # scalloping loss of the sampled compressed peak only: 0 ... -0.5 dB
    assert err.max() < 0.02 and err.min() > -0.5
    np.testing.assert_allclose(eg.theta_al_deg[np.arange(n), k], al, atol=1e-6)
    np.testing.assert_allclose(eg.theta_at_deg[np.arange(n), k], at, atol=1e-6)


@pytest.mark.parametrize("r,al,at", [(4.0, 0, 0), (7.31, 5, 0), (11.2, -3, 6), (9.0, 9, 0)])
def test_sv_integral_single_scatterer_equals_sigma_B(r, al, at):
    sigma = 1.7e-6
    eg = syn.render_echogram(CFG, 1, [0], [r], [al], [at], [sigma])
    I = layer_integral(eg, np.array([r - 1.0, r + 1.0]))[0, 0]
    assert I == pytest.approx(sigma * CFG.B(al, at), rel=2e-3)


def test_two_overlapping_scatterers_interfere_but_conserve_energy_on_average():
    # two targets 0-10 cm apart (pulses overlap): individual pings interfere, but the average
    # over random separations is the incoherent sum
    n = 4000
    rng = np.random.default_rng(1)
    r1 = 8.0 + rng.uniform(0, 0.05, n)
    d = rng.uniform(0.0, 0.10, n)
    ping = np.r_[np.arange(n), np.arange(n)]
    eg = syn.render_echogram(CFG, n, ping, np.r_[r1, r1 + d], np.zeros(2 * n), np.zeros(2 * n),
                             np.full(2 * n, 1e-6))
    I = layer_integral(eg, np.array([7.0, 9.2]))[:, 0]
    close = d < 0.03
    assert I[close].min() < 0.3e-6 and I[close].max() > 3.5e-6  # destructive and constructive
    assert I.mean() == pytest.approx(2e-6, rel=0.03)


# ---------------------------------------------------------------------------------- noise
@pytest.mark.parametrize("level,rref", [(-100.0, 1.0), (-80.0, 5.0)])
def test_noise_level_as_requested(level, rref):
    cfg = syn.SonarConfig(noise_sv_db=level, noise_ref_range_m=rref)
    n = 2000
    eg = syn.render_echogram(cfg, n, [], [], [], [], [], max_range_m=14.0, seed=5)
    mean_sv = 10 * np.log10(np.mean(10 ** (eg.sv_db / 10), axis=0))
    r = eg.range_m
    expect = level + 20 * np.log10(r / rref) + 2 * cfg.absorption_db_m * (r - rref)
    sel = r > 1.0
    # per-bin mean of 2000 exponential samples: SE 0.1 dB; the mean over bins is far tighter
    assert np.max(np.abs(mean_sv[sel] - expect[sel])) < 0.5
    assert np.mean(mean_sv[sel] - expect[sel]) == pytest.approx(0.0, abs=0.03)
    # noise-free echogram has no noise
    eg0 = syn.render_echogram(CFG, 2, [], [], [], [], [])
    assert np.all(eg0.sv_db < -250) and np.all(np.isnan(eg0.theta_al_deg))


def test_angle_noise_matches_split_beam_theory():
    cfg = syn.SonarConfig(noise_sv_db=-95.0)
    n, r, sigma = 1500, (500 + 1) * cfg.dr, 1e-6
    eg = syn.render_echogram(cfg, n, np.arange(n), np.full(n, r), np.full(n, 2.0), np.zeros(n),
                             np.full(n, sigma), seed=11)
    j = 500
    B = cfg.B(2.0, 0.0)
    psi = cfg.psi_sr()
    tau = eg.tau_compressed_s
    ts_noise = (cfg.noise_sv_db + 20 * np.log10(r) + 2 * cfg.absorption_db_m * (r - 1)
                + 20 * np.log10(r) + 10 * np.log10(psi * cfg.sound_speed * tau / 2))
    snr = 10 ** ((10 * np.log10(sigma * B) - ts_noise) / 10)
    assert 10 * np.log10(snr) == pytest.approx(20, abs=1)
    S = cfg.sensitivity(True)
    sd_theory = np.degrees(np.sqrt(2 / snr) / S)
    assert np.std(eg.theta_al_deg[:, j]) == pytest.approx(sd_theory, rel=0.12)
    assert np.std(eg.theta_at_deg[:, j]) == pytest.approx(sd_theory, rel=0.12)
    assert np.mean(eg.theta_al_deg[:, j]) == pytest.approx(2.0, abs=4 * sd_theory / np.sqrt(n) + 0.01)
    # mean power = signal + noise
    p_mean = np.mean(10 ** (eg.ts_db[:, j] / 10))
    assert p_mean == pytest.approx(sigma * B * (1 + 1 / snr), rel=0.03)


# ----------------------------------------------------------------------------- the stream
def _pressure(z, rho=1027.0):
    return P_ATM + rho * G * z


def test_molar_flow_constant_and_volume_expansion():
    st = syn.BubbleStream(q_seabed_m3_s=10e-6 / 60, release="regular",
                          radius=syn.RadiusDistribution.fixed(3e-3), temperature_c=1.0)
    eg, tr = syn.simulate(st, CFG, 1200, seed=2, store_observations=False)
    T = 274.15
    assert tr.n_flow_mol_s == pytest.approx(_pressure(13.0) * 10e-6 / 60 / (R_GAS * T))
    # in-situ volume flow ~ 1/P, x1.77 from 13 to 3 m; P*Q constant
    q = tr.q_insitu_m3_s
    assert q[0] / q[-1] == pytest.approx(_pressure(13) / _pressure(tr.depth_grid_m[0]), rel=1e-9)
    ratio_3_13 = _pressure(13) / _pressure(3)
    assert 1.75 < ratio_3_13 < 1.8
    np.testing.assert_allclose(tr.layer_q_m3_s * _pressure(tr.layer_depth_m),
                               tr.n_flow_mol_s * R_GAS * T, rtol=1e-12)
    np.testing.assert_allclose(tr.q_insitu_m3_s * _pressure(tr.depth_grid_m),
                               tr.n_flow_mol_s * R_GAS * T, rtol=1e-12)
    # realised moles flowing through every layer equal the nominal molar flow
    np.testing.assert_allclose(tr.layer_n_flow_mol_s, tr.n_flow_mol_s, rtol=0.01)
    # realised bubble volume in layers follows hydrostatic expansion
    obs_eg, obs = syn.simulate(st, CFG, 50, seed=2)
    o = obs.observations
    V = 4 / 3 * np.pi * o["a_eq_m"] ** 3
    np.testing.assert_allclose(V * _pressure(o["depth_m"]),
                               4 / 3 * np.pi * 3e-3**3 * _pressure(13.0), rtol=1e-12)


@pytest.mark.parametrize("mode", ["regular", "poisson", "bursty"])
def test_release_statistics_mean_rate(mode):
    st = syn.BubbleStream(q_seabed_m3_s=20e-6 / 60, release=mode, burst_mean_size=6.0)
    rng = np.random.default_rng(0)
    lam = st.bubble_rate()
    t = syn._release_times(st, lam, 0.0, 20000.0 / lam, rng)
    assert t.size / (20000.0 / lam) == pytest.approx(lam, rel=0.05 if mode == "bursty" else 0.025)
    gaps = np.diff(t)
    cv = gaps.std() / gaps.mean()
    expect_cv = {"regular": (0, 0.01), "poisson": (0.95, 1.05), "bursty": (1.5, 10)}[mode]
    assert expect_cv[0] <= cv <= expect_cv[1]


def _analytic_sigma_sum(st, cfg, dz, B, z, n=400_000, seed=9):
    """Q_z dz / (w <V>_z) <sigma>_z B with Monte Carlo number-weighted means."""
    a0 = st.radius.sample(np.random.default_rng(seed), n)
    a = a0 * (_pressure(st.seabed_depth_m) / _pressure(z)) ** (1 / 3)
    V = np.mean(4 / 3 * np.pi * a**3)
    s = np.mean(syn.placeholder_sigma_bs(a))
    Qz = st.n_flow() * R_GAS * st.T_k / _pressure(z)
    return Qz * dz / (st.rise_speed_m_s * V) * s * B


def test_expected_layer_sum_matches_closed_form():
    for geom, B_ax in [(syn.StreamGeometry.constant_angle(0, 0), 1.0),
                       (syn.StreamGeometry.constant_angle(5, 0), CFG.B(5, 0))]:
        st = syn.BubbleStream(q_seabed_m3_s=10e-6 / 60, geometry=geom)
        layers = syn.default_layers(st, CFG)
        ex = syn.expected_layer_sigma(st, CFG, layers)
        cos = np.cos(np.radians(5)) if B_ax < 1 else 1.0
        zc = CFG.transducer_depth_m + layers.centres_m * cos
        ref = np.array([_analytic_sigma_sum(st, CFG, 0.5 * cos, B_ax, z) for z in zc])
        np.testing.assert_allclose(ex["sigma_b"], ref, rtol=3e-3)
        np.testing.assert_allclose(ex["dz"], 0.5 * cos, rtol=1e-3)


def _regular_train_factor(D):
    """Coherent energy factor of an infinite regular train of equal scatterers (range step D):
    1 + 2 sum_k Re[C(2kD/c) exp(j 2 pi f_c 2kD/c)], C = normalised autocorrelation of R."""
    p = syn._Pulse.build(CFG)
    lag = np.arange(-6000, 6001) * 1e-7
    R0 = p(lag)
    out = 1.0
    for k in range(1, 10):
        dt = 2 * k * D / CFG.sound_speed
        C = np.sum(R0 * np.conj(p(lag - dt))) * 1e-7 / p.tau_eff_s
        out += 2 * np.real(C * np.exp(2j * np.pi * CFG.f_centre_hz * dt))
    return out


def test_steady_stream_regular_fixed_size_layer_integral():
    # nearly deterministic bubble field: expectation must hold to ~1 %
    st = syn.BubbleStream(q_seabed_m3_s=5e-6 / 60, release="regular",
                          radius=syn.RadiusDistribution.fixed(2.5e-3),
                          geometry=syn.StreamGeometry.constant_angle(5, 0))
    eg, tr = syn.simulate(st, CFG, 1500, seed=4, store_observations=False)
    ref = tr.expected_sigma_b_sum_m2
    np.testing.assert_allclose(tr.sigma_b_sum_m2.mean(0), ref, rtol=0.02)
    assert tr.sigma_b_sum_m2.mean(0).sum() == pytest.approx(ref.sum(), rel=0.01)
    np.testing.assert_allclose(tr.layer_n_flow_mol_s, tr.n_flow_mol_s, rtol=0.02)
    # a regular train with one rise speed is a frozen coherent array: echo integration is
    # biased by the analytic train factor (pulse side lobes, spacing w/lambda ~ 0.2 m)
    I = layer_integral(eg, tr.layers.edges_m)
    D = st.rise_speed_m_s / st.bubble_rate()
    f = _regular_train_factor(D)
    assert abs(f - 1) > 0.05
    assert I.mean(0).sum() / ref.sum() == pytest.approx(f, rel=0.02)


@pytest.mark.parametrize("q_ml_min,geom", [(10.0, (0, 0)), (60.0, (0, 0)), (60.0, (5, 0)),
                                           (30.0, (3, -4))])
def test_steady_poisson_stream_layer_integral_expectation(q_ml_min, geom):
    # 5 % rise-speed spread lets the relative bubble positions (and interference) evolve
    st = syn.BubbleStream(q_seabed_m3_s=q_ml_min * 1e-6 / 60, release="poisson",
                          rise_speed_sd_frac=0.05,
                          geometry=syn.StreamGeometry.constant_angle(*geom))
    n_ping = 2500
    eg, tr = syn.simulate(st, CFG, n_ping, seed=7, store_observations=False)
    ref = tr.expected_sigma_b_sum_m2
    I = layer_integral(eg, tr.layers.edges_m)
    # (a) echogram vs realised truth, ping by ping summed over layers: coherent overlap is
    #     unbiased in the mean
    assert I.sum() == pytest.approx(tr.sigma_b_sum_m2.sum(), rel=0.02)
    # (b) realised truth vs analytic expectation; statistical tolerance from the number of
    #     bubbles that crossed the window and the spread of sigma
    life = (st.seabed_depth_m - CFG.transducer_depth_m - 0.5) / st.rise_speed_eff()
    n_b = st.bubble_rate() * (n_ping * CFG.ping_interval_s + life)
    a = st.radius.quantiles()
    s = syn.placeholder_sigma_bs(a)
    rel_se = np.sqrt((1 + (s.std() / s.mean()) ** 2) / n_b)
    assert tr.sigma_b_sum_m2.mean(0).sum() == pytest.approx(ref.sum(), rel=3.5 * rel_se)
    assert I.mean(0).sum() == pytest.approx(ref.sum(), rel=3.5 * rel_se + 0.02)
    # number density per layer
    dens = tr.count.mean(0) / tr.layers.thickness_m
    assert dens.mean() == pytest.approx(tr.layer_number_density_per_m.mean(),
                                        rel=3.5 / np.sqrt(n_b))


def test_truth_geometry_and_angles_in_echogram():
    st = syn.BubbleStream(q_seabed_m3_s=3e-6 / 60, geometry=syn.StreamGeometry.vertical(0.8, -0.4))
    eg, tr = syn.simulate(st, CFG, 300, seed=1)
    # truth angles of a vertical offset stream follow asin(x/r)
    r = np.sqrt(0.8**2 + 0.4**2 + (tr.layer_depth_m - CFG.transducer_depth_m) ** 2)
    np.testing.assert_allclose(tr.layer_theta_al_deg, np.degrees(np.arcsin(0.8 / r)), rtol=1e-6)
    np.testing.assert_allclose(tr.layer_theta_at_deg, np.degrees(np.arcsin(-0.4 / r)), rtol=1e-6)
    np.testing.assert_allclose(tr.layer_dz_m * (tr.layer_depth_m - CFG.transducer_depth_m) / r,
                               0.5, rtol=2e-3)
    # energy-weighted echogram angles near the stream follow the truth
    o = tr.observations
    sel = o["range_m"] > 4
    p, rr = o["ping"][sel], o["range_m"][sel]
    j = np.rint(rr / eg.dr).astype(int) - 1
    np.testing.assert_allclose(np.nanmedian(eg.theta_al_deg[p, j]),
                               np.median(o["theta_al_deg"][sel]), atol=0.3)
    np.testing.assert_allclose(np.nanmedian(eg.theta_at_deg[p, j]),
                               np.median(o["theta_at_deg"][sel]), atol=0.3)
    # format
    assert isinstance(eg, Echogram)
    assert eg.sv_db.shape == eg.ts_db.shape == eg.theta_al_deg.shape == (300, eg.range_m.size)
    assert eg.ping_time.dtype == np.dtype("datetime64[ns]")
    assert np.allclose(np.diff(eg.range_m), eg.dr)
    assert eg.f_start_hz == 35e3 and eg.f_stop_hz == 45e3 and eg.pulse_length_s == 0.512e-3
    assert 0.5e-4 < eg.tau_compressed_s < 2e-4


def test_sigma_callable_from_size_model():
    m = SizeModel(a_eq_m=np.array([1e-3, 2e-3, 3e-3]), depth_m=np.array([0.0, 20.0]),
                  sigma_bs_m2=np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]),
                  chi=np.ones((2, 3)), label="t")
    f = syn.sigma_callable_from_size_model(m)
    a = np.array([1.5e-3, 2.5e-3, 5e-3])
    z = np.array([10.0, 5.0, 10.0])
    out = f(a, z)
    np.testing.assert_allclose(out[:2], [m.sigma_bs(1.5e-3, 10.0), m.sigma_bs(2.5e-3, 5.0)])
    assert np.isnan(out[2])
