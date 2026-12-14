"""Quality gate G2, sizing half: single-target sizes -> <V>/<sigma> -> molar flow (synthetic).

Chain: gasflux.synthetic (stream with a known lognormal size distribution, scattering through
gasflux.scattering.build_size_model + synthetic.sigma_callable_from_size_model) -> targets
(detection, layer statistics, overlap correction) -> gasflux.flux.compute_flux.
Stream axis and rise speed are ORACLE values (truth), because gasflux.stream_axis (2.2) and
gasflux.rise_velocity (2.4) are not ready; so these tests isolate the sizing error.
Station-like sonar: 64 us sampling, taper slope 0.2232, 17.1 deg beam, transducer at 0.82 m,
seabed 13 m. Noise: -99 dB Sv at 1 m (mean noise of EK-02/04/06 at 450 W, stand-in estimate
from targets.noise_ts_db). rise_speed_sd_frac = 0.05; the flow is compared with the REALISED
flow (truth.layer_n_flow_mol_s).

Gate: noise-free +-5 %, noisy +-15 % on the mean over layers of the molar flow ratio.
Results on 2026-12-04 (mean over 17 layers; per-layer range in brackets):

* plain estimator (no correction), sparse 2 mL/min: chi 1.8 +14 %, sphere +28 %: FAILS.
* overlap-corrected, sparse: chi 1.8 -2 % (-11..+2 %), sphere 0 % (-15..+9 %): passes.
* dense 50 mL/min (17 bubbles per 0.5 m layer): plain +160 %, corrected +150 %: FAILS
  (single-target sizing is dominated by unresolved echoes; the first-order correction does not
  reach). Marked xfail(strict).
"""
import numpy as np
import pytest

from gasflux import flux
from gasflux import scattering as S
from gasflux import synthetic as syn
from gasflux import targets as T
from gasflux.constants import G, P_ATM
from gasflux.types import Environment, SizeModel, StreamAxis

A_GRID = np.geomspace(0.3e-3, 10e-3, 50)
DEPTHS = np.array([1.0, 7.0, 13.5])
NOISE_SV_DB = -99.0
SONAR = dict(sample_interval_s=6.4e-5, taper_slope=0.2232, beamwidth_al_deg=17.1,
             beamwidth_at_deg=17.1, transducer_depth_m=0.82)
SETTINGS = T.DetectionSettings(ts_threshold_db=-70.0, taper_slope=0.2232, max_range_m=11.5)


def make_env():
    z = np.linspace(0.0, 25.0, 251)
    one = np.ones_like(z)
    return Environment(z, 0 * one, 34.7 * one, 1440 * one, 1027 * one, P_ATM + 1027 * G * z,
                       0.0098 * one, 40e3)


ENV = make_env()


@pytest.fixture(scope="session")
def size_models(request):
    """chi = 1 (sphere) and constant chi = 1.8 (video), tilt SD 17.5 deg; cached on disk."""
    out = {}
    d = request.config.cache.mkdir("gasflux_size_models")
    for law in ("sphere", "constant"):
        f = d / f"{law}_{S.CHI_VIDEO}_{S.TILT_SD_DEG}_v1.npz"
        if f.exists():
            sig = np.load(f)["sig"]
        else:
            m = S.build_size_model(ENV, DEPTHS, A_GRID, S.AspectRatioModel(law, S.CHI_VIDEO))
            sig = m.sigma_bs_m2
            np.savez(f, sig=sig)
        chi = 1.0 if law == "sphere" else S.CHI_VIDEO
        out[law] = SizeModel(A_GRID, DEPTHS, sig, np.full_like(sig, chi), law,
                             S.make_inverter(A_GRID, DEPTHS, sig))
    return out


_CACHE: dict = {}


def run_case(models, law, q_ml_min, angle, noise, n_ping=None, seed=1):
    key = (law, q_ml_min, angle, noise, n_ping, seed)
    if key in _CACHE:
        return _CACHE[key]
    model = models[law]
    n_ping = n_ping or (3000 if q_ml_min <= 5 else 1500)
    sonar = syn.SonarConfig(noise_sv_db=noise, **SONAR)
    stream = syn.BubbleStream(q_seabed_m3_s=q_ml_min * 1e-6 / 60,
                              geometry=syn.StreamGeometry.constant_angle(angle, 0.0),
                              release="poisson", rise_speed_sd_frac=0.05)
    echo, truth = syn.simulate(stream, sonar, n_ping=n_ping, seed=seed,
                               sigma_bs=syn.sigma_callable_from_size_model(model))
    layers = truth.layers
    noise_lin = nts = None
    if noise is not None:
        r = echo.range_m
        noise_lin = 10 ** ((noise + 20 * np.log10(r) + 2 * sonar.absorption_db_m * (r - 1.0)) / 10)
        nts = T.noise_ts_db(echo)
    cand = T.find_candidates(echo, SETTINGS, nts)
    tg = T.to_target_set(echo, cand)
    depths = T.layer_depths(tg, layers, echo.transducer_depth_m)
    plain = T.layer_size_stats(tg, layers, model, echo.transducer_depth_m, depths)
    shape = (n_ping, layers.n)
    al = np.broadcast_to(truth.layer_theta_al_deg, shape).copy()
    at = np.broadcast_to(truth.layer_theta_at_deg, shape).copy()
    axis = StreamAxis(layers, al, at, np.ones(shape, int), np.ones(shape, bool))
    ss = T.sigma_sum_per_layer(echo, layers, al, at, noise_lin)
    corr, info = T.overlap_correction(echo, cand, plain, model, ss, settings=SETTINGS,
                                      noise_ts=nts, depths_m=depths)
    # realised truth: presence-weighted means over the bubbles in each layer
    o = truth.observations
    li = np.searchsorted(layers.edges_m, o["range_m"], side="right") - 1
    ok = (li >= 0) & (li < layers.n)
    cnt = np.bincount(li[ok], None, layers.n)
    v_true = np.bincount(li[ok], 4 / 3 * np.pi * o["a_eq_m"][ok] ** 3, layers.n) / cnt
    s_true = np.bincount(li[ok], o["sigma_bs_m2"][ok], layers.n) / cnt

    def flow_ratio(stats):
        res = flux.compute_flux(echo, ENV, axis, stats, truth.rise_speed_eff_m_s,
                                stream.seabed_depth_m, noise_sv_linear=noise_lin)
        return flux.layer_profile(res) / truth.layer_n_flow_mol_s

    out = dict(
        plain_V=plain.mean_volume_m3 / v_true, plain_S=plain.mean_sigma_bs_m2 / s_true,
        plain_R=plain.volume_per_sigma_m / (v_true / s_true), plain_F=flow_ratio(plain),
        corr_V=corr.mean_volume_m3 / v_true, corr_S=corr.mean_sigma_bs_m2 / s_true,
        corr_R=corr.volume_per_sigma_m / (v_true / s_true), corr_F=flow_ratio(corr),
        n_targets=plain.n_targets, bubbles_per_layer=float(np.mean(cnt) / n_ping),
        long_fraction=float(cand.long_echo.mean()), info=info,
        median_a_true=float(np.median(o["a_eq_m"][ok])),
        median_a_meas=float(np.median(np.concatenate(plain.a_eq_m))),
    )
    _CACHE[key] = out
    return out


def gate(noise):
    return 0.05 if noise is None else 0.15


CASES = [(law, ang, noise) for law in ("constant", "sphere") for ang in (0.0, 5.0)
         for noise in (None, NOISE_SV_DB)]


@pytest.mark.parametrize("law,angle,noise", CASES)
def test_g2_sizes_sparse_corrected(size_models, law, angle, noise):
    r = run_case(size_models, law, 2.0, angle, noise)
    f = r["corr_F"]
    assert np.isfinite(f).sum() >= 15
    assert abs(np.nanmean(f) - 1) < gate(noise), np.round(f, 3)
    assert np.nanmax(np.abs(f - 1)) < 0.20  # per layer (sampling of ~100 bubbles per layer)
    # the size distribution itself: median radius of the targets within 3 %
    assert abs(r["median_a_meas"] / r["median_a_true"] - 1) < 0.03


@pytest.mark.xfail(strict=True, reason="plain single-target sizing is biased +14 % (chi 1.8) "
                   "to +28 % (sphere) by unresolved pairs even at 2 mL/min")
@pytest.mark.parametrize("law", ["constant", "sphere"])
def test_g2_sizes_sparse_plain_fails(size_models, law):
    r = run_case(size_models, law, 2.0, 0.0, None)
    assert abs(np.nanmean(r["plain_F"]) - 1) < 0.05


@pytest.mark.xfail(strict=True, reason="dense stream (17 bubbles per 0.5 m layer): echoes are "
                   "sums of unresolved bubbles; <V>/<sigma> is ~2.5x too high, also corrected")
@pytest.mark.parametrize("law,angle,noise", [("constant", 0.0, None), ("constant", 5.0, NOISE_SV_DB),
                                             ("sphere", 0.0, None)])
def test_g2_sizes_dense(size_models, law, angle, noise):
    r = run_case(size_models, law, 50.0, angle, noise)
    assert abs(np.nanmean(r["corr_F"]) - 1) < gate(noise)


def test_overlap_bias_grows_with_density(size_models):
    """Plain <V>/<sigma> bias versus bubbles per 0.5 m layer (chi 1.8, on axis, noise free)."""
    rows = []
    for q in (0.5, 2.0, 10.0, 50.0):
        r = run_case(size_models, "constant", q, 0.0, None)
        rows.append((r["bubbles_per_layer"], np.nanmean(r["plain_R"]), np.nanmean(r["corr_R"]),
                     r["long_fraction"]))
    rows = np.array(rows)
    print("\nbubbles/layer  plain R  corrected R  long-echo fraction")
    for row in rows:
        print("  ".join(f"{v:8.3f}" for v in row))
    assert np.all(np.diff(rows[:, 1]) > 0)  # bias grows with density
    assert rows[0, 1] < 1.08 and rows[-1, 1] > 2.0
    assert abs(rows[1, 2] - 1) < 0.05  # corrected: fine at 0.7 bubble per layer
    assert rows[2, 2] > 1.2  # ... but not at 3.4 (documented limit)
