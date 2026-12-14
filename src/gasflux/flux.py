"""Method A: echo integration of a single bubble stream, scaled by its single-target size statistics.

For ping t and range layer z (docs/method.md):

1. ``I(t,z) = sum_samples s_v * Psi * r^2 * dr``                [m^2]  = sum_i sigma_bs_i * B_i
2. ``Sigma(t,z) = I / B(theta_stream(t,z))``                    [m^2]  = sum_i sigma_bs_i
3. ``Q(t,z) = w(z) * Sigma / dz * <V>_z / <sigma_bs>_z``        [m^3/s] at the layer pressure
4. ``n(t,z) = P(z) * Q / (R * T(z))``                           [mol/s]

``dz`` is the VERTICAL height of the layer along the stream. A bubble rising vertically at a
horizontal distance from the transducer crosses a range interval ``dr`` over a height
``dr / cos(theta)`` (because ``dr/dz = cos(theta)``), so ``dz = dr / cos(theta_stream)``.
The transducer face is assumed horizontal and the stream locally vertical.

``<V>_z`` and ``<sigma_bs>_z`` are number-weighted means over the bubbles present in the layer.
``w`` is the matching number-weighted mean VERTICAL rise speed of those bubbles (for a
spread of speeds independent of size, that is the harmonic mean of the speeds at release).

Gas is pure CH4, ideal. Surface tension (below 0.2 % of the pressure for a >= 1 mm) is neglected.
"""
from __future__ import annotations

import numpy as np

from gasflux import beam as beam_mod
from gasflux.constants import (
    LAYER_THICKNESS_M,
    MIN_BEAM_DB,
    MIN_RANGE_M,
    R_GAS,
    SAMPLE_COMP_CAP_DB,
    SAMPLE_COMP_SNR_DB,
    SEABED_BACKSTEP_M,
    STP_PRESSURE_PA,
    STP_TEMPERATURE_K,
    T0_K,
)
from gasflux.types import Echogram, Environment, FluxResult, LayerGrid, LayerSizeStats, StreamAxis

ML_PER_MIN = 6.0e7  # m^3/s -> mL/min
MMOL_PER_MIN = 6.0e4  # mol/s -> mmol/min


def make_layers(
    seabed_range_m: float,
    r_min_m: float = MIN_RANGE_M,
    thickness_m: float = LAYER_THICKNESS_M,
    backstep_m: float = SEABED_BACKSTEP_M,
) -> LayerGrid:
    """Whole layers from ``r_min_m`` down to at most ``seabed_range_m - backstep_m``."""
    n = int(np.floor((seabed_range_m - backstep_m - r_min_m) / thickness_m + 1e-9))
    if n < 1:
        raise ValueError("integration window is thinner than one layer")
    return LayerGrid(r_min_m + thickness_m * np.arange(n + 1))


def layer_weights(range_m: np.ndarray, layers: LayerGrid) -> np.ndarray:
    """``[n_range, n_layer]``: fraction of each range sample's bin that lies in each layer.

    Sample ``k`` represents the bin ``range_m[k] +- dr/2``.
    """
    dr = range_m[1] - range_m[0]
    lo = (range_m - 0.5 * dr)[:, None]
    hi = (range_m + 0.5 * dr)[:, None]
    overlap = np.minimum(hi, layers.edges_m[1:][None, :]) - np.maximum(lo, layers.edges_m[:-1][None, :])
    return np.clip(overlap / dr, 0.0, 1.0)


def layer_integral(echo: Echogram, layers: LayerGrid, noise_sv_linear: np.ndarray | None = None) -> np.ndarray:
    """``I(t,z) = sum s_v Psi r^2 dr`` per ping and layer [m^2].

    ``noise_sv_linear`` (``[n_range]`` or ``[n_ping, n_range]``, linear s_v) is subtracted
    before summing, without clipping, so that noise-only layers average to zero. NaN samples
    count as zero. Layers not fully covered by the echogram are NaN.
    """
    r = np.asarray(echo.range_m, float)
    dr = echo.dr
    sv = 10.0 ** (np.asarray(echo.sv_db, float) / 10.0)
    sv = np.where(np.isfinite(sv), sv, 0.0)
    if noise_sv_linear is not None:
        sv = sv - noise_sv_linear
    psi = beam_mod.psi_linear(echo.beam)
    shell = psi * r**2 * dr  # sample volume [m^3]
    out = (sv * shell) @ layer_weights(r, layers)
    covered = (layers.edges_m[:-1] >= r[0] - 0.5 * dr - 1e-9) & (layers.edges_m[1:] <= r[-1] + 0.5 * dr + 1e-9)
    out[:, ~covered] = np.nan
    return out


def layer_sigma_sum_per_sample(
    echo: Echogram,
    layers: LayerGrid,
    axis_b: np.ndarray,
    noise_sv_linear: np.ndarray | None = None,
    cap_db: float = SAMPLE_COMP_CAP_DB,
    min_snr_db: float = SAMPLE_COMP_SNR_DB,
) -> np.ndarray:
    """Second estimator of ``Sigma(t,z)``: every range sample compensated with its OWN angle.

    ``Sigma = sum s_v Psi r^2 dr / B(theta_sample)``, with the compensation capped at ``cap_db``.
    It does not assume that all bubbles of a layer share one angle, so it is not biased low for a
    laterally broad stream. It relies on the split-beam angle of each sample, which is a mixture
    when echoes overlap, and the result depends on the cap when much energy lies far off axis.

    With noise, samples less than ``min_snr_db`` above ``noise_sv_linear`` have unreliable angles;
    their (noise-subtracted) energy is compensated with the layer's stream-axis ``axis_b``
    ``[n_ping, n_layer]`` instead, which keeps noise-only layers averaging to zero.
    """
    r = np.asarray(echo.range_m, float)
    dr = echo.dr
    sv = 10.0 ** (np.asarray(echo.sv_db, float) / 10.0)
    sv = np.where(np.isfinite(sv), sv, 0.0)
    has_angle = np.isfinite(echo.theta_al_deg) & np.isfinite(echo.theta_at_deg)
    comp = beam_mod.compensation_db(
        echo.beam, np.where(has_angle, echo.theta_al_deg, 0.0), np.where(has_angle, echo.theta_at_deg, 0.0)
    )
    gain = 10.0 ** (np.minimum(comp, cap_db) / 10.0)
    signal = sv
    if noise_sv_linear is not None:
        signal = sv - noise_sv_linear
        has_angle = has_angle & (sv >= noise_sv_linear * 10.0 ** (min_snr_db / 10.0))
    shell = beam_mod.psi_linear(echo.beam) * r**2 * dr
    weights = layer_weights(r, layers)
    own = (np.where(has_angle, signal * gain, 0.0) * shell) @ weights
    rest = (np.where(has_angle, 0.0, signal) * shell) @ weights
    out = own + rest / axis_b
    covered = (layers.edges_m[:-1] >= r[0] - 0.5 * dr - 1e-9) & (layers.edges_m[1:] <= r[-1] + 0.5 * dr + 1e-9)
    out[:, ~covered] = np.nan
    return out


def compute_flux(
    echo: Echogram,
    env: Environment,
    axis: StreamAxis,
    sizes: LayerSizeStats,
    rise_speed_m_s: float | np.ndarray,
    seabed_depth_m: float,
    *,
    noise_sv_linear: np.ndarray | None = None,
    seabed_range_m: np.ndarray | None = None,
    backstep_m: float = SEABED_BACKSTEP_M,
    min_beam_db: float = MIN_BEAM_DB,
    compensation: str = "axis",
    sample_cap_db: float = SAMPLE_COMP_CAP_DB,
    sample_snr_db: float = SAMPLE_COMP_SNR_DB,
) -> FluxResult:
    """Method A flux per ping and layer.

    Parameters
    ----------
    rise_speed_m_s : vertical rise speed: scalar, ``[n_layer]`` or ``[n_ping, n_layer]``. For a
        measured range rate pass ``range_rate / cos(theta_stream)`` per ping and layer; then
        ``w / dz`` is exactly ``range_rate / thickness``.
    seabed_depth_m : depth at which ``q_seabed_m3_s`` is expressed.
    seabed_range_m : optional ``[n_ping]`` detected seabed range; layers reaching below
        ``seabed_range - backstep`` are invalid for that ping.
    min_beam_db    : layers with two-way ``B(theta_stream)`` below this are invalid.
    compensation   : ``"axis"`` (agreed Method A: one stream angle per layer) or ``"sample"``
                     (:func:`layer_sigma_sum_per_sample`, second estimate). Validity, depth and
                     ``dz`` come from the stream axis in both, so the two are directly comparable.
    """
    layers = axis.layers
    n_ping, n_layer = len(echo.ping_time), layers.n
    if not np.allclose(layers.edges_m, sizes.layers.edges_m):
        raise ValueError("size statistics and stream axis use different layers")
    if axis.theta_al_deg.shape != (n_ping, n_layer):
        raise ValueError("stream axis does not match the echogram")

    integral = layer_integral(echo, layers, noise_sv_linear)
    b = beam_mod.two_way(echo.beam, axis.theta_al_deg, axis.theta_at_deg)
    valid = axis.valid & np.isfinite(integral) & (10.0 * np.log10(b) >= min_beam_db - 1e-9)
    if seabed_range_m is not None:
        limit = np.asarray(seabed_range_m, float)[:, None] - backstep_m
        valid &= layers.edges_m[1:][None, :] <= limit + 1e-9

    cos_theta = np.cos(np.radians(beam_mod.off_axis_angle_deg(axis.theta_al_deg, axis.theta_at_deg)))
    depth = echo.transducer_depth_m + layers.centres_m[None, :] * cos_theta
    dz = layers.thickness_m[None, :] / cos_theta
    w = np.asarray(rise_speed_m_s, float)
    w = np.broadcast_to(w, (n_ping, n_layer) if w.ndim == 2 else (n_layer,))
    ratio = sizes.volume_per_sigma_m[None, :]
    valid &= np.isfinite(ratio) & np.isfinite(np.atleast_2d(w))

    if compensation == "axis":
        sigma_sum = integral / b
    elif compensation == "sample":
        sigma_sum = layer_sigma_sum_per_sample(echo, layers, b, noise_sv_linear, sample_cap_db, sample_snr_db)
    else:
        raise ValueError(f"unknown compensation {compensation!r}")
    q = w * sigma_sum / dz * ratio
    pressure = env.at("pressure_pa", depth)
    temperature = env.at("temperature_c", depth) + T0_K
    moles = pressure * q / (R_GAS * temperature)
    p_bed = float(env.at("pressure_pa", seabed_depth_m))
    t_bed = float(env.at("temperature_c", seabed_depth_m)) + T0_K
    q_bed = moles * R_GAS * t_bed / p_bed
    q_stp = moles * R_GAS * STP_TEMPERATURE_K / STP_PRESSURE_PA

    def mask(a):
        return np.where(valid, a, np.nan)

    return FluxResult(
        station=echo.station,
        ping_time=echo.ping_time,
        layers=layers,
        sigma_sum_m2=mask(sigma_sum),
        q_layer_m3_s=mask(q),
        n_flow_mol_s=mask(moles),
        q_seabed_m3_s=mask(q_bed),
        q_stp_m3_s=mask(q_stp),
        valid=valid,
        meta={
            "seabed_depth_m": seabed_depth_m,
            "min_beam_db": min_beam_db,
            "compensation": compensation,
            **({"sample_cap_db": sample_cap_db, "sample_snr_db": sample_snr_db} if compensation == "sample" else {}),
        },
    )


def column_series(result: FluxResult, quantity: str = "n_flow_mol_s", min_layers: int = 1) -> np.ndarray:
    """Per-ping mean over the valid layers ``[n_ping]`` (each layer is an estimate of the same molar flow)."""
    values = getattr(result, quantity)
    count = result.valid.sum(axis=1)
    total = np.where(result.valid, values, 0.0).sum(axis=1)
    return np.where(count >= max(min_layers, 1), total / np.maximum(count, 1), np.nan)


def layer_profile(result: FluxResult, quantity: str = "n_flow_mol_s") -> np.ndarray:
    """Time mean per layer ``[n_layer]`` over the valid pings (NaN where a layer is never valid)."""
    values = getattr(result, quantity)
    count = result.valid.sum(axis=0)
    total = np.where(result.valid, values, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)
