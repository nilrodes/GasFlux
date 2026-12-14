"""One-at-a-time sensitivities and a Monte Carlo for one station's central flux estimate.

    uv run python scripts/run_station.py EK-07     # first: outputs/EK-07/
    uv run python scripts/uncertainty.py [EK-07]   # -> outputs/EK-07/uncertainty.json

The flux is linear in <V>/<sigma_bs> per layer, so every change of the size basis is applied to the
saved single targets and the saved per-layer means; the echo integration is not repeated.

The Monte Carlo covers calibration, pulse-energy correction, beam widths, rise speed, ping sampling,
aspect ratio, tilt and the radius limit. It does NOT cover the two largest terms, the overlap bias of
the single-target sizes and the beam geometry (single axis versus per sample); those are handled as
scenarios (README). The equivalent beam angle cancels in Method A and has no term.
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

from gasflux import io, scattering
from gasflux.constants import MAX_BUBBLE_RADIUS_M, NO_LIMIT_RADIUS_M
from gasflux.paths import REPO_ROOT
from gasflux.types import SizeModel

OUT = REPO_ROOT / "outputs"
MODEL_DEPTHS_M = np.array([1.0, 5.0, 9.0, 13.5, 17.5])  # as in run_station.py
RADII = np.geomspace(0.3e-3, MAX_BUBBLE_RADIUS_M, 50)
RADII_ALL = np.geomspace(0.3e-3, NO_LIMIT_RADIUS_M, 90)
TILT_SD_CENTRAL_DEG = 17.5
GAIN_SD_DB = 0.12  # sphere gain, docs/calibration.md
PULSE_SD_DB = 0.10  # pulse-energy (Sa-type) correction
BEAMWIDTH_SD_REL = 0.022
RISE_SD_REL = 0.03
SAMPLING_SD_REL = 0.006
CHI_TRIANGLE = (1.5, 1.8, 2.3)  # video lower quartile, median, upper quartile
TILT_RANGE_DEG = (15.0, 20.0)  # video
N_DRAWS = 400_000
SEED = 20261204


def run(station="EK-07"):
    folder = OUT / station
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    central = summary["central"]
    geometry = central.split("/")[0]
    with open(folder / "layers.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["geometry"] == geometry and r["sizes"] == "chi18"]
    flow = np.array([float(r["mmol_min"]) for r in rows])
    weight = np.array([float(r["valid_fraction"]) for r in rows])
    weight = np.where(np.array([r["in_station_value"] == "True" for r in rows]), weight, 0.0)
    flow = np.where(weight > 0, flow, 0.0)
    depth = np.array([float(r["depth_m"]) for r in rows])
    targets = np.load(folder / "targets.npz")
    layer = np.searchsorted(summary["layer_edges_m"], targets["range_m"], side="right") - 1
    env = io.station_environment(station)

    def model_from(path, radii, chi):
        sigma = np.load(path)["sigma_bs_m2"]
        return SizeModel(radii, MODEL_DEPTHS_M, sigma, np.full_like(sigma, chi), path.stem,
                         scattering.make_inverter(radii, MODEL_DEPTHS_M, sigma))

    def model(chi, tilt):
        path = folder / f"size_model_chi{chi:g}_tilt{tilt:g}.npz"
        if not path.exists():
            built = scattering.build_size_model(env, MODEL_DEPTHS_M, RADII,
                                                scattering.AspectRatioModel("constant", chi), tilt_sd_deg=tilt)
            np.savez(path, sigma_bs_m2=built.sigma_bs_m2)
        return model_from(path, RADII, chi)

    base = model_from(folder / "size_model_chi18.npz", RADII, 1.8)
    unlimited = model_from(folder / "size_model_chi18all.npz", RADII_ALL, 1.8)

    def targets_of(size_model, ts_db, max_radius=None):
        """Accepted (radius, sigma_bs) per layer."""
        out = []
        for k in range(len(rows)):
            sigma = 10.0 ** (ts_db[layer == k] / 10.0)
            radius = np.asarray(size_model.radius(sigma, float(depth[k])), float) if sigma.size else sigma
            ok = np.isfinite(radius)
            if max_radius:
                ok &= radius <= max_radius
            out.append((radius[ok], sigma[ok]))
        return out

    def ratio(per_layer):
        return np.array([np.sum(4 / 3 * np.pi * a**3) / s.sum() if s.size else np.nan for a, s in per_layer])

    accepted = targets_of(base, targets["ts_db"])
    ratio0 = ratio(accepted)

    def value(r, sigma_scale=1.0):
        return float(np.nansum(weight * flow * r / ratio0) / weight.sum() * sigma_scale)

    central_value = value(ratio0)

    def factor(size_model=base, ts_db=targets["ts_db"], max_radius=None, sigma_scale=1.0):
        return value(ratio(targets_of(size_model, ts_db, max_radius)), sigma_scale) / central_value

    # sphere gain: TS and Sv shift together, so Sigma sigma and every single target scale alike
    shifts = [-0.5, -0.36, -0.24, -0.12, 0.0, 0.12, 0.24, 0.36, 0.5]
    gain = [factor(ts_db=targets["ts_db"] + d, sigma_scale=10 ** (d / 10)) for d in shifts]
    beam = {}
    for s in (1 - BEAMWIDTH_SD_REL, 1 + BEAMWIDTH_SD_REL):  # compensation scales as 1 / width^2
        ts = targets["ts_uncomp_db"] + targets["compensation_db"] / s**2
        stream = 10 ** (0.5 * (1 / s**2 - 1) / 10)  # about 0.5 dB compensation of the stream axis
        beam[f"{s:.3f}"] = factor(ts_db=ts, sigma_scale=stream)
    chi = {c: factor(model(c, TILT_SD_CENTRAL_DEG)) for c in (1.5, 2.0, 2.3)}
    tilt = {t: factor(model(1.8, t)) for t in (10.0, 25.0)}
    limit = {"8 mm": factor(max_radius=8e-3), "9 mm": factor(max_radius=9e-3), "none": factor(unlimited)}

    radius = np.concatenate([a for a, _ in accepted])
    sigma = np.concatenate([s for _, s in accepted])
    volume = 4 / 3 * np.pi * radius**3
    sizes = {
        "n": int(radius.size),
        "radius_mm_percentiles_5_50_95": np.round(np.percentile(radius, [5, 50, 95]) * 1e3, 2).tolist(),
        "radius_mm_mean": round(float(radius.mean()) * 1e3, 2),
        "radius_mm_volume_mean": round(float((volume.mean() / (4 / 3 * np.pi)) ** (1 / 3)) * 1e3, 2),
        "mean_volume_ml": round(float(volume.mean()) * 1e6, 3),
        "ts_of_mean_sigma_db": round(float(10 * np.log10(sigma.mean())), 2),
        "volume_per_sigma_mm": round(float(volume.sum() / sigma.sum()) * 1e3, 2),
        "single_volume_mean_radius_factor": float(
            (volume.mean() / np.interp((volume.mean() / (4 / 3 * np.pi)) ** (1 / 3), base.a_eq_m,
                                       base.sigma_bs_m2[2])) / (volume.sum() / sigma.sum())),
    }

    rng = np.random.default_rng(SEED)
    terms = {
        "calibration gain": np.interp(rng.normal(0, 2 * GAIN_SD_DB, N_DRAWS), shifts, gain),
        "pulse-energy correction": 10 ** (rng.normal(0, PULSE_SD_DB, N_DRAWS) / 10),
        "beam widths": 1 + rng.normal(0, 0.007, N_DRAWS),
        "rise speed": 1 + rng.normal(0, RISE_SD_REL, N_DRAWS),
        "ping sampling": 1 + rng.normal(0, SAMPLING_SD_REL, N_DRAWS),
        "aspect ratio": np.interp(rng.triangular(*CHI_TRIANGLE, N_DRAWS), [1.5, 1.8, 2.0, 2.3],
                                  [chi[1.5], 1.0, chi[2.0], chi[2.3]]),
        "tilt": np.interp(rng.uniform(*TILT_RANGE_DEG, N_DRAWS), [10.0, TILT_SD_CENTRAL_DEG, 25.0],
                          [tilt[10.0], 1.0, tilt[25.0]]),
        "radius limit": rng.uniform(limit["9 mm"], limit["none"], N_DRAWS),
    }
    total = np.prod(np.array(list(terms.values())), axis=0)
    result = {
        "station": station,
        "central": central,
        "central_mmol_min": round(central_value, 3),
        "factors": {"gain_shift_db": dict(zip(map(str, shifts), np.round(gain, 4).tolist())),
                    "beam_width": beam, "aspect_ratio": chi, "tilt_sd_deg": tilt, "radius_limit": limit},
        "sizes": sizes,
        "monte_carlo": {
            "draws": N_DRAWS, "seed": SEED,
            "mmol_min_5_50_95": np.round(central_value * np.percentile(total, [5, 50, 95]), 2).tolist(),
            "relative_sd_by_term_percent": {k: round(float(v.std() / v.mean() * 100), 1) for k, v in terms.items()},
            "excluded": ["overlap bias of single-target sizes", "beam geometry (single axis vs per sample)"],
        },
    }
    (folder / "uncertainty.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    run(*sys.argv[1:2])
