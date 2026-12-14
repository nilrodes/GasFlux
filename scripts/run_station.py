"""Method A for one or more stations: raw-data cache -> flux per ping and layer -> outputs/<station>/.

    uv run python -m gasflux.rise_velocity          # first: rise speed per station
    uv run python scripts/run_station.py [EK-07 ...] # default: all analysis stations

All results are PROVISIONAL: the synthetic flux-recovery test fails for dense streams (README).

Sizes are the acoustic single-target radii (decided by Nil, 2026-12-04). Variants:

geometry (changes Sigma sigma)          sizes (changes <V>/<sigma_bs>)
  axis3     single axis, B >= -3 dB       chi18     chi 1.8, plain single targets (central)
  axis6     single axis, B >= -6 dB       chi18ov   chi 1.8, first-order overlap correction
  sample15  per-sample, cap 15 dB
  sample9   per-sample, cap 9 dB          chi23     chi 2.3
  sample24  per-sample, cap 24 dB         sphere    sphere
  spread1   lateral-spread factor 1       chi18all  chi 1.8, no upper radius limit (table to 25 mm)
  spread2   lateral-spread factor 2

Targets whose radius exceeds MAX_BUBBLE_RADIUS_M (10 mm) are left out of <V>/<sigma_bs> (they are
taken as groups of bubbles; their energy stays in Sigma sigma). chi18all keeps them.

The flux is linear in <V>/<sigma_bs> per layer, so each geometry is computed once with a ratio of
1 and scaled by every size variant. "central" is (axis3, chi18); every other combination changes
one of the two from central.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gasflux import beam as beam_mod
from gasflux import flux, io, masks, scattering, stream_axis, targets
from gasflux import rise_velocity as rv
from gasflux.constants import MAX_BUBBLE_RADIUS_M, NO_LIMIT_RADIUS_M, SEABED_BACKSTEP_M
from gasflux.paths import REPO_ROOT, analysis_stations, load_stations
from gasflux.types import LayerGrid, LayerSizeStats, SizeModel

OUT = REPO_ROOT / "outputs"
MODEL_DEPTHS_M = np.array([1.0, 5.0, 9.0, 13.5, 17.5])
# name: (aspect-ratio law, chi, radius table). The table's upper end is the bubble radius limit.
RADII = np.geomspace(0.3e-3, MAX_BUBBLE_RADIUS_M, 50)
SHAPES = {"chi18": ("constant", 1.8, RADII), "chi23": ("constant", 2.3, RADII),
          "sphere": ("sphere", 1.0, RADII),
          "chi18all": ("constant", 1.8, np.geomspace(0.3e-3, NO_LIMIT_RADIUS_M, 90))}
TS_THRESHOLD_DB = -70.0  # single targets, uncompensated
MIN_LAYER_TARGETS = 30  # a layer with fewer accepted targets has no size statistics
MIN_LAYER_VALID = 0.10  # a layer enters the station value if valid in this fraction of pings
GEOMETRIES = {
    "axis3": dict(min_beam_db=-3.0),
    "axis6": dict(min_beam_db=-6.0),
    "sample15": dict(min_beam_db=-3.0, compensation="sample", sample_cap_db=15.0),
    "sample9": dict(min_beam_db=-3.0, compensation="sample", sample_cap_db=9.0),
    "sample24": dict(min_beam_db=-3.0, compensation="sample", sample_cap_db=24.0),
    "spread1": dict(min_beam_db=-3.0, spread_factor=1.0),
    "spread2": dict(min_beam_db=-3.0, spread_factor=2.0),
}
CENTRAL_GEOMETRY = {"EK-07": "axis3", "EK-06": "axis3", "EK-04": "axis6"}  # EK-04: stream rarely within -3 dB


def size_models(station, env, folder):
    models = {}
    for name, (law, chi, radii) in SHAPES.items():
        cache = folder / f"size_model_{name}.npz"
        if cache.exists():
            sigma = np.load(cache)["sigma_bs_m2"]
        else:
            shape = scattering.AspectRatioModel(law, chi)
            sigma = scattering.build_size_model(env, MODEL_DEPTHS_M, radii, shape).sigma_bs_m2
            np.savez(cache, sigma_bs_m2=sigma)
        models[name] = SizeModel(radii, MODEL_DEPTHS_M, sigma, np.full_like(sigma, chi), name,
                                 scattering.make_inverter(radii, MODEL_DEPTHS_M, sigma))
    return models


def range_rate_profile(station, range_m):
    """Measured range rate [m/s] at ``range_m``: linear between reliable depth windows."""
    summary = json.loads((OUT / "rise_velocity" / "rise_velocity_summary.json").read_text())[station]
    windows = summary["windows"]
    use = [w for w in windows[1:] if w["reliable"]] or windows[:1]
    centre = [0.5 * sum(w["range_m"]) for w in use]
    return np.interp(range_m, centre, [w["range_rate"] for w in use])


def prepared_chunks(station, m, cells, layers, spread_factor=0.0):
    """``(echo, positions, axis)`` of every 450 W chunk."""
    for echo in rv.station_chunks(station):
        pos = m.at(np.asarray(echo.meta["ping_index"]))
        use = ~m.exclude[pos]
        if not use.any():
            continue
        axis, _ = cells.to_axis(echo.ping_time, use=use, spread_factor=spread_factor)
        axis.valid &= use[:, None]
        yield echo, pos, axis


def replica_pulse(station, echo):
    """Compressed-pulse model from the transmit replica of the raw file behind ``echo``. It includes
    the WBT and pulse-compression filters, which lengthen the echo by about 5 % over an ideal chirp."""
    stem = Path(echo.meta["file"]).stem
    raw = io.RawFile(next(p for p in io.station_files(station) if p.stem == stem))
    pulse = targets.PulseModel.from_replica(raw.ytx, raw.fs_dec, echo.sound_speed, echo.dr)
    raw.close()
    return pulse


def run(station):
    t0 = time.time()
    folder = OUT / station
    folder.mkdir(parents=True, exist_ok=True)
    env = io.station_environment(station)
    models = size_models(station, env, folder)
    m = masks.build_station_masks(io.load_echograms(station))
    layers = m.layers()
    cells = stream_axis.station_stream_axis(io.load_echograms(station), m, layers)
    rate = range_rate_profile(station, layers.centres_m)

    # ---- pass 1: single targets and Sigma sigma
    settings = targets.DetectionSettings(ts_threshold_db=TS_THRESHOLD_DB, max_range_m=float(layers.edges_m[-1]))
    found, cand_range, cand_ok, cand_comp, sigma_sum = [], [], [], [], []
    template = pulse = None
    for echo, pos, axis in prepared_chunks(station, m, cells, layers):
        template = template or echo
        pulse = pulse or replica_pulse(station, echo)
        noise = m.noise.sv_linear(echo.range_m)
        noise_ts = (10 * np.log10(noise) + 20 * np.log10(np.maximum(echo.range_m, 1e-3))
                    + 10 * np.log10(10 ** (echo.beam.psi_db / 10) * echo.sound_speed * echo.tau_compressed_s / 2))
        c = targets.find_candidates(echo, settings, noise_ts, pulse=pulse)
        use = ~m.exclude[pos]
        bed = m.seabed_range_m[pos]
        keep = use[c.ping_index] & (c.range_m <= bed[c.ping_index] - SEABED_BACKSTEP_M)
        found.append(targets.to_target_set(echo, c, c.accepted & keep))
        cand_range.append(c.range_m[keep])
        cand_ok.append(c.accepted[keep])
        cand_comp.append(c.compensation_db[keep])
        b = beam_mod.two_way(echo.beam, axis.theta_al_deg, axis.theta_at_deg)
        ss = flux.layer_integral(echo, layers, noise) / b
        ok = axis.valid & (10 * np.log10(b) >= GEOMETRIES[CENTRAL_GEOMETRY[station]]["min_beam_db"])
        ok &= layers.edges_m[1:][None, :] <= bed[:, None] - SEABED_BACKSTEP_M
        sigma_sum.append(np.where(ok, ss, np.nan)[use])
    tg = targets.concat_targets(found)
    sigma_sum = np.concatenate(sigma_sum)
    cand = SimpleNamespace(range_m=np.concatenate(cand_range), accepted=np.concatenate(cand_ok),
                           compensation_db=np.concatenate(cand_comp), pulse=pulse)
    depths = targets.layer_depths(tg, layers, template.transducer_depth_m)

    # ---- size statistics
    stats, extra = {}, {}
    for name, model in models.items():
        stats[name] = targets.layer_size_stats(tg, layers, model, template.transducer_depth_m, depths)
    corrected, info = targets.overlap_correction(template, cand, stats["chi18"], models["chi18"], sigma_sum,
                                                 settings=settings, noise_ts=None, depths_m=depths,
                                                 n_sim_bubbles=4000)
    stats["chi18ov"] = corrected
    extra["bubbles_per_layer"] = info["bubbles_per_layer"]
    n_targets = stats["chi18"].n_targets
    ratios = {k: np.where(n_targets >= MIN_LAYER_TARGETS, s.volume_per_sigma_m, np.nan) for k, s in stats.items()}
    median_a = np.array([np.median(a) * 1e3 if a.size else np.nan for a in stats["chi18"].a_eq_m])
    diag = targets.layer_diagnostics(tg, stats["chi18"], models["chi18"], template.transducer_depth_m, depths)

    np.savez_compressed(folder / "targets.npz", **{k: getattr(tg, k) for k in (
        "ping_index", "range_m", "depth_m", "ts_uncomp_db", "ts_db", "theta_al_deg", "theta_at_deg",
        "compensation_db", "echo_length_ratio", "angle_sd_deg")})

    # ---- pass 2: flux for every geometry, ratio = 1
    seabed_range = float(np.nanmedian(m.seabed_range_m[~m.exclude]))
    seabed_depth = template.transducer_depth_m + seabed_range
    unit = LayerSizeStats(layers, n_targets, np.ones(layers.n), np.ones(layers.n), [], [])
    quantities = ("n_flow_mol_s", "q_seabed_m3_s", "q_stp_m3_s")
    series = {}
    for gname, geometry in GEOMETRIES.items():
        kw = dict(geometry)
        spread = kw.pop("spread_factor", 0.0)
        if spread:  # same pings and layers as central: effective angles must not change the selection
            kw["min_beam_db"] = -60.0
        parts = {q: [] for q in quantities}
        parts["valid"], parts["time"], parts["use"] = [], [], []
        for echo, pos, axis in prepared_chunks(station, m, cells, layers, spread):
            cos_t = np.cos(np.radians(beam_mod.off_axis_angle_deg(axis.theta_al_deg, axis.theta_at_deg)))
            res = flux.compute_flux(echo, env, axis, unit, rate[None, :] / cos_t, seabed_depth,
                                    noise_sv_linear=m.noise.sv_linear(echo.range_m),
                                    seabed_range_m=m.seabed_range_m[pos], **kw)
            use = ~m.exclude[pos]
            for q in quantities:
                parts[q].append(getattr(res, q)[use])
            parts["valid"].append(res.valid[use])
            parts["time"].append(np.asarray(echo.ping_time)[use])
        series[gname] = {k: np.concatenate(v) for k, v in parts.items() if v}
        if spread:
            series[gname]["valid"] &= series[CENTRAL_GEOMETRY[station]]["valid"]
        print(station, gname, "done", round(time.time() - t0), "s", flush=True)

    # ---- aggregate
    central_g = CENTRAL_GEOMETRY[station]
    combos = [(central_g, "chi18")]
    combos += [(g, "chi18") for g in GEOMETRIES if g != central_g]
    combos += [(central_g, s) for s in ratios if s != "chi18"]
    units = {"n_flow_mol_s": flux.MMOL_PER_MIN, "q_seabed_m3_s": flux.ML_PER_MIN, "q_stp_m3_s": flux.ML_PER_MIN}
    label = {"n_flow_mol_s": "mmol_min", "q_seabed_m3_s": "ml_min_seabed", "q_stp_m3_s": "ml_min_stp"}
    rows, headline = [], {}
    for g, s in combos:
        data = series[g]
        valid = data["valid"] & np.isfinite(ratios[s])[None, :]
        count = valid.sum(axis=0)
        fraction = count / len(valid)
        mean = {q: np.where(count > 0, np.where(valid, data[q], 0.0).sum(axis=0) / np.maximum(count, 1), np.nan)
                * ratios[s] * units[q] for q in quantities}
        used = fraction >= MIN_LAYER_VALID
        for k in range(layers.n):
            rows.append({"geometry": g, "sizes": s, "range_top_m": layers.edges_m[k],
                         "range_bottom_m": layers.edges_m[k + 1], "depth_m": round(float(depths[k]), 2),
                         "valid_fraction": round(float(fraction[k]), 3), "n_targets": int(n_targets[k]),
                         "volume_per_sigma_mm": round(float(ratios[s][k]) * 1e3, 2),
                         "in_station_value": bool(used[k]),
                         **{label[q]: float(f"{mean[q][k]:.4g}") for q in quantities}})
        w = np.where(used, count, 0)
        h = {"n_layers": int(used.sum())}
        for q in quantities:
            v = mean[q][used]
            h[label[q]] = float(np.sum(w[used] * v) / w.sum()) if used.any() else float("nan")
            h[label[q] + "_layer_range"] = [float(v.min()), float(v.max())] if used.any() else None
        if used.any():
            # same layers, first and second half of the record (gate G4)
            half = len(valid) // 2
            for tag, sl in (("first_half", slice(0, half)), ("second_half", slice(half, None))):
                c = valid[sl].sum(axis=0)
                x = np.where(valid[sl], data["n_flow_mol_s"][sl], 0.0).sum(axis=0) / np.maximum(c, 1)
                ww = np.where(used, c, 0)
                h["mmol_min_" + tag] = (float(np.sum(ww * np.nan_to_num(x * ratios[s])) / ww.sum() * flux.MMOL_PER_MIN)
                                        if ww.sum() else float("nan"))
        headline[f"{g}/{s}"] = h

    with open(folder / "layers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    central = series[central_g]
    valid = central["valid"] & np.isfinite(ratios["chi18"])[None, :]
    np.savez_compressed(folder / "central_series.npz", ping_time=central["time"], layer_edges_m=layers.edges_m,
                        valid=valid, n_flow_mol_s=np.where(valid, central["n_flow_mol_s"] * ratios["chi18"], np.nan))
    summary = {
        "station": station, "status": "PROVISIONAL (quality gates not passed)",
        "central": f"{central_g}/chi18", "primary": bool(load_stations()["stations"][station].get("primary")),
        "n_pings": int(len(valid)), "seabed_depth_m": round(seabed_depth, 2),
        "n_targets": int(len(tg.range_m)),
        "n_targets_above_radius_limit": int(np.nansum(diag["n_dropped"])),
        "layer_edges_m": layers.edges_m.tolist(), "range_rate_m_s": np.round(rate, 4).tolist(),
        "median_radius_mm": np.round(median_a, 2).tolist(),
        "bubbles_per_layer": np.round(extra["bubbles_per_layer"], 2).tolist(),
        "top5pct_volume_share": np.round(diag["top5_volume_share"], 2).tolist(),
        "settings": {"ts_threshold_db": TS_THRESHOLD_DB, "min_layer_targets": MIN_LAYER_TARGETS,
                     "min_layer_valid_fraction": MIN_LAYER_VALID,
                     "nominal_echo_length_m": round(pulse.nominal_length_m, 4)},
        "results": headline, "runtime_s": round(time.time() - t0),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(station, json.dumps(headline[f"{central_g}/chi18"]), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or analysis_stations():
        run(name)
