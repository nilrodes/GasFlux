"""Manuscript figures from the station outputs.

    uv run python scripts/run_station.py EK-07     # first: outputs/EK-07/
    uv run python scripts/make_figures.py [EK-07]  # -> outputs/figures/Figure8_EK-07.png / .tif

Figure 8: CH4 flow rate (per ping, running mean, record mean) over the calibrated Sv echogram,
sharing the time axis. The depth axis (left) belongs to the echogram only; the flow rate has its
own axis on the right, with a second scale that is a unit conversion (1 mmol = 22.414 mL at STP).
The vertical position of the flow curve therefore has no relation to depth.
The layer-by-layer values are in outputs/<station>/layers.csv.
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np

from gasflux import io
from gasflux.constants import R_GAS, STP_PRESSURE_PA, STP_TEMPERATURE_K, STREAM_WINDOW_S
from gasflux.flux import MMOL_PER_MIN
from gasflux.paths import REPO_ROOT

OUT = REPO_ROOT / "outputs"
INK, MUTED = "#191919", "#666666"
MEAN_COLOUR = "#ff6b5e"  # record mean: stands out against viridis and the white running mean
ML_STP_PER_MMOL = R_GAS * STP_TEMPERATURE_K / STP_PRESSURE_PA * 1e3
SV_LIMITS_DB = (-65.0, -30.0)
TIME_BIN_S = 2.0
DEPTH_LIMITS_M = (2.0, 14.6)  # below the ice near field to just below the seabed echo
MAX_GAP_S = 2.0  # longer gaps break the lines


def echogram(station, bin_s=TIME_BIN_S, max_depth_m=15.0):
    """Mean linear Sv in time bins: ``(time edges, depth edges, sv_db[n_depth, n_time])``."""
    total = count = t0 = depth = None
    for echo in io.load_echograms(station):
        t = np.asarray(echo.ping_time)
        if t0 is None:
            t0 = t[0]
            keep = echo.transducer_depth_m + echo.range_m <= max_depth_m + 1e-9
            depth = echo.transducer_depth_m + echo.range_m[keep]
            dr = echo.dr
            total = np.zeros((0, keep.sum()))
            count = np.zeros((0, keep.sum()))
        i = ((t - t0) / np.timedelta64(1, "ms") / 1000.0 // bin_s).astype(int)
        if i.max() + 1 > len(total):
            pad = np.zeros((i.max() + 1 - len(total), total.shape[1]))
            total, count = np.vstack([total, pad]), np.vstack([count, pad])
        sv = 10.0 ** (np.asarray(echo.sv_db[:, keep], float) / 10.0)
        good = np.isfinite(sv)
        np.add.at(total, i, np.where(good, sv, 0.0))
        np.add.at(count, i, good.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        sv_db = 10.0 * np.log10(total / count)
    time_edges = t0 + (np.arange(len(total) + 1) * bin_s * 1000).astype("timedelta64[ms]")
    depth_edges = np.append(depth - 0.5 * dr, depth[-1] + 0.5 * dr)
    return time_edges, depth_edges, sv_db.T


def ping_series(station):
    """Per-ping flow [mmol/min] (mean of the valid layers), its running mean, and the record mean
    over all valid ping-layer cells (the station value)."""
    d = np.load(OUT / station / "central_series.npz")
    time, valid, flow = d["ping_time"], d["valid"], d["n_flow_mol_s"] * MMOL_PER_MIN
    used = valid.sum(axis=0) > 0
    valid, flow = valid[:, used], flow[:, used]
    count = valid.sum(axis=1)
    series = np.where(count > 0, np.where(valid, flow, 0.0).sum(axis=1) / np.maximum(count, 1), np.nan)
    seconds = (time - time[0]) / np.timedelta64(1, "ms") / 1000.0
    lo = np.searchsorted(seconds, seconds - STREAM_WINDOW_S / 2)
    hi = np.searchsorted(seconds, seconds + STREAM_WINDOW_S / 2, side="right")
    good = np.isfinite(series)
    total = np.concatenate([[0.0], np.cumsum(np.where(good, series, 0.0))])
    number = np.concatenate([[0], np.cumsum(good)])
    n = number[hi] - number[lo]
    inside = (seconds - STREAM_WINDOW_S / 2 >= -1e-6) & (seconds + STREAM_WINDOW_S / 2 <= seconds[-1] + 1e-6)
    running = np.where(inside & (n > 0.5 * (hi - lo)), (total[hi] - total[lo]) / np.maximum(n, 1), np.nan)
    gaps = np.flatnonzero(np.diff(seconds) > MAX_GAP_S) + 1
    running[gaps] = np.nan
    return time, series, running, float(flow[valid].mean())


def figure8(station="EK-07"):
    summary = json.loads((OUT / station / "summary.json").read_text(encoding="utf-8"))
    time_edges, depth_edges, sv_db = echogram(station)
    time, series, running, mean = ping_series(station)
    transducer = io.load_echogram(station, slice(0, 1)).transducer_depth_m
    edges = summary["layer_edges_m"]
    window = (transducer + edges[0], transducer + edges[-1])

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
                         "ytick.labelcolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(180 / 25.4, 115 / 25.4), layout="constrained")

    mesh = ax.pcolormesh(mdates.date2num(time_edges), depth_edges, sv_db, cmap="viridis",
                         vmin=SV_LIMITS_DB[0], vmax=SV_LIMITS_DB[1], rasterized=True, shading="flat")
    for z in window:
        ax.axhline(z, color="white", lw=0.8, ls=(0, (1, 2)))
    ax.set_ylim(DEPTH_LIMITS_M[1], DEPTH_LIMITS_M[0])
    ax.set_ylabel("Depth below ice surface (m)")
    x = mdates.date2num(time)
    ax.set_xlim(x[0], x[-1])
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel(f"Time (UTC), {str(time[0])[:10]}")
    bar = fig.colorbar(mesh, ax=ax, location="top", shrink=0.5, aspect=45, pad=0.02, extend="both")
    bar.set_label(r"$S_v$ (dB re 1 m$^{-1}$)", labelpad=3)
    bar.outline.set_linewidth(0.4)

    halo = [path_effects.Stroke(linewidth=2.8, foreground="black"), path_effects.Normal()]
    flow_ax = ax.twinx()
    flow_ax.plot(x, series, ls="none", marker=".", ms=1.3, mew=0, color="white", alpha=0.45,
                 rasterized=True)
    flow_ax.plot(x, running, color="white", lw=1.2, path_effects=halo)
    flow_ax.axhline(mean, color=MEAN_COLOUR, lw=1.1, ls=(0, (6, 3)), path_effects=halo, zorder=3)
    flow_ax.set_ylim(0.0, 10.0)
    flow_ax.set_ylabel(r"CH$_4$ flow rate (mmol min$^{-1}$)")
    stp = flow_ax.secondary_yaxis(1.09, functions=(lambda v: v * ML_STP_PER_MMOL,
                                                   lambda v: v / ML_STP_PER_MMOL))
    stp.set_ylabel(r"CH$_4$ flow rate (mL min$^{-1}$ at STP)")

    handles = [
        plt.Line2D([], [], ls="none", marker="o", ms=4, mew=0.5, mfc="white", mec=MUTED, label="Single ping"),
        plt.Line2D([], [], color="white", lw=1.2, path_effects=halo,
                   label=f"{STREAM_WINDOW_S:.0f}-s running mean"),
        plt.Line2D([], [], color=MEAN_COLOUR, lw=1.1, ls=(0, (4, 2)), path_effects=halo,
                   label=(f"Record mean: about {mean:.1g} mmol min$^{{-1}}$ "
                          f"({round(mean * ML_STP_PER_MMOL, -1):.0f} mL min$^{{-1}}$ at STP)")),
        plt.Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2)), label="Analyzed depth interval"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=7, handlelength=2.2,
               columnspacing=1.4)
    fig.suptitle(f"Station {station}", fontfamily="Calibri", fontsize=10, fontweight="bold")

    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"Figure8_{station}.png", dpi=300)
    fig.savefig(folder / f"Figure8_{station}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"{station}: record mean {mean:.3f} mmol/min = {mean * ML_STP_PER_MMOL:.1f} mL/min STP")
    print("30-s running mean 5-95 %:", np.round(np.nanpercentile(running, [5, 95]), 2),
          " per ping min/max:", np.round([np.nanmin(series), np.nanmax(series)], 2))
    print(folder / f"Figure8_{station}.png")


if __name__ == "__main__":
    figure8(*sys.argv[1:2])
