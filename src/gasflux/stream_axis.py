"""Position of the single bubble stream, ``theta_s(z, t)``, from the split-beam angles
(work package 2.2).

Estimator
---------
For every cell of ``window_s`` (30 s) x layer (0.5 m):

1. Samples used: inside the layer, above ``seabed - backstep``, on usable pings and at least
   ``snr_db`` (10 dB) above the background of :mod:`gasflux.masks` (receiver noise,
   reverberation AND static clutter, so fixed targets do not steer the axis).
2. Weight ``(s_v - background) r^2``: the share of the sample in the layer echo integral
   ``sum sigma_bs B``.
3. Start at the mode of the weighted 2-D angle histogram, then iterate the weighted mean of the
   samples within ``trim_deg`` (6 deg) of the current centre (mean shift, flat kernel).

Why this estimator. When several bubbles share a range sample the split-beam phase is that of the
coherent sum. With random relative phases the cross terms average out, so the energy-weighted
MEAN stays at the power-weighted centroid of the bubbles, while destructive interference (the
cases with wild angles) carries little weight. A plain mean is however dragged by anything far
from the stream (fish, a second stream, wrapped phases, noise-dominated angles); the trimmed
mean around the mode ignores it. On a symmetric stream trimming does not shift the result.

Weak cells. A ``MEASURED`` cell holding less than ``weak_energy_fraction`` (1 %) of the typical
(75th percentile) cell energy of its layer carries at most about that share of the typical flux;
its angle usually belongs to something else (a fish or clutter while the stream is off). By
default such cells are treated as QUIET when filling and in the coverage summary. Set the
fraction to 0 to keep them (relevant if a stream moved far out of the beam, which also makes its
echo weak).

A cell is ``MEASURED`` with at least ``min_samples`` samples from ``min_pings`` pings and at least
``min_concentration`` of the selected energy within ``trim_deg``; ``DISPERSED`` if there is enough
signal but it is not concentrated (single-stream assumption violated: never filled); otherwise
``QUIET`` (stream weak or absent). A quiet cell carries almost no flux, so dropping it would bias
time averages upwards; :meth:`AxisCells.to_axis` can fill it from measured cells of the same layer
within ``max_gap_s`` (``fill="interpolate"``) and, beyond that, from the station median of the
layer (``fill="profile"``, default). Filled entries have ``n_samples = 0``.

Bias (energy weighting and lateral spread)
------------------------------------------
Received energy is ``sigma_bs B``, so the centroid of a stream with lateral spread is pulled
towards the beam axis, and the flux needs ``B_eff = sum sigma_bs B / sum sigma_bs`` (below the B of
any centroid), not ``B(theta_centroid)``. Hence ``B(theta_s)`` is too high and the flux too LOW. A
narrow stream (no spread) is unbiased. :meth:`AxisCells.compensation_db` with ``spread_factor``
applies a Gaussian-beam correction from the energy-weighted angular variance ``s^2`` of the
inliers: with ``k = 6.0206 ln10/10 (2/bw)^2`` per axis and ``g = 1 - 2 k f s^2``,
``B_eff = prod sqrt(g) exp(-k t^2 / g)`` (``t`` = centroid minus beam offset). ``f = 1`` is exact
for one bubble per range sample; with many bubbles per sample, interference halves the angle
variance and ``f = 2`` applies. Real streams lie between, so ``f = 0, 1, 2`` bracket the
systematic uncertainty. The default (``spread_factor=0``) is the plain centroid of the agreed
method.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from gasflux import beam as beam_mod
from gasflux.constants import (
    MIN_BEAM_DB,
    SEABED_BACKSTEP_M,
    SENSITIVITY_BEAM_DB,
    STREAM_WINDOW_S,
)
from gasflux.types import BeamParams, Echogram, LayerGrid, StreamAxis

QUIET, MEASURED, DISPERSED = 0, 1, 2
# source codes of AxisCells.to_axis
SRC_NONE, SRC_MEASURED, SRC_INTERPOLATED, SRC_PROFILE = 0, 1, 2, 3

WEAK_ENERGY_FRACTION = 0.01
_HIST_AL = np.arange(-21.0, 21.01, 1.5)
_HIST_AT = np.arange(-36.0, 36.01, 1.5)


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return float(x[order][min(np.searchsorted(c, 0.5 * c[-1]), len(x) - 1)])


def angle_mode(al: np.ndarray, at: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Mode of the weighted 2-D angle histogram, smoothed over 3 x 3 bins (4.5 deg)."""
    na, nt = len(_HIST_AL) - 1, len(_HIST_AT) - 1
    i = np.clip(((al - _HIST_AL[0]) / 1.5).astype(int), 0, na - 1)
    j = np.clip(((at - _HIST_AT[0]) / 1.5).astype(int), 0, nt - 1)
    h = np.bincount(i * nt + j, w, na * nt).reshape(na, nt)
    p = np.pad(h, 1)
    s = sum(p[1 + di : 1 + di + na, 1 + dj : 1 + dj + nt] for di in (-1, 0, 1) for dj in (-1, 0, 1))
    # break plateaus of the smoothed histogram with the unsmoothed counts
    s = s + 1e-3 * h
    a, b = np.unravel_index(int(np.argmax(s)), s.shape)
    return float(_HIST_AL[a] + 0.75), float(_HIST_AT[b] + 0.75)


def trimmed_centre(al: np.ndarray, at: np.ndarray, w: np.ndarray, trim_deg: float = 6.0,
                   n_iter: int = 30) -> tuple[float, float, np.ndarray]:
    """Weighted mean-shift from the histogram mode; returns ``(theta_al, theta_at, inlier mask)``."""
    a, b = angle_mode(al, at, w)
    r2 = trim_deg**2
    inl = (al - a) ** 2 + (at - b) ** 2 <= r2
    for _ in range(n_iter):
        if not inl.any():
            break
        wk = w[inl]
        na, nb = float(wk @ al[inl] / wk.sum()), float(wk @ at[inl] / wk.sum())
        moved = abs(na - a) + abs(nb - b)
        a, b = na, nb
        inl = (al - a) ** 2 + (at - b) ** 2 <= r2
        if moved < 1e-4:
            break
    return a, b, inl


@dataclass
class AxisCells:
    """Cell estimates ``[n_cell, n_layer]``; cells are ``window_s`` long, aligned to the epoch."""

    layers: LayerGrid
    beam: BeamParams
    window_s: float
    cell_id: np.ndarray  # [n_cell], increasing: floor(unix time / window_s)
    theta_al_deg: np.ndarray  # NaN unless MEASURED or DISPERSED
    theta_at_deg: np.ndarray
    status: np.ndarray  # QUIET / MEASURED / DISPERSED
    n_selected: np.ndarray  # samples above the threshold
    n_inlier: np.ndarray  # samples within trim_deg of the estimate
    concentration: np.ndarray  # energy fraction of the selected samples that are inliers
    energy: np.ndarray  # sum of weights of all selected samples
    sd_al_deg: np.ndarray  # energy-weighted angle SD of the inliers
    sd_at_deg: np.ndarray

    @property
    def cell_time(self) -> np.ndarray:
        """Mid time of every cell."""
        ns = int(round(self.window_s * 1e9))
        return (self.cell_id.astype(np.int64) * ns + ns // 2).astype("datetime64[ns]")

    def compensation_db(self, spread_factor: float = 0.0, theta_al_deg=None, theta_at_deg=None,
                        sd_al_deg=None, sd_at_deg=None) -> np.ndarray:
        """Two-way beam compensation ``-10 log10 B`` per cell [dB]; see the module docstring."""
        al = self.theta_al_deg if theta_al_deg is None else theta_al_deg
        at = self.theta_at_deg if theta_at_deg is None else theta_at_deg
        comp = np.asarray(beam_mod.compensation_db(self.beam, al, at), float)
        if spread_factor <= 0:
            return comp
        sa = self.sd_al_deg if sd_al_deg is None else sd_al_deg
        st = self.sd_at_deg if sd_at_deg is None else sd_at_deg
        return comp + spread_excess_db(self.beam, al, at, sa, st, spread_factor)

    def effective_status(self, weak_energy_fraction: float = WEAK_ENERGY_FRACTION) -> np.ndarray:
        """``status`` with weak MEASURED cells turned into QUIET (see the module docstring)."""
        status = self.status.copy()
        if weak_energy_fraction > 0:
            for j in range(self.layers.n):
                m = self.status[:, j] == MEASURED
                if m.any():
                    ref = np.percentile(self.energy[m, j], 75.0)
                    status[m & (self.energy[:, j] < weak_energy_fraction * ref), j] = QUIET
        return status

    # -------------------------------------------------------------- filling and interpolation

    def filled(self, fill: str = "profile", max_gap_s: float = 300.0, min_profile_cells: int = 3,
               weak_energy_fraction: float = WEAK_ENERGY_FRACTION):
        """``(theta_al, theta_at, sd_al, sd_at, source)`` per cell and layer after filling."""
        if fill not in ("none", "interpolate", "profile"):
            raise ValueError("fill must be 'none', 'interpolate' or 'profile'")
        status = self.effective_status(weak_energy_fraction)
        measured = status == MEASURED
        out = [np.where(measured, a, np.nan) for a in
               (self.theta_al_deg, self.theta_at_deg, self.sd_al_deg, self.sd_at_deg)]
        source = np.where(measured, SRC_MEASURED, SRC_NONE).astype(np.int8)
        if fill == "none":
            return (*out, source)
        t = self.cell_id * self.window_s
        for j in range(self.layers.n):
            m = np.flatnonzero(measured[:, j])
            q = np.flatnonzero(status[:, j] == QUIET)
            if m.size == 0 or q.size == 0:
                continue
            nxt = np.searchsorted(m, q)
            left = m[np.maximum(nxt - 1, 0)]
            right = m[np.minimum(nxt, m.size - 1)]
            dl = np.where(nxt > 0, t[q] - t[left], np.inf)
            dr = np.where(nxt < m.size, t[right] - t[q], np.inf)
            okl, okr = dl <= max_gap_s, dr <= max_gap_s
            both = okl & okr
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = np.where(both, dl / (dl + dr), np.where(okr, 1.0, 0.0))
            near = okl | okr
            for src_arr in out:
                val = (1.0 - frac) * src_arr[left, j] + frac * src_arr[right, j]
                src_arr[q[near], j] = val[near]
            source[q[near], j] = SRC_INTERPOLATED
            far = q[~near]
            if fill == "profile" and far.size and m.size >= min_profile_cells:
                e = self.energy[m, j]
                for src_arr in out:
                    src_arr[far, j] = weighted_median(src_arr[m, j], e)
                source[far, j] = SRC_PROFILE
        return (*out, source)

    def to_axis(self, ping_time: np.ndarray, *, use: np.ndarray | None = None, fill: str = "profile",
                max_gap_s: float = 300.0, spread_factor: float = 0.0,
                weak_energy_fraction: float = WEAK_ENERGY_FRACTION) -> tuple[StreamAxis, np.ndarray]:
        """``(StreamAxis, source [n_ping, n_layer])`` for the given pings.

        Angles are interpolated linearly in time between adjacent cells that have a value.
        ``use`` marks usable pings (others are invalid). With ``spread_factor > 0`` the angles
        are EFFECTIVE angles, moved away from the beam axis so that ``B(theta)`` equals the
        spread-corrected ``B_eff``.
        """
        al, at, sa, st, source = self.filled(fill, max_gap_s, weak_energy_fraction=weak_energy_fraction)
        if spread_factor > 0:
            comp = self.compensation_db(spread_factor, al, at, sa, st)
            al, at = effective_angles(self.beam, al, at, comp)
        ns = int(round(self.window_s * 1e9))
        tns = np.asarray(ping_time).astype("datetime64[ns]").astype(np.int64)
        pid = tns // ns
        n_ping, n_layer = len(tns), self.layers.n
        n_cell = len(self.cell_id)
        k = np.clip(np.searchsorted(self.cell_id, pid), 0, n_cell - 1)
        have = self.cell_id[k] == pid
        # neighbour cell towards which the ping lies
        x = (tns - pid * ns) / ns - 0.5  # -0.5 .. 0.5 cell widths from the mid time
        step = np.where(x >= 0, 1, -1)
        nb = np.clip(k + step, 0, n_cell - 1)
        adjacent = have & (self.cell_id[nb] == pid + step)
        src = np.where(have[:, None], source[k], SRC_NONE).astype(np.int8)
        valid = src != SRC_NONE
        if use is not None:
            valid &= np.asarray(use, bool)[:, None]
        interp_ok = adjacent[:, None] & (source[nb] != SRC_NONE)
        weight = np.where(interp_ok, np.abs(x)[:, None], 0.0)

        def blend(a):
            own = a[k]
            other = np.where(interp_ok, a[nb], own)
            return np.where(valid, (1.0 - weight) * own + weight * other, np.nan)

        n_samples = np.where(valid & (src == SRC_MEASURED), self.n_inlier[k], 0).astype(int)
        axis = StreamAxis(self.layers, blend(al), blend(at), n_samples, valid)
        return axis, np.where(valid, src, SRC_NONE).astype(np.int8)

    # ------------------------------------------------------------------------------ summaries

    def coverage(self, spread_factor: float = 0.0,
                 thresholds_db: tuple[float, ...] = (MIN_BEAM_DB, SENSITIVITY_BEAM_DB),
                 weak_energy_fraction: float = WEAK_ENERGY_FRACTION) -> dict:
        """Per layer: fraction of MEASURED cells, and of the selected echo energy (all cells),
        lying in measured cells with two-way ``B >= threshold``."""
        measured = self.effective_status(weak_energy_fraction) == MEASURED
        comp = self.compensation_db(spread_factor)
        out = {"n_measured": measured.sum(axis=0),
               "fraction_measured": measured.mean(axis=0),
               "fraction_dispersed": (self.status == DISPERSED).mean(axis=0)}
        total = np.maximum(self.energy.sum(axis=0), 1e-300)
        for thr in thresholds_db:
            with np.errstate(invalid="ignore"):
                ok = measured & (comp <= -thr + 1e-9)
            n = measured.sum(axis=0)
            key = f"{-thr:.0f}dB"
            out[f"cells_{key}"] = np.where(n > 0, ok.sum(axis=0) / np.maximum(n, 1), np.nan)
            out[f"energy_{key}"] = np.where(ok, self.energy, 0.0).sum(axis=0) / total
        return out


def spread_excess_db(beam: BeamParams, theta_al_deg, theta_at_deg, sd_al_deg, sd_at_deg,
                     spread_factor: float = 1.0) -> np.ndarray:
    """Extra two-way compensation [dB >= 0] from lateral spread (Gaussian beam, Gaussian spread)."""
    total = 0.0
    for th, sd, off, bw in (
        (theta_al_deg, sd_al_deg, beam.offset_al_deg, beam.beamwidth_al_deg),
        (theta_at_deg, sd_at_deg, beam.offset_at_deg, beam.beamwidth_at_deg),
    ):
        k = beam_mod.HALF_BEAMWIDTH_TWOWAY_DB * np.log(10.0) / 10.0 * (2.0 / bw) ** 2
        t2 = (np.asarray(th, float) - off) ** 2
        g = np.maximum(1.0 - 2.0 * k * spread_factor * np.asarray(sd, float) ** 2, 0.3)
        total = total + 10.0 / np.log(10.0) * (k * t2 * (1.0 / g - 1.0) - 0.5 * np.log(g))
    return total


def effective_angles(beam: BeamParams, theta_al_deg, theta_at_deg, comp_db):
    """Angles on the ray from the beam axis through ``theta`` at which the compensation is
    ``comp_db`` (>= that of ``theta``). A direction on the axis is moved alongship."""
    al = np.asarray(theta_al_deg, float)
    at = np.asarray(theta_at_deg, float)
    x = al - beam.offset_al_deg
    y = at - beam.offset_at_deg
    norm = np.hypot(x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(norm > 1e-6, x / norm, 1.0)
        uy = np.where(norm > 1e-6, y / norm, 0.0)
    lo = np.zeros_like(x)
    hi = np.full_like(x, 60.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        c = beam_mod.compensation_db(beam, beam.offset_al_deg + mid * ux, beam.offset_at_deg + mid * uy)
        with np.errstate(invalid="ignore"):
            lo = np.where(c < comp_db, mid, lo)
            hi = np.where(c < comp_db, hi, mid)
    r = 0.5 * (lo + hi)
    nan = ~np.isfinite(comp_db) | ~np.isfinite(x) | ~np.isfinite(y)
    return (np.where(nan, np.nan, beam.offset_al_deg + r * ux),
            np.where(nan, np.nan, beam.offset_at_deg + r * uy))


class StreamAxisEstimator:
    """Accumulates echogram chunks (in time order) and returns :class:`AxisCells`."""

    def __init__(
        self,
        layers: LayerGrid,
        noise,
        *,
        window_s: float = STREAM_WINDOW_S,
        snr_db: float = 10.0,
        trim_deg: float = 6.0,
        min_samples: int = 20,
        min_pings: int = 5,
        min_concentration: float = 0.5,
        backstep_m: float = SEABED_BACKSTEP_M,
    ):
        """``noise``: a :class:`gasflux.masks.NoiseEstimate`, a linear ``s_v`` array ``[n_range]``
        (or ``[n_ping, n_range]`` for a single chunk), or None (noise-free data)."""
        self.layers = layers
        self.noise = noise
        self.window_s = float(window_s)
        self.snr = 10.0 ** (snr_db / 10.0)
        self.trim_deg = trim_deg
        self.min_samples = min_samples
        self.min_pings = min_pings
        self.min_concentration = min_concentration
        self.backstep_m = backstep_m
        self.beam: BeamParams | None = None
        self._pending: dict[int, list[tuple[np.ndarray, ...]]] = {}
        self._done: dict[int, np.ndarray] = {}
        self._ping_offset = 0

    def _noise_linear(self, echo: Echogram) -> np.ndarray:
        if self.noise is None:
            return np.zeros(echo.range_m.size)
        if hasattr(self.noise, "sv_linear"):
            return self.noise.sv_linear(echo.range_m)
        return np.asarray(self.noise, float)

    def add(self, echo: Echogram, seabed_range_m=None, use: np.ndarray | None = None) -> None:
        """Add pings; ``use`` marks usable pings, ``seabed_range_m [n_ping]`` the seabed."""
        if self.beam is None:
            self.beam = echo.beam
        n_ping = len(echo.ping_time)
        r = np.asarray(echo.range_m, float)
        ns = int(round(self.window_s * 1e9))
        cid = np.asarray(echo.ping_time).astype("datetime64[ns]").astype(np.int64) // ns
        first = int(cid.min())
        if self._done and first <= max(self._done):
            raise ValueError("chunks must be added in time order")
        for c in [c for c in self._pending if c < first]:
            self._finish(c)
        for c in np.unique(cid):
            self._pending.setdefault(int(c), [])

        in_layers = (r >= self.layers.edges_m[0]) & (r < self.layers.edges_m[-1])
        cols = np.flatnonzero(in_layers)
        if cols.size == 0:
            return
        sl = slice(cols[0], cols[-1] + 1)
        rr = r[sl]
        layer = np.searchsorted(self.layers.edges_m, rr, side="right") - 1
        noise = self._noise_linear(echo)
        noise = noise[..., sl]
        use = np.ones(n_ping, bool) if use is None else np.asarray(use, bool)
        bed = None if seabed_range_m is None else np.asarray(seabed_range_m, float)
        for k0 in range(0, n_ping, 4000):
            k = slice(k0, min(k0 + 4000, n_ping))
            sv = 10.0 ** (np.asarray(echo.sv_db[k, sl], float) / 10.0)
            nz = noise[k] if noise.ndim == 2 else noise
            al = np.asarray(echo.theta_al_deg[k, sl])
            at = np.asarray(echo.theta_at_deg[k, sl])
            with np.errstate(invalid="ignore"):
                sel = (sv > nz * self.snr) & (sv > 1e-20) & np.isfinite(al) & np.isfinite(at)
                if bed is not None:
                    sel &= rr[None, :] <= bed[k][:, None] - self.backstep_m
            sel &= use[k][:, None]
            i, j = np.nonzero(sel)
            if i.size == 0:
                continue
            w = ((sv - nz)[i, j] * rr[j] ** 2).astype(np.float64)
            c = cid[k][i]
            ping = (i + k0 + self._ping_offset).astype(np.int64)
            a, b = al[i, j].astype(np.float32), at[i, j].astype(np.float32)
            lay = layer[j].astype(np.int16)
            # pings are time ordered, so c is non-decreasing
            cuts = np.r_[0, np.flatnonzero(np.diff(c)) + 1, c.size]
            for s, e in zip(cuts[:-1], cuts[1:]):
                self._pending[int(c[s])].append((lay[s:e], ping[s:e], a[s:e], b[s:e], w[s:e]))
        self._ping_offset += n_ping

    def _finish(self, c: int) -> None:
        parts = self._pending.pop(c)
        n_layer = self.layers.n
        res = np.zeros((n_layer, 9))
        res[:, :2] = np.nan
        res[:, 7:] = np.nan
        if parts:
            lay, ping, al, at, w = (np.concatenate([p[m] for p in parts]) for m in range(5))
            order = np.argsort(lay, kind="stable")
            lay, ping, al, at, w = (v[order] for v in (lay, ping, al, at, w))
            bounds = np.searchsorted(lay, np.arange(n_layer + 1))
            for j in range(n_layer):
                s, e = bounds[j], bounds[j + 1]
                if e == s:
                    continue
                res[j] = self._cell(ping[s:e], al[s:e].astype(float), at[s:e].astype(float), w[s:e])
        self._done[c] = res

    def _cell(self, ping, al, at, w) -> np.ndarray:
        """``(theta_al, theta_at, status, n_selected, n_inlier, concentration, energy, sd_al, sd_at)``"""
        total = float(w.sum())
        out = np.array([np.nan, np.nan, QUIET, w.size, 0, 0.0, total, np.nan, np.nan])
        if w.size < self.min_samples or len(np.unique(ping)) < self.min_pings:
            return out
        a, b, inl = trimmed_centre(al, at, w, self.trim_deg)
        conc = float(w[inl].sum() / total)
        n_in = int(inl.sum())
        out[[0, 1, 4, 5]] = a, b, n_in, conc
        if n_in:
            wk = w[inl] / w[inl].sum()
            out[7] = np.sqrt(wk @ (al[inl] - a) ** 2)
            out[8] = np.sqrt(wk @ (at[inl] - b) ** 2)
        ok = (conc >= self.min_concentration and n_in >= self.min_samples
              and len(np.unique(ping[inl])) >= self.min_pings)
        out[2] = MEASURED if ok else DISPERSED
        return out

    def cells(self) -> AxisCells:
        for c in list(self._pending):
            self._finish(c)
        if not self._done:
            raise ValueError("no data added")
        ids = np.array(sorted(self._done), np.int64)
        d = np.stack([self._done[c] for c in ids])  # [n_cell, n_layer, 9]
        return AxisCells(
            layers=self.layers, beam=self.beam, window_s=self.window_s, cell_id=ids,
            theta_al_deg=d[..., 0], theta_at_deg=d[..., 1], status=d[..., 2].astype(np.int8),
            n_selected=d[..., 3].astype(int), n_inlier=d[..., 4].astype(int),
            concentration=d[..., 5], energy=d[..., 6], sd_al_deg=d[..., 7], sd_at_deg=d[..., 8],
        )


def estimate_stream_axis(
    echo: Echogram,
    layers: LayerGrid,
    noise_sv_linear=None,
    seabed_range_m=None,
    use: np.ndarray | None = None,
    *,
    fill: str = "profile",
    max_gap_s: float = 300.0,
    spread_factor: float = 0.0,
    weak_energy_fraction: float = WEAK_ENERGY_FRACTION,
    **kw,
) -> tuple[StreamAxis, AxisCells]:
    """Stream axis of one echogram held in memory (see :class:`StreamAxisEstimator`)."""
    est = StreamAxisEstimator(layers, noise_sv_linear, **kw)
    est.add(echo, seabed_range_m, use)
    cells = est.cells()
    axis, _ = cells.to_axis(echo.ping_time, use=use, fill=fill, max_gap_s=max_gap_s,
                            spread_factor=spread_factor, weak_energy_fraction=weak_energy_fraction)
    return axis, cells


def station_stream_axis(chunks: Iterable[Echogram], masks, layers: LayerGrid | None = None,
                        **kw) -> AxisCells:
    """Cells of a whole station from echogram chunks and :class:`gasflux.masks.StationMasks`."""
    layers = layers or masks.layers()
    est = StreamAxisEstimator(layers, masks.noise, **kw)
    for echo in chunks:
        pos = masks.at(np.asarray(echo.meta["ping_index"]))
        use = ~masks.exclude[pos]
        if not use.any():
            continue
        est.add(echo, masks.seabed_range_m[pos], use)
    return est.cells()
