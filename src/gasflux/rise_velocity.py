"""Bubble rise velocity from a static, downward-looking echosounder (work package 2.4).

What the flux needs
===================
``gasflux.flux`` uses the number-weighted mean VERTICAL speed of the bubbles PRESENT in a
layer. In a steady stream the bubbles present are weighted by ``1/w`` relative to the bubbles
released, so this speed is the HARMONIC mean of the speeds at release
(``SyntheticTruth.rise_speed_eff_m_s``).

Primary estimator: Sv space-time correlation
============================================
For a time block the field ``x(t, r) = (s_v r^2)^p`` (``p = compression``) is formed and its
temporal mean over the block is removed at every range (static echoes, ring-down). Strong slow
targets can be limited (``clip_percentile``). A short running mean instead of the block mean
(``highpass_s``) is available but biases short lags upwards at low signal-to-noise (noise is
subtracted from itself: a negative correlation at zero shift of relative size 1/n_pings of the
mean), so it is only a sensitivity run. For every ping pair with
time difference ``tau <= max_lag_s`` (actual ping times; pairs are binned in ``tau``) the
cross-spectrum along range of a tapered reference window of the earlier ping with the whole
search window of the later ping is accumulated. A bubble that rises moves to SHORTER range,
``x(t + tau, r) = x(t, r + v tau)``, with range rate ``v > 0``. The velocity score

    S(v) = Re sum_tau sum_k C_tau(k) exp(-i k v tau)

is the sum over all lags of the correlation at shift ``v tau``. It is evaluated in the Fourier
domain, i.e. at exact sub-sample shifts (no lag quantisation), and its maximum is refined by a
parabola through the three highest points of a fine velocity grid. Because only the reference
window is tapered, there is no finite-overlap bias towards small shifts. Maximising ``S(v)``
is a weighted least-squares fit of the cross-spectral phase ``k v tau``; for small
``k tau sd(v)`` it returns the energy- and presence-weighted MEAN range rate, which equals the
quantity the flux needs when speed does not depend on echo strength. For wide or multi-modal
speed distributions the maximum moves towards the dominant mode (quantified in the tests and
visible in a dependence on ``max_lag_s``; with ``max_lag_s = 0.25`` it stays close to the mean,
but that run is more sensitive to noise and static residuals). When speed does depend on size, a bubble counts
roughly in proportion to ``sigma_bs^(2p)``; the flux strictly needs the volume-weighted speed,
and the spread between ``compression`` values on real data measures the sensitivity.

Scores are additive, so blocks and depth windows can be pooled, and the uncertainty is a
bootstrap over blocks.

Independent check: echo tracking
================================
:func:`track_echoes` links sub-sample echo peaks from ping to ping and fits a line to every
track. The presence-weighted mean speed is total range travelled divided by total time
(= time-weighted mean of the track speeds), which does not depend on how tracks fragment.

Range rate -> vertical speed
============================
See :func:`vertical_speed`. ``gasflux.flux`` takes the stream as locally vertical
(``dz = dr / cos(theta)``). With ``w = range_rate / cos(theta)`` from the SAME ``theta`` the
product ``w * Sigma / dz`` equals ``range_rate * Sigma / dr``, which is exact for any stream
geometry. Use :func:`vertical_speed_along_line` only to report the physical vertical speed of a
stream whose ``theta(r)`` is known.

Comparison models
=================
:func:`rise_mendelson` (Mendelson 1967, clean ellipsoidal bubbles) and
:func:`rise_clift_contaminated` (Grace correlation, Clift et al. 1978, contaminated). Both
formulas are NOT verified against the primary sources (docs/literature.md section 3).

Interface for the flux
----------------------
``res = analyse_station("EK-07")``; ``res.range_rate_at(layer_centres_m)`` gives the range rate
per layer, ``vertical_speed(rate, theta_al, theta_at)`` (stream angles of the flux's
``StreamAxis``) the ``rise_speed_m_s`` of ``flux.compute_flux``; ``res.uncertainty(i)`` the
standard uncertainty of window ``i`` (0 = whole column).

Run all stations: ``uv run python -m gasflux.rise_velocity`` (plots and
``rise_velocity_summary.json`` in outputs/rise_velocity).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft as sp_fft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from gasflux import beam as beam_mod
from gasflux.constants import G
from gasflux.environment import density_eos80
from gasflux.types import Echogram

# ----------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class CorrelationSettings:
    """Settings of the space-time correlation estimator."""

    block_s: float = 60.0  # target block duration
    max_lag_s: float = 1.5
    min_lag_s: float = 0.0  # lag 0 (same ping) is never used
    v_min: float = 0.08  # search range of the range rate [m/s], positive = towards transducer
    v_max: float = 0.60
    v_step: float = 0.002
    compression: float = 0.5  # p in (s_v r^2)^p; 0.5 = amplitude, 1 = intensity
    clip_percentile: float | None = None  # clip x above this percentile (strong targets)
    highpass_s: float | None = None  # None: subtract the block mean; else a running mean
    max_wavelength_m: float = 3.0  # range wavenumbers below 2 pi / this are ignored
    taper_m: float = 0.3  # raised-cosine edges of the reference window
    r_floor_m: float = 2.0  # search data never come closer to the transducer than this
    lag_bin_s: float = 0.005
    min_block_pings: int = 60


@dataclass
class BlockScore:
    """Velocity score of one time block in one range window."""

    t_mid: np.datetime64
    duration_s: float
    n_pings: int
    window: tuple[float, float]  # nominal range window [m]
    ref_window: tuple[float, float]  # tapered reference window actually used [m]
    v_grid: np.ndarray
    score: np.ndarray  # S(v)
    energy: float  # zero-shift energy of the reference pings summed over the same pairs

    @property
    def v(self) -> float:
        return peak_velocity(self.v_grid, self.score)[0]

    @property
    def at_edge(self) -> bool:
        return peak_velocity(self.v_grid, self.score)[1]

    @property
    def rho(self) -> float:
        """Mean correlation coefficient along the best trajectory (quality measure)."""
        return float(np.max(self.score) / self.energy) if self.energy > 0 else float("nan")


@dataclass
class VelocityEstimate:
    """Pooled range rate with block-bootstrap uncertainty. Speeds in m/s."""

    v: float
    se: float
    ci90: tuple[float, float]
    rho: float
    n_blocks: int
    block_median: float
    block_p16: float
    block_p84: float
    at_edge: bool


def peak_velocity(v_grid: np.ndarray, score: np.ndarray) -> tuple[float, bool]:
    """Sub-grid position of the maximum (parabola through three points); True if at an edge."""
    i = int(np.argmax(score))
    if i == 0 or i == len(score) - 1:
        return float(v_grid[i]), True
    y0, y1, y2 = score[i - 1], score[i], score[i + 1]
    den = y0 - 2.0 * y1 + y2
    off = 0.0 if den == 0 else 0.5 * (y0 - y2) / den
    return float(v_grid[i] + off * (v_grid[1] - v_grid[0])), False


def _seconds(t: np.ndarray) -> np.ndarray:
    return (t - t[0]).astype("timedelta64[ns]").astype(np.int64) * 1e-9


def _taper(r: np.ndarray, lo: float, hi: float, edge: float) -> np.ndarray:
    """1 inside [lo, hi] with raised-cosine edges of width ``edge`` inside the window."""
    if edge <= 0:
        return ((r >= lo) & (r <= hi)).astype(float)
    up = np.clip((r - lo) / edge, 0.0, 1.0)
    dn = np.clip((hi - r) / edge, 0.0, 1.0)
    return np.sin(0.5 * np.pi * up) ** 2 * np.sin(0.5 * np.pi * dn) ** 2


def prepare_field(echo: Echogram, rows: slice, cols: np.ndarray, s: CorrelationSettings) -> np.ndarray:
    """``(s_v r^2)^p`` of a block, strong values clipped, static part removed ``[n_ping, n_col]``."""
    r = echo.range_m[cols]
    sv = np.asarray(echo.sv_db[rows][:, cols], dtype=np.float64)
    x = 10.0 ** (sv * s.compression / 10.0) * r ** (2.0 * s.compression)
    x[~np.isfinite(x)] = 0.0
    if s.clip_percentile is not None:
        x = np.minimum(x, np.percentile(x, s.clip_percentile))
    if s.highpass_s is None:
        x -= x.mean(axis=0, keepdims=True)
    else:
        dt = float(np.median(np.diff(_seconds(echo.ping_time[rows]))))
        n = max(3, int(round(s.highpass_s / dt)) | 1)
        x -= uniform_filter1d(x, size=n, axis=0, mode="reflect")
    return x


def block_score(
    echo: Echogram, rows: slice, window: tuple[float, float], s: CorrelationSettings
) -> BlockScore | None:
    """Velocity score of the pings ``rows`` in the range window ``window``."""
    t = _seconds(echo.ping_time[rows])
    n_ping = len(t)
    if n_ping < s.min_block_pings:
        return None
    r_all = np.asarray(echo.range_m, float)
    dr = echo.dr
    margin = s.v_max * s.max_lag_s
    lo, hi = float(window[0]), float(window[1])
    # reference window: a rising echo is found up to `margin` closer to the transducer
    ref_lo = max(lo, s.r_floor_m + margin)
    ref_hi = hi
    if ref_hi - ref_lo < max(2 * s.taper_m, 0.5):
        return None
    cols = np.flatnonzero((r_all >= max(ref_lo - margin - 0.2, s.r_floor_m)) & (r_all <= ref_hi + 0.2))
    r = r_all[cols]
    x = prepare_field(echo, rows, cols, s)
    w = _taper(r, ref_lo, ref_hi, s.taper_m)
    xr = x * w

    nf = sp_fft.next_fast_len(len(r) + int(np.ceil((margin + 1.0) / dr)), real=True)
    f_data = sp_fft.rfft(x, n=nf, axis=1)
    f_ref = sp_fft.rfft(xr, n=nf, axis=1)
    k = 2.0 * np.pi * np.fft.rfftfreq(nf, dr)
    use = k >= 2.0 * np.pi / s.max_wavelength_m
    mult = np.full(len(k), 2.0)
    mult[0] = 1.0
    if nf % 2 == 0:
        mult[-1] = 1.0
    k, mult = k[use], mult[use] / nf
    f_data, f_ref = f_data[:, use], f_ref[:, use]
    e_ping = np.sum(mult * np.real(np.conj(f_ref) * f_data), axis=1)  # = sum_r w x^2

    n_bin = int(np.ceil(s.max_lag_s / s.lag_bin_s)) + 1
    cross = np.zeros((n_bin, len(k)), complex)
    tau_sum = np.zeros(n_bin)
    count = np.zeros(n_bin)
    energy = 0.0
    for lag in range(1, n_ping):
        tau = t[lag:] - t[:-lag]
        ok = (tau > max(s.min_lag_s, 0.0)) & (tau <= s.max_lag_s)
        if not ok.any():
            if tau.min() > s.max_lag_s:
                break
            continue
        i = np.flatnonzero(ok)
        b = (tau[i] / s.lag_bin_s).astype(int)
        order = np.argsort(b, kind="stable")
        i, b = i[order], b[order]
        ub, start = np.unique(b, return_index=True)
        prod = np.conj(f_ref[i]) * f_data[i + lag]
        cross[ub] += np.add.reduceat(prod, start, axis=0)
        tau_sum[ub] += np.add.reduceat(tau[i + 0], start)
        count[ub] += np.diff(np.append(start, len(i)))
        energy += float(e_ping[i].sum())
    have = count > 0
    if not have.any():
        return None
    cross, tau = cross[have] * mult, tau_sum[have] / count[have]

    v_grid = np.arange(s.v_min, s.v_max + 0.5 * s.v_step, s.v_step)
    # S(v) = Re sum_b sum_k C[b,k] exp(-i k v tau_b); k is uniform, so use the recurrence in k
    score = np.empty(len(v_grid))
    phase = np.outer(v_grid, tau)  # [n_v, n_bin], metres of shift
    z0 = np.exp(-1j * k[0] * phase)
    dz = np.exp(-1j * (k[1] - k[0]) * phase)
    acc = np.zeros(len(v_grid))
    z = z0
    for j in range(len(k)):
        acc += np.real(z @ cross[:, j])
        z = z * dz
    score[:] = acc
    t_mid = echo.ping_time[rows][n_ping // 2]
    return BlockScore(t_mid, float(t[-1]), n_ping, (lo, hi), (ref_lo, ref_hi), v_grid, score, energy)


def split_blocks(ping_time: np.ndarray, block_s: float, max_gap_s: float = 5.0) -> list[slice]:
    """Consecutive blocks of about ``block_s``; a gap longer than ``max_gap_s`` ends a segment."""
    t = _seconds(ping_time)
    cuts = np.concatenate([[0], np.flatnonzero(np.diff(t) > max_gap_s) + 1, [len(t)]])
    out: list[slice] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            continue
        n = max(1, int(round((t[b - 1] - t[a]) / block_s)))
        edges = np.searchsorted(t[a:b], np.linspace(t[a], t[b - 1], n + 1)[1:-1]) + a
        edges = np.concatenate([[a], edges, [b]])
        out.extend(slice(int(i), int(j)) for i, j in zip(edges[:-1], edges[1:]) if j > i)
    return out


def pool(
    blocks: Sequence[BlockScore],
    *,
    weighting: str = "energy",
    min_rho: float = 0.0,
    drop_edge: bool = True,
    n_boot: int = 1000,
    seed: int = 0,
) -> VelocityEstimate:
    """Pooled range rate of several blocks.

    ``weighting="energy"`` adds the raw scores (echo-rich blocks count more, as they do in the
    flux); ``"equal"`` normalises each block by its energy first. Blocks with ``rho < min_rho``
    are dropped, and with ``drop_edge`` also blocks whose own score has no maximum inside the
    search range (no usable rising pattern: static or disturbed block). The uncertainty is a bootstrap over blocks; with fewer than two blocks it is NaN.
    """
    sel = [b for b in blocks if b is not None and b.energy > 0 and b.rho >= min_rho
           and not (drop_edge and b.at_edge)]
    if not sel:
        nan = float("nan")
        return VelocityEstimate(nan, nan, (nan, nan), nan, 0, nan, nan, nan, True)
    v_grid = sel[0].v_grid
    sc = np.array([b.score for b in sel])
    en = np.array([b.energy for b in sel])
    if weighting == "equal":
        sc = sc / en[:, None]
        en = np.ones_like(en)
    elif weighting != "energy":
        raise ValueError("weighting must be 'energy' or 'equal'")
    total = sc.sum(axis=0)
    v, edge = peak_velocity(v_grid, total)
    rho = float(total.max() / en.sum())
    per_block = np.array([b.v for b in sel if not b.at_edge])
    if per_block.size:
        p16, med, p84 = np.percentile(per_block, [16, 50, 84])
    else:
        p16 = med = p84 = float("nan")
    se, ci = float("nan"), (float("nan"), float("nan"))
    if len(sel) >= 2 and n_boot > 0:
        rng = np.random.default_rng(seed)
        n = len(sel)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
        vb = np.array([peak_velocity(v_grid, row)[0] for row in counts @ sc])
        se = float(vb.std(ddof=1))
        ci = (float(np.percentile(vb, 5)), float(np.percentile(vb, 95)))
    return VelocityEstimate(v, se, ci, rho, len(sel), float(med), float(p16), float(p84), edge)


@dataclass
class CorrelationResult:
    """Per-block scores for several range windows; pool with :meth:`estimate`."""

    settings: CorrelationSettings
    windows: list[tuple[float, float]]
    blocks: list[list[BlockScore]]  # [n_window][n_block]

    def estimate(self, window: int = 0, **kw) -> VelocityEstimate:
        return pool(self.blocks[window], **kw)


def range_rate_correlation(
    echoes: Echogram | Iterable[Echogram],
    windows: Sequence[tuple[float, float]],
    settings: CorrelationSettings | None = None,
) -> CorrelationResult:
    """Space-time correlation of one echogram or of an iterator of echogram chunks.

    ``windows`` are range windows ``(r_lo, r_hi)`` in metres from the transducer; each must be
    taller than about ``v_max * max_lag_s`` when it starts close to ``r_floor_m``. Blocks never
    span chunks or ping gaps longer than 5 s.
    """
    s = settings or CorrelationSettings()
    if isinstance(echoes, Echogram):
        echoes = [echoes]
    windows = [(float(a), float(b)) for a, b in windows]
    blocks: list[list[BlockScore]] = [[] for _ in windows]
    for echo in echoes:
        for rows in split_blocks(echo.ping_time, s.block_s):
            t = _seconds(echo.ping_time[rows])
            if t[-1] < 0.4 * s.block_s:
                continue
            for i, win in enumerate(windows):
                bs = block_score(echo, rows, win, s)
                if bs is not None:
                    blocks[i].append(bs)
    return CorrelationResult(s, windows, blocks)


# ----------------------------------------------------------------------------- tracking


@dataclass(frozen=True)
class TrackSettings:
    """Settings of the echo tracker (independent check)."""

    threshold_db: float = 10.0  # above the per-range median of s_v over the segment
    neighbourhood: int = 2  # a peak is the largest value within +- this many range samples
    gate_m: float = 0.07  # association gate around the predicted range
    max_gap_s: float = 0.45
    v_min: float = 0.08  # accepted track speed (range rate) [m/s]
    v_max: float = 0.60
    min_points: int = 15
    min_duration_s: float = 2.0
    max_rms_m: float = 0.05
    fit_points: int = 20  # points used to predict the next position
    segment_pings: int = 2000  # length over which the background median is taken


@dataclass
class Tracks:
    """Accepted tracks; every array is ``[n_track]``."""

    range_rate: np.ndarray  # m/s, positive towards the transducer
    duration_s: np.ndarray
    r_mean: np.ndarray
    t_mid: np.ndarray  # datetime64
    rms_m: np.ndarray
    n_points: np.ndarray
    paths: list = field(default_factory=list)  # (t [datetime64], r) per track if kept

    def __len__(self) -> int:
        return len(self.range_rate)

    def select(self, window: tuple[float, float] | None = None) -> np.ndarray:
        if window is None:
            return np.ones(len(self), bool)
        return (self.r_mean >= window[0]) & (self.r_mean < window[1])

    def estimate(self, window=None, n_boot: int = 1000, seed: int = 0) -> dict:
        """Presence-weighted mean range rate (distance / time) with a bootstrap over tracks."""
        m = self.select(window)
        v, d = self.range_rate[m], self.duration_s[m]
        if v.size == 0:
            nan = float("nan")
            return dict(v=nan, se=nan, harmonic=nan, median=nan, p16=nan, p84=nan, n=0)
        mean = float(np.sum(v * d) / np.sum(d))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, v.size, (n_boot, v.size))
        boot = np.sum(v[idx] * d[idx], axis=1) / np.sum(d[idx], axis=1)
        p16, med, p84 = np.percentile(v, [16, 50, 84])
        return dict(v=mean, se=float(boot.std()), harmonic=float(v.size / np.sum(1.0 / v)),
                    median=float(med), p16=float(p16), p84=float(p84), n=int(v.size))


def detect_peaks(sv_db: np.ndarray, range_m: np.ndarray, s: TrackSettings) -> list[np.ndarray]:
    """Sub-sample ranges of the echo peaks of every ping (``sv_db`` restricted to the window)."""
    y = np.array(sv_db, dtype=np.float64)
    y[~np.isfinite(y)] = -300.0
    bg = np.median(y, axis=0)
    peak = (y == maximum_filter1d(y, size=2 * s.neighbourhood + 1, axis=1)) & (y > bg + s.threshold_db)
    peak[:, 0] = peak[:, -1] = False
    ip, jr = np.nonzero(peak)
    y0, y1, y2 = y[ip, jr - 1], y[ip, jr], y[ip, jr + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, 1.0), 0.0)
    r = range_m[jr] + np.clip(off, -0.5, 0.5) * (range_m[1] - range_m[0])
    cuts = np.searchsorted(ip, np.arange(len(y) + 1))
    return [r[cuts[i]:cuts[i + 1]] for i in range(len(y))]


def _link(t: np.ndarray, peaks: list[np.ndarray], s: TrackSettings) -> list[tuple[list, list]]:
    """Greedy nearest-neighbour linking. Returns (times, ranges) of every finished track."""
    done: list[tuple[list, list]] = []
    active: list[list] = []  # [times, ranges]
    for ti, det in zip(t, peaks):
        keep = []
        for tr in active:
            (keep if ti - tr[0][-1] <= s.max_gap_s else done).append(tr)
        active = keep
        used = np.zeros(len(det), bool)
        cand = []
        for a, (tt, rr) in enumerate(active):
            if len(det) == 0:
                break
            dt = ti - tt[-1]
            if len(tt) >= 5:
                n = min(len(tt), s.fit_points)
                tm = sum(tt[-n:]) / n
                rm = sum(rr[-n:]) / n
                sxx = sum((q - tm) ** 2 for q in tt[-n:])
                slope = sum((q - tm) * (p - rm) for q, p in zip(tt[-n:], rr[-n:])) / sxx
                pred = rm + slope * (ti - tm)
                d = np.abs(det - pred)
                lim = s.gate_m
            else:
                # no velocity yet: any displacement from -gate to v_max*dt + gate (upwards)
                d = det - rr[-1]
                inside = (d <= s.gate_m) & (d >= -s.v_max * dt - s.gate_m)
                d = np.where(inside, np.abs(d + 0.5 * s.v_max * dt), np.inf)
                lim = np.inf
            for j in np.flatnonzero(d < lim):
                cand.append((len(tt) < 5, d[j], a, j))
        taken = set()
        for _, _, a, j in sorted(cand):
            if a in taken or used[j]:
                continue
            active[a][0].append(ti)
            active[a][1].append(float(det[j]))
            taken.add(a)
            used[j] = True
        active.extend([[ti], [float(p)]] for p in det[~used])
    done.extend(active)
    return done


def track_echoes(
    echoes: Echogram | Iterable[Echogram],
    window: tuple[float, float],
    settings: TrackSettings | None = None,
    keep_paths: bool = False,
) -> Tracks:
    """Track echo peaks in the range window and fit a straight line to every track."""
    s = settings or TrackSettings()
    if isinstance(echoes, Echogram):
        echoes = [echoes]
    rows: list[tuple] = []
    paths = []
    for echo in echoes:
        r_all = np.asarray(echo.range_m, float)
        cols = np.flatnonzero((r_all >= window[0]) & (r_all <= window[1]))
        n = len(echo.ping_time)
        n_seg = max(1, int(round(n / s.segment_pings)))
        for part in np.array_split(np.arange(n), n_seg):
            sl = slice(int(part[0]), int(part[-1]) + 1)
            times = echo.ping_time[sl]
            t = _seconds(times)
            peaks = detect_peaks(echo.sv_db[sl][:, cols], r_all[cols], s)
            for tt, rr in _link(t, peaks, s):
                if len(tt) < s.min_points or tt[-1] - tt[0] < s.min_duration_s:
                    continue
                ta, ra = np.asarray(tt), np.asarray(rr)
                a = ta - ta.mean()
                slope = float(a @ (ra - ra.mean()) / (a @ a))
                rms = float(np.sqrt(np.mean((ra - ra.mean() - slope * a) ** 2)))
                v = -slope
                if not (s.v_min <= v <= s.v_max) or rms > s.max_rms_m:
                    continue
                t_abs = times[0] + (ta * 1e9).astype("timedelta64[ns]")
                rows.append((v, ta[-1] - ta[0], ra.mean(), t_abs[len(t_abs) // 2], rms, len(ta)))
                if keep_paths:
                    paths.append((t_abs, ra))
    cols_ = list(zip(*rows)) if rows else [[]] * 6
    return Tracks(np.asarray(cols_[0], float), np.asarray(cols_[1], float),
                  np.asarray(cols_[2], float), np.asarray(cols_[3], dtype="datetime64[ns]"),
                  np.asarray(cols_[4], float), np.asarray(cols_[5], int), paths)


# ----------------------------------------------------------------------------- geometry


def vertical_speed(range_rate, theta_al_deg, theta_at_deg):
    """``w = range_rate / cos(theta)`` for a locally vertical stream (convention of ``flux.py``).

    ``theta`` is the angle of the stream from the (horizontal) transducer face normal. Pair this
    with ``dz = dr / cos(theta)`` of the same ``theta``; the flux then depends only on the
    measured range rate.
    """
    theta = np.radians(beam_mod.off_axis_angle_deg(theta_al_deg, theta_at_deg))
    return (np.asarray(range_rate, float) / np.cos(theta))[()]


def vertical_speed_along_line(range_rate, range_m, off_axis_deg):
    """Physical vertical speed of bubbles following a stationary stream line ``theta(r)``.

    The height below the transducer is ``h(r) = r cos(theta(r))``, so ``w = range_rate dh/dr``.
    ``range_m`` (increasing, at least two values) and ``off_axis_deg`` describe the stream;
    returns one value per range. A straight line through the transducer gives
    ``range_rate * cos(theta)``; a vertical stream gives ``range_rate / cos(theta)``.
    Needs a smooth ``theta(r)``: the derivative amplifies angle noise.
    """
    r = np.asarray(range_m, float)
    h = r * np.cos(np.radians(np.asarray(off_axis_deg, float)))
    return np.asarray(range_rate, float) * np.gradient(h, r)


# ----------------------------------------------------------------------------- models


@dataclass(frozen=True)
class FluidProperties:
    """Seawater and gas properties used by the rise-velocity models (SI units)."""

    density: float
    viscosity: float  # dynamic, Pa s
    surface_tension: float  # N/m, clean water-gas interface
    gas_density: float = 0.0

    @property
    def delta_rho(self) -> float:
        return self.density - self.gas_density


def seawater_properties(temperature_c: float, salinity_psu: float, pressure_pa: float = 2.0e5,
                        density: float | None = None, gas_density: float | None = None) -> FluidProperties:
    """Properties of cold seawater and pure CH4.

    Density: EOS-80 (``gasflux.environment``). Viscosity: correlation of Sharqawy et al. (2010).
    Surface tension: IAPWS pure water with the salinity factor of Nayar et al. (2014). The last
    two are stated for temperatures from about 0 degC and are EXTRAPOLATED to -1.9 degC.
    """
    t, sk = float(temperature_c), float(salinity_psu) / 1000.0
    if density is None:
        p_dbar = max(pressure_pa - 101325.0, 0.0) / 1.0e4
        density = float(density_eos80(salinity_psu, temperature_c, p_dbar))
    mu_w = 4.2844e-5 + 1.0 / (0.157 * (t + 64.993) ** 2 - 91.296)
    a = 1.541 + 1.998e-2 * t - 9.52e-5 * t * t
    b = 7.974 - 7.561e-2 * t + 4.724e-4 * t * t
    mu = mu_w * (1.0 + a * sk + b * sk * sk)
    tau = 1.0 - (t + 273.15) / 647.096
    sig_w = 0.2358 * tau**1.256 * (1.0 - 0.625 * tau)
    sig = sig_w * (1.0 + 3.766e-4 * salinity_psu + 2.347e-6 * salinity_psu * t)
    if gas_density is None:
        gas_density = pressure_pa * 0.016043 / (8.314462618 * (t + 273.15))
    return FluidProperties(density, mu, sig, gas_density)


def rise_mendelson(a_eq_m, fluid: FluidProperties):
    """Mendelson (1967): ``U = sqrt(2 sigma / (rho d) + g d / 2)``, ``d = 2 a_eq``.

    Wave analogy for clean ellipsoidal bubbles (a above about 0.7 mm). Formula UNVERIFIED
    against the primary source.
    """
    d = 2.0 * np.asarray(a_eq_m, float)
    return np.sqrt(2.0 * fluid.surface_tension / (fluid.density * d) + 0.5 * G * d)[()]


def rise_clift_contaminated(a_eq_m, fluid: FluidProperties):
    """Grace correlation for contaminated ellipsoidal bubbles (Clift, Grace & Weber 1978).

    Taken from the TAMOC source code (second hand, docs/literature.md); UNVERIFIED against the
    book. NaN outside ``H > 2``, ``Eo < 40``, ``Mo < 1e-3``.
    """
    d = 2.0 * np.asarray(a_eq_m, float)
    rho, mu, sig, drho = fluid.density, fluid.viscosity, fluid.surface_tension, fluid.delta_rho
    eo = G * drho * d * d / sig
    mo = G * mu**4 * drho / (rho**2 * sig**3)
    h = 4.0 / 3.0 * eo * mo**-0.149 * (mu / 0.0009) ** -0.14
    j = np.where(h > 59.3, 3.42 * h**0.441, 0.94 * h**0.757)
    re = mo**-0.149 * (j - 0.857)
    u = mu * re / (rho * d)
    return np.where((h > 2.0) & (eo < 40.0) & (mo < 1e-3), u, np.nan)[()]


# ----------------------------------------------------------------------------- real data

# raw files without usable seep data: the sphere calibration recording of EK-04 and the
# 8 s file recorded right after it
EXCLUDED_FILES = ("Cryo-seep-EK80-04-D20260318-T142948", "Cryo-seep-EK80-04-D20260318-T145409")
STATION_POWER_W = 450.0
STATIONS = ("EK-04", "EK-06", "EK-07")
STREAM_ANGLE_SD_DEG = 2.0  # uncertainty of the rough stream angle used for cos(theta)
ESTIMATOR_BIAS_FRAC = 0.01  # largest mean bias on synthetic unimodal streams (tests)
# a depth window is used in the profile only if its estimate passes all three limits
MIN_WINDOW_BLOCKS = 10
MAX_WINDOW_REL_SE = 0.02
MIN_WINDOW_RHO = 0.03


def station_chunks(station: str, chunk_pings: int = 2000):
    """450 W echogram chunks of a station without the calibration recordings."""
    from pathlib import Path

    from gasflux import io as io_mod

    for eg in io_mod.load_echograms(station, tx_power_w=STATION_POWER_W, chunk_pings=chunk_pings):
        if Path(eg.meta["file"]).stem not in EXCLUDED_FILES:
            yield eg


def station_seabed_range(station: str) -> float:
    """Median detected seabed range [m] (``gasflux.masks.detect_seabed``)."""
    from gasflux.masks import detect_seabed

    r = np.concatenate([detect_seabed(eg).range_m for eg in station_chunks(station)])
    return float(np.nanmedian(r))


def stream_off_axis_profile(echoes: Iterable[Echogram], edges: np.ndarray,
                            percentile: float = 99.0) -> np.ndarray:
    """Rough off-axis angle of the stream in each range bin [deg] (strong samples only).

    Median split-beam angles of the samples above the given Sv percentile of each chunk and bin,
    combined over chunks. Only for the cos(theta) conversion (0.4 % at 5 deg, 1.5 % at 10 deg);
    ``gasflux.stream_axis`` is the proper estimate.
    """
    al: list[list] = [[] for _ in edges[:-1]]
    at: list[list] = [[] for _ in edges[:-1]]
    for eg in echoes:
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            cols = np.flatnonzero((eg.range_m >= lo) & (eg.range_m < hi))
            sv = np.asarray(eg.sv_db[:, cols], float)
            # strongest samples relative to the per-range median (removes static echoes)
            excess = sv - np.nanmedian(sv, axis=0)
            m = excess > np.nanpercentile(excess, percentile)
            al[i].append(np.nanmedian(np.asarray(eg.theta_al_deg[:, cols])[m]))
            at[i].append(np.nanmedian(np.asarray(eg.theta_at_deg[:, cols])[m]))
    return np.array([beam_mod.off_axis_angle_deg(np.nanmedian(a), np.nanmedian(b))
                     for a, b in zip(al, at)], float)


@dataclass
class StationVelocity:
    """Rise-velocity results of one station."""

    station: str
    seabed_range_m: float
    windows: list[tuple[float, float]]  # window 0 = whole column, then depth sub-windows
    correlation: CorrelationResult
    estimates: list[VelocityEstimate]  # per window (range rate)
    off_axis_deg: np.ndarray  # per window
    tracks: Tracks
    sensitivity: dict  # label -> pooled range rate of the whole column

    def vertical(self, window: int = 0) -> float:
        return float(self.estimates[window].v / np.cos(np.radians(self.off_axis_deg[window])))

    def reliable(self, window: int) -> bool:
        e = self.estimates[window]
        return bool(np.isfinite(e.v) and not e.at_edge and e.n_blocks >= MIN_WINDOW_BLOCKS
                    and e.se <= MAX_WINDOW_REL_SE * e.v and e.rho >= MIN_WINDOW_RHO)

    def range_rate_at(self, range_m) -> np.ndarray:
        """Range rate at the given ranges: linear between the centres of the reliable depth
        windows, end values held. Convert with :func:`vertical_speed` and the stream angle used
        by the flux, e.g. at the layer centres."""
        use = [i for i in range(1, len(self.windows)) if self.reliable(i)]
        if not use:
            use = [0]
        centre = [0.5 * sum(self.windows[i]) for i in use]
        return np.interp(range_m, centre, [self.estimates[i].v for i in use])

    def uncertainty(self, window: int = 0) -> dict:
        """Standard uncertainty of the vertical speed [m/s] and its terms.

        ``bootstrap``: block bootstrap. ``method``: correlation minus tracking, taken as the
        half width of a rectangular distribution. ``settings``: RMS change of the whole-column
        value in the sensitivity runs. ``angle``: ``STREAM_ANGLE_SD_DEG`` in cos(theta).
        ``estimator``: ``ESTIMATOR_BIAS_FRAC`` as rectangular half width.
        """
        e = self.estimates[window]
        theta = np.radians(self.off_axis_deg[window])
        if not np.isfinite(e.v):
            return dict.fromkeys(("bootstrap", "method", "settings", "angle", "estimator", "total"),
                                 float("nan"))
        w = self.vertical(window)
        tr = self.tracks.estimate(None if window == 0 else self.windows[window])
        method = abs(tr["v"] - e.v) / np.sqrt(3.0) / np.cos(theta) if np.isfinite(tr["v"]) else np.nan
        vals = np.array([v for v in self.sensitivity.values() if np.isfinite(v)])
        sett = (np.sqrt(np.mean((vals / self.estimates[0].v - 1.0) ** 2)) * w
                if vals.size else np.nan)
        out = dict(bootstrap=e.se / np.cos(theta), method=method, settings=sett,
                   angle=w * np.tan(theta) * np.radians(STREAM_ANGLE_SD_DEG),
                   estimator=w * ESTIMATOR_BIAS_FRAC / np.sqrt(3.0))
        out = {k: float(v) for k, v in out.items()}
        out["total"] = float(np.sqrt(np.nansum(np.square(list(out.values())))))
        return out


def analyse_station(station: str, *, settings: CorrelationSettings | None = None,
                    track_settings: TrackSettings | None = None, sensitivity: bool = True,
                    seabed_range_m: float | None = None, r_top: float = 3.0,
                    window_height_m: float = 2.0) -> StationVelocity:
    """Correlation (whole column and depth windows), tracking and sensitivity runs of a station."""
    base = settings or CorrelationSettings()
    if seabed_range_m is None:
        seabed_range_m = station_seabed_range(station)
    r_bot = seabed_range_m - 0.5
    windows = [(r_top, r_bot)]
    n = max(1, int(round((r_bot - r_top) / window_height_m)))
    edges = np.linspace(r_top, r_bot, n + 1)
    windows += [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]
    corr = range_rate_correlation(station_chunks(station), windows, base)
    est = [corr.estimate(i) for i in range(len(windows))]
    off = stream_off_axis_profile(station_chunks(station), edges)
    # whole column: cos(theta) averaged with the echo energy that weights the pooled estimate
    weight = np.array([sum(b.energy for b in corr.blocks[i] if not b.at_edge)
                       for i in range(1, len(windows))])
    weight[~np.isfinite(off)] = 0.0
    cos_all = float(np.sum(weight * np.cos(np.radians(np.nan_to_num(off)))) / weight.sum())
    off = np.concatenate([[np.degrees(np.arccos(cos_all))], off])
    tracks = track_echoes(station_chunks(station), windows[0], track_settings)
    sens: dict[str, float] = {}
    if sensitivity:
        variants = {
            "max_lag 0.25 s": dict(max_lag_s=0.25),  # closest to the mean for wide spreads
            "max_lag 0.6 s": dict(max_lag_s=0.6),
            "max_lag 3 s": dict(max_lag_s=3.0),
            "compression 0.25": dict(compression=0.25),
            "compression 1": dict(compression=1.0),
            "block 30 s": dict(block_s=30.0),
            "block 180 s": dict(block_s=180.0),
            "high-pass 6 s": dict(highpass_s=6.0),
            "clip 98 %": dict(clip_percentile=98.0),
        }
        for label, kw in variants.items():
            s = replace(base, **kw)
            if s == base:
                continue
            e = range_rate_correlation(station_chunks(station), windows[:1], s).estimate(n_boot=0)
            sens[label] = float("nan") if e.at_edge else e.v
        sens["equal block weights"] = corr.estimate(0, weighting="equal", n_boot=0).v
    return StationVelocity(station, seabed_range_m, windows, corr, est, off, tracks, sens)


def station_summary(res: StationVelocity) -> dict:
    """Plain-number summary (JSON serialisable)."""
    out = dict(station=res.station, seabed_range_m=res.seabed_range_m, windows=[])
    for i, (win, e) in enumerate(zip(res.windows, res.estimates)):
        tr = res.tracks.estimate(None if i == 0 else win)
        out["windows"].append(dict(
            range_m=[round(win[0], 2), round(win[1], 2)], off_axis_deg=float(res.off_axis_deg[i]),
            reliable=res.reliable(i),
            range_rate=e.v, w_vertical=res.vertical(i), se_bootstrap=e.se, ci90=list(e.ci90),
            rho=e.rho, n_blocks=e.n_blocks, block_median=e.block_median, block_p16=e.block_p16,
            block_p84=e.block_p84, track=tr, uncertainty=res.uncertainty(i)))
    out["sensitivity_range_rate"] = res.sensitivity
    return out


def plot_station(res: StationVelocity, out_dir, models: dict | None = None):
    """Four-panel summary figure of a station."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey = "#2a78d6", "#d9622b", "#6b6a66"
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    ax = axs[0, 0]
    v_grid = res.correlation.blocks[0][0].v_grid
    total = np.sum([b.score for b in res.correlation.blocks[0]], axis=0)
    ax.plot(v_grid, total / total.max(), color=blue, lw=2, label="pooled correlation score")
    if len(res.tracks):
        h, edges = np.histogram(res.tracks.range_rate, bins=np.arange(0.08, 0.605, 0.01),
                                weights=res.tracks.duration_s)
        ax.bar(edges[:-1], h / h.max(), width=np.diff(edges), align="edge", color=orange,
               alpha=0.45, label=f"tracks (n = {len(res.tracks)}, time-weighted)")
    ax.axvline(res.estimates[0].v, color=blue, ls="--", lw=1)
    ax.set(xlabel="range rate (m/s)", ylabel="normalised", title="whole column")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[0, 1]
    bl = res.correlation.blocks[0]
    t = np.array([(b.t_mid - bl[0].t_mid) / np.timedelta64(1, "s") for b in bl]) / 60.0
    v = np.array([b.v for b in bl])
    rho = np.array([b.rho for b in bl])
    sc = ax.scatter(t, v, c=rho, s=18, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="correlation at best velocity")
    ax.axhline(res.estimates[0].v, color=blue, ls="--", lw=1)
    med = res.estimates[0].block_median
    ax.set(xlabel="time since first block (min)", ylabel="range rate (m/s)",
           title=f"time blocks (median {med:.3f} m/s)",
           ylim=(max(0.05, med - 0.12), min(0.62, med + 0.12)))

    ax = axs[1, 0]
    use = [i for i in range(1, len(res.windows)) if res.reliable(i)]
    zc = np.array([0.5 * sum(res.windows[i]) for i in use])
    w = np.array([res.vertical(i) for i in use])
    se = np.array([res.uncertainty(i)["bootstrap"] for i in use])
    tw = np.array([res.tracks.estimate(res.windows[i])["v"]
                   / np.cos(np.radians(res.off_axis_deg[i])) for i in use])
    tse = np.array([res.tracks.estimate(res.windows[i])["se"] for i in use])
    ax.errorbar(w, zc, xerr=1.645 * se, fmt="o", color=blue, capsize=3, label="correlation (90 %)")
    ax.errorbar(tw, zc + 0.15, xerr=1.645 * tse, fmt="s", color=orange, capsize=3,
                label="tracking (90 %)")
    ax.axvline(res.vertical(0), color=grey, lw=1, ls=":", label="whole column")
    ax.invert_yaxis()
    left_out = len(res.windows) - 1 - len(use)
    ax.set(xlabel="vertical speed w (m/s)", ylabel="range from transducer (m)",
           title="depth windows" + (f" ({left_out} without usable signal)" if left_out else ""))
    ax.legend(fontsize=8, frameon=False)

    ax = axs[1, 1]
    a = np.linspace(0.7e-3, 8e-3, 200)
    if models:
        fl = models["fluid"]
        ax.plot(a * 1e3, rise_mendelson(a, fl), color="#1baf7a", lw=2, label="Mendelson (clean)")
        ax.plot(a * 1e3, rise_clift_contaminated(a, fl), color="#7a5cc4", lw=2,
                label="Clift/Grace (contaminated)")
    w0, u0 = res.vertical(0), res.uncertainty(0)["total"]
    ax.axhspan(w0 - 1.645 * u0, w0 + 1.645 * u0, color=blue, alpha=0.18)
    ax.axhline(w0, color=blue, lw=2, label=f"measured w = {w0:.3f} +- {u0:.3f} m/s (1 sd)")
    ax.set(xlabel="equivalent radius (mm)", ylabel="rise speed (m/s)", ylim=(0.1, 0.45),
           title="comparison models")
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{res.station}: bubble rise velocity")
    out = out_dir / f"{res.station}_rise_velocity.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main(stations: Sequence[str] = STATIONS) -> dict:  # pragma: no cover - needs raw data
    import json

    from gasflux import io as io_mod
    from gasflux.paths import REPO_ROOT

    out_dir = REPO_ROOT / "outputs" / "rise_velocity"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rise_velocity_summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary = {k: v for k, v in summary.items() if k in STATIONS}
    for st in stations:
        res = analyse_station(st)
        env = io_mod.station_environment(st)
        z = 0.82 + 0.5 * sum(res.windows[0])
        fluid = seawater_properties(float(env.at("temperature_c", z)),
                                    float(env.at("salinity_psu", z)), float(env.at("pressure_pa", z)))
        summary[st] = station_summary(res)
        summary[st]["fluid"] = fluid.__dict__
        summary[st]["models_a_mm"] = {
            str(a): dict(mendelson=float(rise_mendelson(a * 1e-3, fluid)),
                         clift=float(rise_clift_contaminated(a * 1e-3, fluid)))
            for a in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)}
        plot_station(res, out_dir, dict(fluid=fluid))
        path.write_text(json.dumps(summary, indent=1))
        s0 = summary[st]["windows"][0]
        print(st, f"seabed {res.seabed_range_m:.2f} m  w = {s0['w_vertical']:.4f} m/s", s0["uncertainty"],
              "tracks", s0["track"], flush=True)
    return summary


if __name__ == "__main__":  # pragma: no cover
    import sys

    main(tuple(sys.argv[1:]) or STATIONS)
