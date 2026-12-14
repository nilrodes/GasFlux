"""Integration window, seabed detection, background (noise) estimate and ping exclusion flags
(work package 2.2).

Integration window
------------------
Samples are used from ``MIN_RANGE_M`` (3 m below the transducer: near field, ring-down and the
under-ice zone) down to ``seabed_range - SEABED_BACKSTEP_M`` (0.5 m, which is more than the
0.37 m support of the compressed 0.512 ms pulse above a seabed echo).

Seabed
------
The platform is fast ice, so the seabed echo is stationary (apart from tide and from moves of the
transducer), whereas bubbles move. For each block of ``block_s`` seconds the ``percentile``-th
percentile of Sv over the pings is taken per range sample (intermittent targets are suppressed),
the strongest echo in ``search_m`` is located and the profile is followed UPWARDS from it while it
stays above ``T = max(peak - drop_db, water_column + above_wc_db)`` (gaps up to ``gap_m`` are
bridged). ``water_column`` is the median of the same profile 3.5-6 m above the strongest echo,
so a dense stream raises the threshold. The result is the LEADING EDGE, i.e. the first seabed
contact (which may be an off-axis return well above the strongest echo, as at EK-02).

Per ping the block value is interpolated in time; if a ping shows a very strong echo
(``> block peak - strong_drop_db``) up to ``max_shallow_m`` above the block edge, that shallower
range is used (the line can only move up). Pings are flagged ``dropout`` when the seabed echo is
much weaker than in their block, and ``disturbed`` when the seabed echo pattern below the edge
differs from the block median pattern (transducer moved or handled) or the block edge jumps.

Background (noise) estimate
---------------------------
What is subtracted before echo integration is the incoherent BACKGROUND that is present
without bubbles: receiver noise, late reverberation of earlier pings (at EK-02 it is the
dominant part: its Sv does not change between 450 W and 45 W), weak diffuse volume scattering and
static clutter (ice, moorings) at fixed ranges. It is expressed in "normalised" form
``n(r) = s_v(r) / TVG(r)`` with ``TVG(r) = (r/1m)^2 10^(2 alpha (r-1)/10)``, which is constant for
range-independent receiver noise.

There are no passive pings, and the samples below the seabed hold reverberation and the second
seabed echo, so the estimate uses the quietest blocks of pings in the water column:

1. per block, the 5th and 25th percentile over the pings at every range sample;
2. the "quiet" blocks are those whose water-column 25th percentile lies within ``quiet_window_db``
   of its 5th percentile over blocks (at least ``min_quiet_blocks``);
3. for complex Gaussian noise the power is exponential, so ``mean = Q5 / -ln(0.95)``
   (+12.9 dB) and ``Q25 - Q5 = 7.5 dB``. A static (constant-amplitude) echo has ``Q25 = Q5 = mean``.
   Between the two, ``mean = w (Q5 + 12.9 dB) + (1 - w) Q25`` with ``w`` from the observed
   ``Q25 - Q5``.

Bias. If a stream is present in a fraction ``p`` of the pings of the quiet blocks, Q5 is the
quantile ``0.05/(1-p)`` of the noise, i.e. the mean is overestimated by about
``-10 log10(1-p)`` dB (3 dB for p = 0.5), and without bound as p -> 0.95. Picking the quietest
blocks biases pure noise low by a few tenths of a dB. A stream that never stops (EK-07) cannot
be separated at all: the estimate is then only an upper bound, it is flagged ``contaminated``
(floor more than ``contamination_db`` above a reference floor from a quiet station) and the
reference floor is used instead.

Noise-equivalent flux (99th percentile activity threshold)
-----------------------------------------------------------
The flux of a noise-only ping is ``Q = w/dz <V>/<sigma_bs> I_noise / B(theta_s)`` where
``I_noise = sum (s_v - background) Psi r^2 dr`` fluctuates about zero. The percentile of
``I_noise`` per layer is given by :func:`noise_integral_percentile` (Monte Carlo of band-limited
complex Gaussian noise at the floor level) and, empirically, by :func:`layer_integrals`
evaluated on ``NoiseEstimate.empty_ping_index`` (blocks without detectable echoes; includes
residual clutter variations and weak scatterers, so it is larger; empty if the station never
goes quiet).

Flags
-----
Bit flags per ping: transmit power different from 450 W, guard time at a power change, the sphere
calibration recording, seabed dropout, transducer disturbance, broadband interference, and listed
intervals with a foreign object in the beam (the CTD cast during EK-04).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from gasflux import beam as beam_mod
from gasflux.constants import MIN_RANGE_M, NOISE_ACTIVITY_PERCENTILE, SEABED_BACKSTEP_M
from gasflux.flux import layer_weights
from gasflux.types import BeamParams, Echogram, LayerGrid

NOMINAL_POWER_W = 450.0
# Files that are calibration recordings, not observations (docs/calibration.md section 1).
CALIBRATION_FILES: dict[str, tuple[str, ...]] = {"EK-04": ("D20260318-T142948",)}
# Time intervals (UTC) with a foreign object in the beam. EK-04: the CTD-06 cast (logged from
# 14:14:37) is tracked by the echosounder down to the seabed (14:16:27) and leaves a cloud of
# disturbed water or sediment until about 14:20.
EXCLUDED_INTERVALS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "EK-04": (("2026-03-18T14:14:30", "2026-03-18T14:20:30", "CTD-06 cast in the beam"),),
}
# Background floor of a quiet station, normalised to 1 m [dB re 1 m^-1]: median over 8 m to the
# seabed of the quiet-block estimate of EK-06 (19 Mar, 450 W; same day as EK-07). Used where a
# station never goes quiet. Reproduced by tests/test_masks.py (data).
REFERENCE_FLOOR_DB = -116.7

FLAG_POWER = 1
FLAG_POWER_TRANSITION = 2
FLAG_CALIBRATION = 4
FLAG_SEABED_DROPOUT = 8
FLAG_DISTURBED = 16
FLAG_INTERFERENCE = 32
FLAG_FOREIGN_OBJECT = 64
FLAG_NAMES = {
    FLAG_POWER: "power",
    FLAG_POWER_TRANSITION: "power_transition",
    FLAG_CALIBRATION: "calibration",
    FLAG_SEABED_DROPOUT: "seabed_dropout",
    FLAG_DISTURBED: "disturbed",
    FLAG_INTERFERENCE: "interference",
    FLAG_FOREIGN_OBJECT: "foreign_object",
}

_Q_LOW, _Q_HIGH, _Q_TOP = 0.05, 0.25, 0.95
_NOISE_Q5_TO_MEAN_DB = float(-10 * np.log10(-np.log(1 - _Q_LOW)))  # +12.90 dB
_NOISE_SPREAD_DB = float(10 * np.log10(np.log(1 - _Q_HIGH) / np.log(1 - _Q_LOW)))  # 7.49 dB
_STATIC_SPREAD_DB = 1.0
_NOISE_TOP_SPREAD_DB = float(10 * np.log10(np.log(1 - _Q_TOP) / np.log(1 - _Q_LOW)))  # 17.7 dB


def _linear(sv_db) -> np.ndarray:
    sv = 10.0 ** (np.asarray(sv_db, float) / 10.0)
    return np.where(np.isfinite(sv), sv, 0.0)


def _db(x) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def tvg_linear(range_m, absorption_db_m: float) -> np.ndarray:
    """``s_v`` shape of range-independent received noise, 1 at 1 m."""
    r = np.maximum(np.asarray(range_m, float), 0.05)
    return r**2 * 10.0 ** (2.0 * absorption_db_m * (r - 1.0) / 10.0)


def time_blocks(ping_time: np.ndarray, block_s: float, min_fill: float = 0.5) -> list[slice]:
    """Consecutive ping slices of about ``block_s``; a short tail joins its predecessor."""
    n = len(ping_time)
    if n == 0:
        return []
    t = (ping_time - ping_time[0]) / np.timedelta64(1, "s")
    lab = np.floor(t / block_s).astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(lab)) + 1]
    ends = np.r_[starts[1:], n]
    out: list[slice] = []
    typical = np.median(ends - starts) if len(starts) > 1 else n
    for a, b in zip(starts, ends):
        if out and (b - a) < min_fill * typical:
            out[-1] = slice(out[-1].start, int(b))
        else:
            out.append(slice(int(a), int(b)))
    return out


# ------------------------------------------------------------------------------------ window


def window_mask(
    range_m,
    seabed_range_m,
    r_min_m: float = MIN_RANGE_M,
    backstep_m: float = SEABED_BACKSTEP_M,
) -> np.ndarray:
    """``[n_ping, n_range]``: samples between the near-field limit and the seabed backstep.

    Pings without a detected seabed (NaN) have no valid sample.
    """
    r = np.asarray(range_m, float)
    bed = np.atleast_1d(np.asarray(seabed_range_m, float))
    with np.errstate(invalid="ignore"):
        return (r[None, :] >= r_min_m) & (r[None, :] <= bed[:, None] - backstep_m)


# ------------------------------------------------------------------------------------ seabed


@dataclass
class SeabedResult:
    """Per-ping seabed detection ``[n_ping]``."""

    range_m: np.ndarray  # leading edge used for masking (NaN: not found)
    block_range_m: np.ndarray  # stationary (block) leading edge, interpolated to pings
    peak_sv_db: np.ndarray  # strongest echo below the edge
    pattern_dev_db: np.ndarray  # mean |Sv - block median| below the edge
    dropout: np.ndarray
    disturbed: np.ndarray


def leading_edge(
    profile_db: np.ndarray,
    range_m: np.ndarray,
    search_m: tuple[float, float] = (6.0, 25.0),
    drop_db: float = 45.0,
    above_wc_db: float = 8.0,
    gap_m: float = 0.35,
    min_contrast_db: float = 15.0,
) -> tuple[float, float, float]:
    """``(edge range, threshold, peak)`` of a stationary Sv profile; edge NaN if no seabed."""
    r = np.asarray(range_m, float)
    p = np.where(np.isfinite(profile_db), profile_db, -300.0)
    idx = np.flatnonzero((r >= search_m[0]) & (r <= search_m[1]))
    if idx.size == 0:
        return np.nan, np.nan, np.nan
    i_max = int(idx[np.argmax(p[idx])])
    peak = float(p[i_max])
    wc_zone = (r >= max(r[i_max] - 6.0, MIN_RANGE_M)) & (r <= r[i_max] - 3.5)
    if not wc_zone.any():
        wc_zone = (r >= MIN_RANGE_M) & (r <= r[i_max] - 1.0)
    wc = float(np.median(p[wc_zone])) if wc_zone.any() else -300.0
    if peak - wc < min_contrast_db:
        return np.nan, np.nan, peak
    thr = max(peak - drop_db, wc + above_wc_db)
    above = np.flatnonzero((p[: i_max + 1] >= thr) & (r[: i_max + 1] >= MIN_RANGE_M))
    edge = i_max
    for k in above[::-1]:
        if r[edge] - r[k] <= gap_m + (r[1] - r[0]):
            edge = int(k)
        else:
            break
    return float(r[edge]), float(thr), peak


def detect_seabed(
    echo: Echogram,
    *,
    search_m: tuple[float, float] = (6.0, 25.0),
    block_s: float = 30.0,
    percentile: float = 20.0,
    drop_db: float = 45.0,
    above_wc_db: float = 8.0,
    gap_m: float = 0.35,
    strong_drop_db: float = 20.0,
    max_shallow_m: float = 1.5,
    dropout_db: float = 15.0,
    disturbed_db: float = 1.5,
    jump_m: float = 0.3,
) -> SeabedResult:
    """Seabed leading edge per ping (see the module docstring)."""
    r = np.asarray(echo.range_m, float)
    dr = echo.dr
    sv = np.asarray(echo.sv_db, float)
    sv = np.where(np.isfinite(sv), sv, -300.0)
    n_ping = sv.shape[0]
    blocks = time_blocks(echo.ping_time, block_s)
    t = (echo.ping_time - echo.ping_time[0]) / np.timedelta64(1, "s")
    zone = (r >= MIN_RANGE_M) & (r <= search_m[1] + 4.0)
    j0 = int(np.flatnonzero(zone)[0])
    rz, svz = r[zone], sv[:, zone]

    edges = np.full(len(blocks), np.nan)
    peaks = np.full(len(blocks), np.nan)
    for b, sl in enumerate(blocks):
        prof = np.percentile(svz[sl], percentile, axis=0)
        edges[b], _, peaks[b] = leading_edge(prof, rz, search_m, drop_db, above_wc_db, gap_m)
    good = np.isfinite(edges)
    centres = np.array([0.5 * (t[sl.start] + t[sl.stop - 1]) for sl in blocks])
    jump = np.zeros(len(blocks), bool)
    for b in range(1, len(blocks)):
        if good[b] and good[b - 1] and abs(edges[b] - edges[b - 1]) > jump_m:
            jump[b] = jump[b - 1] = True

    block_range = np.full(n_ping, np.nan)
    rng_out = np.full(n_ping, np.nan)
    peak = np.full(n_ping, np.nan)
    dev = np.full(n_ping, np.nan)
    dropout = np.zeros(n_ping, bool)
    disturbed = np.zeros(n_ping, bool)
    for b, sl in enumerate(blocks):
        if not good[b]:
            dropout[sl] = True
            continue
        # interpolate between block centres, but never across a jump
        est = np.interp(t[sl], centres[good], edges[good])
        est = np.where(np.abs(est - edges[b]) > jump_m, edges[b], est)
        block_range[sl] = est
        disturbed[sl] |= jump[b]
        i_e = int(round((edges[b] - r[0]) / dr)) - j0
        below = slice(max(i_e + 2, 0), min(i_e + int(round(3.0 / dr)), rz.size))
        s_below = svz[sl, below]
        ping_peak = s_below.max(axis=1)
        peak[sl] = ping_peak
        med_peak = np.median(ping_peak)
        dropout[sl] |= ping_peak < med_peak - dropout_db
        ref = np.median(s_below, axis=0)
        strong_part = ref > ref.max() - 30.0  # pattern comparison on the energetic samples only
        d = np.mean(np.abs(s_below[:, strong_part] - ref[strong_part]), axis=1)
        dev[sl] = d
        disturbed[sl] |= d > disturbed_db
        # strong echo shallower than the block edge in this ping
        lo = max(i_e - int(round(max_shallow_m / dr)), 0)
        strong = svz[sl, lo : max(i_e, lo)] > med_peak - strong_drop_db
        first = np.where(strong.any(axis=1), rz[lo + np.argmax(strong, axis=1)] if strong.shape[1] else np.inf, np.inf)
        rng_out[sl] = np.minimum(est, first)
    return SeabedResult(rng_out, block_range, peak, dev, dropout, disturbed)


# -------------------------------------------------------------------------------- background


@dataclass
class NoiseEstimate:
    """Background ``s_v`` versus range, normalised by :func:`tvg_linear`."""

    range_m: np.ndarray
    background_norm_db: np.ndarray  # per range sample: floor and static clutter
    floor_norm_db: float  # range-independent floor (median over the reference zone)
    static: np.ndarray  # bool per range sample: dominated by a static echo
    absorption_db_m: float
    contaminated: bool = False
    own_floor_norm_db: float = np.nan  # the station's own estimate (equal to floor if clean)
    quiet_ping_index: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    # pings of blocks without any detectable echo in the reference zone (may be empty)
    empty_ping_index: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    method: str = ""

    def sv_linear(self, range_m=None) -> np.ndarray:
        """Background linear ``s_v`` ``[n_range]``: pass to ``flux.compute_flux(noise_sv_linear=)``."""
        r = self.range_m if range_m is None else np.asarray(range_m, float)
        norm = np.interp(r, self.range_m, self.background_norm_db, left=self.background_norm_db[0],
                         right=self.floor_norm_db)
        return 10.0 ** (norm / 10.0) * tvg_linear(r, self.absorption_db_m)

    def floor_sv_linear(self, range_m=None) -> np.ndarray:
        """Range-independent receiver-noise-like floor only, as linear ``s_v``."""
        r = self.range_m if range_m is None else np.asarray(range_m, float)
        return 10.0 ** (self.floor_norm_db / 10.0) * tvg_linear(r, self.absorption_db_m)

    def sv_db_at(self, r_m: float) -> float:
        return float(_db(self.floor_sv_linear(np.array([r_m])))[0])


class BackgroundEstimator:
    """Accumulates block percentiles from echogram chunks; :meth:`finalize` gives the estimate."""

    def __init__(self, block_s: float = 30.0, min_pings: int = 60):
        self.block_s = block_s
        self.min_pings = min_pings
        self._q_low: list[np.ndarray] = []
        self._q_high: list[np.ndarray] = []
        self._q_top: list[np.ndarray] = []
        self._pings: list[np.ndarray] = []
        self._bed: list[float] = []
        self.range_m: np.ndarray | None = None
        self.absorption_db_m = np.nan

    def add(self, echo: Echogram, seabed_range_m=None, use: np.ndarray | None = None) -> None:
        n_ping = len(echo.ping_time)
        use = np.ones(n_ping, bool) if use is None else np.asarray(use, bool)
        r = np.asarray(echo.range_m, float)
        if self.range_m is None:
            self.range_m, self.absorption_db_m = r, echo.absorption_db_m
        elif r.shape != self.range_m.shape or not np.allclose(r, self.range_m):
            raise ValueError("range axis differs between chunks")
        index = np.asarray(echo.meta.get("ping_index", np.arange(n_ping)))
        tvg = tvg_linear(r, echo.absorption_db_m)
        bed = None if seabed_range_m is None else np.asarray(seabed_range_m, float)
        for sl in time_blocks(echo.ping_time, self.block_s):
            k = np.flatnonzero(use[sl]) + sl.start
            if k.size < self.min_pings:
                continue
            norm = _linear(echo.sv_db[k]) / tvg
            q = np.quantile(norm, [_Q_LOW, _Q_HIGH, _Q_TOP], axis=0)
            self._q_low.append(_db(q[0]).astype(np.float32))
            self._q_high.append(_db(q[1]).astype(np.float32))
            self._q_top.append(_db(q[2]).astype(np.float32))
            self._pings.append(index[k])
            self._bed.append(np.inf if bed is None or not np.isfinite(bed[k]).any()
                             else float(np.nanmin(bed[k])))

    def finalize(
        self,
        *,
        ref_zone_m: tuple[float, float] = (8.0, np.inf),
        quiet_window_db: float = 3.0,
        min_quiet_blocks: int = 5,
        reference_floor_db: float | None = REFERENCE_FLOOR_DB,
        contamination_db: float = 20.0,
        empty_excess_db: float = 4.0,
        backstep_m: float = SEABED_BACKSTEP_M,
    ) -> NoiseEstimate:
        if not self._q_low:
            raise ValueError("no block with enough pings")
        r = self.range_m
        q5 = np.array(self._q_low, float)
        q25 = np.array(self._q_high, float)
        bed = np.array(self._bed)
        bed_min = np.min(bed[np.isfinite(bed)]) if np.isfinite(bed).any() else r[-1]
        z_top = min(ref_zone_m[1], bed_min - backstep_m)
        zone = (r >= min(ref_zone_m[0], z_top - 2.0)) & (r <= z_top)
        score = np.median(q25[:, zone], axis=1)
        n_min = min(min_quiet_blocks, len(score))
        quiet = score <= np.percentile(score, 5.0) + quiet_window_db
        if quiet.sum() < n_min:
            quiet = np.zeros(len(score), bool)
            quiet[np.argsort(score)[:n_min]] = True
        low = np.median(q5[quiet], axis=0)
        high = np.median(q25[quiet], axis=0)
        w = np.clip((high - low - _STATIC_SPREAD_DB) / (_NOISE_SPREAD_DB - _STATIC_SPREAD_DB), 0.0, 1.0)
        mean = w * (low + _NOISE_Q5_TO_MEAN_DB) + (1.0 - w) * high
        static = w < 0.5
        flat = zone & ~static
        own_floor = float(np.median(mean[flat] if flat.any() else mean[zone]))
        contaminated = reference_floor_db is not None and own_floor > reference_floor_db + contamination_db
        if contaminated:
            floor = float(reference_floor_db)
            mean = np.full_like(mean, floor)
            static = np.zeros_like(static)
            method = (f"stream never absent: own quiet-block estimate {own_floor:.1f} dB is an upper "
                      f"bound only; reference floor {floor:.1f} dB used (no static clutter)")
        else:
            floor = own_floor
            method = f"Q5/Q25 of {int(quiet.sum())} quiet blocks of {self.block_s:.0f} s (of {len(score)})"
        pings = np.concatenate([p for p, q in zip(self._pings, quiet) if q])
        # "empty" blocks: noise-like up to the 95th percentile and close to the quietest level
        top = np.array(self._q_top, float)
        empty = (np.median(top[:, zone] - q5[:, zone], axis=1) <= _NOISE_TOP_SPREAD_DB + empty_excess_db)
        empty &= score <= np.percentile(score, 5.0) + 2.0 * quiet_window_db
        if contaminated:
            empty[:] = False
        none = np.empty(0, int)
        empty_pings = np.concatenate([none] + [p for p, q in zip(self._pings, empty) if q])
        return NoiseEstimate(r.copy(), mean, floor, static, float(self.absorption_db_m),
                             bool(contaminated), own_floor, pings, empty_pings, method)


def estimate_noise(echo: Echogram, seabed_range_m=None, use=None, block_s: float = 30.0,
                   **kw) -> NoiseEstimate:
    """Background estimate of a single echogram (see :class:`BackgroundEstimator`)."""
    est = BackgroundEstimator(block_s=block_s, min_pings=min(60, len(echo.ping_time)))
    est.add(echo, seabed_range_m, use)
    return est.finalize(**kw)


def layer_integrals(echo: Echogram, layers: LayerGrid, noise_sv_linear: np.ndarray) -> np.ndarray:
    """``sum (s_v - background) Psi r^2 dr`` per ping and layer [m^2] (as ``flux.layer_integral``)."""
    r = np.asarray(echo.range_m, float)
    shell = beam_mod.psi_linear(echo.beam) * r**2 * echo.dr
    return ((_linear(echo.sv_db) - noise_sv_linear) * shell) @ layer_weights(r, layers)


def noise_integral_percentile(
    noise_sv_linear: np.ndarray,
    range_m: np.ndarray,
    layers: LayerGrid,
    beam: BeamParams,
    *,
    bandwidth_hz: float = 10e3,
    sound_speed: float = 1440.0,
    percentile: float = NOISE_ACTIVITY_PERCENTILE,
    n_real: int = 20000,
    seed: int = 0,
) -> np.ndarray:
    """Percentile over pure-noise pings of the noise-subtracted layer integral ``[n_layer]`` [m^2].

    Noise is complex Gaussian with a flat spectrum of width ``bandwidth_hz`` (pulse-compressed
    receiver noise), sampled at the echogram range step. Divide by ``B(theta_s)`` and apply the
    flux equation to obtain the noise-equivalent flux.
    """
    r = np.asarray(range_m, float)
    dr = r[1] - r[0]
    use = (r >= layers.edges_m[0] - dr) & (r <= layers.edges_m[-1] + dr)
    ru = r[use]
    n = int(2 ** np.ceil(np.log2(ru.size + 64)))
    f = np.fft.fftfreq(n, d=2.0 * dr / sound_speed)
    keep = np.abs(f) <= 0.5 * bandwidth_hz
    gain = np.sqrt(n / keep.sum())
    rng = np.random.default_rng(seed)
    shell = beam_mod.psi_linear(beam) * ru**2 * dr
    wmat = layer_weights(r, layers)[use]
    noise = np.asarray(noise_sv_linear, float)[use]
    out = []
    step = 2000
    for k0 in range(0, n_real, step):
        m = min(step, n_real - k0)
        z = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))) / np.sqrt(2.0)
        z = np.fft.ifft(np.where(keep, z, 0.0) * gain, axis=1, norm="ortho")[:, : ru.size]
        out.append(((np.abs(z) ** 2 - 1.0) * noise * shell) @ wmat)
    return np.percentile(np.concatenate(out), percentile, axis=0)


# ------------------------------------------------------------------------------------- flags


def interference_pings(echo: Echogram, zone_m: tuple[float, float] = (22.0, 30.0),
                       excess_db: float = 10.0, block_s: float = 30.0) -> np.ndarray:
    """Pings whose far-range level (below the seabed) jumps above the block median.

    The reverberation there is stationary on a static platform, so a rise of the median over
    ``zone_m`` is broadband noise or another transmitter. Returns False everywhere if the
    echogram does not reach the zone.
    """
    r = np.asarray(echo.range_m, float)
    zone = (r >= zone_m[0]) & (r <= zone_m[1])
    out = np.zeros(len(echo.ping_time), bool)
    if zone.sum() < 20:
        return out
    level = np.median(np.asarray(echo.sv_db, float)[:, zone], axis=1)
    for sl in time_blocks(echo.ping_time, block_s):
        out[sl] = level[sl] > np.median(level[sl]) + excess_db
    return out


def ping_flags(echo: Echogram, seabed: SeabedResult | None = None,
               nominal_power_w: float = NOMINAL_POWER_W) -> np.ndarray:
    """Bit flags per ping of one chunk (power-transition guards need :func:`transition_guard`)."""
    n = len(echo.ping_time)
    flags = np.zeros(n, np.int16)
    if abs(echo.tx_power_w - nominal_power_w) > 0.5:
        flags |= FLAG_POWER
    name = str(echo.meta.get("file", ""))
    if any(tag in name for tag in CALIBRATION_FILES.get(echo.station, ())):
        flags |= FLAG_CALIBRATION
    flags[interference_pings(echo)] |= FLAG_INTERFERENCE
    for start, stop, _ in EXCLUDED_INTERVALS.get(echo.station, ()):
        t = np.asarray(echo.ping_time)
        flags[(t >= np.datetime64(start)) & (t <= np.datetime64(stop))] |= FLAG_FOREIGN_OBJECT
    if seabed is not None:
        flags[seabed.dropout] |= FLAG_SEABED_DROPOUT
        flags[seabed.disturbed] |= FLAG_DISTURBED
    return flags


def transition_guard(ping_time: np.ndarray, tx_power_w: np.ndarray, guard_s: float = 5.0) -> np.ndarray:
    """True within ``guard_s`` of a change of transmit power."""
    t = (ping_time - ping_time[0]) / np.timedelta64(1, "s")
    out = np.zeros(len(t), bool)
    for k in np.flatnonzero(np.diff(np.asarray(tx_power_w, float)) != 0):
        out |= (t >= t[k] - guard_s) & (t <= t[k + 1] + guard_s)
    return out


def flag_summary(flags: np.ndarray) -> dict[str, int]:
    return {name: int(np.count_nonzero(flags & bit)) for bit, name in FLAG_NAMES.items()}


# ----------------------------------------------------------------------------------- station


@dataclass
class StationMasks:
    """Station-wide masks. Per-ping arrays are ordered by the station ping index."""

    station: str
    ping_index: np.ndarray
    ping_time: np.ndarray
    tx_power_w: np.ndarray
    seabed_range_m: np.ndarray
    seabed_block_range_m: np.ndarray
    seabed_peak_sv_db: np.ndarray
    flags: np.ndarray
    noise: NoiseEstimate

    @property
    def exclude(self) -> np.ndarray:
        """Pings not to be used for flux (any flag)."""
        return self.flags != 0

    def at(self, ping_index: np.ndarray) -> np.ndarray:
        """Positions in these arrays of the station-wide ``ping_index`` values."""
        pos = np.searchsorted(self.ping_index, ping_index)
        if np.any(pos >= len(self.ping_index)) or np.any(self.ping_index[pos] != ping_index):
            raise KeyError("ping index not part of these masks")
        return pos

    def layers(self, **kw) -> LayerGrid:
        """Layers down to the deepest usable seabed (99th percentile); ``compute_flux`` removes
        per ping the layers below ``seabed - backstep``."""
        from gasflux.flux import make_layers

        use = ~self.exclude & np.isfinite(self.seabed_range_m)
        return make_layers(float(np.percentile(self.seabed_range_m[use], 99.0)), **kw)


def build_station_masks(chunks: Iterable[Echogram], station: str | None = None,
                        reference_floor_db: float | None = REFERENCE_FLOOR_DB,
                        seabed_kw: dict | None = None, noise_kw: dict | None = None) -> StationMasks:
    """Seabed, flags and background from echogram chunks (e.g. ``io.load_echograms(station)``).

    Pings flagged for power or calibration do not enter the background estimate.
    """
    bg = BackgroundEstimator()
    cols: dict[str, list] = {k: [] for k in ("index", "time", "power", "bed", "block", "peak", "flags")}
    for echo in chunks:
        station = station or echo.station
        bed = detect_seabed(echo, **(seabed_kw or {}))
        flags = ping_flags(echo, bed)
        bg.add(echo, bed.range_m, use=flags == 0)
        n = len(echo.ping_time)
        cols["index"].append(np.asarray(echo.meta.get("ping_index", np.arange(n))))
        cols["time"].append(np.asarray(echo.ping_time))
        cols["power"].append(np.full(n, echo.tx_power_w))
        cols["bed"].append(bed.range_m)
        cols["block"].append(bed.block_range_m)
        cols["peak"].append(bed.peak_sv_db)
        cols["flags"].append(flags)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(c["index"], kind="stable")
    c = {k: v[order] for k, v in c.items()}
    c["flags"][transition_guard(c["time"], c["power"])] |= FLAG_POWER_TRANSITION
    noise = bg.finalize(reference_floor_db=reference_floor_db, **(noise_kw or {}))
    return StationMasks(station, c["index"], c["time"], c["power"], c["bed"], c["block"],
                        c["peak"], c["flags"], noise)
