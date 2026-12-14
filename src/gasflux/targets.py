"""Single-target detection on pulse-compressed TS, and per-layer bubble size statistics (WP 2.3).

Detection (:func:`find_candidates`, :func:`detect_targets`)
------------------------------------------------------------
Works on the calibrated, pulse-compressed sample TS of an :class:`~gasflux.types.Echogram`
(``ts_db`` is uncompensated) and the split-beam angles. For every ping:

1. Candidates are local maxima of the sample TS inside the range window, above an absolute
   threshold on UNCOMPENSATED TS and, if a noise estimate is given, ``min_snr_db`` above the noise.
2. Sub-sample peak: a parabola through the three samples (in dB) gives the peak position and
   level; the residual bias of that estimator for the actual compressed-pulse shape (up to
   ~0.3 dB at 64 us sampling) is removed with a table computed from a model of the compressed
   pulse (:class:`PulseModel`). The raw sample peak can be up to 0.76 dB below the true peak
   (docs/calibration.md); after correction the error is < 0.05 dB for a point target.
3. Echo length: distance between the -6 dB crossings (linear interpolation in dB between
   samples) around the peak, divided by the NOMINAL compressed-pulse echo length, which is the
   mean of the same measurement made on the model pulse over all sub-sample positions. A point
   target therefore has a ratio of 1 (+-0.02 from the sample position). Accepted:
   ``ECHO_LENGTH_RATIO`` (0.8-1.8).
4. Angles: power-weighted mean of the face-normal split-beam angles over the peak +-1 sample;
   angle stability = max of the alongship/athwartship SD over the same three samples
   (as for the sphere hits in gasflux.calibration). Accepted: SD <= ``MAX_ANGLE_SD_DEG``.
5. Beam compensation (two-way, :func:`gasflux.beam.compensation_db`) from the target's own
   angles (default) or from the stream axis (``StreamAxis`` per ping and layer: in a
   single-stream geometry every bubble in a layer sits at the stream angle, and the axis is far
   less noisy than single-target angles at low SNR). Accepted: compensation <= 3 dB.
6. Optional isolation test: no other candidate within ``min_separation_ratio`` nominal echo
   lengths that is less than ``neighbour_db`` weaker (merged pairs whose -6 dB dip separates
   them still perturb each other's peak).

TS(f) smoothness (Weidner et al. 2019) is an additional, optional flag
(:func:`ts_f_roughness_db`, :func:`smooth_spectrum`); it needs the complex data
(``gasflux.io.ts_spectra``) and is therefore applied to accepted targets only, as a QA flag.
On the 38.1 mm sphere the peak-to-peak roughness (window -3/+4 samples) is 1.8 dB (90 %: 4.0
dB); on accepted bubble targets it is 15 dB (EK-07, 0.2 % below 4 dB) and 14 dB (EK-06, 11 %
below 4 dB), i.e. most echoes that pass the agreed criteria are still multiple scatterers.

Sub-sample peak: on station data the corrected parabola agrees with the band-limited
interpolation of ``io.ts_spectra`` to 0.00 dB (median), IQR +-0.06-0.1 dB, 5-95 % -0.22/+0.33 dB.

Size statistics (:func:`layer_size_stats`)
------------------------------------------
Every accepted target in a range layer is inverted ``sigma_bs -> a_eq`` with the
:class:`~gasflux.types.SizeModel` at the layer depth; ``<V> = mean(4/3 pi a^3)`` and
``<sigma_bs> = mean(sigma_bs measured)`` over the targets (a bubble detected in k pings counts k
times, which is the presence weighting that Method A needs: ``<V>`` and ``<sigma_bs>`` are means
over the bubbles PRESENT in the layer). Targets outside the model's radius table are dropped
from both means and counted in the diagnostics.

Known biases (quantified in tests/test_g2_sizes.py and reported by :func:`layer_diagnostics`):

* detection threshold: small bubbles and off-axis positions fall below the threshold. In
  ``V/sigma`` (~ a in the geometric regime) this does not cancel; it raises ``<V>/<sigma>``.
  :func:`truncation_corrected_stats` fits a left-truncated lognormal per layer (truncation at
  the detection cut, per target) and returns the moments of the fitted full distribution.
  This assumes a lognormal radius distribution; it is offered as a sensitivity case.
* overlap: unresolved pairs inside one compressed pulse (closer than ~0.1 m) add coherently
  (on average ``sigma_1 + sigma_2``) and pass the echo-length test; they inflate ``sigma`` and
  the inferred radius. ``<V>`` grows faster than ``<sigma>`` (``V ~ sigma^1.5``), so the ratio
  is biased high, increasingly with bubble density. In a single stream all bubbles share one
  line and one angle, so neither the angle test nor any echo-length limit removes them.
  Synthetic (chi 1.8, Poisson release): +4 % at 0.17 bubbles per 0.5 m layer, +14 % at 0.7,
  +79 % at 3.4, +160 % at 17 (sphere model: +28 % at 0.7). :func:`overlap_correction`
  (first-order parametric bootstrap) brings the sparse cases to within -3..+1 % but fails
  above ~1 bubble per layer.
* upper-size sensitivity: ``<V>`` is dominated by the few largest bubbles; the diagnostics
  give the share of ``sum V`` carried by the largest 5 % of targets and a ping-block bootstrap
  of ``<V>/<sigma>`` (detections of one bubble in consecutive pings are not independent).
* angle noise: enters through the compensation (<= 3 dB) and is symmetric to first order.
* inversion ambiguity: ``model.inverter.ambiguity`` (non-monotone sigma(a)) is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special

from gasflux import beam as beam_mod
from gasflux.constants import ECHO_LENGTH_RATIO, MAX_ANGLE_SD_DEG, MAX_COMPENSATION_DB, MIN_RANGE_M
from gasflux.types import Echogram, LayerGrid, LayerSizeStats, SizeModel, StreamAxis, TargetSet

REAL_TAPER_SLOPE = 0.2232  # EK80 'slope' in every Cryo-Seep raw file (docs/calibration.md)
LEVEL_DB = 6.0  # echo length measured at -6 dB


# ----------------------------------------------------------------------- pulse model
def _chirp(f_start, f_stop, T, slope, fs):
    n = int(round(T * fs)) + 1
    t = np.arange(n) / fs
    fc = 0.5 * (f_start + f_stop)
    k = (f_stop - f_start) / T
    s = np.exp(1j * (2 * np.pi * (f_start - fc) * t + np.pi * k * t * t))
    nw = int(2 * np.floor(slope * n))
    if nw > 1:
        w = np.hanning(nw)
        h = nw // 2
        s = s * np.concatenate([w[:h], np.ones(n - nw), w[h:]])
    return s


def _parabola(ym, y0, yp):
    """Vertex of the parabola through (-1, ym), (0, y0), (1, yp): (offset, value)."""
    den = ym - 2.0 * y0 + yp
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den < 0, 0.5 * (ym - yp) / den, 0.0)
    d = np.clip(d, -0.5, 0.5)
    return d, y0 - 0.25 * (ym - yp) * d


def _crossings(seg, centre, level):
    """-6 dB crossings in a [n, m] block of dB values around column ``centre``.

    Returns (left, right) positions in samples relative to the centre column (NaN if the
    signal does not fall below ``level`` within the block).
    """
    n, m = seg.shape
    below = seg < level[:, None]
    left = np.full(n, np.nan)
    right = np.full(n, np.nan)
    # right side
    rb = below[:, centre + 1:]
    has = rb.any(axis=1)
    j = np.argmax(rb, axis=1) + centre + 1
    rows = np.flatnonzero(has)
    jj = j[rows]
    y1, y0 = seg[rows, jj], seg[rows, jj - 1]
    right[rows] = (jj - 1 - centre) + (y0 - level[rows]) / np.where(y0 > y1, y0 - y1, 1.0)
    # left side
    lb = below[:, :centre][:, ::-1]
    has = lb.any(axis=1)
    j = centre - 1 - np.argmax(lb, axis=1)
    rows = np.flatnonzero(has)
    jj = j[rows]
    y1, y0 = seg[rows, jj], seg[rows, jj + 1]
    left[rows] = (jj + 1 - centre) - (y0 - level[rows]) / np.where(y0 > y1, y0 - y1, 1.0)
    return left, right


@dataclass
class PulseModel:
    """Compressed-pulse power envelope and the sampled-peak estimator's calibration.

    ``envelope(x)``: |R|^2 versus range offset ``x`` [m] (peak 1). ``nominal_length_m``: mean
    -6 dB echo length that :func:`find_candidates` measures for a point target.
    ``peak_correction_db(d)``: true peak minus the parabola estimate, versus the estimated
    sub-sample offset ``d``.
    """

    dr: float
    x_m: np.ndarray
    power: np.ndarray
    nominal_length_m: float
    length_sd_m: float
    d_table: np.ndarray
    corr_table_db: np.ndarray
    pos_table: np.ndarray
    slope: float
    r_complex: np.ndarray | None = None  # complex baseband autocorrelation on x_m (R(0) = 1)
    f_centre_hz: float = 40e3
    sound_speed: float = 1440.0

    @classmethod
    def build(cls, f_start_hz, f_stop_hz, pulse_length_s, sound_speed, dr, slope=REAL_TAPER_SLOPE,
              n_offsets=101):
        """Model of an ideal LFM with the EK80 Hann ramp (no transceiver filters)."""
        fs = 64.0 * (f_stop_hz - f_start_hz)
        s = _chirp(f_start_hz, f_stop_hz, pulse_length_s, slope, fs)
        r = np.correlate(s, s, mode="full") / np.sum(np.abs(s) ** 2)
        x = (np.arange(r.size) - (s.size - 1)) / fs * sound_speed / 2.0
        return cls._calibrate(x, r, dr, slope, 0.5 * (f_start_hz + f_stop_hz), sound_speed,
                              n_offsets)

    @classmethod
    def from_replica(cls, ytx, fs_dec, sound_speed, dr, f_centre_hz=40e3, upsample=64,
                     n_offsets=101):
        """From the filtered, decimated transmit replica of a raw file (``gasflux.io``):
        the compressed echo of a point target is the replica autocorrelation. Use this for
        station data: the WBT/PC filters lengthen the -6 dB echo by ~5 % relative to
        :meth:`build` (12.6 vs 12.1 cm at 64 us). The 38.1 mm sphere (EK-04 T142948) gives an
        echo-length ratio of 0.95 (median; 5-95 %: 0.82-0.98) against this nominal length."""
        from gasflux import io as io_mod

        ac = io_mod.autocorrelation(np.asarray(ytx, complex))
        n = np.arange(ac.size) - (len(ytx) - 1)
        shift = io_mod.band_shift_hz(fs_dec, f_centre_hz)
        bb = ac * np.exp(-2j * np.pi * shift * n / fs_dec)  # band centre at baseband 0
        m = bb.size
        spec = np.fft.fft(np.fft.ifftshift(np.pad(bb, (0, 0))))
        big = np.zeros(m * upsample, complex)
        h = (m + 1) // 2
        big[:h] = spec[:h]
        big[m * upsample - (m - h):] = spec[h:]
        up = np.fft.fftshift(np.fft.ifft(big) * upsample)
        # lag axis of the shifted, upsampled sequence
        lag = (np.arange(m * upsample) - (m * upsample) // 2) / (fs_dec * upsample)
        lag = lag + (n[0] + m // 2) / fs_dec
        k0 = np.argmax(np.abs(up))
        lag = lag - lag[k0]
        up = up / up[k0]
        return cls._calibrate(lag * sound_speed / 2.0, up, dr, float("nan"), f_centre_hz,
                              sound_speed, n_offsets)

    @classmethod
    def _calibrate(cls, x, r, dr, slope, f_centre_hz, sound_speed, n_offsets):
        p = np.abs(r) ** 2
        offs = (np.arange(n_offsets) + 0.5) / n_offsets - 0.5  # true peak offset in samples
        half = int(np.ceil(0.5 * (x.max() - x.min()) / dr)) + 2
        k = np.arange(-half, half + 1)
        samp = np.interp((k[None, :] - offs[:, None]) * dr, x, p, left=0.0, right=0.0)
        db = 10 * np.log10(np.maximum(samp, 1e-30))
        c = half
        # the sampled maximum may be at k = +-1 for |offs| near 0.5: re-centre on it
        imax = np.argmax(db, axis=1)
        rows = np.arange(n_offsets)
        d, pk = _parabola(db[rows, imax - 1], db[rows, imax], db[rows, imax + 1])
        shift = imax - c
        est_pos = shift + d
        left, right = _crossings(np.array([np.roll(row, -s_) for row, s_ in zip(db, shift)]), c,
                                 pk - LEVEL_DB)
        length = (right - left) * dr
        order = np.argsort(d)
        return cls(dr=dr, x_m=x, power=p, nominal_length_m=float(np.mean(length)),
                   length_sd_m=float(np.std(length)), d_table=d[order],
                   corr_table_db=(0.0 - pk)[order], pos_table=(offs - est_pos)[order], slope=slope,
                   r_complex=r, f_centre_hz=f_centre_hz, sound_speed=sound_speed)

    @classmethod
    def for_echogram(cls, echo: Echogram, slope: float | None = None):
        if slope is None:
            slope = echo.meta.get("taper_slope", REAL_TAPER_SLOPE)
        return cls.build(echo.f_start_hz, echo.f_stop_hz, echo.pulse_length_s, echo.sound_speed,
                         echo.dr, slope)

    def peak_correction_db(self, d):
        return np.interp(d, self.d_table, self.corr_table_db)

    def position_correction(self, d):
        return np.interp(d, self.d_table, self.pos_table)


# ---------------------------------------------------------------------- detection
@dataclass(frozen=True)
class DetectionSettings:
    ts_threshold_db: float = -75.0  # on uncompensated, interpolated TS
    min_snr_db: float = 10.0  # above the noise TS, if a noise estimate is given
    echo_length_ratio: tuple[float, float] = ECHO_LENGTH_RATIO
    max_angle_sd_deg: float = MAX_ANGLE_SD_DEG
    max_compensation_db: float = MAX_COMPENSATION_DB
    min_range_m: float = MIN_RANGE_M
    max_range_m: float | None = None  # e.g. seabed - backstep
    min_separation_ratio: float = 0.0  # isolation test off by default (see module docstring)
    neighbour_db: float = 20.0
    angle_source: str = "target"  # "target" | "stream" (needs a StreamAxis)
    taper_slope: float | None = None  # None: echo.meta['taper_slope'] or the raw-file value


@dataclass
class Candidates:
    """All local maxima above threshold, with the measured quantities and the test outcomes."""

    ping_index: np.ndarray
    range_m: np.ndarray
    ts_uncomp_db: np.ndarray
    theta_al_deg: np.ndarray
    theta_at_deg: np.ndarray
    angle_sd_deg: np.ndarray
    echo_length_ratio: np.ndarray
    compensation_db: np.ndarray
    ok_length: np.ndarray
    ok_angle: np.ndarray
    ok_comp: np.ndarray
    ok_isolated: np.ndarray
    long_echo: np.ndarray  # echo longer than the upper limit (merged / overlapping echoes)
    pulse: PulseModel
    meta: dict = field(default_factory=dict)

    @property
    def accepted(self) -> np.ndarray:
        return self.ok_length & self.ok_angle & self.ok_comp & self.ok_isolated

    def __len__(self):
        return len(self.range_m)


def noise_ts_db(echo: Echogram, percentile: float = 5.0, r_lo: float = MIN_RANGE_M,
                r_hi: float | None = None) -> np.ndarray:
    """STAND-IN noise estimate (until gasflux.masks provides one): mean noise TS [n_range].

    The (low) percentile over pings of the range-compensated power ``TS - 40log r - 2 alpha r`` in
    each sample, scaled to the mean of exponential (complex Gaussian) noise power, then the
    median over the window; returned as a TS profile. Fails where bubbles are present in
    nearly every ping (EK-07): check against a sparse station. Assumes white
    receiver noise, constant with range before TVG.
    """
    r = echo.range_m
    tvg = 40 * np.log10(np.maximum(r, 1e-3)) + 2 * echo.absorption_db_m * r
    sel = (r >= r_lo) & (r <= (r_hi if r_hi is not None else r[-1]))
    lin = 10 ** ((np.asarray(echo.ts_db, float)[:, sel] - tvg[sel]) / 10)
    # complex Gaussian noise: power is exponential, so the p-th percentile is
    # -ln(1 - p) times the mean
    lev = np.median(np.percentile(lin, percentile, axis=0)) / -np.log1p(-percentile / 100.0)
    return 10 * np.log10(lev) + tvg


def find_candidates(echo: Echogram, settings: DetectionSettings = DetectionSettings(),
                    noise_ts: np.ndarray | None = None, axis: StreamAxis | None = None,
                    pulse: PulseModel | None = None) -> Candidates:
    """Local TS maxima of every ping with all single-target measures (see module docstring)."""
    s = settings
    pulse = pulse or PulseModel.for_echogram(echo, s.taper_slope)
    ts = np.asarray(echo.ts_db, float)
    al_all = np.asarray(echo.theta_al_deg, float)
    at_all = np.asarray(echo.theta_at_deg, float)
    r = echo.range_m
    dr = echo.dr
    n_ping, n_r = ts.shape
    half = int(np.ceil(1.6 * s.echo_length_ratio[1] * pulse.nominal_length_m / dr)) + 2
    r_hi = s.max_range_m if s.max_range_m is not None else r[-1]
    win = (r >= s.min_range_m) & (r <= r_hi)
    win[: half + 1] = False
    win[n_r - half - 1:] = False
    tsw = np.where(np.isfinite(ts), ts, -999.0)
    loc = np.zeros_like(win, shape=ts.shape)
    loc[:, 1:-1] = (tsw[:, 1:-1] > tsw[:, :-2]) & (tsw[:, 1:-1] >= tsw[:, 2:])
    loc &= win[None, :]
    # cheap pre-threshold on the raw sample (the interpolated peak is at most ~0.8 dB higher)
    loc &= tsw > s.ts_threshold_db - 1.0
    p_idx, i_idx = np.nonzero(loc)
    ym, y0, yp = tsw[p_idx, i_idx - 1], tsw[p_idx, i_idx], tsw[p_idx, i_idx + 1]
    d, pk = _parabola(ym, y0, yp)
    pk = pk + pulse.peak_correction_db(d)
    pos = i_idx + d + pulse.position_correction(d)
    keep = pk >= s.ts_threshold_db
    if noise_ts is not None:
        keep &= pk - np.asarray(noise_ts, float)[i_idx] >= s.min_snr_db
    p_idx, i_idx, d, pk, pos = p_idx[keep], i_idx[keep], d[keep], pk[keep], pos[keep]
    # echo length
    cols = i_idx[:, None] + np.arange(-half, half + 1)[None, :]
    seg = tsw[p_idx[:, None], cols]
    left, right = _crossings(seg, half, pk - LEVEL_DB)
    length = (right - left) * dr
    ratio = np.where(np.isfinite(length), length / pulse.nominal_length_m, np.inf)
    # angles over the peak +-1 sample, power weighted
    c3 = i_idx[:, None] + np.arange(-1, 2)[None, :]
    w = 10 ** (tsw[p_idx[:, None], c3] / 10)
    a3 = al_all[p_idx[:, None], c3]
    t3 = at_all[p_idx[:, None], c3]
    finite = np.isfinite(a3).all(axis=1) & np.isfinite(t3).all(axis=1)
    with np.errstate(invalid="ignore"):
        al = np.sum(w * a3, axis=1) / w.sum(axis=1)
        at = np.sum(w * t3, axis=1) / w.sum(axis=1)
        sd = np.maximum(np.std(a3, axis=1), np.std(t3, axis=1))
    sd = np.where(finite, sd, np.inf)
    rng_m = r[0] + pos * dr
    if s.angle_source == "stream":
        if axis is None:
            raise ValueError("angle_source='stream' needs a StreamAxis")
        li = np.clip(np.searchsorted(axis.layers.edges_m, rng_m, side="right") - 1, 0, axis.layers.n - 1)
        inside = (rng_m >= axis.layers.edges_m[0]) & (rng_m < axis.layers.edges_m[-1])
        ok_ax = inside & axis.valid[p_idx, li]
        c_al = np.where(ok_ax, axis.theta_al_deg[p_idx, li], al)
        c_at = np.where(ok_ax, axis.theta_at_deg[p_idx, li], at)
    else:
        c_al, c_at = al, at
    comp = np.where(np.isfinite(c_al) & np.isfinite(c_at),
                    beam_mod.compensation_db(echo.beam, c_al, c_at), np.inf)
    lo, hi = s.echo_length_ratio
    ok_iso = np.ones(len(pk), bool)
    if s.min_separation_ratio > 0 and len(pk):
        lim = s.min_separation_ratio * pulse.nominal_length_m
        order = np.lexsort((rng_m, p_idx))
        pp, rr, tt = p_idx[order], rng_m[order], pk[order]
        bad = np.zeros(len(pp), bool)
        for step in range(1, 4):
            same = pp[step:] == pp[:-step]
            close = same & (rr[step:] - rr[:-step] < lim)
            # the earlier element is disturbed by the later if the later is not much weaker
            bad[:-step] |= close & (tt[step:] > tt[:-step] - s.neighbour_db)
            bad[step:] |= close & (tt[:-step] > tt[step:] - s.neighbour_db)
        ok_iso[order] = ~bad
    return Candidates(
        ping_index=p_idx, range_m=rng_m, ts_uncomp_db=pk, theta_al_deg=al, theta_at_deg=at,
        angle_sd_deg=sd, echo_length_ratio=ratio, compensation_db=comp,
        ok_length=(ratio >= lo) & (ratio <= hi), ok_angle=sd <= s.max_angle_sd_deg,
        ok_comp=comp <= s.max_compensation_db, ok_isolated=ok_iso, long_echo=ratio > hi,
        pulse=pulse,
        meta={"settings": s, "nominal_length_m": pulse.nominal_length_m, "n_ping": n_ping},
    )


def to_target_set(echo: Echogram, cand: Candidates, mask: np.ndarray | None = None) -> TargetSet:
    m = cand.accepted if mask is None else mask
    al, at = cand.theta_al_deg[m], cand.theta_at_deg[m]
    ping = cand.ping_index[m]
    if "ping_index" in echo.meta:  # station-wide ping index for real data
        ping = np.asarray(echo.meta["ping_index"])[ping]
    return TargetSet(
        station=echo.station, ping_index=ping, range_m=cand.range_m[m],
        depth_m=beam_mod.depth_from_range(cand.range_m[m], al, at, echo.transducer_depth_m),
        ts_uncomp_db=cand.ts_uncomp_db[m], theta_al_deg=al, theta_at_deg=at,
        compensation_db=cand.compensation_db[m], ts_db=cand.ts_uncomp_db[m] + cand.compensation_db[m],
        echo_length_ratio=cand.echo_length_ratio[m], angle_sd_deg=cand.angle_sd_deg[m],
    )


def detect_targets(echo: Echogram, settings: DetectionSettings = DetectionSettings(),
                   noise_ts: np.ndarray | None = None, axis: StreamAxis | None = None) -> TargetSet:
    """Accepted single targets of an echogram (see module docstring)."""
    return to_target_set(echo, find_candidates(echo, settings, noise_ts, axis))


def concat_targets(sets: list[TargetSet]) -> TargetSet:
    sets = [t for t in sets if t is not None]
    keys = ("ping_index", "range_m", "depth_m", "ts_uncomp_db", "theta_al_deg", "theta_at_deg",
            "compensation_db", "ts_db", "echo_length_ratio", "angle_sd_deg")
    out = {k: np.concatenate([getattr(t, k) for t in sets]) for k in keys}
    ts_f = None
    freq = sets[0].freq_hz if sets else None
    if freq is not None and all(t.ts_f_db is not None for t in sets):
        ts_f = np.concatenate([t.ts_f_db for t in sets])
    return TargetSet(station=sets[0].station if sets else "", freq_hz=freq, ts_f_db=ts_f, **out)


def subset(t: TargetSet, m: np.ndarray) -> TargetSet:
    keys = ("ping_index", "range_m", "depth_m", "ts_uncomp_db", "theta_al_deg", "theta_at_deg",
            "compensation_db", "ts_db", "echo_length_ratio", "angle_sd_deg")
    return TargetSet(station=t.station, freq_hz=t.freq_hz,
                     ts_f_db=None if t.ts_f_db is None else t.ts_f_db[m],
                     **{k: getattr(t, k)[m] for k in keys})


# ------------------------------------------------------------------ TS(f) smoothness
def ts_f_roughness_db(freq_hz, ts_f_db, degree: int = 2) -> np.ndarray:
    """Peak-to-peak residual [dB] of TS(f) about a polynomial of ``degree`` in f, per target.

    A single bubble has a smooth TS(f) over 35-45 kHz (far above resonance); two echoes
    inside one compressed pulse interfere and give ripples with period ``c / (2 dr)``. For two
    scatterers with amplitude ratio rho the ripple is ``20 log10((1+rho)/(1-rho))`` dB
    (3 dB for a pair 15 dB apart).
    """
    f = np.asarray(freq_hz, float)
    y = np.atleast_2d(np.asarray(ts_f_db, float))
    x = (f - f.mean()) / (np.ptp(f) / 2)
    V = np.vander(x, degree + 1)
    out = np.full(y.shape[0], np.nan)
    ok = np.isfinite(y).all(axis=1)
    if ok.any():
        coef, *_ = np.linalg.lstsq(V, y[ok].T, rcond=None)
        res = y[ok].T - V @ coef
        out[ok] = np.ptp(res, axis=0)
    return out


def smooth_spectrum(freq_hz, ts_f_db, max_ripple_db: float = 4.0, degree: int = 2) -> np.ndarray:
    """True where TS(f) passes the smoothness check (NaN spectra fail)."""
    rough = ts_f_roughness_db(freq_hz, ts_f_db, degree)
    return np.isfinite(rough) & (rough <= max_ripple_db)


# -------------------------------------------------------------------- size statistics
def _layer_index(range_m, layers: LayerGrid):
    i = np.searchsorted(layers.edges_m, range_m, side="right") - 1
    return np.where((i >= 0) & (i < layers.n), i, -1)


def layer_depths(targets: TargetSet, layers: LayerGrid, transducer_depth_m: float) -> np.ndarray:
    """Depth of each layer centre along the targets' median direction (vertical if empty)."""
    li = _layer_index(targets.range_m, layers)
    out = np.empty(layers.n)
    for k in range(layers.n):
        m = li == k
        if m.any():
            th = beam_mod.off_axis_angle_deg(np.median(targets.theta_al_deg[m]),
                                            np.median(targets.theta_at_deg[m]))
        else:
            th = 0.0
        out[k] = transducer_depth_m + layers.centres_m[k] * np.cos(np.radians(th))
    return out


def layer_size_stats(targets: TargetSet, layers: LayerGrid, model: SizeModel,
                     transducer_depth_m: float, depths_m: np.ndarray | None = None) -> LayerSizeStats:
    """Number-weighted ``<V>`` and ``<sigma_bs>`` of the accepted targets in each layer."""
    depths = layer_depths(targets, layers, transducer_depth_m) if depths_m is None else depths_m
    li = _layer_index(targets.range_m, layers)
    sig = 10 ** (targets.ts_db / 10)
    n = np.zeros(layers.n, int)
    mv = np.full(layers.n, np.nan)
    ms = np.full(layers.n, np.nan)
    radii, sigmas = [], []
    for k in range(layers.n):
        s_k = sig[li == k]
        a_k = np.asarray(model.radius(s_k, float(depths[k])), float) if s_k.size else np.empty(0)
        ok = np.isfinite(a_k)
        a_k, s_k = a_k[ok], s_k[ok]
        radii.append(a_k)
        sigmas.append(s_k)
        n[k] = a_k.size
        if a_k.size:
            mv[k] = np.mean(4.0 / 3.0 * np.pi * a_k**3)
            ms[k] = np.mean(s_k)
    return LayerSizeStats(layers, n, mv, ms, radii, sigmas)


def layer_diagnostics(targets: TargetSet, stats: LayerSizeStats, model: SizeModel,
                      transducer_depth_m: float, depths_m: np.ndarray | None = None,
                      n_boot: int = 200, block_pings: int = 50, seed: int = 0) -> dict:
    """Per-layer diagnostics: dropped targets, top-5 % share of sum V, block-bootstrap SE.

    ``ratio_rel_se``: relative SE of ``<V>/<sigma>`` from a bootstrap over blocks of
    ``block_pings`` pings (consecutive detections of one bubble are correlated).
    Pass the same ``depths_m`` as to :func:`layer_size_stats`.
    """
    layers = stats.layers
    depths = layer_depths(targets, layers, transducer_depth_m) if depths_m is None else depths_m
    li = _layer_index(targets.range_m, layers)
    rng = np.random.default_rng(seed)
    out = {k: np.full(layers.n, np.nan) for k in
           ("n_in_layer", "n_dropped", "top5_volume_share", "ratio_rel_se", "median_a_mm",
            "n_blocks", "mean_compensation_db")}
    out["depth_m"] = np.asarray(depths, float)
    sig_all = 10 ** (targets.ts_db / 10)
    for k in range(layers.n):
        m = li == k
        out["n_in_layer"][k] = m.sum()
        out["n_dropped"][k] = m.sum() - stats.n_targets[k]
        if stats.n_targets[k] == 0:
            continue
        s_k = sig_all[m]
        a_k = np.asarray(model.radius(s_k, float(depths[k])), float)
        good = np.isfinite(a_k)
        v = 4 / 3 * np.pi * a_k[good] ** 3
        out["median_a_mm"][k] = np.median(a_k[good]) * 1e3
        out["mean_compensation_db"][k] = np.mean(targets.compensation_db[m])
        top = np.sort(v)[::-1][: max(1, int(np.ceil(0.05 * v.size)))]
        out["top5_volume_share"][k] = top.sum() / v.sum()
        blocks = targets.ping_index[m][good] // block_pings
        ub, idx = np.unique(blocks, return_inverse=True)
        out["n_blocks"][k] = ub.size
        if ub.size < 3:
            continue
        vb = np.bincount(idx, v, ub.size)
        sb = np.bincount(idx, s_k[good], ub.size)
        draws = rng.integers(0, ub.size, (n_boot, ub.size))
        ratio = vb[draws].sum(1) / sb[draws].sum(1)
        out["ratio_rel_se"][k] = np.std(ratio) / (vb.sum() / sb.sum())
    out["ambiguity"] = getattr(model.inverter, "ambiguity", None)
    return out


# -------------------------------------------------- detection-truncation correction
def _lognormal_trunc_fit(a, a_min):
    """MLE of (mu, s) of ln a for a sample left-truncated at a_min (per observation)."""
    la, lm = np.log(a), np.log(a_min)

    def nll(p):
        mu, ls = p
        s = np.exp(ls)
        z = (la - mu) / s
        zt = (lm - mu) / s
        return -np.sum(-0.5 * z * z - np.log(s) - special.log_ndtr(-zt))

    p0 = np.array([np.mean(la), np.log(max(np.std(la), 0.05))])
    res = optimize.minimize(nll, p0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    return float(res.x[0]), float(np.exp(res.x[1])), bool(res.success)


def truncation_corrected_stats(targets: TargetSet, layers: LayerGrid, model: SizeModel,
                               transducer_depth_m: float, ts_cut_uncomp_db: float,
                               min_targets: int = 30) -> tuple[LayerSizeStats, dict]:
    """``<V>``, ``<sigma>`` per layer from a lognormal fitted to the targets above a cut.

    Only targets with ``ts_uncomp_db >= ts_cut_uncomp_db`` are used (choose the cut ~1-2 dB
    above the detection threshold so that detection is complete above it). Each target's
    truncation radius follows from its own compensation: ``sigma_min = 10^((cut + C)/10)``.
    The moments of the fitted (untruncated) lognormal give ``<V>`` analytically and
    ``<sigma>`` through ``model.sigma_bs`` (below the table, sigma ~ a^2 from the first
    entry; above it NaN -> the layer fails). ASSUMES a lognormal radius distribution.
    """
    depths = layer_depths(targets, layers, transducer_depth_m)
    li = _layer_index(targets.range_m, layers)
    keep = targets.ts_uncomp_db >= ts_cut_uncomp_db
    n = np.zeros(layers.n, int)
    mv = np.full(layers.n, np.nan)
    ms = np.full(layers.n, np.nan)
    radii, sigmas = [], []
    info = {"mu": np.full(layers.n, np.nan), "s": np.full(layers.n, np.nan),
            "frac_below_cut": np.full(layers.n, np.nan)}
    q = (np.arange(4001) + 0.5) / 4001
    zq = special.ndtri(q)
    for k in range(layers.n):
        m = (li == k) & keep
        sig = 10 ** (targets.ts_db[m] / 10)
        smin = 10 ** ((ts_cut_uncomp_db + targets.compensation_db[m]) / 10)
        z = float(depths[k])
        a = np.asarray(model.radius(sig, z), float)
        amin = np.asarray(model.radius(smin, z), float)
        amin = np.where(np.isfinite(amin), amin, model.a_eq_m[0])
        ok = np.isfinite(a)
        a, sig, amin = a[ok], sig[ok], np.minimum(amin[ok], a[ok])
        radii.append(a)
        sigmas.append(sig)
        n[k] = a.size
        if a.size < min_targets:
            continue
        mu, s, _ = _lognormal_trunc_fit(a, amin)
        info["mu"][k], info["s"][k] = mu, s
        info["frac_below_cut"][k] = special.ndtr((np.log(np.median(amin)) - mu) / s)
        mv[k] = 4 / 3 * np.pi * np.exp(3 * mu + 4.5 * s * s)
        aq = np.exp(mu + s * zq)
        sq = np.asarray(model.sigma_bs(aq, z), float)
        a0, s0 = model.a_eq_m[0], float(model.sigma_bs(model.a_eq_m[0], z))
        sq = np.where(aq < a0, s0 * (aq / a0) ** 2, sq)
        ms[k] = np.mean(sq) if np.all(np.isfinite(sq)) else np.nan
    return LayerSizeStats(layers, n, mv, ms, radii, sigmas), info


# ------------------------------------------------- forward-model fit (overlap + threshold)
def render_line(pulse: PulseModel, range_m: np.ndarray, ping: np.ndarray, sigma_b: np.ndarray,
                n_ping: int, r0: float, n_r: int, noise_sigma: float | None = None,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample TS [dB] of point scatterers on a line (all at one beam angle) [n_ping, n_r].

    Independent of gasflux.synthetic: coherent sum of compressed echoes
    ``sqrt(sigma B) R(r_j - r_i) exp(-i 4 pi f_c r_i / c)`` on the range grid
    ``r0 + j dr``, with complex Gaussian noise of mean power ``noise_sigma`` [m^2, TS units]
    filtered by the compressed pulse. ``sigma_b`` is ``sigma_bs * B``.
    """
    dr = pulse.dr
    half = int(np.ceil(np.max(np.abs(pulse.x_m)) / dr))
    off = np.arange(-half, half + 1)
    j0 = np.rint((range_m - r0) / dr).astype(np.int64)
    j = j0[:, None] + off[None, :]
    ok = (j >= 0) & (j < n_r)
    dx = r0 + j * dr - range_m[:, None]
    rr = (np.interp(dx, pulse.x_m, pulse.r_complex.real, left=0, right=0)
          + 1j * np.interp(dx, pulse.x_m, pulse.r_complex.imag, left=0, right=0))
    amp = np.sqrt(sigma_b) * np.exp(-1j * 4 * np.pi * pulse.f_centre_hz * range_m / pulse.sound_speed)
    c = (amp[:, None] * rr)[ok]
    flat = (ping[:, None] * n_r + j)[ok]
    y = (np.bincount(flat, c.real, n_ping * n_r) + 1j * np.bincount(flat, c.imag, n_ping * n_r))
    y = y.reshape(n_ping, n_r)
    if noise_sigma is not None and noise_sigma > 0:
        rng = rng or np.random.default_rng(0)
        k = (np.interp(off * dr, pulse.x_m, pulse.r_complex.real)
             + 1j * np.interp(off * dr, pulse.x_m, pulse.r_complex.imag))
        w = (rng.standard_normal((n_ping, n_r + k.size - 1))
             + 1j * rng.standard_normal((n_ping, n_r + k.size - 1)))
        from scipy.signal import fftconvolve
        nz = fftconvolve(w, k[None, :], mode="valid", axes=1)
        nz *= np.sqrt(noise_sigma / np.mean(np.abs(nz) ** 2))
        y = y + nz
    return 10 * np.log10(np.maximum(np.abs(y) ** 2, 1e-30))


def _line_echogram(template: Echogram, ts_db, r0, n_r) -> Echogram:
    from gasflux.types import BeamParams

    n_ping = ts_db.shape[0]
    zero = np.zeros_like(ts_db)
    return Echogram(
        station="FIT", ping_time=np.arange(n_ping).astype("datetime64[ns]"),
        range_m=r0 + np.arange(n_r) * template.dr, sv_db=ts_db, ts_db=ts_db,
        theta_al_deg=zero, theta_at_deg=zero, beam=BeamParams(90.0, 90.0, 0.0, 0.0, 0.0, 40e3),
        transducer_depth_m=0.0, sound_speed=template.sound_speed, absorption_db_m=0.0,
        f_start_hz=template.f_start_hz, f_stop_hz=template.f_stop_hz,
        pulse_length_s=template.pulse_length_s, tau_compressed_s=template.tau_compressed_s,
        tx_power_w=template.tx_power_w)


def simulate_layer_detections(echo: Echogram, settings: DetectionSettings, pulse: PulseModel,
                              model: SizeModel, depth: float, range_c: float, thickness: float,
                              comp_db: float, draw, sigma_sum_per_ping: np.ndarray,
                              noise_ts_db: float | None, mean_sigma: float, n_ping: int = 400,
                              seed: int = 0) -> dict:
    """Detections in a simulated layer with Poisson bubble positions along the stream.

    ``draw(rng, n)`` returns ``n`` radii [m]. The bubble intensity of each simulated ping is a
    value of ``sigma_sum_per_ping`` (beam-corrected ``Sigma sigma`` of the layer, drawn at
    random) divided by ``mean_sigma`` and the thickness. All bubbles sit at one beam angle with
    compensation ``comp_db``; the detector is :func:`find_candidates` with ``settings``
    (angle tests not simulated). Returns the accepted compensated TS, and the ratios of the
    plain estimator to the truth of the bubbles present in the layer: ``b_volume``
    (``<V>``), ``b_sigma`` (``<sigma>``) and ``b_ratio`` (``<V>/<sigma>``).
    """
    rng = np.random.default_rng(seed)
    margin = 0.6
    length = thickness + 2 * margin
    r0 = range_c - length / 2
    n_r = int(np.ceil(length / pulse.dr)) + 1
    sp = rng.choice(np.asarray(sigma_sum_per_ping, float), n_ping)
    lam = np.clip(sp, 0, None) / mean_sigma / thickness  # bubbles per metre, per ping
    counts = rng.poisson(lam * length)
    ping = np.repeat(np.arange(n_ping), counts)
    rr = r0 + rng.uniform(0, length, ping.size)
    a = np.asarray(draw(rng, ping.size), float)
    sig = _sigma_extrap(model, a, depth)
    b = 10 ** (-comp_db / 10)
    noise = None if noise_ts_db is None else 10 ** (noise_ts_db / 10)
    ts = render_line(pulse, rr, ping, sig * b, n_ping, r0, n_r, noise, rng)
    eg = _line_echogram(echo, ts, r0, n_r)
    st = DetectionSettings(**{**settings.__dict__, "min_range_m": r0, "max_range_m": r0 + length,
                              "angle_source": "target"})
    nts = None if noise_ts_db is None else np.full(n_r, noise_ts_db)
    cand = find_candidates(eg, st, nts, pulse=pulse)
    lo, hi = range_c - thickness / 2, range_c + thickness / 2
    m = cand.ok_length & cand.ok_isolated & (cand.range_m >= lo) & (cand.range_m < hi)
    ts_acc = cand.ts_uncomp_db[m] + comp_db
    inl = (rr >= lo) & (rr < hi)
    out = {"ts_db": ts_acc, "n_ping": n_ping, "b_volume": np.nan, "b_sigma": np.nan,
           "b_ratio": np.nan, "n_true": int(inl.sum())}
    s_det = 10 ** (ts_acc / 10)
    a_det = np.asarray(model.radius(s_det, depth), float)
    g = np.isfinite(a_det)
    if inl.any() and g.any():
        out["b_volume"] = np.mean(a_det[g] ** 3) / np.mean(a[inl] ** 3)
        out["b_sigma"] = np.mean(s_det[g]) / np.mean(sig[inl])
        out["b_ratio"] = out["b_volume"] / out["b_sigma"]
    return out


def _sigma_extrap(model: SizeModel, a, depth):
    """``model.sigma_bs`` with sigma ~ a^2 outside the radius table."""
    a = np.asarray(a, float)
    sig = np.asarray(model.sigma_bs(a, depth), float)
    a0, a1 = model.a_eq_m[0], model.a_eq_m[-1]
    sig = np.where(a < a0, float(model.sigma_bs(a0, depth)) * (a / a0) ** 2, sig)
    return np.where(a > a1, float(model.sigma_bs(a1, depth)) * (a / a1) ** 2, sig)


def _smooth(x, n):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if n > 1 and x.size > n:
        return np.convolve(x, np.ones(n) / n, mode="valid")
    return x


def overlap_correction(echo: Echogram, cand: Candidates, stats: LayerSizeStats, model: SizeModel,
                       sigma_sum: np.ndarray, *, settings: DetectionSettings,
                       noise_ts: np.ndarray | None = None, depths_m: np.ndarray | None = None,
                       smooth_pings: int = 250, n_sim_bubbles: int = 8000, seed: int = 0,
                       layers_to_fit=None) -> tuple[LayerSizeStats, dict]:
    """First-order correction of ``<V>`` and ``<sigma>`` for overlapping echoes.

    Parametric bootstrap per layer: the detection is simulated
    (:func:`simulate_layer_detections`) with the layer's MEASURED radii (resampled), its
    compensation and noise, and the bubble intensity from echo integration,
    ``Sigma sigma / (<sigma>_meas dz)`` (``sigma_sum`` ``[n_ping, n_layer]``, running mean over
    ``smooth_pings``; a per-ping value is one Poisson realisation and would over-disperse the
    counts). The simulated ratios plain/true, ``b_volume`` and ``b_sigma``, divide the measured
    means.

    Validated (tests/test_g2_sizes.py) only for sparse streams (below ~1 bubble per 0.5 m
    layer, where the bias is small and first order). For denser streams the measured radii are
    themselves inflated and ``<sigma>_meas`` too large, so the simulated intensity, and the
    correction, are too small (at 3 bubbles per layer the corrected ratio is still ~+50 %
    high). ``info['unresolved_fraction']`` = ``1 - exp(-2 lambda d)`` with ``d`` the nominal echo
    length (probability that a bubble has a partner it cannot be separated from) flags this.
    ASSUMES Poisson (unclustered) positions along the stream.
    """
    layers = stats.layers
    depths = np.asarray(depths_m if depths_m is not None else np.full(layers.n, np.nan), float)
    li = _layer_index(cand.range_m, layers)
    mv = np.full(layers.n, np.nan)
    ms = np.full(layers.n, np.nan)
    info = {k: np.full(layers.n, np.nan) for k in ("b_volume", "b_sigma", "b_ratio",
                                                   "bubbles_per_layer", "unresolved_fraction")}
    todo = range(layers.n) if layers_to_fit is None else layers_to_fit
    for k in todo:
        a_obs = stats.a_eq_m[k]
        if a_obs.size < 10 or not np.isfinite(stats.mean_sigma_bs_m2[k]):
            continue
        z = float(depths[k]) if np.isfinite(depths[k]) else float(echo.transducer_depth_m + layers.centres_m[k])
        m = (li == k) & cand.accepted
        comp = float(np.median(cand.compensation_db[m])) if m.any() else 0.0
        ss = _smooth(sigma_sum[:, k], smooth_pings)
        if ss.size == 0 or not np.isfinite(np.mean(ss)):
            continue  # no echo-integration estimate (stream axis invalid in this layer)
        rng_c = float(layers.centres_m[k])
        nts = None if noise_ts is None else float(np.interp(rng_c, echo.range_m, noise_ts))
        msig = float(np.mean(_sigma_extrap(model, a_obs, z)))
        per_layer = max(np.mean(ss) / msig, 1e-3)
        n_sim = int(np.clip(n_sim_bubbles / per_layer, 300, 20000))
        res = simulate_layer_detections(
            echo, settings, cand.pulse, model, z, rng_c, float(layers.thickness_m[k]), comp,
            lambda rng, n, pool=a_obs: rng.choice(pool, n), ss, nts, msig, n_sim, seed + 1000 * k)
        if not np.isfinite(res["b_volume"]):
            continue
        bv, bs = res["b_volume"], res["b_sigma"]
        info["b_volume"][k], info["b_sigma"][k], info["b_ratio"][k] = bv, bs, bv / bs
        info["bubbles_per_layer"][k] = per_layer
        lam = per_layer / float(layers.thickness_m[k])
        info["unresolved_fraction"][k] = 1 - np.exp(-2 * lam * cand.pulse.nominal_length_m)
        mv[k] = stats.mean_volume_m3[k] / bv
        ms[k] = stats.mean_sigma_bs_m2[k] / bs
    out = LayerSizeStats(layers, stats.n_targets, mv, ms, stats.a_eq_m, stats.sigma_bs_m2)
    return out, info


def sigma_sum_per_layer(echo: Echogram, layers: LayerGrid, theta_al_deg, theta_at_deg,
                        noise_sv_linear=None) -> np.ndarray:
    """Beam-corrected ``Sigma sigma`` ``[n_ping, n_layer]`` = layer integral / B(stream angle)."""
    from gasflux import flux

    integral = flux.layer_integral(echo, layers, noise_sv_linear)
    b = beam_mod.two_way(echo.beam, theta_al_deg, theta_at_deg)
    return integral / b
