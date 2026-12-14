"""Bubble shape statistics (aspect ratio and tilt, scale free) from underwater video.

Pipeline
--------
1. Candidates: bright spots in the white top-hat of the green channel, outside masked areas
   (ice, transducer and other orange equipment).
2. Shape: the local background is a plane fitted around the spot. The bubble outline is every
   pixel that departs from it, brighter OR darker, by more than a fraction of the local peak
   (a bubble seen side-on has a bright cap and a dark lower rim). The ellipse follows from the
   second moments of the filled outline.
3. Tracking: spots are linked from frame to frame after removing the camera motion. Only tracks
   that rise are bubbles; static features and slowly drifting particles are rejected. A track is
   ONE bubble, so frames are not independent samples: every track gets total weight 1.
4. View frame: a radially symmetric camera model, calibrated from the optical flow while the
   camera pans, removes lens distortion, perspective and camera roll/pitch from each ellipse.
5. Bias: synthetic ellipses are rendered with pixel integration, optical blur and motion blur and
   measured with the same estimator. The off-axis smear of the lens is estimated from the data.

Conventions
-----------
* ``chi``  : major/minor axis of the projected ellipse (>= 1). Under orthographic projection the
  projected aspect ratio of an oblate spheroid is never larger than the true one.
* ``tilt`` : angle of the major axis from the image horizontal, degrees, in (-90, 90], positive
  when the right-hand end is higher (counter-clockwise on screen).
* Image coordinates: x to the right, y DOWN, pixel centres at integers.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

_SQ3 = np.ones((3, 3), bool)


@dataclass(frozen=True)
class ShapeConfig:
    """All thresholds of the pipeline (pixels and 8-bit digital numbers, DN)."""

    # candidates and masks
    tophat_size: int = 31
    seed_threshold: float = 12.0
    water_y_min: int = 600  # rows above are ice or the ice/water boundary
    border: int = 4
    orange_dilate: int = 31
    # outline
    outline_fraction: float = 0.40
    # quality filters on single detections
    min_contrast: float = 18.0
    min_deq_px: float = 5.5  # sqrt(major * minor): size cut that does not prefer a shape
    min_major_px: float = 0.0
    min_minor_px: float = 2.5
    max_major_px: float = 24.0  # longer outlines are smears or merged spots
    max_blur_px: float = 3.5  # image displacement during the exposure
    min_sharpness: float = 0.30
    min_fill: float = 0.82
    max_fill: float = 1.15
    # tracking and track filters
    initial_rise_px: float = 4.5  # prior upward displacement per frame of a new track
    gate_px: float = 7.0
    max_gap: int = 2
    min_track_len: int = 6
    min_rise_px: float = 1.5  # median upward displacement per frame, camera motion removed
    min_total_rise_px: float = 15.0
    min_good_per_track: int = 2


@dataclass(frozen=True)
class BlobFit:
    x: float
    y: float
    major: float
    minor: float
    tilt: float
    fill: float  # outline area / area of the moment ellipse (1 for a filled ellipse)
    contrast: float  # DN
    sharpness: float  # edge gradient / intensity range, about 0.4/sigma_px for a blurred step
    clipped: bool  # outline touches the patch, the image border or a masked area

    @property
    def chi(self) -> float:
        return self.major / self.minor


# --------------------------------------------------------------------------- shape of one blob


def ellipse_from_mask(mask: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Moment ellipse of a filled binary region: ``(x, y, major, minor, tilt, fill)``."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        raise ValueError("region too small")
    mx, my = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - mx, ys - my]), bias=True) + np.eye(2) / 12.0
    major, minor, tilt = ellipse_from_cov(cov)
    return mx, my, major, minor, tilt, len(xs) / (np.pi / 4 * major * minor)


def ellipse_from_cov(cov: np.ndarray) -> tuple[float, float, float]:
    """``(major, minor, tilt)`` of the uniform ellipse with second moments ``cov`` (x, y down)."""
    ev, vec = np.linalg.eigh(cov)
    major, minor = 4 * np.sqrt(max(ev[1], 1e-9)), 4 * np.sqrt(max(ev[0], 1e-9))
    tilt = np.degrees(np.arctan2(-vec[1, 1], vec[0, 1]))
    return float(major), float(minor), float(wrap_tilt(tilt))


def cov_from_ellipse(major: float, minor: float, tilt: float) -> np.ndarray:
    t = np.radians(tilt)
    u = np.array([np.cos(t), -np.sin(t)])
    v = np.array([np.sin(t), np.cos(t)])
    return (major / 4) ** 2 * np.outer(u, u) + (minor / 4) ** 2 * np.outer(v, v)


def wrap_tilt(tilt):
    """Wrap an axis angle to (-90, 90]."""
    return 90.0 - np.mod(90.0 - np.asarray(tilt, float), 180.0)


def _plane_background(patch: np.ndarray, ring: int = 5) -> tuple[np.ndarray, float]:
    """Robust plane through the outer ring of the patch; returns (plane, noise sd)."""
    h, w = patch.shape
    yy, xx = np.mgrid[0:h, 0:w]
    edge = (xx < ring) | (yy < ring) | (xx >= w - ring) | (yy >= h - ring)
    a = np.column_stack([np.ones(edge.sum()), xx[edge], yy[edge]])
    z = patch[edge]
    keep = np.ones(len(z), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        res = z - a @ coef
        sd = max(1.4826 * np.median(np.abs(res - np.median(res))), 0.7)
        keep = np.abs(res) < 2.5 * sd
    return coef[0] + coef[1] * xx + coef[2] * yy, float(sd)


def fit_blob(
    image: np.ndarray,
    x: float,
    y: float,
    *,
    fraction: float = 0.40,
    two_sided: bool = True,
    half: int = 20,
    exclude: np.ndarray | None = None,
) -> BlobFit | None:
    """Measure the blob whose bright part is at ``(x, y)`` in a single-channel image.

    ``two_sided`` includes pixels darker than the background in the outline; ``False`` keeps only
    the bright part. Returns ``None`` when there is no usable bright core near the point.
    """
    h, w = image.shape
    ix, iy = int(round(x)), int(round(y))
    x0, y0 = max(ix - half, 0), max(iy - half, 0)
    x1, y1 = min(ix + half + 1, w), min(iy + half + 1, h)
    patch = image[y0:y1, x0:x1].astype(float)
    if min(patch.shape) < 12:
        return None
    plane, noise = _plane_background(patch)
    res = patch - plane
    cy, cx = iy - y0, ix - x0
    core = res[max(cy - 3, 0) : cy + 4, max(cx - 3, 0) : cx + 4]
    peak = float(core.max()) if core.size else 0.0
    if peak < 4 * noise:
        return None
    lab, n = ndimage.label(res > max(0.5 * peak, 3 * noise), _SQ3)
    if n == 0:
        return None
    ys, xs = np.nonzero(lab)
    i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    if (xs[i] - cx) ** 2 + (ys[i] - cy) ** 2 > 36:
        return None
    seed = lab == lab[ys[i], xs[i]]
    near = ndimage.binary_dilation(seed, _SQ3, iterations=4)
    amp = float(np.percentile(np.abs(res[near]), 98))
    thr = max(fraction * amp, 3 * noise)
    mask = (np.abs(res) > thr) if two_sided else (res > thr)
    # close the zero crossing between a bright cap and its dark rim
    mask = ndimage.binary_closing(np.pad(mask, 2), _SQ3)[2:-2, 2:-2] | mask
    lab, _ = ndimage.label(mask, _SQ3)
    ids = np.unique(lab[seed & mask])
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None
    mask = ndimage.binary_fill_holes(np.isin(lab, ids))
    if mask.sum() < 4:
        return None
    mx, my, major, minor, tilt, fill = ellipse_from_mask(mask)
    grown = ndimage.binary_dilation(mask, _SQ3)
    gy, gx = np.gradient(res)
    rng = np.percentile(res[near], 98) - np.percentile(res[near], 2)
    sharp = float(np.percentile(np.hypot(gx, gy)[grown], 90) / max(rng, 1e-6))
    clipped = bool(grown[0].any() or grown[-1].any() or grown[:, 0].any() or grown[:, -1].any())
    if exclude is not None:
        clipped = clipped or bool((grown & exclude[y0:y1, x0:x1]).any())
    return BlobFit(mx + x0, my + y0, major, minor, tilt, fill, amp, sharp, clipped)


# --------------------------------------------------------------------------------- whole frames


def exclusion_mask(frame_bgr: np.ndarray, cfg: ShapeConfig) -> np.ndarray:
    """True where nothing may be measured: ice, orange equipment and the transducer pole."""
    import cv2

    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    orange = (((hue < 25) | (hue > 168)) & (sat > 90) & (val > 60)).astype(np.uint8)
    mask = cv2.dilate(orange, np.ones((cfg.orange_dilate, cfg.orange_dilate), np.uint8)) > 0
    n, _, st, _ = cv2.connectedComponentsWithStats(orange, 8)
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        if area > 400:  # transducer housing: also mask the pole above and a margin around it
            mask[max(y - int(1.6 * bh), 0) : y + int(1.25 * bh) + 15, max(x - 30, 0) : x + bw + 30] = True
    mask[: min(cfg.water_y_min, h)] = True
    b = cfg.border
    mask[:, :b] = mask[:, w - b :] = True
    mask[h - b :] = True
    return mask


def detect_frame(
    frame_bgr: np.ndarray,
    cfg: ShapeConfig = ShapeConfig(),
    variants: dict[str, tuple[float, bool]] | None = None,
) -> list[dict]:
    """Measure all candidate spots of one frame.

    ``variants`` maps a column suffix to ``(outline_fraction, two_sided)`` for extra estimates
    used in the sensitivity analysis.
    """
    import cv2

    green = frame_bgr[..., 1]
    excl = exclusion_mask(frame_bgr, cfg)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.tophat_size, cfg.tophat_size))
    top = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, ker)
    top[excl] = 0
    n, _, st, cen = cv2.connectedComponentsWithStats(
        (top > cfg.seed_threshold).astype(np.uint8), 8
    )
    out: list[dict] = []
    order = np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if n > 1 else []
    for k in order:
        area = st[k, cv2.CC_STAT_AREA]
        if area < 4 or area > 2000:
            continue
        size = max(st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT])
        half = int(np.clip(size + 12, 20, 60))
        cx, cy = cen[k]
        fit = fit_blob(green, cx, cy, fraction=cfg.outline_fraction, half=half, exclude=excl)
        if fit is None:
            continue
        if any((fit.x - d["x"]) ** 2 + (fit.y - d["y"]) ** 2 < 16 for d in out):
            continue  # second seed inside an outline already measured
        row = {f: getattr(fit, f) for f in BlobFit.__dataclass_fields__}
        for name, (frac, two) in (variants or {}).items():
            alt = fit_blob(green, cx, cy, fraction=frac, two_sided=two, half=half)
            for f in ("major", "minor", "tilt"):
                row[f"{f}_{name}"] = getattr(alt, f) if alt else np.nan
        out.append(row)
    return out


def camera_motion(prev_gray: np.ndarray, gray: np.ndarray, y_max: int = 640) -> np.ndarray:
    """Similarity transform (2x3) mapping scene points of the previous frame into this frame.

    Estimated from the texture of the ice (and the transducer) in the upper part of the image.
    """
    import cv2

    ident = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    pts = cv2.goodFeaturesToTrack(prev_gray[:y_max], 250, 0.01, 12)
    if pts is None or len(pts) < 8:
        return ident
    new, ok, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(31, 31), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return ident
    m, _ = cv2.estimateAffinePartial2D(pts[ok], new[ok], ransacReprojThreshold=1.0)
    return ident if m is None else m


# ------------------------------------------------------------------------------------- tracking


def link_tracks(det: pd.DataFrame, motions: dict[int, np.ndarray], cfg: ShapeConfig) -> pd.DataFrame:
    """Link detections (columns ``frame, x, y``) into tracks.

    Adds ``track``, ``wvx, wvy`` (scene velocity, px/frame, camera motion removed) and
    ``ivx, ivy`` (image velocity, px/frame, which sets the motion blur).
    """
    det = det.reset_index(drop=True)
    n = len(det)
    track = np.full(n, -1)
    wv = np.full((n, 2), np.nan)
    iv = np.full((n, 2), np.nan)
    xy = det[["x", "y"]].to_numpy(float)
    by_frame = {int(f): np.asarray(i) for f, i in det.groupby("frame").indices.items()}
    if not by_frame:
        return det.assign(track=track, wvx=wv[:, 0], wvy=wv[:, 1], ivx=iv[:, 0], ivy=iv[:, 1])
    active: list[dict] = []
    next_id = 0
    ident = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    for frame in range(min(by_frame), max(by_frame) + 1):
        m = motions.get(frame, ident)
        for t in active:
            t["scene"] = m[:, :2] @ t["scene"] + m[:, 2]  # last position, carried along
            t["gap"] += 1
        active = [t for t in active if t["gap"] <= cfg.max_gap + 1]
        free = list(by_frame.get(frame, []))
        # established tracks choose first, then single-detection tracks
        for established in (True, False):
            tr = [t for t in active if (t["n"] > 1) == established and t["gap"] > 0]
            if not tr or not free:
                continue
            cost = np.full((len(tr), len(free)), 1e6)
            for a, t in enumerate(tr):
                vel = t["vel"] if established else np.array([0.0, -cfg.initial_rise_px])
                pred = t["scene"] + vel * t["gap"]
                for b, j in enumerate(free):
                    d = xy[j] - pred
                    if established:
                        c = np.hypot(*d) / (cfg.gate_px + 2 * (t["gap"] - 1))
                    else:
                        c = np.hypot(d[0] / 1.4, d[1]) / (cfg.gate_px * t["gap"])
                    if c <= 1:
                        cost[a, b] = c
            used = []
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] > 1:
                    continue
                t, j = tr[a], free[b]
                v = (xy[j] - t["scene"]) / t["gap"]
                vi = (xy[j] - t["image"]) / t["gap"]
                t["vel"] = v if t["n"] == 1 else 0.6 * t["vel"] + 0.4 * v
                wv[j], iv[j] = v, vi
                if t["n"] == 1:
                    wv[t["last"]], iv[t["last"]] = v, vi
                t.update(scene=xy[j].copy(), image=xy[j].copy(), gap=0, n=t["n"] + 1, last=j)
                track[j] = t["id"]
                used.append(j)
            free = [j for j in free if j not in used]
        for j in free:
            active.append(
                {"id": next_id, "scene": xy[j].copy(), "image": xy[j].copy(), "gap": 0,
                 "n": 1, "vel": np.zeros(2), "last": j}
            )
            track[j] = next_id
            next_id += 1
    return det.assign(track=track, wvx=wv[:, 0], wvy=wv[:, 1], ivx=iv[:, 0], ivy=iv[:, 1])


# -------------------------------------------------------------------------- filters, statistics


def quality_reason(det: pd.DataFrame, cfg: ShapeConfig) -> pd.Series:
    """First failed single-detection filter per row, or ``""``."""
    tests = [
        ("faint", det.contrast < cfg.min_contrast),
        ("small", (np.sqrt(det.major * det.minor) < cfg.min_deq_px)
         | (det.major < cfg.min_major_px) | (det.minor < cfg.min_minor_px)),
        ("large", det.major > cfg.max_major_px),
        ("motion blur", np.hypot(det.blur_dx, det.blur_dy) > cfg.max_blur_px
         if "blur_dx" in det else det.major < 0),
        ("blurred", det.sharpness < cfg.min_sharpness),
        ("irregular", (det.fill < cfg.min_fill) | (det.fill > cfg.max_fill)),
        ("clipped", det.clipped.astype(bool)),
    ]
    reason = pd.Series("", index=det.index, dtype=object)
    for name, failed in tests:
        reason[(reason == "") & failed] = name
    return reason


def classify(det: pd.DataFrame, cfg: ShapeConfig) -> pd.DataFrame:
    """Add ``reason`` ("" = accepted) and ``weight`` (each accepted bubble sums to 1)."""
    out = det.copy()
    reason = quality_reason(out, cfg)
    g = out.groupby("track")
    length = g.y.transform("size")
    vy = g.wvy.transform("median")
    total = -g.wvy.transform("sum")
    reason[length < cfg.min_track_len] = "short track"
    rising = (-vy >= cfg.min_rise_px) & (total >= cfg.min_total_rise_px)
    reason[(length >= cfg.min_track_len) & ~rising] = "not rising"
    good = (reason == "").astype(int).groupby(out.track).transform("sum")
    reason[(reason == "") & (good < cfg.min_good_per_track)] = "too few good frames"
    out["reason"] = reason
    ok = reason == ""
    counts = out[ok].groupby("track").track.transform("size")
    out["weight"] = 0.0
    out.loc[ok, "weight"] = 1.0 / counts
    return out


def weighted_quantile(values, q, weights=None) -> np.ndarray:
    v = np.asarray(values, float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(v) & (w > 0)
    v, w = v[ok], w[ok]
    if v.size == 0:
        return np.full(np.shape(q), np.nan)
    i = np.argsort(v)
    v, w = v[i], w[i]
    p = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, p, v)


def bootstrap_quantiles(values, tracks, q, weights, n_boot: int = 1000, seed: int = 1) -> np.ndarray:
    """Quantiles of ``n_boot`` resamples of whole tracks (bubbles); shape ``[n_boot, len(q)]``."""
    rng = np.random.default_rng(seed)
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    groups = list(pd.Series(np.asarray(tracks)).groupby(np.asarray(tracks)).indices.values())
    out = np.empty((n_boot, len(q)))
    for b in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        out[b] = weighted_quantile(values[idx], q, weights[idx])
    return out


def tilt_summary(tilt, weights=None) -> dict[str, float]:
    t = np.asarray(tilt, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)
    mean = float(np.average(t, weights=w))
    p = weighted_quantile(t, [0.1, 0.5, 0.9], w)
    return {
        "n": int((w > 0).sum()),
        "mean_deg": mean,
        "median_deg": float(p[1]),
        "p10_deg": float(p[0]),
        "p90_deg": float(p[2]),
        "sd_deg": float(np.sqrt(np.average((t - mean) ** 2, weights=w))),
        "rms_deg": float(np.sqrt(np.average(t**2, weights=w))),
        "median_abs_deg": float(weighted_quantile(np.abs(t), 0.5, w)),
    }


# ------------------------------------------------------------------- synthetic images and bias


def render_ellipse(
    shape: tuple[int, int],
    x: float,
    y: float,
    major: float,
    minor: float,
    tilt: float,
    *,
    amplitude: float = 50.0,
    background: float = 90.0,
    blur_sigma: float = 0.8,
    motion: tuple[float, float] = (0.0, 0.0),
    lower_amplitude: float | None = None,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
    supersample: int = 6,
) -> np.ndarray:
    """Image of one ellipse with pixel integration, Gaussian blur and linear motion blur.

    ``motion`` is the displacement (dx, dy) in pixels during the exposure. With
    ``lower_amplitude`` (e.g. negative) the half below the major axis gets that amplitude, which
    mimics the bright cap / dark rim appearance of a bubble.
    """
    h, w = shape
    s = supersample
    pad = int(np.ceil(major / 2 + 4 * blur_sigma + np.hypot(*motion) / 2)) + 2
    x0, x1 = max(int(x) - pad, 0), min(int(x) + pad + 2, w)
    y0, y1 = max(int(y) - pad, 0), min(int(y) + pad + 2, h)
    off = (np.arange(s) + 0.5) / s - 0.5
    gx = (np.arange(x0, x1)[:, None] + off).ravel()
    gy = (np.arange(y0, y1)[:, None] + off).ravel()
    t = np.radians(tilt)
    n_motion = max(int(np.ceil(np.hypot(*motion) * s / 1.5)), 1)
    acc = np.zeros((gy.size, gx.size))
    for k in range(n_motion):
        f = (k + 0.5) / n_motion - 0.5
        dx = gx[None, :] - (x + f * motion[0])
        dy = gy[:, None] - (y + f * motion[1])
        u = dx * np.cos(t) - dy * np.sin(t)  # along the major axis
        v = dx * np.sin(t) + dy * np.cos(t)  # along the minor axis, downwards
        inside = (2 * u / major) ** 2 + (2 * v / minor) ** 2 <= 1
        if lower_amplitude is None:
            acc += inside * amplitude
        else:
            acc += inside * np.where(v < 0, amplitude, lower_amplitude)
    acc /= n_motion
    pix = acc.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))
    img = np.zeros(shape)
    img[y0:y1, x0:x1] = pix
    if blur_sigma > 0:
        img = ndimage.gaussian_filter(img, blur_sigma)
    img += background
    if noise > 0:
        img += (rng or np.random.default_rng(0)).normal(0, noise, shape)
    return img


def measure_synthetic(
    major: float, minor: float, tilt: float, *, fraction: float = 0.40, two_sided: bool = True,
    offset: tuple[float, float] = (0.0, 0.0), **render
) -> BlobFit | None:
    """Render an ellipse and measure it with the production estimator."""
    half = int(np.clip(major + 12, 20, 60))
    size = 2 * half + 9
    c = size // 2
    img = render_ellipse((size, size), c + offset[0], c + offset[1], major, minor, tilt, **render)
    return fit_blob(img, c + offset[0], c + offset[1], fraction=fraction, two_sided=two_sided, half=half)


def bias_table(
    majors, chis, *, blur_sigma: float, motion: tuple[float, float] = (0.0, 0.0),
    tilt_sd: float = 10.0, noise: float = 2.0, n: int = 24, seed: int = 2, **kwargs
) -> pd.DataFrame:
    """Median measured chi of synthetic ellipses with random sub-pixel position and tilt."""
    rng = np.random.default_rng(seed)
    rows = []
    for major in majors:
        for chi in chis:
            got = []
            for _ in range(n):
                true_tilt = rng.normal(0, tilt_sd)
                f = measure_synthetic(
                    major, major / chi, true_tilt, blur_sigma=blur_sigma,
                    motion=motion, noise=noise, rng=rng, offset=tuple(rng.uniform(-0.5, 0.5, 2)),
                    **kwargs,
                )
                if f:
                    got.append((f.chi, f.major, f.minor, wrap_tilt(f.tilt - true_tilt)))
            m = np.median(got, axis=0) if got else (np.nan,) * 4
            err = float(np.std([g[3] for g in got])) if got else np.nan
            rows.append(dict(major=major, chi=chi, chi_measured=m[0], major_measured=m[1],
                             minor_measured=m[2], bias_ratio=m[0] / chi, tilt_error_sd=err))
    return pd.DataFrame(rows)


def correct_blur_bias(
    major: float, minor: float, tilt: float, motion: tuple[float, float], *,
    blur_sigma: float = 0.8, fraction: float = 0.40, n_iter: int = 6
) -> tuple[float, float, float]:
    """Ellipse that, rendered with this blur and motion, is measured as ``(major, minor, tilt)``.

    Fixed-point iteration on the second-moment matrix. The model is a uniformly bright ellipse.
    """
    target = cov_from_ellipse(major, minor, tilt)
    guess = target.copy()
    for _ in range(n_iter):
        a, b, t = ellipse_from_cov(guess)
        offs = ((0.0, 0.0), (0.25, 0.25), (-0.25, 0.25))
        covs = []
        for off in offs:
            f = measure_synthetic(a, b, t, fraction=fraction, blur_sigma=blur_sigma,
                                  motion=motion, offset=off)
            if f:
                covs.append(cov_from_ellipse(f.major, f.minor, f.tilt))
        if not covs:
            break
        guess = guess + 0.8 * (target - np.mean(covs, axis=0))
        ev, vec = np.linalg.eigh(guess)
        ev = np.maximum(ev, (0.8 / 4) ** 2)  # not thinner than 0.8 px
        guess = (vec * ev) @ vec.T
    return ellipse_from_cov(guess)


# ------------------------------------------------------------------------------- view geometry


def projected_aspect(chi, elevation_deg):
    """Apparent aspect of an upright oblate spheroid seen ``elevation_deg`` from horizontal."""
    b = np.radians(elevation_deg)
    chi = np.asarray(chi, float)
    return chi / np.sqrt(np.cos(b) ** 2 + (chi * np.sin(b)) ** 2)


def deprojected_aspect(chi_apparent, elevation_deg, chi_max: float = 8.0):
    """Inverse of :func:`projected_aspect`, limited to ``chi_max`` where it is ill-posed."""
    b = np.radians(elevation_deg)
    c = np.asarray(chi_apparent, float)
    den = 1 - (c * np.sin(b)) ** 2
    out = c * np.cos(b) / np.sqrt(np.clip(den, 1e-6, None))
    return np.minimum(np.where(den <= 0, chi_max, out), chi_max)


@dataclass(frozen=True)
class CameraModel:
    """Radially symmetric lens plus camera attitude, as seen from the water.

    Image radius from the centre: ``r = f_px * (t + k3 t**3 + k5 t**5)``, ``t`` the angle from the
    optical axis IN WATER (lens and flat window together). ``pitch_deg`` is nose-down positive,
    ``roll_deg`` positive when the true horizon rises to the right in the image. Camera
    coordinates: x right, y down, z forward.
    """

    f_px: float = 1330.0
    k3: float = 0.0
    k5: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    cx: float = 960.0
    cy: float = 720.0

    def _radius(self, theta):
        return self.f_px * (theta + self.k3 * theta**3 + self.k5 * theta**5)

    def ray(self, x: float, y: float) -> np.ndarray:
        """Unit vector in water of pixel ``(x, y)``."""
        dx, dy = x - self.cx, y - self.cy
        r = np.hypot(dx, dy)
        if r < 1e-9:
            return np.array([0.0, 0.0, 1.0])
        grid = np.linspace(0, 1.4, 2801)
        theta = np.interp(r, np.maximum.accumulate(self._radius(grid)), grid)
        s = np.sin(theta) / r
        return np.array([dx * s, dy * s, np.cos(theta)])

    def pixel(self, d: np.ndarray) -> np.ndarray:
        d = d / np.linalg.norm(d)
        s = np.hypot(d[0], d[1])
        if s < 1e-12:
            return np.array([self.cx, self.cy])
        r = self._radius(np.arctan2(s, d[2]))
        return np.array([self.cx + r * d[0] / s, self.cy + r * d[1] / s])

    def up(self) -> np.ndarray:
        p, r = np.radians([self.pitch_deg, self.roll_deg])
        return np.array([-np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), -np.sin(p)])

    def local_frame(self, x: float, y: float) -> tuple[np.ndarray, float]:
        """``(J, elevation_deg)`` at a pixel.

        ``J`` maps small displacements across the line of sight, along (world horizontal, world
        down), in radians, to image pixels (x, y down).
        """
        d, u = self.ray(x, y), self.up()
        down = -(u - (u @ d) * d)
        down /= np.linalg.norm(down)
        right = np.cross(down, d)
        e = 1e-5
        j = np.column_stack(
            [(self.pixel(d + e * v) - self.pixel(d - e * v)) / (2 * e) for v in (right, down)]
        )
        return j, float(np.degrees(np.arcsin(u @ d)))


def to_view_frame(
    major: float, minor: float, tilt: float, x: float, y: float, camera: CameraModel
) -> tuple[float, float, float, float]:
    """Ellipse as seen across the line of sight, free of lens distortion and camera attitude.

    Returns ``(major, minor, tilt, elevation_deg)``; the axes are scaled by ``camera.f_px`` so
    they stay close to pixels, and the tilt is measured from the WORLD horizontal.
    """
    j, elevation = camera.local_frame(x, y)
    jinv = np.linalg.inv(j / camera.f_px)
    a, b, t = ellipse_from_cov(jinv @ cov_from_ellipse(major, minor, tilt) @ jinv.T)
    return a, b, t, elevation


def fit_rotating_camera(
    a: np.ndarray,
    b: np.ndarray,
    pair: np.ndarray,
    *,
    start: CameraModel = CameraModel(1330.0, 0.33, 0.13, 8.0, 2.0),
) -> tuple[CameraModel, dict]:
    """Calibrate lens and attitude from features tracked between frames of a panning camera.

    ``a``, ``b`` are pixel positions ``[n, 2]`` in the first and second frame of pair ``pair``.
    Each pair has its own rotation and a translation relative to a horizontal ceiling (the ice
    underside, whose normal gives pitch and roll). ``f_px``, ``k3``, ``k5``, pitch and roll are
    common to all pairs. Also returns the residuals and the mean rotation axis, which for a
    camera turning on a vertical pole is an independent estimate of the vertical.
    """
    pair = np.unique(pair, return_inverse=True)[1]
    n = int(pair.max()) + 1
    centre = np.array([start.cx, start.cy])
    theta = np.linspace(0, 1.4, 4001)

    def residual(p):
        f, k3, k5 = p[0] * 1000, p[1], p[2]
        w = p[5:].reshape(n, 6)
        radius = np.maximum.accumulate(f * (theta + k3 * theta**3 + k5 * theta**5))
        d = a - centre
        r = np.hypot(*d.T)
        t = np.interp(r, radius, theta)
        s = np.sin(t) / np.maximum(r, 1e-9)
        d = np.column_stack([d[:, 0] * s, d[:, 1] * s, np.cos(t)])
        up = CameraModel(pitch_deg=p[3] * 10, roll_deg=p[4] * 10).up()
        d = d + w[pair, 3:] * np.maximum(d @ up, 0)[:, None]  # ceiling parallax
        d /= np.linalg.norm(d, axis=1)[:, None]
        d = Rotation.from_rotvec(w[pair, :3]).apply(d)
        s = np.hypot(d[:, 0], d[:, 1])
        t = np.arctan2(s, d[:, 2])
        r = f * (t + k3 * t**3 + k5 * t**5)
        return (centre + d[:, :2] * (r / np.maximum(s, 1e-12))[:, None] - b).ravel()

    sparsity = lil_matrix((2 * len(a), 5 + 6 * n), dtype=int)
    sparsity[:, :5] = 1
    for k in range(n):
        idx = np.nonzero(pair == k)[0]
        sparsity[np.ix_(np.concatenate([2 * idx, 2 * idx + 1]), range(5 + 6 * k, 11 + 6 * k))] = 1
    x = np.r_[start.f_px / 1000, start.k3, start.k5, start.pitch_deg / 10, start.roll_deg / 10,
              np.zeros(6 * n)]
    scale = np.r_[0.2, 0.2, 0.2, 0.3, 0.3, np.full(6 * n, 0.02)]
    for loss, f_scale, n_eval in (("soft_l1", 8.0, 40), ("soft_l1", 2.0, 40), ("cauchy", 0.7, 60)):
        sol = least_squares(residual, x, jac_sparsity=sparsity, loss=loss, f_scale=f_scale,
                            x_scale=scale, max_nfev=n_eval)
        x = sol.x
    camera = CameraModel(x[0] * 1000, x[1], x[2], x[3] * 10, x[4] * 10, start.cx, start.cy)
    err = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    rot = x[5:].reshape(n, 6)[:, :3]
    axis = np.median(rot * np.sign(rot[:, 1:2]), axis=0)
    axis /= np.linalg.norm(axis)
    info = {
        "n_pairs": n, "n_points": len(a),
        "residual_median_px": float(np.median(err)), "residual_p75_px": float(np.percentile(err, 75)),
        "axis_roll_deg": float(np.degrees(np.arctan2(axis[0], axis[1]))),
        "axis_pitch_deg": float(np.degrees(np.arcsin(axis[2]))),
    }
    return camera, info


# ------------------------------------------------------------------------- off-axis lens smear


def view_covariances(det: pd.DataFrame, camera: CameraModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """View-frame second moments ``[n, 2, 2]``, the image radial unit vector mapped into the
    view frame ``[n, 2]`` and the radius from the image centre of each detection."""
    cov = np.empty((len(det), 2, 2))
    radial = np.empty((len(det), 2))
    radius = np.empty(len(det))
    for i, r in enumerate(det.itertuples()):
        j, _ = camera.local_frame(r.x, r.y)
        jinv = np.linalg.inv(j / camera.f_px)
        cov[i] = jinv @ cov_from_ellipse(r.major, r.minor, r.tilt) @ jinv.T
        d = np.array([r.x - camera.cx, r.y - camera.cy])
        radius[i] = np.hypot(*d)
        radial[i] = jinv @ (d / max(radius[i], 1e-9))
    return cov, radial, radius


def fit_radial_smear(cov, radial, radius, weights) -> float:
    """``k`` in ``variance = k * (radius / 1000 px)**4`` of a radial image smear.

    ASSUMES that bubbles are level on average, so that any systematic off-diagonal moment that
    grows toward the image corners comes from the lens. Not independent of the tilt result.
    """
    g = radial[:, 0] * radial[:, 1] * (radius / 1000.0) ** 4
    w = np.asarray(weights, float)
    return float(np.sum(w * cov[:, 0, 1] * g) / np.sum(w * g * g))


def remove_radial_smear(cov, radial, radius, k: float) -> np.ndarray:
    """Ellipses ``[n, (major, minor, tilt)]`` after subtracting the fitted radial smear."""
    out = np.empty((len(cov), 3))
    for i in range(len(cov)):
        c = cov[i] - max(k, 0) * (radius[i] / 1000.0) ** 4 * np.outer(radial[i], radial[i])
        ev, vec = np.linalg.eigh(c)
        c = (vec * np.maximum(ev, (1.2 / 4) ** 2)) @ vec.T  # not thinner than 1.2 px
        out[i] = ellipse_from_cov(c)
    return out


# --------------------------------------------------------------------------- GoPro telemetry


def _boxes(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, kind = struct.unpack(">I4s", f.read(8))
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", f.read(8))[0], 16
        elif size == 0:
            size = end - pos
        if size < head:
            return
        yield kind, pos + head, pos + size
        pos += size


def _find(f, span, *path):
    out = []
    for kind, a, b in _boxes(f, *span):
        if kind == path[0]:
            out += [(a, b)] if len(path) == 1 else _find(f, (a, b), *path[1:])
    return out


def _read(f, span) -> bytes:
    f.seek(span[0])
    return f.read(span[1] - span[0])


def parse_klv(buf: bytes):
    """Yield ``(key, type, struct_size, repeat, payload)`` of a GPMF buffer, depth first."""
    pos = 0
    while pos + 8 <= len(buf):
        key, kind, size = buf[pos : pos + 4], buf[pos + 4 : pos + 5], buf[pos + 5]
        repeat = struct.unpack(">H", buf[pos + 6 : pos + 8])[0]
        if key == b"\0\0\0\0":
            return
        data = buf[pos + 8 : pos + 8 + size * repeat]
        if kind == b"\0":
            yield from parse_klv(data)
        else:
            yield key, kind, size, repeat, data
        pos += 8 + (size * repeat + 3) // 4 * 4


def read_gopro_telemetry(path) -> dict:
    """Camera model, settings, accelerometer (1 s means, raw axis order) and shutter times."""
    fmt = {b"s": "h", b"S": "H", b"l": "i", b"L": "I", b"f": "f", b"b": "b", b"B": "B"}

    def numbers(kind, size, repeat, data):
        code = fmt[kind]
        k = size // struct.calcsize(code)
        return np.array(struct.unpack(f">{k * repeat}{code}", data), float).reshape(repeat, k)

    info: dict = {"settings": {}, "accel": [], "shutter_s": []}
    with open(path, "rb") as f:
        end = f.seek(0, 2)
        moov = _find(f, (0, end), b"moov")[0]
        for span in _find(f, moov, b"udta", b"GPMF"):
            for key, kind, size, repeat, data in parse_klv(_read(f, span)):
                if key in (b"MINF", b"FMWR", b"VFOV", b"EISE", b"EISA", b"PTSH", b"OREN"):
                    info["settings"][key.decode()] = data.rstrip(b"\0").decode("latin1")
        for trak in _find(f, moov, b"trak"):
            stbl = _find(f, trak, b"mdia", b"minf", b"stbl")[0]
            if _read(f, _find(f, stbl, b"stsd")[0])[12:16] != b"gpmd":
                continue
            sz = _read(f, _find(f, stbl, b"stsz")[0])
            fixed, n = struct.unpack(">II", sz[4:12])
            sizes = [fixed] * n if fixed else struct.unpack(f">{n}I", sz[12 : 12 + 4 * n])
            co = _read(f, _find(f, stbl, b"stco")[0])
            m = struct.unpack(">I", co[4:8])[0]
            offsets = struct.unpack(f">{m}I", co[8 : 8 + 4 * m])  # one sample per chunk
            for offset, length in zip(offsets, sizes):
                f.seek(offset)
                scale = 1.0
                for key, kind, size, repeat, data in parse_klv(f.read(length)):
                    if key == b"SCAL" and kind in fmt:
                        scale = numbers(kind, size, repeat, data).ravel()[0]
                    elif key == b"ACCL":
                        info["accel"].append(numbers(kind, size, repeat, data).mean(0) / scale)
                    elif key == b"SHUT":
                        info["shutter_s"].append(np.median(numbers(kind, size, repeat, data)))
    info["accel"] = np.array(info["accel"])
    info["shutter_s"] = np.array(info["shutter_s"])
    return info


def load_shape_table(path) -> pd.DataFrame:
    """Quantile table written by ``scripts/video_shape.py`` (comment lines start with ``#``)."""
    return pd.read_csv(path, comment="#")


def sample_chi(table: pd.DataFrame, n: int, column: str = "chi", rng=None) -> np.ndarray:
    """Draw aspect ratios from the tabulated quantile function."""
    rng = rng or np.random.default_rng(0)
    return np.interp(rng.uniform(0, 1, n), table["quantile"], table[column])
