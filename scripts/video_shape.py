"""Bubble aspect ratio and tilt from the EK-07 GoPro video.

    uv run python scripts/video_shape.py detect    --video <GH011834.MP4>
    uv run python scripts/video_shape.py calibrate --video <GH011834.MP4>
    uv run python scripts/video_shape.py analyse   --video <GH011834.MP4>

``detect`` reads the video (about 2 min on 8 processes) and caches every candidate in
outputs/video/. ``calibrate`` fits the lens/attitude model from the camera pans. ``analyse``
tracks, filters, applies the view-frame transform, quantifies bias, draws the QA mosaics and
writes config/video_shape_ek07.csv. The video is only read; no frame leaves outputs/
(gitignored). ``all`` runs the three stages.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from gasflux import video as gv
from gasflux.paths import CONFIG_DIR, REPO_ROOT

OUT = REPO_ROOT / "outputs" / "video"

# Underwater part of GH011834 with the camera in clear water. 0-18 s, 67-85 s and > 154 s are
# in air; 19-66 s is underwater but fogged/hazy and showed no candidates in a 4 Hz scan.
WINDOWS = [(86.0, 154.0)]
T_START = 92.0  # before this the camera is still being lowered into place (smears, loose ice)
CHUNK_S = 4.0
VARIANTS = {"f30": (0.30, True), "f50": (0.50, True), "bright": (0.40, False)}
TILT_MAX_RADIUS = 900.0  # px from the image centre; beyond this the lens smear biases the tilt
MAX_ELEVATION = 15.0  # deg; de-projection of the view angle is only attempted below this
ROLL_UNCERTAINTY_DEG = 3.0
TILT_MIN_CHI = 1.5  # the major axis of a rounder outline has no meaningful direction
# Optical + codec blur for the corrected case, px. The data support about 0.5: at 0.8 and 1.2 many
# observed minor axes are thinner than a blurred ellipse can be, and the inversion runs away.
BLUR_SIGMA = 0.5


def _detect_chunk(args):
    import cv2

    path, first, last = args
    cfg = gv.ShapeConfig()
    cap = cv2.VideoCapture(path)
    start = max(first - 1, 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    prev, rows, motions = None, [], {}
    for frame in range(start, last):
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if frame >= first:
            if prev is not None:
                motions[frame] = gv.camera_motion(prev, gray)
            for row in gv.detect_frame(img, cfg, VARIANTS):
                rows.append({"frame": frame, **row})
        prev = gray
    return rows, motions


def detect(video: str, workers: int) -> None:
    import cv2

    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS)
    jobs = []
    for t0, t1 in WINDOWS:
        a, b, step = int(t0 * fps), int(t1 * fps), int(CHUNK_S * fps)
        jobs += [(video, s, min(s + step, b)) for s in range(a, b, step)]
    rows, motions = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for r, m in pool.map(_detect_chunk, jobs):
            rows += r
            motions.update(m)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "candidates.csv.gz", index=False)
    keys = sorted(motions)
    np.savez_compressed(OUT / "motion.npz", frame=keys, m=np.stack([motions[k] for k in keys]), fps=fps)
    print(f"{len(rows)} candidates in {len(keys)} frames")


# --------------------------------------------------------------------------------- calibration


def calibrate(video: str) -> None:
    """Camera model from features tracked on the ice while the camera pans."""
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    t0, t1 = WINDOWS[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    prev, pairs = None, []
    for i in range(int((t1 - t0) * fps)):
        if not cap.grab():
            break
        if i % 6:
            continue
        img = cap.retrieve()[1]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            roi = np.zeros_like(gray)
            roi[10:600, 10:1910] = 255
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            orange = ((hsv[..., 0] < 25) & (hsv[..., 1] > 90)).astype(np.uint8)
            roi[cv2.dilate(orange, np.ones((91, 91), np.uint8)) > 0] = 0
            p0 = cv2.goodFeaturesToTrack(prev, 400, 0.008, 15, mask=roi)
            lk = dict(winSize=(31, 31), maxLevel=4)
            p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **lk)
            good = (ok1.ravel() == 1) & (ok2.ravel() == 1)
            good &= np.linalg.norm(back - p0, axis=2).ravel() < 0.3
            a, b = p0[good, 0].astype(float), p1[good, 0].astype(float)
            if len(a) > 60:
                move = np.median(np.linalg.norm(b - a, axis=1))
                if move > 5:
                    pairs.append((move, a, b))
        prev = gray
    pairs.sort(key=lambda p: -p[0])
    rng = np.random.default_rng(0)
    pa, pb, pid = [], [], []
    for k, (_, a, b) in enumerate(pairs[:150]):
        i = rng.permutation(len(a))[:100]
        pa.append(a[i]), pb.append(b[i]), pid.append(np.full(len(i), k))
    camera, info = gv.fit_rotating_camera(np.vstack(pa), np.vstack(pb), np.concatenate(pid))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "camera.json").write_text(json.dumps({"camera": asdict(camera), "fit": info}, indent=1))
    print("camera", {k: round(float(v), 3) for k, v in asdict(camera).items()})
    print("fit", {k: round(float(v), 2) for k, v in info.items()})


# ------------------------------------------------------------------------------------ analysis


def load(video: str):
    det = pd.read_csv(OUT / "candidates.csv.gz")
    z = np.load(OUT / "motion.npz")
    motions = dict(zip(z["frame"].tolist(), z["m"]))
    tel = gv.read_gopro_telemetry(video)
    saved = json.loads((OUT / "camera.json").read_text())
    return det, motions, float(z["fps"]), tel, gv.CameraModel(**saved["camera"]), saved["fit"]


def prepare(det, motions, fps, tel, cfg):
    det = gv.link_tracks(det, motions, cfg)
    det["t"] = det.frame / fps
    sec = np.clip(det.t.astype(int), 0, len(tel["shutter_s"]) - 1)
    det["exposure_s"] = tel["shutter_s"][sec]
    # image velocity of a detection: median over its track neighbours, robust against jitter
    g = det.groupby("track")
    for c in ("ivx", "ivy"):
        det[c + "_s"] = g[c].transform(lambda s: s.rolling(5, center=True, min_periods=1).median())
    det["blur_dx"] = det.ivx_s.fillna(0) * det.exposure_s * fps
    det["blur_dy"] = det.ivy_s.fillna(0) * det.exposure_s * fps
    return det


def reweight(a: pd.DataFrame) -> pd.DataFrame:
    """Every bubble present in the subset gets total weight 1."""
    return a.assign(weight=1.0 / a.groupby("track").track.transform("size"))


def view_frame(a: pd.DataFrame, camera) -> pd.DataFrame:
    """``chi_img, tilt_img`` keep the image values; ``chi, tilt`` become view-frame values."""
    got = np.array([gv.to_view_frame(r.major, r.minor, r.tilt, r.x, r.y, camera)
                    for r in a.itertuples()]).reshape(-1, 4)
    return a.assign(chi_img=a.major / a.minor, tilt_img=a.tilt, chi=got[:, 0] / got[:, 1],
                    tilt_view=got[:, 2], elevation_deg=got[:, 3],
                    radius=np.hypot(a.x - camera.cx, a.y - camera.cy))


def accepted(det, cfg, camera, suffix="", t_start=T_START):
    d = det.copy()
    if suffix:
        for c in ("major", "minor", "tilt"):
            d[c] = d[f"{c}_{suffix}"]
        if suffix == "bright":
            d["fill"] = 1.0
    d = gv.classify(d, cfg)
    d.loc[(d.t < t_start) & (d.reason == ""), "reason"] = "camera settling"
    a = d[(d.reason == "") & d.major.notna() & d.minor.notna()]
    return d, view_frame(reweight(a), camera)


def stats_row(a: pd.DataFrame, label: str, chi_col="chi") -> dict:
    a = reweight(a[a[chi_col].notna()])
    q = gv.weighted_quantile(a[chi_col], [0.1, 0.25, 0.5, 0.75, 0.9], a.weight)
    t = a[a.radius <= TILT_MAX_RADIUS]
    ts = gv.tilt_summary(t.tilt_view, reweight(t).weight) if len(t) > 5 else {}
    return {"case": label, "bubbles": a.track.nunique(), "detections": len(a),
            **dict(zip(("p10", "p25", "median", "p75", "p90"), np.round(q, 2))),
            "tilt_bubbles": t.track.nunique(),
            "tilt_mean": round(ts.get("mean_deg", np.nan), 1),
            "tilt_sd": round(ts.get("sd_deg", np.nan), 1)}


def sensitivity(det, cfg, camera) -> pd.DataFrame:
    base = accepted(det, cfg, camera)[1]
    rows = [stats_row(base, "baseline (view frame)")]
    cases = {
        "d_eq >= 4.5 px": dict(min_deq_px=4.5),
        "d_eq >= 6.5 px": dict(min_deq_px=6.5),
        "d_eq >= 8 px": dict(min_deq_px=8.0),
        "size cut major >= 8 px instead": dict(min_deq_px=0.0, min_major_px=8.0),
        "size cut major >= 12 px instead": dict(min_deq_px=0.0, min_major_px=12.0),
        "min_minor 3.5 px": dict(min_minor_px=3.5),
        "max_major 60 px": dict(max_major_px=60.0),
        "sharpness >= 0.25": dict(min_sharpness=0.25),
        "sharpness >= 0.40": dict(min_sharpness=0.40),
        "contrast >= 30": dict(min_contrast=30.0),
        "fill 0.90-1.10": dict(min_fill=0.90, max_fill=1.10),
        "fill filter off": dict(min_fill=0.0, max_fill=9.0),
        "motion blur <= 2 px": dict(max_blur_px=2.0),
        "track >= 12 frames": dict(min_track_len=12),
        "rise >= 3 px/frame": dict(min_rise_px=3.0),
    }
    for label, kw in cases.items():
        rows.append(stats_row(accepted(det, replace(cfg, **kw), camera)[1], label))
    for suffix, label in (("f30", "outline threshold 0.30"), ("f50", "outline threshold 0.50"),
                          ("bright", "bright part only (v1 scratch method)")):
        rows.append(stats_row(accepted(det, cfg, camera, suffix)[1], label))
    rows.append(stats_row(base, "no lens/view transform (image frame)", "chi_img"))
    rows.append(stats_row(accepted(det, cfg, camera, t_start=0)[1], "including 86-92 s"))
    for lo, hi in ((92, 104), (104, 114), (114, 154)):
        rows.append(stats_row(base[(base.t >= lo) & (base.t < hi)], f"time {lo}-{hi} s"))
    deq = np.sqrt(base.major * base.minor)
    for lo, hi in ((5.5, 6.5), (6.5, 8), (8, 40)):
        rows.append(stats_row(base[(deq >= lo) & (deq < hi)], f"d_eq {lo}-{hi} px"))
    for lo, hi in ((8, 10), (10, 13), (13, 25)):
        rows.append(stats_row(base[(base.major >= lo) & (base.major < hi)], f"major {lo}-{hi} px"))
    for lo, hi in ((0, 700), (700, 900), (900, 1050), (1050, 1300)):
        rows.append(stats_row(base[(base.radius >= lo) & (base.radius < hi)], f"radius {lo}-{hi} px"))
    one = base.groupby("track")[["chi", "tilt_view", "radius"]].median().reset_index()
    rows.append(stats_row(one, "one median value per bubble"))
    return pd.DataFrame(rows)


def _blur_correct(args):
    major, minor, tilt, dx, dy, sigma = args
    return gv.correct_blur_bias(major, minor, tilt, (dx, dy), blur_sigma=sigma)


def corrections(a: pd.DataFrame, camera, workers: int) -> tuple[pd.DataFrame, float]:
    """Systematic-error cases for the accepted detections."""
    with ProcessPoolExecutor(workers) as pool:
        for sigma in (BLUR_SIGMA, 0.8):
            jobs = [(r.major, r.minor, r.tilt, r.blur_dx, r.blur_dy, sigma) for r in a.itertuples()]
            got = np.array(list(pool.map(_blur_correct, jobs, chunksize=20)))
            view = view_frame(a.assign(major=got[:, 0], minor=got[:, 1], tilt=got[:, 2]), camera)
            a[f"chi_blur_s{sigma}"] = view.chi
            a[f"floor_s{sigma}"] = got[:, 1] < 0.85  # minor axis ran into the 0.8 px limit
    a["chi_blur"] = a[f"chi_blur_s{BLUR_SIGMA}"]
    cov, radial, radius = gv.view_covariances(a, camera)
    k = gv.fit_radial_smear(cov, radial, radius, a.weight)
    got = gv.remove_radial_smear(cov, radial, radius, k)
    a["chi_desmeared"], a["tilt_desmeared"] = got[:, 0] / got[:, 1], got[:, 2]
    near = a.elevation_deg.abs() <= MAX_ELEVATION
    a["chi_deproj"] = np.where(near, gv.deprojected_aspect(a.chi, a.elevation_deg), np.nan)
    # direction of the camera-motion-free velocity, CCW from the world vertical, view frame
    a["rise_deg"] = [np.degrees(np.arctan2(-v[0], -v[1])) for v in (
        np.linalg.solve(camera.local_frame(r.x, r.y)[0] / camera.f_px, (r.wvx, r.wvy))
        for r in a.itertuples())]
    return a, k


def bias_report() -> pd.DataFrame:
    """Synthetic ellipses at the observed sizes, blurred and rendered, measured as the data."""
    frames = []
    for sigma in (0.5, 0.8, 1.2):
        for blur in (0.0, 2.0):
            b = gv.bias_table([8, 10, 13, 18], [1.0, 1.5, 2.0, 2.5, 3.5], blur_sigma=sigma,
                              motion=(0.0, -blur) if blur else (0.0, 0.0))
            frames.append(b.assign(blur_sigma=sigma, motion_px=blur))
    return pd.concat(frames, ignore_index=True).round(3)


def read_frames(video: str, frames) -> dict:
    """Sequential decode of the requested frame numbers."""
    import cv2

    cap = cv2.VideoCapture(video)
    want = sorted(set(int(f) for f in frames))
    out, pos = {}, None
    for f in want:
        if pos is None or f - pos > 300 or f < pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if ok:
            out[f] = img
    return out


def tile(img, r, label, label2, colour, size=40, zoom=7):
    import cv2

    pad = cv2.copyMakeBorder(img, size, size, size, size, cv2.BORDER_CONSTANT)
    x0, y0 = int(round(r.x)) - size // 2 + size, int(round(r.y)) - size // 2 + size
    crop = pad[y0 : y0 + size, x0 : x0 + size]
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    raw = big.copy()
    # fitted ellipse; crop pixel k covers [k*zoom, (k+1)*zoom)
    cx = (r.x - round(r.x) + size // 2 + 0.5) * zoom
    cy = (r.y - round(r.y) + size // 2 + 0.5) * zoom
    cv2.ellipse(big, (int(cx * 16), int(cy * 16)), (int(r.major / 2 * zoom * 16), int(r.minor / 2 * zoom * 16)),
                -r.tilt, 0, 360, colour, 1, cv2.LINE_AA, 4)
    both = np.hstack([raw, big])
    both[:, size * zoom - 1 : size * zoom + 1] = 60
    bar = np.zeros((40, both.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, label2, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    out = np.vstack([bar, both])
    out[:, -3:] = 255
    out[-3:] = 255
    return out


def mosaic(video, rows: pd.DataFrame, camera, path, title, rejected=False, ncol=4):
    import cv2

    frames = read_frames(video, rows.frame)
    tiles = []
    for i, r in enumerate(rows.itertuples()):
        major, minor, tilt, _ = gv.to_view_frame(r.major, r.minor, r.tilt, r.x, r.y, camera)
        l1 = f"#{i} t={r.t:.2f}s x={r.x:.0f} y={r.y:.0f} trk{r.track}  {r.major:.0f}x{r.minor:.1f}px"
        l2 = f"chi {r.major / r.minor:.2f}->{major / minor:.2f}  tilt {r.tilt:+.0f}->{tilt:+.0f}"
        if rejected:
            l2 = f"{r.reason.upper()}  chi {major / minor:.2f} S{r.sharpness:.2f} F{r.fill:.2f}"
        tiles.append(tile(frames[int(r.frame)], r, l1, l2, (80, 80, 255) if rejected else (0, 255, 255)))
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + ncol]) for i in range(0, len(tiles), ncol)])
    head = np.zeros((34, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, grid]))


def context_figure(video, det, a, path):
    """All accepted detections (green) and rejected candidates (red) over one frame."""
    import cv2

    img = next(iter(read_frames(video, [int(a.frame.median())]).values())).copy()
    for r in det[det.reason != ""].itertuples():
        cv2.circle(img, (int(r.x), int(r.y)), 1, (0, 0, 255), -1)
    for r in a.itertuples():
        cv2.circle(img, (int(r.x), int(r.y)), 2, (0, 255, 0), -1)
    cv2.imwrite(str(path), img)


def write_table(path, a, bright, cfg, camera, fit, k, bias_note: str) -> None:
    q = np.round(np.linspace(0, 1, 101), 2)

    def wq(sub, col):
        sub = reweight(sub[sub[col].notna()])
        return gv.weighted_quantile(sub[col], q, sub.weight)

    table = pd.DataFrame({"quantile": q})
    table["chi"] = wq(a, "chi")
    boot = gv.bootstrap_quantiles(a.chi, a.track, q, a.weight)
    table["chi_boot_p05"], table["chi_boot_p95"] = np.percentile(boot, [5, 95], axis=0)
    table["chi_image_frame"] = wq(a, "chi_img")
    table["chi_blur_corrected"] = wq(a, "chi_blur")
    table["chi_desmeared"] = wq(a, "chi_desmeared")
    table["chi_deprojected"] = wq(a, "chi_deproj")
    table["chi_bright_only"] = wq(bright, "chi")
    t = reweight(a[(a.radius <= TILT_MAX_RADIUS) & (a.chi >= TILT_MIN_CHI)])
    t2 = reweight(t[t.chi >= 2])
    table["tilt_deg"] = gv.weighted_quantile(t.tilt_view, q, t.weight)
    table["tilt_chi2_deg"] = gv.weighted_quantile(t2.tilt_view, q, t2.weight)

    def qs(s, c):
        s = reweight(s[s[c].notna()])
        return "/".join(f"{x:.2f}" for x in gv.weighted_quantile(s[c], [0.1, 0.25, 0.5, 0.75, 0.9], s.weight))

    def tl(s, c="tilt_view"):
        s = reweight(s)
        v = gv.tilt_summary(s[c], s.weight)
        return (f"{s.track.nunique()} bubbles: mean {v['mean_deg']:.1f}, median {v['median_deg']:.1f}, "
                f"p10 {v['p10_deg']:.1f}, p90 {v['p90_deg']:.1f}, sd {v['sd_deg']:.1f}, rms {v['rms_deg']:.1f}, "
                f"median |tilt| {v['median_abs_deg']:.1f}")

    cam = {k_: round(float(v), 3) for k_, v in asdict(camera).items()}
    tilt_base = a[(a.radius <= TILT_MAX_RADIUS) & (a.chi >= TILT_MIN_CHI)]
    rise = float(gv.weighted_quantile(a.rise_deg, 0.5, a.weight))
    head = f"""# Bubble aspect ratio (chi = major/minor of the projected outline) and tilt, station EK-07, GH011834
# Produced by scripts/video_shape.py (gasflux.video). Camera: GoPro HERO7 Black (file metadata).
# Quantile function of accepted detections; every tracked bubble has total weight 1.
# n_bubbles = {a.track.nunique()}, n_detections = {len(a)}, time {T_START:.0f}-{WINDOWS[0][1]:.0f} s
# Filters (px, 8-bit DN of the green channel): {json.dumps(asdict(cfg))}
# View frame: lens + attitude model fitted from camera pans {json.dumps(cam)},
#   residual median {fit['residual_median_px']:.2f} px; rotation-axis check roll {fit['axis_roll_deg']:.1f}, pitch {fit['axis_pitch_deg']:.1f} deg
# chi p10/p25/p50/p75/p90:
#   chi (recommended central)        {qs(a, 'chi')}
#   image frame, no lens model       {qs(a, 'chi_img')}
#   blur(sigma {BLUR_SIGMA}) + pixel + motion corr {qs(a, 'chi_blur')}
#   radial lens smear removed (k = {k:.2f} px^2) {qs(a, 'chi_desmeared')}
#   view elevation de-projected (|elev| <= {MAX_ELEVATION:.0f} deg only) {qs(a[a.chi_deproj.notna()], 'chi_deproj')}
#   bright part of the bubble only   {qs(bright, 'chi')}
# Tilt of the major axis from the world horizontal [deg], positive = right end up; in-image-plane
#   component only; includes measurement noise; systematic uncertainty of the mean +- {ROLL_UNCERTAINTY_DEG:.0f} deg.
#   Horizon: camera-pan model roll {cam['roll_deg']:.1f} / rotation axis {fit['axis_roll_deg']:.1f}, accelerometer ~2,
#   transducer pole ~4-6 (manual), ice edge ~3 (manual); view-frame median rise direction {rise:.1f} deg.
#   r <= {TILT_MAX_RADIUS:.0f} px, chi >= {TILT_MIN_CHI} (column tilt_deg)  {tl(tilt_base)}
#   r <= {TILT_MAX_RADIUS:.0f} px, chi >= 2 (column tilt_chi2_deg)        {tl(tilt_base[tilt_base.chi >= 2])}
#   r <= {TILT_MAX_RADIUS:.0f} px, major >= 12 px                        {tl(tilt_base[tilt_base.major >= 12])}
#   r >  {TILT_MAX_RADIUS:.0f} px, chi >= {TILT_MIN_CHI} (lens-biased mean)        {tl(a[(a.radius > TILT_MAX_RADIUS) & (a.chi >= TILT_MIN_CHI)])}
# {bias_note}
# Columns: chi = recommended; chi_boot_* = 90 % bootstrap over bubbles (sampling only, NOT the
#   systematic error, which is the spread between the other chi_* columns).
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(head)
        table.round(3).to_csv(f, index=False, lineterminator="\n")


def analyse(video: str, workers: int) -> None:
    cfg = gv.ShapeConfig()
    det, motions, fps, tel, camera, fit = load(video)
    det = prepare(det, motions, fps, tel, cfg)
    det, a = accepted(det, cfg, camera)
    a, k = corrections(a.copy(), camera, workers)
    det.to_csv(OUT / "detections.csv.gz", index=False)
    a.to_csv(OUT / "accepted.csv", index=False)

    print("camera settings:", tel["settings"])
    sec = a.t.astype(int).unique()
    acc = tel["accel"][sec]
    print("exposure s:", round(float(a.exposure_s.median()), 5),
          "| accelerometer pitch", round(float(np.degrees(np.arctan2(acc[:, 0], acc[:, 2])).mean()), 1),
          "roll", round(float(np.degrees(np.arctan2(-acc[:, 1], acc[:, 2])).mean()), 1), "deg")
    print("candidates", len(det))
    print(det.reason.replace("", "ACCEPTED").value_counts().to_string())
    print("accepted bubbles (tracks):", a.track.nunique(), "detections:", len(a))
    print("good frames per bubble p25/50/75:", a.groupby("track").size().quantile([0.25, 0.5, 0.75]).tolist())
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    print("blur inversion at the 0.8 px floor, fraction: sigma 0.5:", round(float(a["floor_s0.5"].mean()), 3),
          " sigma 0.8:", round(float(a["floor_s0.8"].mean()), 3))
    for c in ["major", "minor", "chi_img", "chi", "chi_blur", "chi_blur_s0.8",
              "chi_desmeared", "elevation_deg", "radius"]:
        print(f"{c:14s}", gv.weighted_quantile(a[c], q, a.weight).round(2))
    near = reweight(a[a.chi_deproj.notna()])
    print("chi_deproj    ", gv.weighted_quantile(near.chi_deproj, q, near.weight).round(2), near.track.nunique(), "bubbles")
    boot = gv.bootstrap_quantiles(a.chi, a.track, [0.25, 0.5, 0.75], a.weight)
    print("bootstrap 90% of p25/50/75:", np.percentile(boot, [5, 95], axis=0).round(2).tolist())
    print("motion blur px p50/p90:", np.percentile(np.hypot(a.blur_dx, a.blur_dy), [50, 90]).round(2))
    print("radial smear k [px^2 at 1000 px]:", round(k, 2))
    print("rise direction, deg CCW from world vertical p25/50/75:",
          gv.weighted_quantile(a.rise_deg, [0.25, 0.5, 0.75], a.weight).round(1))
    el = a[a.chi >= TILT_MIN_CHI]
    for label, s in (("r<=900 chi>=1.5", el[el.radius <= TILT_MAX_RADIUS]),
                     ("r<=900 major>=12", a[(a.radius <= TILT_MAX_RADIUS) & (a.major >= 12)]),
                     ("r<=900 chi>=2", a[(a.radius <= TILT_MAX_RADIUS) & (a.chi >= 2)]),
                     ("r>900 chi>=1.5", el[el.radius > TILT_MAX_RADIUS]),
                     ("all r<=900", a[a.radius <= TILT_MAX_RADIUS])):
        s = reweight(s)
        print("tilt", label, s.track.nunique(), {k_: round(v, 1) for k_, v in gv.tilt_summary(s.tilt_view, s.weight).items()})
        w = s.groupby("track").tilt_view.agg(["mean", "std"])
        print("   within-bubble sd median", round(float(w["std"].median()), 1), "sd of bubble means", round(float(w["mean"].std()), 1))
    print("tilt by position (view frame):")
    print(a.groupby([pd.cut(a.x, [0, 300, 900, 1300, 1920]), pd.cut(a.y, [600, 900, 1100, 1440])], observed=True)
          .agg(n=("t", "size"), tilt_img=("tilt_img", "median"), tilt_view=("tilt_view", "median"),
               chi_img=("chi_img", "median"), chi=("chi", "median")).round(1).to_string())

    sens = sensitivity(det.drop(columns=["reason", "weight"]), cfg, camera)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    print(sens.to_string(index=False))
    bias = bias_report()
    bias.to_csv(OUT / "synthetic_bias.csv", index=False)
    print(bias[bias.chi.isin([1.0, 2.0, 3.5])].to_string(index=False))

    med = lambda c: float(gv.weighted_quantile(a[c], 0.5, a.weight))
    note = (f"Synthetic blur/pixel bias: median chi {med('chi'):.2f} measured -> {med('chi_blur'):.2f} corrected "
            f"for blur sigma {BLUR_SIGMA} px; sigma 0.8 px is ill-posed ({a['floor_s0.8'].mean():.0%} of outlines "
            "thinner than the model allows). View geometry: projected chi <= true chi.")
    bright = accepted(det.drop(columns=["reason", "weight"]), cfg, camera, "bright")[1]
    write_table(CONFIG_DIR / "video_shape_ek07.csv", a, bright, cfg, camera, fit, k, note)

    # QA mosaics: one randomly chosen good frame of randomly chosen bubbles
    one = a.sample(frac=1, random_state=7).drop_duplicates("track")
    pick = one.sample(min(48, len(one)), random_state=3).sort_values("t")
    mosaic(video, pick, camera, OUT / "qa_mosaic.png",
           f"ACCEPTED: random {len(pick)} of {a.track.nunique()} bubbles (raw | fit). chi/tilt: image -> view frame")
    rej = det[(det.reason != "") & (det.contrast >= 12)]
    pr = pd.concat([g.sample(min(6, len(g)), random_state=5) for _, g in rej.groupby("reason")])
    mosaic(video, pr, camera, OUT / "qa_rejected.png", "REJECTED: random examples per reason", rejected=True)
    context_figure(video, det[det.t >= T_START], a, OUT / "qa_positions.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["detect", "calibrate", "analyse", "all"])
    p.add_argument("--video", default=os.environ.get("GASFLUX_VIDEO"), help="or set GASFLUX_VIDEO")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not args.video or not os.path.exists(args.video):
        p.error("video not found: give --video or set GASFLUX_VIDEO")
    if args.stage in ("detect", "all"):
        detect(args.video, args.workers)
    if args.stage in ("calibrate", "all"):
        calibrate(args.video)
    if args.stage in ("analyse", "all"):
        analyse(args.video, args.workers)


if __name__ == "__main__":
    main()
