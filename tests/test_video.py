"""gasflux.video on synthetic images and detections (no video file needed)."""
import struct

import numpy as np
import pandas as pd
import pytest

from gasflux import video as gv


@pytest.mark.parametrize("major,minor,tilt", [(20, 8, 0), (14, 6, 25), (30, 10, -40), (9, 9, 0)])
def test_covariance_round_trip(major, minor, tilt):
    m, n, t = gv.ellipse_from_cov(gv.cov_from_ellipse(major, minor, tilt))
    assert (m, n) == pytest.approx((major, minor))
    if major != minor:
        assert t == pytest.approx(tilt)


def test_tilt_is_positive_when_right_end_is_up():
    img = np.zeros((41, 41), bool)
    for k in range(-12, 13):  # a thick line rising to the right (row index decreases)
        img[19 - k // 2 : 22 - k // 2, 20 + k] = True
    assert gv.ellipse_from_mask(img)[4] == pytest.approx(26.6, abs=4)


@pytest.mark.parametrize("tilt", [0.0, 20.0, -35.0])
def test_sharp_large_ellipse_is_recovered(tilt):
    f = gv.measure_synthetic(28, 12, tilt, blur_sigma=0.7, noise=1.0, rng=np.random.default_rng(0))
    assert f.chi == pytest.approx(28 / 12, rel=0.10)
    assert f.major == pytest.approx(28, abs=2)
    assert f.tilt == pytest.approx(tilt, abs=3)
    assert f.fill == pytest.approx(1.0, abs=0.08)
    assert not f.clipped


def test_blur_lowers_the_aspect_of_small_blobs_and_sharpness():
    sharp = gv.measure_synthetic(10, 3.5, 0, blur_sigma=0.4)
    soft = gv.measure_synthetic(10, 3.5, 0, blur_sigma=1.5)
    assert soft.chi < sharp.chi
    assert soft.chi < 10 / 3.5
    assert soft.sharpness < sharp.sharpness


def test_defocused_blob_fails_the_sharpness_filter():
    cfg = gv.ShapeConfig()
    sharp = gv.measure_synthetic(16, 8, 0, blur_sigma=0.8, amplitude=60)
    soft = gv.measure_synthetic(16, 8, 0, blur_sigma=4.0, amplitude=90)
    assert sharp.sharpness > cfg.min_sharpness > soft.sharpness


def test_vertical_motion_blur_lowers_chi_and_the_correction_undoes_it():
    true = (14.0, 5.6, 10.0)
    kw = dict(blur_sigma=0.8, motion=(0.0, -3.0))
    f = gv.measure_synthetic(*true, **kw)
    assert f.chi < 0.9 * true[0] / true[1]
    major, minor, tilt = gv.correct_blur_bias(f.major, f.minor, f.tilt, kw["motion"], blur_sigma=0.8)
    assert major / minor == pytest.approx(2.5, rel=0.12)
    assert tilt == pytest.approx(10.0, abs=4)


def test_bright_cap_dark_rim_needs_the_two_sided_outline():
    kw = dict(lower_amplitude=-35.0, amplitude=50.0, blur_sigma=0.7)
    both = gv.measure_synthetic(20, 9, 0, two_sided=True, **kw)
    bright = gv.measure_synthetic(20, 9, 0, two_sided=False, **kw)
    assert both.chi == pytest.approx(20 / 9, rel=0.15)
    assert bright.chi > 1.35 * 20 / 9


def test_bias_table_columns():
    t = gv.bias_table([10], [1.0, 2.5], blur_sigma=0.8, n=6)
    assert list(t.chi) == [1.0, 2.5]
    assert t.chi_measured.iloc[0] == pytest.approx(1.1, abs=0.12)
    assert t.chi_measured.iloc[1] < 2.6


def _tracking_input(n_frames=20):
    rows = []
    shift = np.array([2.0, 0.3])  # camera motion per frame
    for k in range(n_frames):
        cam = k * shift
        for x, y, vx, vy in ((100, 900, 0.5, -5.0), (400, 1000, -0.5, -4.0), (700, 800, 0.0, 0.0),
                             (900, 700, 0.2, 0.4)):  # two bubbles, a static spot, a sinking flake
            rows.append(dict(frame=k, x=x + vx * k + cam[0], y=y + vy * k + cam[1]))
    motions = {k: np.array([[1, 0, shift[0]], [0, 1, shift[1]]]) for k in range(1, n_frames)}
    det = pd.DataFrame(rows).assign(major=12.0, minor=5.0, tilt=0.0, contrast=40.0, sharpness=0.3,
                                    fill=1.0, clipped=False)
    return det, motions


def test_only_rising_tracks_are_bubbles_and_each_has_unit_weight():
    cfg = gv.ShapeConfig()
    det, motions = _tracking_input()
    out = gv.classify(gv.link_tracks(det, motions, cfg), cfg)
    ok = out[out.reason == ""]
    assert ok.track.nunique() == 2
    assert len(ok) == 40
    assert ok.groupby("track").weight.sum().to_numpy() == pytest.approx([1, 1])
    assert set(out[out.reason != ""].reason) == {"not rising"}
    assert ok.wvy.median() == pytest.approx(-4.5, abs=0.6)
    assert sorted(ok.groupby("track").ivy.median().round(1)) == [-4.7, -3.7]


def test_short_tracks_and_poor_detections_are_rejected():
    cfg = gv.ShapeConfig()
    det, motions = _tracking_input(4)
    assert set(gv.classify(gv.link_tracks(det, motions, cfg), cfg).reason) == {"short track"}
    det, motions = _tracking_input()
    det.loc[det.frame % 2 == 0, "major"] = 5.0
    out = gv.classify(gv.link_tracks(det, motions, cfg), cfg)
    assert (out.reason == "small").sum() == 20  # track filters take precedence
    assert (out.reason == "").sum() == 20


def test_weighted_quantile_and_bootstrap():
    assert gv.weighted_quantile([1, 2, 3], 0.5) == pytest.approx(2)
    assert gv.weighted_quantile([1, 10], 0.5, [9, 1]) < 3
    boot = gv.bootstrap_quantiles([2, 2, 2, 2], [0, 0, 1, 1], [0.5], [0.5] * 4, n_boot=20)
    assert np.all(boot == 2)


def test_projection_never_increases_aspect_and_inverts():
    elev = np.array([0.0, 10.0, 20.0])
    app = gv.projected_aspect(2.5, elev)
    assert app[0] == pytest.approx(2.5)
    assert np.all(np.diff(app) < 0)
    assert gv.deprojected_aspect(app, elev) == pytest.approx(2.5)
    assert gv.projected_aspect(2.5, 90.0) == pytest.approx(1.0)
    assert gv.deprojected_aspect(4.0, 30.0) == 8.0


def test_view_frame_is_neutral_on_axis_and_removes_roll():
    cam = gv.CameraModel(f_px=1300.0, roll_deg=4.0)
    major, minor, tilt, elev = gv.to_view_frame(12, 5, 4.0, 960, 720, cam)
    assert (major, minor) == pytest.approx((12, 5), rel=1e-3)
    assert tilt == pytest.approx(0.0, abs=0.05)  # a level bubble in a rolled image
    assert elev == pytest.approx(0.0, abs=0.01)


def test_view_frame_pinhole_perspective_of_a_level_axis():
    """Pinhole: a horizontal direction across the line of sight, seen off axis and below the
    centre, runs uphill on the left of the image and downhill on the right."""
    theta = np.linspace(0, 1.0, 6)
    f = 1300.0
    cam = gv.CameraModel(f_px=f, k3=1 / 3, k5=2 / 15)  # series of tan(theta)
    assert cam._radius(theta[2]) == pytest.approx(f * np.tan(theta[2]), rel=2e-3)
    j_left, elev = cam.local_frame(300, 1100)
    j_right, _ = cam.local_frame(1620, 1100)
    assert -j_left[1, 0] / j_left[0, 0] > 0.1
    assert -j_right[1, 0] / j_right[0, 0] < -0.1
    assert abs(j_left[0, 1] / j_left[1, 1]) < 0.01  # verticals stay vertical for a level camera
    assert elev < -10
    # a level bubble measured with that image tilt is level again in the view frame
    img = gv.ellipse_from_cov(j_left / f @ gv.cov_from_ellipse(12, 5, 0) @ j_left.T / f)
    assert gv.to_view_frame(*img, 300, 1100, cam)[:3] == pytest.approx((12, 5, 0), abs=0.01)


def test_camera_calibration_from_a_synthetic_pan():
    from scipy.spatial.transform import Rotation

    truth = gv.CameraModel(f_px=1300.0, k3=0.2, k5=0.3, pitch_deg=9.0, roll_deg=3.0)
    rng = np.random.default_rng(5)
    a, b, pair = [], [], []
    for k in range(30):
        pts = np.column_stack([rng.uniform(20, 1900, 60), rng.uniform(20, 590, 60)])
        yaw = rng.uniform(0.015, 0.03) * rng.choice([-1, 1])
        rot = Rotation.from_rotvec(yaw * -truth.up() + rng.normal(0, 0.002, 3))
        shift = rng.normal(0, 0.01, 3)
        rays = np.array([truth.ray(*p) for p in pts])
        moved = rays + shift * np.maximum(rays @ truth.up(), 0)[:, None]
        moved = rot.apply(moved / np.linalg.norm(moved, axis=1)[:, None])
        a.append(pts)
        b.append(np.array([truth.pixel(d) for d in moved]) + rng.normal(0, 0.1, (60, 2)))
        pair.append(np.full(60, k))
    cam, info = gv.fit_rotating_camera(np.vstack(a), np.vstack(b), np.concatenate(pair))
    assert info["residual_median_px"] < 0.3
    assert cam.roll_deg == pytest.approx(3.0, abs=1.0)
    assert info["axis_roll_deg"] == pytest.approx(3.0, abs=1.5)
    for xy in ((50, 1200), (1800, 1000), (960, 200)):
        got, want = cam.local_frame(*xy)[0], truth.local_frame(*xy)[0]
        angle = lambda j: np.degrees(np.arctan2(-j[1, 0], j[0, 0]))
        aniso = lambda j: np.linalg.norm(j[:, 0]) / np.linalg.norm(j[:, 1])
        assert angle(got) == pytest.approx(angle(want), abs=2.0)
        assert aniso(got) == pytest.approx(aniso(want), rel=0.06)


def test_radial_smear_is_recovered_and_removed():
    rng = np.random.default_rng(4)
    n, k = 4000, 3.0
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = rng.uniform(300, 1150, n)
    radial = np.column_stack([np.cos(angle), np.sin(angle)])
    level = gv.cov_from_ellipse(11, 5, 0)
    cov = level + k * (radius / 1000)[:, None, None] ** 4 * radial[:, :, None] * radial[:, None, :]
    got = gv.fit_radial_smear(cov, radial, radius, np.ones(n))
    assert got == pytest.approx(k, rel=1e-6)
    out = gv.remove_radial_smear(cov, radial, radius, got)
    assert out == pytest.approx(np.tile([11, 5, 0], (n, 1)), abs=1e-6)


def test_detect_frame_finds_a_bubble_and_ignores_orange_equipment():
    pytest.importorskip("cv2")
    shape = (1440, 1920)
    spot = gv.render_ellipse(shape, 300.3, 900.6, 18, 8, 15, amplitude=60, background=0)
    frame = np.dstack([np.full(shape, 120.0), 100 + spot, np.full(shape, 30.0)])
    frame[700:800, 900:1040] = (60, 80, 220)  # BGR orange housing
    frame[740:746, 960:975] = (150, 180, 250)  # bright mark on it
    frame[300:306, 300:320] = 250  # something in the ice region
    found = gv.detect_frame(np.clip(frame, 0, 255).astype(np.uint8), variants={"bright": (0.4, False)})
    assert len(found) == 1
    assert found[0]["x"] == pytest.approx(300.3, abs=0.6)
    assert found[0]["major"] / found[0]["minor"] == pytest.approx(18 / 8, rel=0.12)
    assert "major_bright" in found[0]


def test_camera_motion_recovers_a_shift():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.integers(0, 255, (720, 960)).astype(np.uint8), (0, 0), 3)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    moved = cv2.warpAffine(img, np.float32([[1, 0, 3.0], [0, 1, -2.0]]), (960, 720))
    m = gv.camera_motion(img, moved, y_max=600)
    assert m[:, 2] == pytest.approx([3.0, -2.0], abs=0.2)


def test_klv_parser_and_table_sampling(tmp_path):
    item = b"ACCL" + b"s" + bytes([6]) + struct.pack(">H", 1) + struct.pack(">3h", 1, 2, 3) + b"\0\0"
    nest = b"STRM" + b"\0" + bytes([1]) + struct.pack(">H", len(item)) + item
    (key, kind, size, repeat, data), = list(gv.parse_klv(nest))
    assert (key, size, repeat, struct.unpack(">3h", data)) == (b"ACCL", 6, 1, (1, 2, 3))
    path = tmp_path / "t.csv"
    path.write_text("# header\nquantile,chi\n0,1\n0.5,2\n1,3\n", encoding="utf-8")
    x = gv.sample_chi(gv.load_shape_table(path), 4000)
    assert x.min() >= 1 and x.max() <= 3 and np.median(x) == pytest.approx(2, abs=0.1)
