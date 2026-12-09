"""The camera-motion runtime (stratamodels/runtimes/cameramotion.py): a textured picture moved by a known shift, zoom and turn, written as a real video
and read back with OpenCV, must come out as that track; a person moving in front of a still camera must not read as camera motion; a flat clip is
lost, not invented; the arithmetic helpers are exact."""

import math

import cv2
import numpy as np
import pytest

from stratamodels.registry import Model
from stratamodels.runtimes import RunError
from stratamodels.runtimes import cameramotion as C

W, H, FPS = 320, 240, 25


def texture(seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H * 2, W * 2), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def write(path, frames) -> str:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for f in frames:
        out.write(f)
    out.release()
    return str(path)


def view(big, dx=0.0, dy=0.0, zoom=0.0, roll=0.0):
    """The part of `big` that a camera shifted by (dx, dy) pixels and zoomed in by `zoom` sees: the content then moves by (-dx, -dy) in the frame and
    grows by `zoom`; with `roll` the content is turned that many degrees clockwise. That is what the track must read as."""
    s = 1.0 + zoom
    m = cv2.getRotationMatrix2D((W, H), -roll, s)  # about the big picture's centre
    m[0, 2] += (W / 2 - W) - dx
    m[1, 2] += (H / 2 - H) - dy
    return cv2.warpAffine(big, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def handle(size=320):
    return C.load(
        Model(
            key="m", runtime="camera-motion", name="n", roles=("camera-motion",), vram_gb=0.0, options={"size": size}
        ),
        "",
    )


def test_a_steady_pan_reads_as_the_content_moving_the_other_way(tmp_path):
    big = texture()
    frames = [view(big, dx=2.0 * i) for i in range(25)]  # the camera pans right 2 px a frame: content moves LEFT
    res = C.run(handle(), dict(path=write(tmp_path / "pan.avi", frames), highpass=0))
    assert res["frames"] == 25 and res["rate"] == FPS
    assert res["lost"] == 0 and not res["clipped"]
    assert res["dx"][-1] == pytest.approx(-48.0 / W, abs=0.01)
    assert max(abs(v) for v in res["dy"]) < 0.01
    assert abs(res["zoom"][-1]) < 0.01 and abs(res["roll"][-1]) < 0.5


def test_a_zoom_and_a_turn_are_measured(tmp_path):
    big = texture()
    frames = [view(big, zoom=0.004 * i, roll=0.2 * i) for i in range(21)]
    res = C.run(handle(), dict(path=write(tmp_path / "zr.avi", frames), highpass=0))
    assert res["zoom"][-1] == pytest.approx(0.08, abs=0.02)
    assert res["roll"][-1] == pytest.approx(4.0, abs=0.6)


def test_the_highpass_takes_a_pan_out_and_keeps_the_shake(tmp_path):
    big = texture()
    shake = [1.5 * math.sin(i * 1.3) for i in range(50)]
    frames = [view(big, dx=1.0 * i + s, dy=s) for i, s in enumerate(shake)]
    path = write(tmp_path / "shake.avi", frames)
    raw = C.run(handle(), dict(path=path, highpass=0))
    hp = C.run(handle(), dict(path=path, highpass=1.0))
    assert abs(raw["dx"][-1]) > 0.1  # the pan
    assert max(abs(v) for v in hp["dx"]) < 0.05  # only the shake is left
    assert hp["peak"]["dy"] > 0.002  # and it is there


def test_a_moving_person_is_not_camera_motion(tmp_path):
    big = texture()
    frames = []
    for i in range(25):
        f = view(big).copy()
        x = 20 + 8 * i
        cv2.rectangle(
            f, (x, 90), (x + 60, 230), (20, 200, 240), -1
        )  # a big flat figure walking across, with its own texture
        f[90:230, x : x + 60] = (f[90:230, x : x + 60] * 0.2 + 120).astype(np.uint8)
        frames.append(f)
    res = C.run(handle(), dict(path=write(tmp_path / "person.avi", frames), highpass=0))
    assert max(abs(v) for v in res["dx"]) < 0.02 and max(abs(v) for v in res["dy"]) < 0.02


def test_a_flat_clip_is_lost_not_invented(tmp_path):
    frames = [np.full((H, W, 3), 90, np.uint8) for _ in range(10)]
    res = C.run(handle(), dict(path=write(tmp_path / "flat.avi", frames)))
    assert res["lost"] == 9 and res["peak"]["dx"] == 0


def test_start_seconds_and_rate_select_the_frames(tmp_path):
    big = texture()
    path = write(tmp_path / "long.avi", [view(big, dx=float(i)) for i in range(50)])
    res = C.run(handle(), dict(path=path, start=0.5, seconds=1.0, rate=5, highpass=0))
    assert res["rate"] == 5 and res["frames"] == 6 and res["seconds"] == pytest.approx(1.2)


def similarity(scale=1.0, degrees=0.0, tx=0.0, ty=0.0, about=(0.0, 0.0)):
    """The 3x3 matrix of a turn and scale about a point, then a shift."""
    r = math.radians(degrees)
    a, b = scale * math.cos(r), scale * math.sin(r)
    ax, ay = about
    return np.array([[a, -b, tx + ax - a * ax + b * ay], [b, a, ty + ay - b * ax - a * ay], [0.0, 0.0, 1.0]])


def test_track_composes_steps_so_a_pan_then_a_zoom_puts_the_shift_where_the_zoom_carries_it():
    cx, cy = (W - 1) / 2, (H - 1) / 2
    t = C.track([similarity(tx=10.0), similarity(scale=2.0, about=(cx, cy))], W, H)
    assert t["dx"][1] == pytest.approx(10 / W)
    assert t["dx"][2] == pytest.approx(
        20 / W
    )  # the 10 px shift doubled by the zoom about the centre; a plain sum would say 10
    assert t["zoom"][2] == pytest.approx(1.0) and t["roll"][2] == pytest.approx(0.0)


def test_track_composes_a_pan_then_a_turn():
    cx, cy = (W - 1) / 2, (H - 1) / 2
    t = C.track([similarity(tx=10.0), similarity(degrees=90.0, about=(cx, cy))], W, H)
    assert t["roll"][2] == pytest.approx(90.0)
    assert t["dx"][2] == pytest.approx(0.0, abs=1e-9) and t["dy"][2] == pytest.approx(
        10 / H
    )  # the shift swung round with the turn


def test_a_lost_step_is_no_motion():
    t = C.track([similarity(tx=10.0), None, similarity(tx=10.0)], W, H)
    assert t["dx"] == pytest.approx([0, 10 / W, 10 / W, 20 / W])


def test_clip_holds_the_track_inside_what_motion_track_accepts():
    t, clipped = C.clip(dict(dx=[0.0, 0.7, -0.9], dy=[0.0] * 3, zoom=[0.0] * 3, roll=[0.0, 12.0, -30.0]))
    assert clipped and t["dx"] == [0.0, 0.5, -0.5] and t["roll"] == [0.0, 10.0, -10.0]
    t, clipped = C.clip(dict(dx=[0.1], dy=[0.0], zoom=[0.0], roll=[1.0]))
    assert not clipped and t["dx"] == [0.1]


def test_high_is_zero_for_a_constant_and_removes_a_ramp_in_the_middle():
    assert C.high([2.0] * 9, 25, 0.4) == pytest.approx([0.0] * 9)
    ramp = [float(i) for i in range(21)]
    assert C.high(ramp, 10, 1.0)[10] == pytest.approx(0.0)


def test_bad_params_are_refused(tmp_path):
    with pytest.raises(RunError, match="video file"):
        C.run(handle(), dict(path=str(tmp_path / "nope.avi")))
    big = texture()
    path = write(tmp_path / "ok.avi", [view(big)] * 5)
    with pytest.raises(RunError, match="seconds"):
        C.run(handle(), dict(path=path, seconds=0))
    with pytest.raises(RunError, match="seconds"):
        C.run(handle(), dict(path=path, seconds=500))
    with pytest.raises(RunError, match="start"):
        C.run(handle(), dict(path=path, start=-1))
    for bad in (dict(seconds=[1]), dict(start="soon"), dict(highpass=[1]), dict(rate="nan"), dict(rate=float("inf"))):
        with pytest.raises(RunError):
            C.run(handle(), dict(path=path, **bad))
    junk = tmp_path / "junk.avi"
    junk.write_bytes(b"not a video")
    with pytest.raises(RunError):
        C.run(handle(), dict(path=str(junk)))


def test_a_clip_with_one_frame_and_a_bad_rate_are_refused(tmp_path):
    big = texture()
    one = write(tmp_path / "one.avi", [view(big)])
    with pytest.raises(RunError, match="fewer than two"):
        C.run(handle(), dict(path=one))
    two = write(tmp_path / "two.avi", [view(big)] * 4)
    with pytest.raises(RunError, match="rate"):
        C.run(handle(), dict(path=two, rate=-1))


def test_unload_empties_the_handle():
    h = handle()
    C.unload(h)
    assert h == {}
