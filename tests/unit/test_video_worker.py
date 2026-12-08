"""The video-enhance venv-worker (stratamodels/workers/video.py) without ffmpeg, a model or a GPU: fake ffprobe/ffmpeg runs, a fake Popen for the
engines' own CLIs, a fake /proc. The real thing (spandrel on the card, the diffusion engines' CLIs): tests/gpu."""

import json
import os
import re
import shutil
import subprocess
import sys
import types

import pytest

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import protocol  # noqa: E402
import video as V  # noqa: E402

SRC = dict(width=720, height=576, fps=25.0, frames=200, seconds=8.0, audio=True)


def P(**kw):
    return {**V.DEFAULTS, **kw}


class FakeRun:
    """ffprobe answers a 720 x 576 25 fps clip with audio (or the result's 1440 x 1080 50 fps); ffmpeg writes its last argument (the output)."""

    def __init__(self, fail=None, seconds=8.0):
        self.calls, self.fail, self.seconds = [], fail, seconds

    def __call__(self, cmd, capture_output=True, text=False, **kw):
        self.calls.append(cmd)
        if cmd[0] == "ffprobe":
            path = cmd[-1]
            if "missing" in path:
                return subprocess.CompletedProcess(cmd, 1, "", "No such file")
            out = path.endswith(".mp4") and "clip" not in os.path.basename(path)
            streams = [
                dict(
                    codec_type="video",
                    width=1440 if out else 720,
                    height=1080 if out else 576,
                    r_frame_rate="50/1" if out else "25/1",
                    nb_frames="400" if out else "N/A",
                )
            ]
            if "silent" not in path:
                streams.append(dict(codec_type="audio"))
            if "noimage" in path:
                streams = [dict(codec_type="audio")]
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps(dict(streams=streams, format=dict(duration=str(self.seconds)))), ""
            )
        if self.fail and any(self.fail in str(a) for a in cmd):
            return subprocess.CompletedProcess(cmd, 1, b"", b"Error while filtering")
        if cmd[-1] == "-":  # a measuring run: ffmpeg's ssim/psnr/signalstats log, or a raw frame
            if "rawvideo" in cmd:
                w, h = (int(v) for v in re.search(r"scale=(\d+):(\d+)", cmd[cmd.index("-vf") + 1]).groups())
                return subprocess.CompletedProcess(cmd, 0, bytes(i * 37 % 251 for i in range(w * h * 3)), b"")
            log = "[Parsed_ssim_4] SSIM Y:0.96 U:0.97 V:0.97 All:0.9650 (14.5)\n[Parsed_psnr_5] PSNR y:33.1 u:40.2 v:40.0 average:34.20 min:30\n"
            log += "".join(f"lavfi.signalstats.YAVG={v}\n" for v in (99, 4.0, 6.0))
            return subprocess.CompletedProcess(cmd, 0, b"", log.encode())
        with open(cmd[-1], "wb") as f:
            f.write(b"x")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "clip.mkv"
    p.write_bytes(b"x")
    return str(p)


def test_probe_reads_size_rate_frames_and_audio(clip):
    r = V.probe(clip, run=FakeRun())
    assert r == dict(
        width=720, height=576, fps=25.0, frames=200, seconds=8.0, audio=True
    )  # no nb_frames: seconds x fps


def test_probe_says_what_is_wrong(tmp_path):
    with pytest.raises(protocol.ParamError, match="cannot read"):
        V.probe(str(tmp_path / "missing.mkv"), run=FakeRun())
    with pytest.raises(protocol.ParamError, match="no video stream"):
        V.probe(str(tmp_path / "noimage.mkv"), run=FakeRun())


def test_prep_filter_deinterlaces_with_the_field_order_forced_crops_and_makes_square_pixels():
    f = V.prep_filter(P(crop=[14, 0, 692, 568]), SRC)
    assert f == "bwdif=mode=send_field:parity=tff:deint=all,crop=692:568:14:0,scale=768:576:flags=lanczos,setsar=1"
    assert V.prep_filter(P(deinterlace="yadif", field_order="bff"), SRC).startswith("yadif=mode=send_field:parity=bff")
    assert (
        V.prep_filter(P(deinterlace="none", crop=[0, 0, 720, 576]), SRC) == "scale=768:576:flags=lanczos,setsar=1"
    )  # the whole frame: no crop


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(field_order="auto"), "field_order"),
        (dict(deinterlace="nnedi"), "deinterlace"),
        (dict(crop=[0, 0, 800, 576]), "not inside"),
        (dict(crop=[0, 0, 720]), r"\[x, y, w, h\]"),
        (dict(crop=[0, 0, 0, 576]), "not inside"),
        (dict(prep_size=[768]), r"\[width, height\]"),
    ],
)
def test_prep_filter_refuses_bad_params(kw, match):
    with pytest.raises(protocol.ParamError, match=match):
        V.prep_filter(P(**kw), SRC)


def test_region_box_maps_source_pixels_to_the_result_and_clips_to_the_crop():
    crop, size = (14, 0, 692, 568), (1440, 1080)
    b = V.region_box([200, 90, 260, 195], crop, size)
    assert b[0] % 2 == b[1] % 2 == b[2] % 2 == b[3] % 2 == 0
    assert b == [386, 170, 540, 370]
    assert V.region_box([0, 500, 100, 200], crop, size) == [
        0,
        950,
        178,
        128,
    ]  # clipped to the crop, kept inside the frame
    assert V.region_box([710, 0, 20, 20], crop, size) is None  # all outside the crop
    with pytest.raises(protocol.ParamError, match="box"):
        V.region_box([1, 2, 3], crop, size)


def test_finish_args_resize_encode_and_take_the_sources_audio():
    a = V.finish_args(["-i", "up.mp4"], P(), "out.mp4", 50.0, "clip.mkv")
    assert a[: a.index("-map")] == ["-i", "up.mp4", "-i", "clip.mkv"]
    assert a[a.index("-map", a.index("-map") + 1) + 1] == "1:a:0?"
    assert a[a.index("-vf") + 1] == "scale=1440:1080:flags=lanczos,setsar=1,format=yuv420p"
    assert a[a.index("-crf") + 1] == "14" and a[a.index("-r") + 1] == "50" and a[-1] == "out.mp4"
    own = V.finish_args(["-i", "clip.mkv"], P(size=[960, 720]), "o.mp4", 50.0, "clip.mkv", prefilter="hqdn3d")
    assert own.count("-i") == 1 and "0:a:0?" in own and own[own.index("-vf") + 1].startswith("hqdn3d,scale=960:720")
    silent = V.finish_args(["-i", "up.mp4"], P(), "o.mp4", 25.0)
    assert "-c:a" not in silent and silent.count("-map") == 1


def test_extras_crop_each_region_nearest_neighbour_and_keep_stills_inside_the_clip(tmp_path):
    run = FakeRun(seconds=6.0)
    res = str(tmp_path / "video-1.mp4")
    open(res, "wb").close()
    p = P(
        regions=[
            dict(id="face", label="Face", box=[200, 90, 260, 195]),
            dict(box=[710, 0, 10, 10]),
            dict(box=[0, 0, 100, 75]),
        ],
        crop_width=961,
    )
    info, crops, stills = V.extras(p, res, (14, 0, 692, 568), str(tmp_path / "video-1"), run=run)
    assert info["width"] == 1440 and [c["id"] for c in crops] == [
        "face",
        "region3",
    ]  # the second is outside the crop: no file
    face = run.calls[1]
    assert face[face.index("-vf") + 1] == "crop=540:370:386:170,scale=960:658:flags=neighbor,setsar=1,format=yuv420p"
    assert crops[0] == dict(
        id="face",
        label="Face",
        box=[200, 90, 260, 195],
        path=str(tmp_path / "video-1.face.mp4"),
        stills=[str(tmp_path / "video-1.face.3s.png")],
    )  # 6 s is past the end
    assert [os.path.basename(s) for s in stills] == [
        "video-1.still1s.png",
        "video-1.still3s.png",
        "video-1.still5s.png",
    ]  # 7 s is past the end
    with pytest.raises(protocol.ParamError, match="needs a box"):
        V.extras(P(regions=[dict(id="x")]), res, (0, 0, 720, 576), "s", run=run)


def test_ffmpeg_failure_names_ffmpegs_complaint(clip):
    with pytest.raises(RuntimeError, match="Error while filtering"):
        V.ffmpeg(["-i", clip, "out.mp4"], run=FakeRun(fail="out.mp4"))


def test_cli_flags():
    assert V.cli_flags(dict(blocks_to_swap=16, vae_decode_tiled=True, debug=False, x=None, **{"--seed": 1})) == [
        "--blocks_to_swap",
        "16",
        "--vae_decode_tiled",
        "--seed",
        "1",
    ]
    assert V.cli_flags(None) == []


def test_tiles_cover_the_frame_with_overlap():
    assert V._tiles(576, 0, 16) == [0] and V._tiles(200, 256, 16) == [0]
    t = V._tiles(576, 256, 16)
    assert (
        t == [0, 240, 480] and t[-1] < 576 <= t[-1] + 256
    )  # the last tile is partial, its overlap with the one before stays 16


def test_descendants_walks_the_process_tree(tmp_path):
    for pid, ppid in [(10, 1), (11, 10), (12, 11), (13, 1)]:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (py thon) S {ppid} 0 0")
    (tmp_path / "self").mkdir()
    (tmp_path / "14").mkdir()  # no stat: skipped
    assert V.descendants(10, proc=str(tmp_path)) == {10, 11, 12}
    assert V.descendants(5, proc=str(tmp_path / "none")) == {5}


def test_gpu_mb_sums_the_given_processes():
    out = "10, 2048\n11, 1024\n99, 4000\nbad line\n12, n/a\n"
    run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, out, "")
    assert V.gpu_mb({10, 11, 12}, run=run) == 3072.0

    def boom(cmd, **kw):
        raise OSError("no nvidia-smi")

    assert V.gpu_mb({10}, run=boom) == 0.0


def test_peak_keeps_the_highest_reading():
    seen = iter([100.0, 900.0, 300.0] + [200.0] * 100)
    pk = V.Peak(1, every=0.001, sample=lambda: next(seen))
    assert pk.done() == 900.0


class FakeProc:
    def __init__(self, rc=0, on_wait=None):
        self.pid, self.rc, self.on_wait = 4242, rc, on_wait

    def wait(self, *a):
        if self.on_wait:
            self.on_wait()
        return self.rc


def test_run_cli_reports_peak_and_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "gpu_mb", lambda pids, run=None: 512.0)
    log = open(tmp_path / "log", "w")
    assert V.run_cli(["py", "inference_cli.py"], str(tmp_path), log, popen=lambda *a, **k: FakeProc()) == 512.0
    with pytest.raises(RuntimeError, match="inference_cli.py exited 3"):
        V.run_cli(["py", "inference_cli.py"], str(tmp_path), log, popen=lambda *a, **k: FakeProc(3))
    log.close()


@pytest.fixture
def ffmpeg_on_path(monkeypatch):
    monkeypatch.setattr(V.shutil, "which", lambda name: f"/usr/bin/{name}")


def test_load_checks_ffmpeg_engine_and_files(monkeypatch, tmp_path, ffmpeg_on_path):
    assert V.load(dict(key="video-lanczos", options=dict(engine="ffmpeg")), str(tmp_path)) == dict(engine="ffmpeg")
    with pytest.raises(RuntimeError, match="unknown engine"):
        V.load(dict(options=dict(engine="magic")), str(tmp_path))
    with pytest.raises(RuntimeError, match="setup_worker_venv.sh seedvr2"):
        V.load(dict(options=dict(engine="seedvr2")), str(tmp_path))
    (tmp_path / "src" / "flashvsr-plus").mkdir(parents=True)
    assert V.load(dict(options=dict(engine="flashvsr")), str(tmp_path))["repo"] == str(
        tmp_path / "src" / "flashvsr-plus"
    )
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    )
    monkeypatch.setitem(sys.modules, "spandrel", types.SimpleNamespace(ModelLoader=object))
    with pytest.raises(RuntimeError, match="missing .*RealESRGAN_x4plus.pth"):
        V.load(dict(name="RealESRGAN_x4plus.pth", options=dict(engine="spandrel")), str(tmp_path))
    monkeypatch.setattr(V.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg and ffprobe"):
        V.load(dict(options=dict(engine="ffmpeg")), str(tmp_path))


def test_load_spandrel_puts_the_model_on_the_device_in_half_when_it_can(monkeypatch, tmp_path, ffmpeg_on_path):
    (tmp_path / "spandrel").mkdir()
    (tmp_path / "spandrel" / "m.pth").write_bytes(b"x")

    class Net:
        def eval(self):
            return self

        def to(self, dev):
            self.dev = dev
            return self

        def half(self):
            self.halved = True
            return self

    desc = types.SimpleNamespace(
        model=Net(), scale=4, supports_half=True, architecture=types.SimpleNamespace(name="ESRGAN")
    )
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    )
    monkeypatch.setitem(
        sys.modules,
        "spandrel",
        types.SimpleNamespace(ModelLoader=lambda: types.SimpleNamespace(load_from_file=lambda p: desc)),
    )
    info = V.load(dict(name="x", options=dict(engine="spandrel", file="m.pth")), str(tmp_path))
    assert info == dict(engine="spandrel", scale=4, architecture="ESRGAN", half=True, device="cuda")
    assert desc.model.dev == "cuda" and desc.model.halved and V.E["scale"] == 4


def test_engine_cmd_builds_each_clis_command(tmp_path):
    V.E.clear()
    V.E.update(engine="seedvr2", repo="/r", models_dir="/m", options=dict(args=dict(blocks_to_swap=16, batch_size=5)))
    cmd, cwd = V.engine_cmd(P(), "prep.mp4", "up.mp4", 50.0)
    assert (
        cmd[1:5] == [os.path.join("/r", "inference_cli.py"), "prep.mp4", "--output", "up.mp4"] and cwd == "/r"
    )  # the OS's separator
    assert (
        cmd[cmd.index("--resolution") + 1] == "1080"
        and cmd[cmd.index("--model_dir") + 1] == os.path.join("/m", "seedvr2")
        and cmd[cmd.index("--blocks_to_swap") + 1] == "16"
    )
    V.E.update(engine="flashvsr", options=dict(args=dict(mode="base", cf=True)))
    cmd, _ = V.engine_cmd(P(), "prep.mp4", "up.mp4", 50.0)
    assert (
        cmd[1:3] == ["-m", "inference.run_stream"]
        and cmd[cmd.index("--width") + 1] == "1536"
        and cmd[cmd.index("--height") + 1] == "1152"
    )
    assert cmd[cmd.index("--mode") + 1] == "base" and "--cf" in cmd
    with pytest.raises(protocol.ParamError, match="multiples of 128"):
        V.engine_cmd(P(engine_size=[1440, 1080]), "prep.mp4", "up.mp4", 50.0)


def test_run_ffmpeg_engine_end_to_end(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    V.load(dict(key="video-lanczos-hqdn3d", options=dict(engine="ffmpeg", filters="hqdn3d=2:1.5:3:3")), str(tmp_path))
    run = FakeRun()
    r = V.run(
        dict(
            path=clip,
            crop=[14, 0, 692, 568],
            regions=[dict(id="face", box=[200, 90, 260, 195])],
            out_dir=str(tmp_path / "out"),
        ),
        run_=run,
    )
    main = run.calls[1]
    assert main[main.index("-vf") + 1].startswith(
        "bwdif=mode=send_field:parity=tff:deint=all,crop=692:568:14:0,scale=768:576:flags=lanczos,setsar=1,hqdn3d=2:1.5:3:3,scale=1440:1080"
    )
    assert (
        r["engine"] == "ffmpeg"
        and r["model"] == "video-lanczos-hqdn3d"
        and r["fps"] == 50.0
        and r["frames"] == 400
        and r["peak_vram_mb"] == 0.0
    )
    assert [c["id"] for c in r["crops"]] == ["face"] and len(r["stills"]) == 4 and r["path"].endswith(".mp4")


def test_run_refuses_a_missing_clip(tmp_path, ffmpeg_on_path):
    V.load(dict(options=dict(engine="ffmpeg")), str(tmp_path))
    with pytest.raises(protocol.ParamError, match="no such clip"):
        V.run(dict(path=str(tmp_path / "nope.mkv")))


def test_run_cli_engine_prepares_runs_the_cli_and_finishes(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    (tmp_path / "src" / "seedvr2").mkdir(parents=True)
    V.load(dict(key="video-seedvr2-3b", options=dict(engine="seedvr2", args=dict(batch_size=5))), str(tmp_path))
    monkeypatch.setattr(V, "gpu_mb", lambda pids, run=None: 9000.0)
    seen = {}

    def popen(cmd, cwd=None, stdout=None, stderr=None):
        seen["cmd"] = cmd
        out = cmd[cmd.index("--output") + 1]
        return FakeProc(on_wait=lambda: open(out, "wb").write(b"up"))

    run = FakeRun()
    r = V.run(dict(path=clip, out_dir=str(tmp_path / "out")), run_=run, popen=popen)
    prep = run.calls[1]
    assert prep[prep.index("-qp") + 1] == "0" and seen["cmd"][2].endswith("prep.mp4")
    finish = run.calls[2]
    assert (
        finish[finish.index("-i") + 1].endswith("up.mp4") and r["peak_vram_mb"] == 9000.0 and r["engine"] == "seedvr2"
    )
    assert not [
        d for d in os.listdir(tmp_path / "out") if d.startswith("video-") and os.path.isdir(tmp_path / "out" / d)
    ]  # the work folder is gone

    def silent(cmd, cwd=None, stdout=None, stderr=None):
        return FakeProc()

    with pytest.raises(RuntimeError, match="wrote no video"):
        V.run(dict(path=clip, out_dir=str(tmp_path / "out")), run_=FakeRun(), popen=silent)


def test_run_spandrel_engine_pipes_frames_through_the_model(monkeypatch, tmp_path, clip):
    import numpy as np

    frame = np.zeros((576, 768, 3), np.uint8)

    class Pipe:
        def __init__(self, data=b""):
            self.data, self.written = data, []

        def read(self, n):
            out, self.data = self.data[:n], self.data[n:]
            return out

        def write(self, b):
            self.written.append(len(b))

        def close(self):
            pass

    procs = []

    def popen(cmd, stdout=None, stdin=None):
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(frame.tobytes() * 2 + b"xx"), stdin=Pipe(), wait=lambda: 0)
        procs.append(p)
        return p

    resets = []
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            reset_peak_memory_stats=lambda: resets.append(1), max_memory_reserved=lambda: 3 * 2**30
        )
    )
    V.E.clear()
    V.E.update(
        engine="spandrel", key="video-realesrgan-x2plus", scale=2, device="cuda", torch=torch, options=dict(tile=0)
    )
    monkeypatch.setattr(
        V, "upscale_frame", lambda f, tile=0, mm=None: np.zeros((f.shape[0] * 2, f.shape[1] * 2, 3), np.uint8)
    )
    r = V.run(dict(path=clip, out_dir=str(tmp_path)), run_=FakeRun(), popen=popen)
    _dec, enc = procs
    assert (
        enc.cmd[enc.cmd.index("-s") + 1] == "1536x1152" and enc.stdin.written == [1536 * 1152 * 3] * 2
    )  # the half frame at the end is dropped
    assert r["peak_vram_mb"] == 3072.0 and resets == [1]
    procs.clear()
    monkeypatch.setattr(V, "upscale_frame", lambda f, tile=0, mm=None: f)

    def none(cmd, stdout=None, stdin=None):
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(b""), stdin=Pipe(), wait=lambda: 0)
        return p

    with pytest.raises(RuntimeError, match="0 frames"):
        V.run(dict(path=clip, out_dir=str(tmp_path)), run_=FakeRun(), popen=none)


def test_prepare_file_writes_a_lossless_clip_without_audio(tmp_path, clip):
    run = FakeRun()
    path, peak = V.prepare_file(P(path=clip), SRC, str(tmp_path), run=run)
    assert (
        path == str(tmp_path / "prep.mp4")
        and peak == 0.0
        and "-an" in run.calls[0]
        and run.calls[0][run.calls[0].index("-qp") + 1] == "0"
    )


def test_spandrel_engine_stops_ffmpeg_when_the_model_fails(monkeypatch, tmp_path, clip):
    # A decoder blocked on its full pipe never exits on its own: a failed frame (out of VRAM) must kill both ffmpegs before waiting.
    import numpy as np

    frame = np.zeros((576, 768, 3), np.uint8)
    procs = []

    class Proc:
        def __init__(self, cmd):
            self.cmd, self.killed = cmd, False
            self.stdout = types.SimpleNamespace(read=lambda n: frame.tobytes()[:n])
            self.stdin = types.SimpleNamespace(write=lambda b: None, close=lambda: None)

        def kill(self):
            self.killed = True

        def wait(self):
            assert self.killed, "waited on an ffmpeg that was never stopped"
            return -9

    def popen(cmd, stdout=None, stdin=None):
        procs.append(Proc(cmd))
        return procs[-1]

    def oom(f, tile=0, mm=None):
        raise MemoryError("CUDA out of memory")

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda: None))
    V.E.clear()
    V.E.update(
        engine="spandrel", key="video-realesrgan-x2plus", scale=2, device="cuda", torch=torch, options=dict(tile=0)
    )
    monkeypatch.setattr(V, "upscale_frame", oom)
    with pytest.raises(MemoryError):
        V.run(dict(path=clip, out_dir=str(tmp_path)), run_=FakeRun(), popen=popen)
    assert len(procs) == 2 and all(p.killed for p in procs)


def test_cleanup_filters_run_on_the_tapes_own_pixels_before_the_resize():
    f = V.prep_filter(
        P(crop=[14, 0, 692, 568], cleanup=dict(chroma_shift=[-2, 0, -2, 0], filters="hqdn3d=0:4:0:6")), SRC
    )
    assert f == (
        "bwdif=mode=send_field:parity=tff:deint=all,crop=692:568:14:0,format=yuv444p,"
        "chromashift=cbh=-2:cbv=0:crh=-2:crv=0:edge=smear,hqdn3d=0:4:0:6,scale=768:576:flags=lanczos,setsar=1"
    )
    assert V.cleanup_filters(None) == [] and V.cleanup_filters(dict(model="m.pth")) == []


@pytest.mark.parametrize(
    ("c", "match"),
    [
        (dict(sharpen=1), "cleanup is a table"),
        ("hqdn3d", "cleanup is a table"),
        (dict(chroma_shift=[1, 2]), "chroma_shift"),
        (dict(chroma_shift=[1, 2, 3, 99]), "chroma_shift"),
        (dict(filters=3), "string of ffmpeg filters"),
    ],
)
def test_cleanup_refuses_bad_stages(c, match):
    with pytest.raises(protocol.ParamError, match=match):
        V.prep_filter(P(cleanup=c), SRC)


def fake_model(scale, device="cpu"):
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: 2**30)
    )
    return dict(model=object(), scale=scale, device=device, half=False, torch=torch, architecture="Compact")


def test_cleanup_model_is_loaded_once_and_must_keep_the_size(monkeypatch, tmp_path):
    loads = []
    monkeypatch.setattr(
        V,
        "load_spandrel",
        lambda f, models_dir, half=True, cpu=False: loads.append(f) or fake_model(2 if "x2" in f else 1),
    )
    V.E.clear()
    V.E.update(models_dir=str(tmp_path))
    assert V.cleanup_model(P()) is None
    m = V.cleanup_model(P(cleanup=dict(model="1x_BleedOut.pth")))
    assert V.cleanup_model(P(cleanup=dict(model="1x_BleedOut.pth"))) is m and loads == ["1x_BleedOut.pth"]
    with pytest.raises(protocol.ParamError, match="keeps the size"):
        V.cleanup_model(P(cleanup=dict(model="x2.pth")))


class Pipe:
    def __init__(self, data=b""):
        self.data, self.written = data, []

    def read(self, n):
        out, self.data = self.data[:n], self.data[n:]
        return out

    def write(self, b):
        self.written.append(len(b))

    def close(self):
        pass


def frames_popen(procs, n=1):
    import numpy as np

    frame = np.zeros((576, 768, 3), np.uint8).tobytes()

    def popen(cmd, stdout=None, stdin=None, **kw):
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(frame * n), stdin=Pipe(), wait=lambda: 0, pid=1)
        procs.append(p)
        return p

    return popen


def test_ffmpeg_engine_with_a_cleanup_model_pipes_frames_through_it(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    V.load(dict(key="video-lanczos", options=dict(engine="ffmpeg", filters="hqdn3d=1")), str(tmp_path))
    cm = fake_model(1)
    seen = []
    monkeypatch.setattr(V, "cleanup_model", lambda p: cm)
    monkeypatch.setattr(V, "upscale_frame", lambda f, tile=0, mm=None: seen.append((mm is cm, tile)) or f)
    procs = []
    r = V.run(
        dict(path=clip, out_dir=str(tmp_path), cleanup=dict(model="1x.pth", tile=128)),
        run_=FakeRun(),
        popen=frames_popen(procs, 2),
    )
    _dec, enc = procs
    assert seen == [(True, 128)] * 2 and enc.cmd[enc.cmd.index("-s") + 1] == "768x576"
    assert enc.cmd[enc.cmd.index("-vf") + 1].startswith("hqdn3d=1,scale=1440:1080") and r["peak_vram_mb"] == 0.0


def test_spandrel_engine_chains_the_cleanup_model_before_the_upscaler(monkeypatch, tmp_path, clip):
    import numpy as np

    cm = fake_model(1, "cuda")
    V.E.clear()
    V.E.update(fake_model(2, "cuda"), engine="spandrel", key="x2", options=dict(tile=0), models_dir=str(tmp_path))
    order = []

    def up(f, tile=0, mm=None):
        order.append(mm["scale"])
        return np.zeros((f.shape[0] * mm["scale"], f.shape[1] * mm["scale"], 3), np.uint8)

    monkeypatch.setattr(V, "cleanup_model", lambda p: cm)
    monkeypatch.setattr(V, "upscale_frame", up)
    procs = []
    r = V.run(
        dict(path=clip, out_dir=str(tmp_path), cleanup=dict(model="1x.pth")), run_=FakeRun(), popen=frames_popen(procs)
    )
    assert order == [1, 2] and procs[1].cmd[procs[1].cmd.index("-s") + 1] == "1536x1152" and r["peak_vram_mb"] == 1024.0


def test_cli_engine_cleans_the_prepared_clip_with_the_model(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    (tmp_path / "src" / "flashvsr-plus").mkdir(parents=True)
    V.load(dict(key="video-flashvsr-plus-turbo", options=dict(engine="flashvsr")), str(tmp_path))
    monkeypatch.setattr(V, "cleanup_model", lambda p: fake_model(1, "cuda"))
    monkeypatch.setattr(V, "upscale_frame", lambda f, tile=0, mm=None: f)
    monkeypatch.setattr(V, "gpu_mb", lambda pids, run=None: 500.0)
    procs = []
    base = frames_popen(procs)

    def popen(cmd, cwd=None, stdout=None, stderr=None, stdin=None):
        if cmd[0] == "ffmpeg":
            return base(cmd, stdout=stdout, stdin=stdin)
        out = cmd[cmd.index("--output") + 1]
        return types.SimpleNamespace(pid=2, wait=lambda: open(out, "wb").write(b"up") and 0)

    r = V.run(dict(path=clip, out_dir=str(tmp_path / "out"), cleanup=dict(model="1x.pth")), run_=FakeRun(), popen=popen)
    enc = procs[1].cmd
    assert (
        enc[-1].endswith("prep.mp4") and enc[enc.index("-qp") + 1] == "0" and r["peak_vram_mb"] == 1024.0
    )  # the cleanup's peak beats the CLI's


def test_quality_measures_fidelity_flicker_sharpness_and_noise(tmp_path, clip):
    run = FakeRun()
    res = str(tmp_path / "video-q.mp4")
    open(res, "wb").close()
    q = V.quality(
        P(path=clip, crop=[14, 0, 692, 568], cleanup=dict(filters="hqdn3d")), SRC, res, dict(seconds=8.0), run=run
    )
    assert q["ssim"] == 0.965 and q["psnr"] == 34.2 and q["flicker"] == 5.0 and q["flicker_ratio"] == 1.0
    assert q["sharpness"] > 0 and q["luma_noise"] > 0 and q["chroma_noise"] > 0
    fid = next(c for c in run.calls if "-filter_complex" in c)
    assert "hqdn3d" not in fid[fid.index("-filter_complex") + 1]  # measured against the tape as it is, not as cleaned
    assert len([c for c in run.calls if "rawvideo" in c]) == 4  # a still at each of 1, 3, 5, 7 s


def test_quality_copes_with_what_ffmpeg_does_not_say(tmp_path, clip, monkeypatch):
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        V._ffmpeg_log(
            ["-i", "x"], run=lambda cmd, capture_output=True: subprocess.CompletedProcess(cmd, 1, b"", b"Invalid data")
        )
    monkeypatch.setattr(V, "_ffmpeg_log", lambda args, run=None: "PSNR y:inf average:inf")
    monkeypatch.setattr(V, "frames_at", lambda *a, **k: [])
    q = V.quality(P(path=clip), SRC, "r.mp4", dict(seconds=8.0))
    assert q == dict(ssim=None, psnr=99.0, flicker=None, flicker_source=None, flicker_ratio=None)


def test_noise_and_sharpness_read_planes():
    import numpy as np

    flat = np.full((20, 20), 100, np.uint8)
    rng = np.random.default_rng(0)
    noisy = np.clip(100 + rng.normal(0, 8, (64, 64)), 0, 255).astype(np.uint8)
    assert V.noise_sigma(flat) == 0.0 and 6 < V.noise_sigma(noisy) < 10 and V.noise_sigma(np.zeros((2, 2))) == 0.0
    assert V.sharpness(flat) == 0.0 and V.sharpness(noisy) > 100
    assert (
        V.frames_at(
            "x.mp4", [1], (8, 6), run=lambda cmd, capture_output=True: subprocess.CompletedProcess(cmd, 1, b"", b"")
        )
        == []
    )


def test_cleanup_on_one_kind_of_plane_merges_the_others_from_the_original():
    f = V.cleanup_filters(dict(filters="hqdn3d=4:4:6:6", planes="chroma"))
    assert f == [
        "format=yuv420p,split[cl_orig][cl_in];[cl_in]hqdn3d=4:4:6:6[cl_out];[cl_orig][cl_out]mergeplanes=map0s=0:map0p=0:map1s=1:map1p=1:map2s=1:map2p=2:format=yuv420p"
    ]
    luma = V.cleanup_filters(dict(chroma_shift=[-2, 0, -2, 0], filters="nlmeans", planes="luma"))
    assert luma[-1].startswith("format=yuv444p,split") and luma[-1].endswith(
        "mergeplanes=map0s=1:map0p=0:map1s=0:map1p=1:map2s=0:map2p=2:format=yuv444p"
    )
    assert V.cleanup_filters(dict(filters="hqdn3d", planes="all")) == ["hqdn3d"]
    with pytest.raises(protocol.ParamError, match="planes is all, luma or chroma"):
        V.cleanup_filters(dict(filters="hqdn3d", planes="red"))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="needs ffmpeg on the PATH to filter a real picture (CI runners may not have it)",
)
@pytest.mark.parametrize(("planes", "kept", "changed"), [("chroma", "y", "u"), ("luma", "u", "y")])
def test_cleanup_leaves_the_untouched_planes_bit_identical(planes, kept, changed):
    src = "testsrc2=s=64x48:d=0.4,noise=alls=20:allf=t,format=yuv420p"
    vf = V.cleanup_filters(dict(filters="hqdn3d=4:4:6:6", planes=planes))[0]

    def plane(chain, pl):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            src,
            "-vf",
            f"{chain}extractplanes={pl}",
            "-f",
            "rawvideo",
            "-",
        ]
        return subprocess.run(cmd, capture_output=True, check=True).stdout

    assert plane(f"{vf},", kept) == plane("", kept)
    assert plane(f"{vf},", changed) != plane("", changed)


def test_a_model_given_no_vram_keeps_its_cleanup_model_off_the_card(monkeypatch, tmp_path, ffmpeg_on_path):
    seen = []
    monkeypatch.setattr(
        V, "load_spandrel", lambda f, models_dir, half=True, cpu=False: seen.append(cpu) or fake_model(1)
    )
    V.load(dict(key="video-lanczos", vram_gb=0.0, options=dict(engine="ffmpeg")), str(tmp_path))
    V.cleanup_model(P(cleanup=dict(model="a.pth")))
    V.load(dict(key="video-lanczos-cleanup", vram_gb=1.5, options=dict(engine="ffmpeg")), str(tmp_path))
    V.cleanup_model(P(cleanup=dict(model="a.pth")))
    assert seen == [True, False]


def test_load_spandrel_on_the_cpu_when_asked(monkeypatch, tmp_path):
    (tmp_path / "spandrel").mkdir()
    (tmp_path / "spandrel" / "c.pth").write_bytes(b"x")

    class Net:
        def eval(self):
            return self

        def to(self, dev):
            self.dev = dev
            return self

    desc = types.SimpleNamespace(
        model=Net(), scale=1, supports_half=True, architecture=types.SimpleNamespace(name="Compact")
    )
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    )
    monkeypatch.setitem(
        sys.modules,
        "spandrel",
        types.SimpleNamespace(ModelLoader=lambda: types.SimpleNamespace(load_from_file=lambda p: desc)),
    )
    m = V.load_spandrel("c.pth", str(tmp_path), cpu=True)
    assert m["device"] == "cpu" and not m["half"] and desc.model.dev == "cpu"


def test_vs_script_deinterlaces_with_qtgmc_and_degrains_the_planes_asked():
    q = V.vs_script(P(deinterlace="qtgmc"), "/t/c.mkv")
    assert "c = core.bs.VideoSource(source='/t/c.mkv')" in q and "c = core.std.SetFieldBased(c, 2)" in q
    assert (
        "c = QTempGaussMC().deinterlace(c, tff=True)" in q and q.endswith("c.set_output()\n") and "mc_degrain" not in q
    )
    d = V.vs_script(
        P(field_order="bff", cleanup=dict(vs=dict(degrain=dict(tr=3, thsad=400)), planes="luma")), "/t/c.mkv"
    )
    assert "c = core.bwdif.Bwdif(c, field=2)" in d and "c = mc_degrain(c, tr=3, thsad=400, blksize=16, planes=0)" in d
    both = V.vs_script(  # a pipeline: SMDegrain on luma in the stage, the ffmpeg filters on chroma after it
        P(
            deinterlace="qtgmc",
            cleanup=dict(vs=dict(degrain={}, planes="luma"), filters="hqdn3d=3:3:4:4", planes="chroma"),
        ),
        "/t/c.mkv",
    )
    assert "planes=0)" in both and "QTempGaussMC" in both
    assert "hqdn3d=3:3:4:4" in V.prep_filter(
        {**P(deinterlace="none"), "cleanup": dict(filters="hqdn3d=3:3:4:4", planes="chroma")},
        dict(width=720, height=576),
    )
    n = V.vs_script(P(deinterlace="none", cleanup=dict(vs=dict(degrain={}), planes="chroma")), "/t/c.mkv")
    assert "SetFieldBased" not in n and "planes=[1, 2]" in n and "tr=2, thsad=300" in n
    assert (
        V.needs_vs(P(deinterlace="qtgmc")) and V.needs_vs(P(cleanup=dict(vs=dict(degrain={})))) and not V.needs_vs(P())
    )


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(deinterlace="yadif", cleanup=dict(vs=dict(degrain={}))), "use bwdif, qtgmc or none"),
        (dict(cleanup=dict(vs="smdegrain")), "cleanup vs takes"),
        (dict(cleanup=dict(vs=dict(degrain=dict(tr=0)))), "whole numbers"),
        (dict(cleanup=dict(vs=dict(degrain=dict(radius=2)))), "whole numbers"),
        (dict(cleanup=dict(vs=dict(degrain={}), planes="red")), "planes is all, luma or chroma"),
        (dict(cleanup=dict(vs=dict(degrain={}, planes="red"))), "planes is all, luma or chroma"),
        (dict(cleanup=dict(vs=dict(degrain={}, strength=2))), "cleanup vs takes"),
    ],
)
def test_vs_script_refuses_bad_stages(kw, match):
    with pytest.raises(protocol.ParamError, match=match):
        V.vs_script(P(**kw), "/t/c.mkv")


def test_vspipe_comes_from_the_vapoursynth_venv(tmp_path):
    with pytest.raises(RuntimeError, match="setup_worker_venv.sh vapoursynth"):
        V.vspipe_of(str(tmp_path), {})
    exe = tmp_path / "venvs" / "vapoursynth" / "bin" / "vspipe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert V.vspipe_of(str(tmp_path), {}) == str(exe) and V.vspipe_of("/none", dict(vspipe=str(exe))) == str(exe)


def test_qtgmc_runs_the_vapoursynth_stage_then_the_engine_on_its_intermediate(
    monkeypatch, tmp_path, clip, ffmpeg_on_path
):
    vspipe = tmp_path / "vspipe"
    vspipe.write_text("")
    V.load(dict(key="video-lanczos", options=dict(engine="ffmpeg", vspipe=str(vspipe))), str(tmp_path))
    monkeypatch.setattr(V, "quality", lambda p, src, out, info, run=None: dict(seen=p["deinterlace"], path=p["path"]))
    procs = []

    def popen(cmd, stdout=None, stdin=None, **kw):
        if cmd[0] == "ffmpeg":
            open(cmd[-1], "wb").write(b"ffv1")
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(b""), wait=lambda: 0)
        procs.append(p)
        return p

    run = FakeRun()
    out = tmp_path / "out"
    r = V.run(
        dict(
            path=clip,
            out_dir=str(out),
            crop=[14, 0, 692, 568],
            deinterlace="qtgmc",
            cleanup=dict(vs=dict(degrain={}), planes="luma", filters="hqdn3d=1"),
        ),
        run_=run,
        popen=popen,
    )
    vsp, enc = procs
    assert (
        vsp.cmd[:3] == [str(vspipe), "-c", "y4m"]
        and enc.cmd[enc.cmd.index("-c:v") + 1] == "ffv1"
        and enc.cmd[-1].endswith("vs.mkv")
    )
    main = next(
        c
        for c in run.calls
        if c[0] == "ffmpeg" and c[-1].endswith(".mp4") and "-vf" in c and "scale=1440:1080" in c[c.index("-vf") + 1]
    )
    vf = main[main.index("-vf") + 1]
    assert (
        main[main.index("-i") + 1].endswith("vs.mkv") and not vf.startswith(("bwdif", "yadif")) and "hqdn3d=1" in vf
    )  # deinterlaced already; the ffmpeg cleanup still runs
    assert main[main.index("-r") + 1] == "25"  # the intermediate's own rate (the fake probe says 25): not doubled again
    assert r["quality"] == dict(seen="bwdif", path=clip)  # measured against the tape, deinterlaced the plain way
    assert not [d for d in os.listdir(out) if d.startswith("video-vs-")]  # the intermediate is gone

    def failing(cmd, stdout=None, stdin=None, **kw):
        return types.SimpleNamespace(cmd=cmd, stdout=Pipe(b""), wait=lambda: 1)

    with pytest.raises(RuntimeError, match="VapourSynth stage failed"):
        V.run(dict(path=clip, out_dir=str(out), deinterlace="qtgmc"), run_=FakeRun(), popen=failing)


def test_quality_without_numpy_keeps_the_ffmpeg_readings_and_says_what_was_skipped(monkeypatch, tmp_path, clip):
    import builtins

    real = builtins.__import__

    def no_numpy(name, *a, **k):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("No module named 'numpy'")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    q = V.quality(P(path=clip, crop=[14, 0, 692, 568]), SRC, str(tmp_path / "r.mp4"), dict(seconds=8.0), run=FakeRun())
    assert q["ssim"] == 0.965 and q["flicker_ratio"] == 1.0 and "sharpness" not in q and "luma_noise" not in q
    assert "numpy is not installed" in q["skipped"]


def test_a_reading_that_fails_never_fails_the_job(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    from stratamodels.evals import metrics as M

    V.load(dict(key="video-lanczos", options=dict(engine="ffmpeg")), str(tmp_path))

    def broken(*a, **k):
        raise RuntimeError("ffmpeg failed: no ssim")

    monkeypatch.setattr(V, "quality", broken)
    r = V.run(dict(path=clip, out_dir=str(tmp_path / "out")), run_=FakeRun())
    assert r["path"].endswith(".mp4") and r["quality"] == dict(skipped="RuntimeError: ffmpeg failed: no ssim")
    assert (
        M.METRICS["sharpness"].score({}, r, None) is None and M.METRICS["fidelity_ssim"].score({}, r, None) is None
    )  # not measured, not a failure
    assert M.METRICS["failed"].score({}, r, None) is False
    r2 = V.run(dict(path=clip, out_dir=str(tmp_path / "out"), quality=False), run_=FakeRun())
    assert r2["quality"] is None


def test_refine_step_back_projection_blend_and_fallback():
    import numpy as np

    rng = np.random.default_rng(1)
    lr = rng.random((12, 16, 3)).astype(np.float32)
    exact = V._resize(lr, 32, 24)  # an upscale that agrees with the tape
    invented = np.clip(
        exact + 0.4 * (rng.random((24, 32, 3)).astype(np.float32) - 0.5), 0, 1
    )  # one that adds what the tape lacks
    err = lambda hr: float(np.abs(V._resize(hr, 16, 12) - lr).mean())
    bp = V.refine_step("backproject", lr, [invented], dict(iterations=2, strength=1.0))
    assert err(bp) < err(invented) / 2 and bp.min() >= 0 and bp.max() <= 1
    half = V.refine_step("backproject", lr, [invented], {})  # default: one pass at half strength
    assert err(bp) < err(half) < err(invented)
    bl = V.refine_step(
        "blend", lr, [np.ones((24, 32, 3), np.float32), np.zeros((24, 32, 3), np.float32)], dict(weight=0.25)
    )
    assert np.allclose(bl, 0.25)
    fb = V.refine_step(
        "fallback", lr, [invented, exact], dict(low=0.0, high=1e-6)
    )  # every difference is "too much": all from the faithful one
    assert np.allclose(fb, np.clip(exact, 0, 1), atol=1e-5)
    keep = V.refine_step("fallback", lr, [invented], dict(low=10, high=20))  # nothing is: all the first source
    assert np.allclose(keep, np.clip(invented, 0, 1), atol=1e-5)
    assert V._box(np.arange(9, dtype=float).reshape(3, 3), 3)[1, 1] == 4.0


def test_refine_engine_puts_the_tape_and_the_sources_through_refine_step(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    import numpy as np

    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    V.load(dict(key="video-refine", vram_gb=0, options=dict(engine="refine")), str(tmp_path))
    procs = []
    lr = np.zeros((576, 768, 3), np.uint8).tobytes()
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def popen(cmd, stdout=None, stdin=None, **kw):
        data = lr * 2 if any("crop=" in str(c) for c in cmd) else hr * 3
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(data), stdin=Pipe(), wait=lambda: 0, kill=lambda: None, pid=1)
        procs.append(p)
        return p

    seen = []
    monkeypatch.setattr(
        V,
        "refine_step",
        lambda method, lr_, hrs, r: seen.append((method, lr_.shape, [h.shape for h in hrs], r)) or hrs[0],
    )
    out = tmp_path / "out"
    res = V.run(
        dict(
            path=clip,
            crop=[14, 0, 692, 568],
            out_dir=str(out),
            sources=[str(a), str(b)],
            refine=dict(method="blend", weight=0.6),
        ),
        run_=FakeRun(),
        popen=popen,
    )
    assert (
        seen == [("blend", (576, 768, 3), [(1080, 1440, 3)] * 2, dict(method="blend", weight=0.6))] * 2
    )  # the tape had two frames
    tape, *_ups, enc = procs
    assert "hqdn3d" not in tape.cmd[tape.cmd.index("-vf") + 1] and enc.stdin.written == [1440 * 1080 * 3] * 2
    assert res["engine"] == "refine" and res["peak_vram_mb"] == 0.0


def test_refine_against_the_cleaned_tape_keeps_the_cleanup_filters(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    # a pipeline's upscale (denoised first) back-projected against the raw tape would get the tape's noise back: `cleaned` keeps the cleanup
    import numpy as np

    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-refine", vram_gb=0, options=dict(engine="refine")), str(tmp_path))
    lr = np.zeros((576, 768, 3), np.uint8).tobytes()
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def tape_vf(against):
        procs = []

        def popen(cmd, stdout=None, stdin=None, **kw):
            data = lr if any("crop=" in str(c) for c in cmd) else hr
            p = types.SimpleNamespace(
                cmd=cmd, stdout=Pipe(data), stdin=Pipe(), wait=lambda: 0, kill=lambda: None, pid=1
            )
            procs.append(p)
            return p

        monkeypatch.setattr(V, "refine_step", lambda method, lr_, hrs, r: hrs[0])
        V.run(
            dict(
                path=clip,
                crop=[14, 0, 692, 568],
                out_dir=str(tmp_path / f"o-{against}"),
                sources=[str(a)],
                cleanup=dict(filters="hqdn3d=3:3:4:4", planes="chroma"),
                refine=dict(method="backproject", **({"against": against} if against else {})),
            ),
            run_=FakeRun(),
            popen=popen,
        )
        return procs[0].cmd[procs[0].cmd.index("-vf") + 1]

    assert "hqdn3d" not in tape_vf(None) and "hqdn3d" not in tape_vf("tape") and "hqdn3d=3:3:4:4" in tape_vf("cleaned")


@pytest.mark.parametrize(
    ("p", "match"),
    [
        (dict(refine=dict(method="backproject", against="lanczos")), "refine against is tape or cleaned"),
        (dict(refine=dict(method="sharpen")), "refine method"),
        (dict(refine=dict(method="blend")), "needs the source outputs"),
        (dict(refine=dict(method="blend"), sources=["/none.mp4"]), "needs the source outputs"),
    ],
)
def test_refine_refuses_bad_params(tmp_path, clip, ffmpeg_on_path, p, match):
    V.load(dict(key="video-refine", vram_gb=0, options=dict(engine="refine")), str(tmp_path))
    with pytest.raises(protocol.ParamError, match=match):
        V.run(dict(path=clip, out_dir=str(tmp_path / "o"), **p), run_=FakeRun())


def test_blend_needs_two_sources(tmp_path, clip, ffmpeg_on_path):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-refine", vram_gb=0, options=dict(engine="refine")), str(tmp_path))
    with pytest.raises(protocol.ParamError, match="two sources"):
        V.run(
            dict(path=clip, out_dir=str(tmp_path / "o"), sources=[str(a)], refine=dict(method="blend")), run_=FakeRun()
        )


def test_refine_fails_when_a_decoder_fails_part_way(tmp_path, clip, ffmpeg_on_path):
    # Codex on #74: a source decoder that errors after some frames looked like a normal end, and a cut-short clip was kept as a success
    import numpy as np

    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-refine", vram_gb=0, options=dict(engine="refine")), str(tmp_path))
    lr = np.zeros((576, 768, 3), np.uint8).tobytes()
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def popen_with(source_rc, source_frames):
        def popen(cmd, stdout=None, stdin=None, **kw):
            tape = any("crop=" in str(c) for c in cmd)
            rc = 0 if tape or stdin else source_rc
            data = lr * 3 if tape else hr * source_frames
            return types.SimpleNamespace(
                cmd=cmd, stdout=Pipe(data), stdin=Pipe(), wait=lambda: rc, kill=lambda: None, pid=1
            )

        return popen

    with pytest.raises(RuntimeError, match="source 1 decoding"):
        V.run(
            dict(
                path=clip,
                crop=[14, 0, 692, 568],
                out_dir=str(tmp_path / "o"),
                sources=[str(a)],
                refine=dict(method="backproject"),
            ),
            run_=FakeRun(),
            popen=popen_with(1, 2),
        )
    r = V.run(
        dict(
            path=clip,
            crop=[14, 0, 692, 568],
            out_dir=str(tmp_path / "o"),
            sources=[str(a)],
            refine=dict(method="backproject"),
        ),
        run_=FakeRun(),
        popen=popen_with(0, 5),
    )
    assert (
        r["engine"] == "refine"
    )  # a source longer than the tape is cut, and that is fine (the kill's exit status is not an error)


def test_desmear_rows_takes_the_overshoot_after_edges_out_and_keeps_the_rest():
    import numpy as np

    taps = list(range(-2, 9))
    ring = np.array(
        [0.1, 0.25, 0.4, 0.25, 0.1, -0.08, -0.12, -0.08, -0.04, -0.02, -0.01]
    )  # a blur with a one-sided negative lobe: overshoot after edges
    h = (ring / ring.sum()).tolist()
    ideal = np.full((4, 200), 200.0)
    ideal[:, 60:66] = 40.0  # a dark stroke on a light ground
    smeared = np.stack([np.convolve(r, ring / ring.sum(), mode="full")[2 : 2 + 200] for r in ideal])
    over = lambda a: float(a[:, 70:80].max() - 200)
    fixed = V.desmear_rows(smeared, taps, h, lam=0.001, sigma=1.0)
    assert over(smeared) > 10 and abs(over(fixed)) < over(smeared) / 4
    assert abs(float(fixed[:, 120:180].mean()) - 200) < 1  # the flat ground is left as it was
    assert float(fixed[:, 60:66].min()) < 100  # the stroke is still dark
    trail = V.desmear_rows(smeared, taps, h, lam=0.001, sigma=1.0, trail=dict(a=0.01, tau=10, dark=40))
    assert float(trail[:, 70:90].mean()) < float(fixed[:, 70:90].mean())  # the trail term darkens what follows dark ink
    assert np.allclose(trail[:, :55], fixed[:, :55], atol=1e-6)  # one-sided: nothing before the ink moves


def test_vs_script_desmear_and_dehalo_run_after_the_deinterlace_and_before_degrain():
    k = dict(taps=[-1, 0, 1, 2], h=[0.2, 0.5, 0.4, -0.1])
    q = V.vs_script(
        P(
            cleanup=dict(
                vs=dict(degrain=dict(tr=2), dehalo=dict(kind="alpha"), desmear=dict(k, lam=0.01, sigma=0.5)),
                planes="luma",
            )
        ),
        "/t/c.mkv",
    )
    lines = q.splitlines()
    i_bw, i_ds, i_dh, i_dg = (
        next(i for i, line in enumerate(lines) if s in line)
        for s in ("core.bwdif", "ModifyFrame", "dehalo_alpha(c", "mc_degrain(c")
    )
    assert i_bw < i_ds < i_dh < i_dg
    assert (
        f"sys.path.insert(0, {V.WORKER_DIR!r})" in q
        and "from video import desmear_rows" in q
        and "'lam': 0.01" in q
        and "'sigma': 0.5" in q
    )
    assert "from vsdenoise import Prefilter" in q and "brightstr=1.0, darkstr=0.0" in q and "planes=0" in q
    fine = V.vs_script(P(cleanup=dict(vs=dict(dehalo=dict(kind="fine", sigma=1.2)))), "/t/c.mkv")
    assert "fine_dehalo(c, brightstr=1.0, darkstr=0.0, blur=Prefilter.GAUSS(sigma=1.2), planes=0)" in fine


@pytest.mark.parametrize(
    ("vs", "match"),
    [
        (dict(sharpen={}), "cleanup vs takes"),
        (dict(dehalo=dict(kind="strong")), "dehalo is"),
        (dict(dehalo=dict(radius=2)), "dehalo is"),
        (dict(desmear=dict(taps=[0, 1], h=[1.0])), "impulse response"),
        (dict(desmear=dict(taps=[0.5], h=[1.0])), "impulse response"),
        (dict(desmear=dict(taps=[0], h=[1.0], shape="box")), "desmear is"),
        (dict(desmear=dict(taps=[0], h=[1.0], trail=dict(a=1, k=2))), "trail is"),
    ],
)
def test_vs_script_refuses_bad_smear_steps(vs, match):
    with pytest.raises(protocol.ParamError, match=match):
        V.vs_script(P(cleanup=dict(vs=vs)), "/t/c.mkv")


def test_the_vapoursynth_stage_runs_desmear_in_numpy_on_real_frames():
    # the generated ModifyFrame code is plain Python over numpy: run its body on an array as VapourSynth would hand it over
    import numpy as np

    lines = V._desmear_lines(dict(taps=[0, 1], h=[0.8, 0.2], lam=0.01, sigma=1.0))
    body = "\n".join(lines[3:9])
    frame = np.full((2, 40), 128, np.uint8)

    class Frame:
        format = types.SimpleNamespace(bits_per_sample=8)

        def __init__(self):
            self.a = frame.copy()

        def copy(self):
            return self

        def __getitem__(self, i):
            return self.a

    ns = dict(np=np, desmear_rows=V.desmear_rows)
    exec(body, ns)  # noqa: S102  (our own generated code, the same text the VapourSynth script runs: defines _desmear)
    out = ns["_desmear"](0, Frame())
    assert out.a.dtype == np.uint8 and abs(int(out.a.mean()) - 128) <= 1


def _smear_kernels():
    import pathlib
    import tomllib

    spec = tomllib.loads((pathlib.Path(__file__).parents[2] / "evals" / "specs" / "vhs-smear.toml").read_text())
    return [
        c["params"]["cleanup"]["vs"]["desmear"]
        for c in spec["candidates"]
        if "desmear" in c.get("params", {}).get("cleanup", {}).get("vs", {})
    ]


@pytest.mark.parametrize("d", _smear_kernels())
def test_desmear_rows_leaves_a_flat_frame_as_it_was(d):
    import numpy as np

    y = np.full((4, 720), 200.0)
    out = V.desmear_rows(y, d["taps"], d["h"], lam=d["lam"], sigma=d["sigma"])
    assert np.abs(out - 200).max() < 0.5  # the regularisation does not dim it


@pytest.mark.parametrize("d", _smear_kernels())
def test_desmear_rows_does_not_wrap_the_row_end_into_its_start(d):
    import numpy as np

    y = np.where(np.arange(720) < 620, 128.0, 16.0)[None, :].repeat(2, axis=0)
    out = V.desmear_rows(y, d["taps"], d["h"], lam=d["lam"], sigma=d["sigma"])
    assert np.abs(out[:, :500] - 128).max() < 0.5  # flat far from the step, the left end included


def test_engine_cmd_keep_builds_the_cli_with_the_clips_own_rate(monkeypatch):
    """The KEEP engine: inference_keep.py from its repo, the work folder as -o (its result lands one folder deeper,
    which _run's search picks up), and the prepared clip's own rate passed -- or the writer's 15 fps default slows
    the result by half."""
    monkeypatch.setattr(
        V,
        "E",
        dict(engine="keep", options=dict(engine="keep", args={}), repo="/m/src/keep", models_dir="/m"),
    )
    p = dict(seed=42, size=[1440, 1080])
    cmd, cwd = V.engine_cmd(p, "/w/prep.mp4", "/w/up.mp4", 50.0)
    assert cmd[0] == sys.executable  # not endswith("python"): Windows runs python.exe
    assert cmd[1] == os.path.join("/m/src/keep", "inference_keep.py")
    flat = list(cmd)
    assert flat[flat.index("-i") + 1] == "/w/prep.mp4" and flat[flat.index("-o") + 1] == "/w"
    assert "--save_video" in flat
    assert flat[flat.index("--save_video_fps") + 1] == "50.0"
    assert flat[flat.index("--upscale") + 1] == "2" and flat[flat.index("--bg_upsampler") + 1] == "realesrgan"
    assert "--face_upsample" in flat  # a True flag, not "--face_upsample True" (store_true would take the value)
    assert cwd == "/m/src/keep"  # E["repo"] passed through verbatim, never joined: the same string on every OS


def test_engine_cmd_keep_merges_the_models_args_over_the_defaults(monkeypatch):
    monkeypatch.setattr(
        V,
        "E",
        dict(engine="keep", options=dict(engine="keep", args={"max_length": 12}), repo="/m/src/keep", models_dir="/m"),
    )
    cmd, _ = V.engine_cmd(dict(seed=42, size=[1440, 1080]), "/w/prep.mp4", "/w/up.mp4", 50.0)
    flat = list(cmd)
    assert flat[flat.index("--max_length") + 1] == "12"
    assert flat[flat.index("--upscale") + 1] == "2"  # the untouched defaults stay


def test_grain_engine_gives_each_source_frame_its_own_seeded_grain_and_finishes_it(
    monkeypatch, tmp_path, clip, ffmpeg_on_path
):
    import numpy as np

    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-grain", vram_gb=0, options=dict(engine="grain")), str(tmp_path))
    procs = []
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def popen(cmd, stdout=None, stdin=None, **kw):
        p = types.SimpleNamespace(cmd=cmd, stdout=Pipe(hr * 3), stdin=Pipe(), wait=lambda: 0, kill=lambda: None, pid=1)
        procs.append(p)
        return p

    seen = []
    monkeypatch.setattr(
        V.film_grain, "grain_step", lambda method, rgb, seed, g: seen.append((method, rgb.shape, seed, dict(g))) or rgb
    )
    res = V.run(
        dict(
            path=clip,
            crop=[14, 0, 692, 568],
            out_dir=str(tmp_path / "out"),
            sources=[str(a)],
            grain=dict(method="shaped", strength=5, size=0.7, seed=2),
        ),
        run_=FakeRun(),
        popen=popen,
    )
    g = dict(strength=5, size=0.7)
    assert seen == [
        ("shaped", (1080, 1440, 3), 2_000_006 + n, g) for n in range(3)
    ]  # a seed per frame, nothing carried over
    dec, enc = procs
    assert dec.cmd[dec.cmd.index("-i") + 1] == str(a) and enc.stdin.written == [1440 * 1080 * 3] * 3
    assert res["engine"] == "grain" and res["peak_vram_mb"] == 0.0


def test_grain_engine_on_the_card_reports_the_cards_peak_memory(monkeypatch, tmp_path, clip, ffmpeg_on_path):
    import numpy as np

    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    calls = []
    cuda = types.SimpleNamespace(
        reset_peak_memory_stats=lambda: calls.append("reset"), max_memory_reserved=lambda: 512 * 2**20
    )
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(cuda=cuda)
    )  # the unit suite has no torch: the one fake the card needs
    V.load(dict(key="video-grain-gpu", vram_gb=2, options=dict(engine="grain", device="cuda")), str(tmp_path))
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def popen(cmd, stdout=None, stdin=None, **kw):
        return types.SimpleNamespace(stdout=Pipe(hr), stdin=Pipe(), wait=lambda: 0, kill=lambda: None, pid=1)

    seen = []
    monkeypatch.setattr(V.film_grain, "grain_step", lambda method, rgb, seed, g: seen.append(dict(g)) or rgb)
    res = V.run(
        dict(
            path=clip,
            crop=[14, 0, 692, 568],
            out_dir=str(tmp_path / "out"),
            sources=[str(a)],
            grain=dict(method="boolean"),
        ),
        run_=FakeRun(),
        popen=popen,
    )
    assert calls == ["reset"] and seen == [dict(device="cuda")] and res["peak_vram_mb"] == 512.0


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (dict(grain=dict(method="noise")), "grain method is"),
        (dict(grain=dict(method="gauss", sharp=1)), "no setting sharp"),
        (dict(grain=dict(method="boolean", scale=0)), "scale is a whole number of 1 or more"),
        (dict(grain=dict(method="boolean", samples=2.5)), "samples is a whole number of 1 or more"),
        (dict(grain=dict(method="shaped", size=0)), "size is a number of 0.01 or more"),
        (dict(grain=dict(method="gauss", strength=-1)), "strength is a number of 0 or more"),
        (dict(grain=dict(method="gauss"), sources=[]), "one source output"),
        (dict(grain=dict(method="gauss"), sources=["/nowhere/a.mp4", "/nowhere/b.mp4"]), "one source output"),
    ],
)
def test_grain_engine_refuses_bad_params(tmp_path, clip, ffmpeg_on_path, extra, match):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-grain", vram_gb=0, options=dict(engine="grain")), str(tmp_path))
    params = dict(path=clip, out_dir=str(tmp_path / "out"), **{"sources": [str(a)], **extra})
    with pytest.raises(protocol.ParamError, match=match):
        V.run(params, run_=FakeRun(), popen=lambda *a, **k: None)


def test_grain_engine_refuses_a_gpu_device_on_a_model_with_no_vram_budget(tmp_path, clip, ffmpeg_on_path):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-grain", vram_gb=0, options=dict(engine="grain", device="cuda")), str(tmp_path))
    params = dict(path=clip, out_dir=str(tmp_path / "out"), sources=[str(a)], grain=dict(method="boolean"))
    with pytest.raises(protocol.ParamError, match="needs a model with a VRAM budget"):
        V.run(params, run_=FakeRun(), popen=lambda *a, **k: None)


def test_grain_engine_kills_ffmpeg_and_says_so_when_a_frame_fails_or_ffmpeg_does(
    monkeypatch, tmp_path, clip, ffmpeg_on_path
):
    import numpy as np

    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-grain", vram_gb=0, options=dict(engine="grain")), str(tmp_path))
    hr = np.full((1080, 1440, 3), 200, np.uint8).tobytes()

    def run(grain_step, data, code):
        killed = []

        def popen(cmd, stdout=None, stdin=None, **kw):
            return types.SimpleNamespace(
                cmd=cmd,
                stdout=Pipe(data),
                stdin=Pipe(),
                wait=lambda: code,
                kill=lambda: killed.append(cmd[0]),
                pid=1,
            )

        monkeypatch.setattr(V.film_grain, "grain_step", grain_step)
        params = dict(
            path=clip, out_dir=str(tmp_path / "out"), sources=[str(a)], grain=dict(method="gauss", strength=4)
        )
        try:
            V.run(params, run_=FakeRun(), popen=popen)
        finally:
            run.killed = killed

    def boom(*a, **k):
        raise ArithmeticError("boom")

    with pytest.raises(ArithmeticError):
        run(boom, hr, 0)
    assert run.killed == ["ffmpeg", "ffmpeg"]  # the decoder and the encoder are both stopped, not left running
    with pytest.raises(RuntimeError, match="decode exit 1, encode exit 1, 1 frames"):
        run(lambda method, rgb, seed, g: rgb, hr, 1)
    with pytest.raises(RuntimeError, match="0 frames"):
        run(lambda method, rgb, seed, g: rgb, b"", 0)


def test_grain_engine_stops_the_decoder_when_the_encoder_cannot_start_and_skips_the_tapes_vapoursynth_stage(
    monkeypatch, tmp_path, clip, ffmpeg_on_path
):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"x")
    V.load(dict(key="video-grain", vram_gb=0, options=dict(engine="grain")), str(tmp_path))
    killed, started = [], []

    def popen(cmd, stdout=None, stdin=None, **kw):
        if stdin is not None:  # the encoder
            raise OSError("no such file: ffmpeg")
        started.append(cmd)
        return types.SimpleNamespace(
            cmd=cmd, stdout=Pipe(b""), wait=lambda: 0, kill=lambda: killed.append(cmd[0]), pid=1
        )

    monkeypatch.setattr(V, "run_vs", lambda *a, **k: pytest.fail("the tape's VapourSynth stage ran for a grain job"))
    params = dict(
        path=clip, out_dir=str(tmp_path / "out"), sources=[str(a)], deinterlace="qtgmc", grain=dict(method="gauss")
    )
    with pytest.raises(OSError, match="no such file"):
        V.run(params, run_=FakeRun(), popen=popen)
    assert len(started) == 1 and killed == ["ffmpeg"]  # the decoder that did start is not left running
