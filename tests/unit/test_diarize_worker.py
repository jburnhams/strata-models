"""The diarize venv-worker (stratamodels/workers/diarize.py) without pyannote, DiariZen, NeMo or ffmpeg: the engines' answers are stood in
for, so these test what is shared (checking params, naming voices, the summary, the track gains, the NeMo answer's format). The tracks with
the real ffmpeg: tests/integration/test_diarize_tracks.py. The real models: tests/gpu."""

import os
import sys

import numpy as np
import pytest

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import diarize as D  # noqa: E402
import protocol  # noqa: E402


@pytest.fixture
def media(tmp_path):
    p = tmp_path / "tape.mp4"
    p.write_bytes(b"x")
    return str(p)


@pytest.fixture
def engine(monkeypatch):
    """A loaded worker whose engine answers what the test sets, and a to_wav that writes nothing and says the clip is 30 s."""
    got = dict(segments=[], calls=[])

    def fake(wav, hints):
        got["calls"].append((os.path.basename(wav), hints))
        return got["segments"]

    def set_engine(name):
        D.M.clear()
        D.M.update(key=f"m-{name}", engine=name, opts={}, device="cpu", version=f"{name} 1.0")
        monkeypatch.setitem(D.RUN, name, fake)

    monkeypatch.setattr(D, "to_wav", lambda path, clip, dest: 30.0)
    got["set"] = set_engine
    set_engine("pyannote")
    return got


def test_voices_are_named_in_the_order_they_first_speak_and_times_are_the_files(engine, media):
    engine["segments"] = [
        (5.0, 7.0, "SPEAKER_01"),
        (0.5, 2.0, "SPEAKER_03"),
        (2.5, 4.0, "SPEAKER_01"),
        (3.5, 6.0, "SPEAKER_03"),
    ]
    r = D.run(dict(path=media, clip=[100, 130]))
    assert [(t["start"], t["end"], t["speaker"]) for t in r["turns"]] == [
        (100.5, 102.0, "S1"),
        (102.5, 104.0, "S2"),
        (103.5, 106.0, "S1"),
        (105.0, 107.0, "S2"),
    ]
    assert r["speakers"] == [
        dict(id="S1", seconds=4.0, turns=2, first=100.5),
        dict(id="S2", seconds=3.5, turns=2, first=102.5),
    ]
    assert (r["speech_s"], r["overlap_s"], r["duration"], r["clip"]) == (6.0, 1.5, 30.0, [100.0, 130.0])
    assert r["model"] == "m-pyannote" and r["engine"] == "pyannote 1.0" and "tracks" not in r and "ignored" not in r


def test_short_turns_go_when_asked_and_hints_reach_the_engine(engine, media):
    engine["segments"] = [(0.0, 0.2, "a"), (1.0, 3.0, "b")]
    r = D.run(dict(path=media, min_turn_s=0.5, num_speakers=2))
    assert [t["speaker"] for t in r["turns"]] == ["S1"] and r["clip"] is None
    assert engine["calls"][-1] == ("clip.wav", dict(num_speakers=2))


def test_nemotron_counts_voices_itself_and_says_the_hints_were_ignored(engine, media):
    engine["set"]("nemotron")
    engine["segments"] = [(0.0, 1.0, "speaker_0")]
    r = D.run(dict(path=media, min_speakers=2, max_speakers=4))
    assert r["ignored"] == ["max_speakers", "min_speakers"] and engine["calls"][-1][1] == {}


def test_tracks_are_written_for_the_voices_found(engine, media, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(D, "write_tracks", lambda *a: seen.update(args=a) or [dict(speaker="S1", path="x.flac")])
    engine["segments"] = [(1.0, 2.0, "a")]
    r = D.run(dict(path=media, tracks=True, out_dir=str(tmp_path)))
    assert r["tracks"] == [dict(speaker="S1", path="x.flac")]
    assert seen["args"][3] == str(tmp_path) and seen["args"][4:] == (0.15, 0.02)
    engine["segments"] = []
    assert (
        D.run(dict(path=media, tracks=True, out_dir=str(tmp_path)))["tracks"] == []
    )  # nobody spoke: no tracks, and no ffmpeg run


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (dict(path="/nowhere.wav"), "no such file"),
        (dict(clip=[3, 1]), "clip must be"),
        (dict(clip="0-5"), "clip must be"),
        (dict(num_speakers=0), "num_speakers must be a whole number"),
        (dict(num_speakers=True), "num_speakers must be a whole number"),
        (dict(num_speakers=2, max_speakers=3), "not both"),
        (dict(min_speakers=4, max_speakers=2), "more than max_speakers"),
        (dict(tracks="yes"), "tracks must be true or false"),
        (dict(pad_s=5), "pad_s must be a number"),
        (dict(colour="red"), "unknown params"),
    ],
)
def test_bad_params_fail_the_job_not_the_worker(engine, media, params, message):
    with pytest.raises(protocol.ParamError, match=message):
        D.run({"path": media, **params})


def test_the_nemo_answer_is_read_whether_text_or_lists():
    assert D.parse_nemo(["0.00, 1.52, speaker_0", "1.6 2 speaker_1", [2.5, 3.0, "speaker_0"]]) == [
        (0.0, 1.52, "speaker_0"),
        (1.6, 2.0, "speaker_1"),
        (2.5, 3.0, "speaker_0"),
    ]
    with pytest.raises(RuntimeError, match="unexpected segment"):
        D.parse_nemo(["0.0 1.0"])


def test_each_voice_is_heard_through_its_padded_turns_with_ramps():
    turns = [
        dict(start=1.0, end=2.0, speaker="S1"),
        dict(start=2.1, end=3.0, speaker="S1"),
        dict(start=5.0, end=6.0, speaker="S2"),
    ]
    pts = D.gain_points(turns, pad_s=0.1, fade_s=0.05)
    assert pts["S1"] == ([0.85, 0.9, 3.1, 3.15], [0.0, 1.0, 1.0, 0.0])  # the padded turns touch, so they are one span
    t = np.array([0.0, 0.875, 1.5, 3.125, 4.0, 5.5])
    assert np.interp(t, *pts["S1"], left=0, right=0).tolist() == pytest.approx([0, 0.5, 1, 0.5, 0, 0])
    assert np.interp(t, *pts["S2"], left=0, right=0).tolist() == pytest.approx([0, 0, 0, 0, 0, 1])


def test_the_summary_counts_overlap_once_however_many_speak():
    turns = [dict(start=0, end=4, speaker="A"), dict(start=1, end=3, speaker="B"), dict(start=2, end=5, speaker="C")]
    speakers, speech, overlap = D.summary(turns)
    assert (speech, overlap) == (5.0, 3.0) and [s["seconds"] for s in speakers] == [4.0, 2.0, 3.0]


def test_load_refuses_an_unknown_engine():
    with pytest.raises(ValueError, match="options.engine must be one of"):
        D.load(dict(key="m", name="x", options=dict(engine="whisper")), "/models")


# ---- the engines and ffmpeg, stood in for -----------------------------------------------------------------------------------------------


class _Turn:
    def __init__(self, start, end):
        self.start, self.end = start, end


class _Annotation:
    def __init__(self, *tracks):
        self.tracks = tracks

    def itertracks(self, yield_label=False):
        assert yield_label
        for a, b, label in self.tracks:
            yield _Turn(a, b), "_", label


def test_each_engine_is_read_the_same_way(monkeypatch):
    ann = _Annotation((0.0, 1.0, "SPEAKER_00"), (1.5, 2.0, "SPEAKER_01"))
    seen = {}

    class Pyannote4:
        def __call__(self, wav, **hints):
            seen["pyannote"] = hints
            return type("Out", (), {"speaker_diarization": ann})()

    D.M.update(pipe=Pyannote4())
    assert D.run_pyannote("a.wav", dict(num_speakers=2)) == [(0.0, 1.0, "SPEAKER_00"), (1.5, 2.0, "SPEAKER_01")]
    assert seen["pyannote"] == dict(num_speakers=2)

    class Diarizen:
        min_speakers, max_speakers = 1, 8

        def __call__(self, wav):
            seen["diarizen"] = (self.min_speakers, self.max_speakers)
            return ann

    D.M.update(pipe=Diarizen())
    assert D.run_diarizen("a.wav", dict(num_speakers=3)) == [(0.0, 1.0, "SPEAKER_00"), (1.5, 2.0, "SPEAKER_01")]
    assert seen["diarizen"] == (3, 3) and (D.M["pipe"].min_speakers, D.M["pipe"].max_speakers) == (
        1,
        8,
    )  # put back after the job
    D.run_diarizen("a.wav", dict(max_speakers=4))
    assert seen["diarizen"] == (1, 4)

    class Nemo:
        def diarize(self, audio, batch_size):
            seen["nemo"] = (audio, batch_size)
            return [["0.0 1.0 speaker_0"]]

    D.M.update(net=Nemo())
    assert D.run_nemotron("a.wav", {}) == [(0.0, 1.0, "speaker_0")] and seen["nemo"] == (["a.wav"], 1)


def _fake_libraries(monkeypatch, made):
    """torch, pyannote.audio, diarizen and NeMo as modules that record how they were loaded."""
    import types

    torch = types.ModuleType("torch")
    torch.__version__ = "2.9"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.device = lambda kind: types.SimpleNamespace(type=kind)

    class Pipe:
        def __init__(self, name, **kw):
            made.append((name, kw))

        def to(self, device):
            made.append(("to", device.type))

    class Pipeline:
        @staticmethod
        def from_pretrained(name, token=None):
            return None if name == "gated" else Pipe(name, token=token)

    class DiariZenPipeline:
        @staticmethod
        def from_pretrained(name):
            pipe = Pipe(name)
            pipe._segmentation, pipe.embedding_batch_size = types.SimpleNamespace(batch_size=32), 32  # its config's
            return pipe

    class Modules:
        pass

    class Sortformer(Pipe):
        sortformer_modules = Modules()

        @classmethod
        def from_pretrained(cls, name):
            return cls(name)

        def eval(self):
            made.append(("eval",))

        def _check_streaming_parameters(self):
            m = self.sortformer_modules
            made.append(
                ("streaming", m.spkcache_len, m.fifo_len, m.chunk_len, m.chunk_right_context, m.spkcache_update_period)
            )

    mods = {
        "torch": torch,
        "pyannote": types.ModuleType("pyannote"),
        "pyannote.audio": types.SimpleNamespace(Pipeline=Pipeline),
        "diarizen": types.ModuleType("diarizen"),
        "diarizen.pipelines": types.ModuleType("diarizen.pipelines"),
        "diarizen.pipelines.inference": types.SimpleNamespace(DiariZenPipeline=DiariZenPipeline),
        "nemo": types.ModuleType("nemo"),
        "nemo.collections": types.ModuleType("nemo.collections"),
        "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.models": types.SimpleNamespace(SortformerEncLabelModel=Sortformer),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9")


def test_load_picks_the_engine_turns_telemetry_off_and_sets_nemotrons_latency(monkeypatch):
    made = []
    _fake_libraries(monkeypatch, made)
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    info = D.load(dict(key="p", name="pyannote/community-1", options=dict(engine="pyannote")), "/models")
    assert info == dict(engine="pyannote.audio 9.9", device="cpu") and os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
    assert made[:2] == [("pyannote/community-1", dict(token="t")), ("to", "cpu")]
    with pytest.raises(RuntimeError, match="accept its conditions"):
        D.load(dict(key="p", name="gated", options=dict(engine="pyannote")), "/models")
    assert (
        D.load(dict(key="d", name="BUT/diarizen", options=dict(engine="diarizen")), "/m")["engine"]
        == "diarizen 9.9, torch 2.9"
    )
    assert D.M["pipe"]._segmentation.batch_size == 8 and D.M["pipe"].embedding_batch_size == 8  # 32 ran out of memory
    D.load(dict(key="d", name="BUT/diarizen", options=dict(engine="diarizen", batch_size=4)), "/m")
    assert D.M["pipe"]._segmentation.batch_size == 4
    made.clear()
    info = D.load(dict(key="n", name="nvidia/x", options=dict(engine="nemotron", latency="low")), "/m")
    assert (
        info["engine"] == "nemo-toolkit 9.9 (low)" and ("streaming", 264, 264, 9, 4, 222) in made and ("eval",) in made
    )
    with pytest.raises(ValueError, match="options.latency"):
        D.load(dict(key="n", name="nvidia/x", options=dict(engine="nemotron", latency="instant")), "/m")


class _Proc:
    """A Popen stand-in: a reader answers `out` on stdout; a writer keeps what is written to its stdin."""

    def __init__(self, out=b"", code=0):
        import io

        self.stdout, self.stderr, self.code = io.BytesIO(out), io.BytesIO(b"bad input"), code
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None  # keep the bytes readable after the worker closes it

    def wait(self, timeout=None):
        return self.code

    def poll(self):
        return self.code


def test_tracks_are_the_source_sound_gated_per_voice_block_by_block(monkeypatch, tmp_path, media):
    import subprocess

    rate = 100
    pcm = np.full((3 * rate, 2), 1000, np.int16)  # 3 s of stereo at 100 Hz, so the gains are easy to read
    procs = []

    def popen(cmd, **kw):
        p = _Proc(pcm.tobytes()) if "-i" in cmd and cmd[cmd.index("-i") + 1] != "-" else _Proc()
        procs.append((cmd, p))
        return p

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, f"{rate},2\n", "")

    monkeypatch.setattr(D, "TRACK_BLOCK_S", 1.0)
    turns = [dict(start=10.5, end=11.0, speaker="S1"), dict(start=11.5, end=12.0, speaker="S2")]
    got = D.write_tracks(media, (10.0, 13.0), turns, str(tmp_path), 0.0, 0.0, popen=popen, run=run)
    assert [t["speaker"] for t in got] == ["S1", "S2"] and got[0]["path"].endswith("tape-10s-S1.flac")
    reader = procs[0][0]
    assert reader[reader.index("-ss") + 1] == "10.000" and "-ac" in reader
    s1 = np.frombuffer(procs[1][1].stdin.getvalue(), np.int16).reshape(-1, 2)
    assert len(s1) == 3 * rate and (s1[:50] == 0).all() and (s1[51:99] == 1000).all() and (s1[101:] == 0).all()


def test_tracks_fail_loudly_when_ffmpeg_does(monkeypatch, tmp_path, media):
    import subprocess

    run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "100,1\n", "")
    turns = [dict(start=0.0, end=1.0, speaker="S1")]
    bad_reader = lambda cmd, **kw: _Proc(b"", 1) if "-ss" not in cmd and cmd[-1] == "-" else _Proc()
    with pytest.raises(protocol.ParamError, match="could not read the sound"):
        D.write_tracks(media, None, turns, str(tmp_path), 0.0, 0.0, popen=bad_reader, run=run)
    bad_writer = lambda cmd, **kw: _Proc(np.zeros(100, np.int16).tobytes()) if cmd[-1] == "-" else _Proc(code=1)
    with pytest.raises(RuntimeError, match="could not write the tracks of S1"):
        D.write_tracks(media, None, turns, str(tmp_path), 0.0, 0.0, popen=bad_writer, run=run)


def test_the_clip_is_made_by_ffmpeg_and_its_failure_is_the_jobs(monkeypatch, tmp_path, media):
    import subprocess

    def ok(cmd, **kw):
        with open(cmd[-1], "wb") as f:
            f.write(b"\0" * (44 + 2 * 16000 * 2))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    dest = str(tmp_path / "c.wav")
    assert D.to_wav(media, (1.0, 3.0), dest, run=ok) == 2.0
    with pytest.raises(protocol.ParamError, match="no audio in the clip"):
        D.to_wav(
            media, None, str(tmp_path / "none.wav"), run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, b"", b"")
        )


def test_the_token_is_hf_token_else_the_one_a_login_saved(tmp_path):
    home, hf = tmp_path / "home", tmp_path / "models-hf"
    assert D.hf_token({}, str(home)) is None
    (home / ".cache" / "huggingface").mkdir(parents=True)
    (home / ".cache" / "huggingface" / "token").write_text("login\n")
    assert D.hf_token({"HF_HOME": str(hf)}, str(home)) == "login"  # the runtime moved HF_HOME; the login is still found
    hf.mkdir()
    (hf / "token").write_text("models")
    assert D.hf_token({"HF_HOME": str(hf)}, str(home)) == "models"
    assert D.hf_token({"HF_HOME": str(hf), "HF_TOKEN": "env"}, str(home)) == "env"
