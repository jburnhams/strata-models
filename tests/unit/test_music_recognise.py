"""The music-recognise runtime's planner and backends (stratamodels/runtimes/musicrecognise.py): which windows are asked first, what a
backend's answer means, and the AudD call over real HTTP to a local server that speaks AudD's answer shape. The ffmpeg path and the
whole job on a real track are in tests/integration/test_music_recognise_runtime.py."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from strata_python import oslib

from stratamodels import keys
from stratamodels.registry import Model
from stratamodels.runtimes import RunError
from stratamodels.runtimes import musicrecognise as mr

RATE = mr.SAMPLE_RATE


def tone(seconds: float, freqs=(440.0, 660.0, 880.0), amp=0.3) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return sum(amp * np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)


def noise(seconds: float, seed: int = 1, amp=0.3) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-amp, amp, int(seconds * RATE))


def test_music_blocks_tell_tones_from_noise_and_silence():
    flags = mr.music_blocks(np.concatenate([tone(1.0), noise(1.0), np.zeros(RATE)]))
    assert len(flags) == 30
    assert flags[:10].all() and not flags[10:20].any() and not flags[20:].any()


def test_windows_cover_the_track_every_hop_and_a_short_track_is_one_window():
    spans = mr.windows(60.0, 12.0, 6.0)
    assert spans[0] == (0.0, 12.0) and spans[-1] == (48.0, 60.0) and len(spans) == 9
    assert mr.windows(5.0, 12.0, 6.0) == [(0.0, 5.0)]
    assert mr.windows(0.0, 12.0, 6.0) == []


def test_coverage_is_the_share_of_music_blocks_in_each_window():
    flags = np.array([True] * 10 + [False] * 10 + [True] * 10)  # 3 s of music, 3 s not, 3 s of music
    assert mr.coverage(flags, [(0.0, 2.0), (1.0, 3.0), (2.0, 3.0)]) == [0.5, 0.5, 1.0]


def test_windows_are_prioritised_by_music_then_by_time_and_low_coverage_is_left_out():
    spans = [(0.0, 12.0), (6.0, 18.0), (12.0, 24.0), (18.0, 30.0)]
    cover = [0.5, 0.9, 0.9, 0.2]
    assert mr.prioritise(cover, spans, min_coverage=0.5) == [1, 2, 0]


def test_a_window_touching_a_named_stretch_is_skipped_and_the_next_one_is_not():
    named = [(12.0, 24.0)]
    assert mr.overlaps_named((18.0, 30.0), named)  # half a window over: still the same song, so skipped
    assert mr.overlaps_named((23.9, 35.9), named)
    assert not mr.overlaps_named((24.0, 36.0), named)  # the window past its end is asked


def test_wav_bytes_is_a_mono_16_bit_clip_at_the_sample_rate():
    import io
    import wave

    with wave.open(io.BytesIO(mr.wav_bytes(tone(0.5))), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, RATE, RATE // 2)


def test_multipart_carries_text_fields_and_the_file():
    body, ctype = mr.multipart({"api_token": "tok"}, "file", "clip.wav", b"RIFFdata")
    boundary = ctype.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and body.endswith(f"--{boundary}--\r\n".encode())
    assert b'name="api_token"\r\n\r\ntok\r\n' in body and b'filename="clip.wav"' in body and b"RIFFdata" in body


def test_audd_answers_are_read_as_match_no_match_or_refusal():
    hit = dict(status="success", result=dict(artist="A", title="T", song_link="https://x"))
    assert mr.parse_audd(hit) == dict(title="T", artist="A", url="https://x")
    assert mr.parse_audd(dict(status="success", result=None)) is None
    with pytest.raises(RunError, match="quota exceeded"):
        mr.parse_audd(dict(status="error", error=dict(error_code=901, error_message="quota exceeded")))


class _AuddStub(BaseHTTPRequestHandler):
    """A local server speaking AudD's shape: the form's api_token is recorded, the answer is the next one in `answers`."""

    answers: list = []
    seen: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _AuddStub.seen.append((self.headers["Content-Type"], body))
        status, answer = _AuddStub.answers.pop(0)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def audd_server(monkeypatch):
    _AuddStub.answers, _AuddStub.seen = [], []
    server = HTTPServer(("127.0.0.1", 0), _AuddStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AUDD_API_TOKEN", "test-token-0123456789")
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


def handle(endpoint: str, **over) -> dict:
    h = dict(
        key="audd",
        backend="audd",
        exe="ffmpeg",
        endpoint=endpoint,
        window_s=12.0,
        hop_s=6.0,
        min_coverage=0.5,
        max_queries=30,
        timeout_s=10.0,
        python=None,
    )
    h.update(over)
    return h


def test_identify_audd_sends_the_clip_with_the_token_over_http(audd_server):
    _AuddStub.answers = [(200, dict(status="success", result=dict(artist="A", title="T", song_link=None)))]
    found = mr.identify_audd(mr.wav_bytes(tone(1.0)), handle(audd_server))
    assert found == dict(title="T", artist="A", url=None)
    ctype, body = _AuddStub.seen[0]
    assert ctype.startswith("multipart/form-data") and b"test-token-0123456789" in body and b"RIFF" in body


def test_identify_audd_says_when_the_service_is_down_or_refuses(audd_server):
    _AuddStub.answers = [(500, dict(status="error"))]
    with pytest.raises(RunError, match="HTTP 500"):
        mr.identify_audd(mr.wav_bytes(tone(1.0)), handle(audd_server))


def test_identify_audd_without_a_key_names_where_to_put_it(audd_server, monkeypatch, tmp_path):
    monkeypatch.delenv("AUDD_API_TOKEN", raising=False)
    monkeypatch.setenv("STRATAMODELS_SECRETS", str(tmp_path / "none.env"))
    with pytest.raises(keys.MissingKey, match="AUDD_API_TOKEN"):
        mr.identify_audd(mr.wav_bytes(tone(1.0)), handle(audd_server))


def model(**options) -> Model:
    return Model(key="m", runtime="music-recognise", name="m", roles=("music-recognise",), vram_gb=0.0, options=options)


def test_load_refuses_an_unknown_backend_and_a_missing_shazamio_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: "/usr/bin/ffmpeg")
    with pytest.raises(RunError, match="backend must be one of"):
        mr.load(model(backend="dejavu"), str(tmp_path))
    with pytest.raises(RunError, match="setup_worker_venv.sh recognise"):
        mr.load(model(backend="shazamio", venv="recognise"), str(tmp_path))
    ok = mr.load(model(backend="audd"), str(tmp_path))  # no key needed to load: a job names the missing key itself
    assert ok["backend"] == "audd" and ok["python"] is None


def test_load_without_ffmpeg_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: None)
    with pytest.raises(RunError, match="ffmpeg is not installed"):
        mr.load(model(backend="audd"), str(tmp_path))


def test_run_refuses_a_missing_track_and_a_bad_bound(audd_server):
    with pytest.raises(RunError, match="no such track"):
        mr.run(handle(audd_server), dict(path="/no/such/track.mp3"))
    with pytest.raises(RunError, match="window_s must be from"):
        mr.run(handle(audd_server), dict(path=__file__, window_s=30))
    with pytest.raises(RunError, match="must be a number"):
        mr.run(handle(audd_server), dict(path=__file__, max_queries="many"))


def test_the_shazam_probe_reads_a_match_and_no_match():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("shazam_probe", pathlib.Path(mr.PROBE))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert probe.song({}) is None
    assert probe.song({"track": {"title": "Song", "subtitle": "Band", "url": "https://s"}}) == dict(
        title="Song", artist="Band", url="https://s"
    )


def test_listen_asks_the_music_first_and_names_each_song_once(audd_server):
    # 40 s: 10 s of noise, 20 s of a chord the stub knows, 10 s of noise. Real HTTP to the stub; the samples are synthetic.
    samples = np.concatenate([noise(10.0), tone(20.0), noise(10.0, seed=2)])
    _AuddStub.answers = [(200, dict(status="success", result=dict(artist="A", title="T", song_link=None)))] * 10
    out = mr.listen(samples, handle(audd_server), dict(path="x"))
    assert out["duration"] == pytest.approx(40.0, abs=0.01)
    assert [h["start"] for h in out["hits"]] == [
        12.0,
        24.0,
    ]  # the chord's windows, the most music first, earliest on ties
    assert out["queried"] == len(_AuddStub.seen) == 2 and out["skipped"] > 0
    assert out["music_s"] == pytest.approx(20.0, abs=0.2) and out["named_music_s"] == pytest.approx(18.0, abs=0.2)
    assert all(h["title"] == "T" and h["backend"] == "audd" for h in out["hits"])


def test_listen_stops_at_the_query_budget(audd_server):
    samples = tone(30.0)
    _AuddStub.answers = [(200, dict(status="success", result=None))] * 3
    out = mr.listen(samples, handle(audd_server), dict(path="x", max_queries=3))
    assert out["queried"] == 3 and out["hits"] == []


def test_listen_checks_its_bounds_before_asking(audd_server):
    with pytest.raises(RunError, match="max_queries must be from"):
        mr.listen(tone(5.0), handle(audd_server), dict(max_queries=0))
    with pytest.raises(RunError, match="min_coverage must be from"):
        mr.settings(handle(audd_server), dict(min_coverage=1.5))


def test_a_track_with_no_music_asks_nothing(audd_server):
    out = mr.listen(noise(30.0), handle(audd_server), dict())
    assert out["queried"] == 0 and out["music_s"] == 0.0 and out["hits"] == []


def test_shazamio_failures_are_said_not_taken_for_silence(tmp_path):
    # the probe imports shazamio, which the unit suite does not install: its failure is a real subprocess failure, named
    h = handle("", backend="shazamio", python=sys.executable, timeout_s=60.0)
    with pytest.raises(RunError, match="shazamio failed"):
        mr.identify_shazamio(mr.wav_bytes(tone(1.0)), h, str(tmp_path))


def test_load_finds_the_shazamio_venv_python(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: "/usr/bin/ffmpeg")
    python = oslib.venv_python(str(tmp_path / "venvs" / "recognise"))
    os.makedirs(os.path.dirname(python))
    open(python, "w").close()
    ok = mr.load(model(backend="shazamio", venv="recognise"), str(tmp_path))
    assert ok["python"] == python


def test_the_probe_script_says_how_it_is_run(tmp_path):
    out = subprocess.run([sys.executable, mr.PROBE], capture_output=True, text=True, check=False)
    assert out.returncode == 2 and "usage: shazam_probe.py CLIP.wav" in out.stderr


def test_binary_takes_the_option_path_else_the_ffmpeg_on_the_path(tmp_path, monkeypatch):
    exe = tmp_path / "ffmpeg-custom"
    exe.write_text("")
    assert mr.binary(str(exe)) == str(exe)
    assert mr.binary("no-such-command-xyz") is None
    monkeypatch.setattr(mr.shutil, "which", lambda name: f"/opt/{name}")
    assert mr.binary() == "/opt/ffmpeg"


def test_run_names_a_missing_music_stem_before_decoding(audd_server):
    with pytest.raises(RunError, match="no such music stem"):
        mr.run(handle(audd_server), dict(path=__file__, music="/no/such/stem.flac"))


def test_a_file_the_decoder_cannot_read_fails_with_its_reason(audd_server, tmp_path):
    # a real subprocess that exits non-zero, standing in for an ffmpeg that cannot read the file
    not_audio = tmp_path / "not-audio.txt"
    not_audio.write_text("this is not sound")
    h = handle(audd_server, exe=sys.executable)
    with pytest.raises(RunError, match="could not read the sound"):
        mr.run(h, dict(path=str(not_audio)))


def test_an_empty_track_has_no_music_blocks():
    assert mr.music_blocks(np.zeros(10)).size == 0


def test_an_audd_endpoint_that_is_down_is_said_not_taken_for_silence(monkeypatch):
    monkeypatch.setenv("AUDD_API_TOKEN", "test-token-0123456789")
    closed = HTTPServer(("127.0.0.1", 0), _AuddStub)
    port = closed.server_port
    closed.server_close()
    with pytest.raises(RunError, match="could not be reached"):
        mr.identify_audd(mr.wav_bytes(tone(1.0)), handle(f"http://127.0.0.1:{port}/", timeout_s=2.0))
