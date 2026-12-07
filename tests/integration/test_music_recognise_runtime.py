"""The music-recognise runtime on a real track: ffmpeg decodes a WAV made here (45 s of noise, a 30 s chord, 20 s of noise... cut to fit),
the planner finds the chord and the AudD backend is asked over real HTTP at a local server that answers by ear: a match only for the chord,
the way a recogniser that knows one song would. ffmpeg is installed in CI for this (apt, brew and choco in integration.yml)."""

import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from stratamodels.runtimes import musicrecognise as mr

RATE = mr.SAMPLE_RATE
CHORD = (440.0, 660.0, 880.0)
MUSIC = (20.0, 50.0)  # seconds in the track where the chord plays


def track_samples() -> np.ndarray:
    t = np.arange(int(60 * RATE)) / RATE
    rng = np.random.default_rng(7)
    out = rng.uniform(-0.3, 0.3, t.size)  # speech stand-in: white noise, no tone
    inside = (t >= MUSIC[0]) & (t < MUSIC[1])
    out[inside] = sum(0.3 * np.sin(2 * np.pi * f * t[inside]) for f in CHORD) / len(CHORD)
    return out


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    path = tmp_path_factory.mktemp("recognise") / "tape-soundtrack.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(track_samples(), -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def clip_knows_the_chord(clip: bytes) -> bool:
    with wave.open(io.BytesIO(clip), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / RATE)
    tone = sum(spectrum[np.argmin(np.abs(freqs - f))] for f in CHORD)
    return tone > 0.5 * spectrum.sum()  # the chord's bins hold most of the clip's energy


class Recogniser(BaseHTTPRequestHandler):
    asked = 0

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Recogniser.bodies.append(body)
        start = body.index(b"RIFF")
        clip = body[start : body.rindex(b"\r\n--")]
        Recogniser.asked += 1
        answer = (
            dict(status="success", result=dict(artist="Made Up Band", title="The Chord", song_link=None))
            if clip_knows_the_chord(clip)
            else dict(status="success", result=None)
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, *args):
        pass


def audd_handle(endpoint: str) -> dict:
    return dict(
        key="audd",
        backend="audd",
        exe=mr.binary() or "ffmpeg",
        endpoint=endpoint,
        window_s=12.0,
        hop_s=6.0,
        min_coverage=0.5,
        max_queries=30,
        timeout_s=20.0,
        python=None,
    )


@pytest.fixture
def recogniser(monkeypatch):
    Recogniser.asked = 0
    Recogniser.bodies = []
    server = HTTPServer(("127.0.0.1", 0), Recogniser)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AUDD_API_TOKEN", "test-token-0123456789")
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


def test_the_chord_is_found_by_asking_the_music_first(track, recogniser):
    handle = audd_handle(recogniser)
    out = mr.run(handle, dict(path=track))
    assert out["duration"] == pytest.approx(60.0, abs=0.05)
    assert out["hits"], out
    for hit in out["hits"]:
        assert hit["title"] == "The Chord" and hit["artist"] == "Made Up Band" and hit["backend"] == "audd"
        assert hit["start"] >= MUSIC[0] - 6 and hit["end"] <= MUSIC[1] + 6  # only the chord's stretch is named
    named = sum(h["end"] - h["start"] for h in out["hits"])
    assert named >= 20.0
    assert out["queried"] == Recogniser.asked and out["queried"] <= 30
    assert out["queried"] < out["windows"]  # the windows over the speech were not all asked
    assert out["music_s"] == pytest.approx(MUSIC[1] - MUSIC[0], abs=1.0)


def test_a_separate_music_stem_is_what_is_listened_to(track, recogniser, tmp_path):
    music = tmp_path / "music-stem.wav"
    with wave.open(str(music), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(track_samples() * 0.0, -1, 1) * 32767).astype("<i2").tobytes())  # a silent stem
    handle = audd_handle(recogniser)
    out = mr.run(handle, dict(path=track, music=str(music)))
    assert out["hits"] == [] and out["music_s"] == 0.0 and out["queried"] == 0


# Subprocess and loopback-network cases live here, not in the unit suite (its rule: no external processes or network).


def test_a_file_the_decoder_cannot_read_fails_with_its_reason(recogniser, tmp_path):
    # a real subprocess that exits non-zero, standing in for an ffmpeg that cannot read the file
    import sys

    not_audio = tmp_path / "not-audio.txt"
    not_audio.write_text("this is not sound")
    h = audd_handle(recogniser)
    h["exe"] = sys.executable
    with pytest.raises(mr.RunError, match="could not read the sound"):
        mr.run(h, dict(path=str(not_audio)))


def test_shazamio_failures_are_said_not_taken_for_silence(tmp_path, monkeypatch):
    # a stand-in probe that fails, so the result does not depend on whether the shazamio package is installed
    import sys

    failing = tmp_path / "failing_probe.py"
    failing.write_text("import sys\nprint('boom', file=sys.stderr)\nsys.exit(1)\n")
    monkeypatch.setattr(mr, "PROBE", str(failing))
    h = audd_handle("")
    h.update(backend="shazamio", python=sys.executable)
    with pytest.raises(mr.RunError, match="shazamio failed: boom"):
        mr.identify_shazamio(mr.wav_bytes(np.zeros(RATE)), h, str(tmp_path))


def test_the_probe_script_says_how_it_is_run():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, mr.PROBE], capture_output=True, text=True, check=False)
    assert out.returncode == 2 and "usage: shazam_probe.py CLIP.wav" in out.stderr


def test_an_audd_endpoint_that_is_down_is_said_not_taken_for_silence(monkeypatch):
    from http.server import HTTPServer

    monkeypatch.setenv("AUDD_API_TOKEN", "test-token-0123456789")
    closed = HTTPServer(("127.0.0.1", 0), Recogniser)
    port = closed.server_port
    closed.server_close()
    with pytest.raises(mr.RunError, match="could not be reached"):
        mr.identify_audd(mr.wav_bytes(np.zeros(RATE)), audd_handle(f"http://127.0.0.1:{port}/") | dict(timeout_s=2.0))


class Refuser(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "error"}')

    def log_message(self, *args):
        pass


def serve(handler, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("AUDD_API_TOKEN", "test-token-0123456789")
    return server


def test_identify_audd_sends_the_token_and_the_clip_and_reads_the_match(recogniser):
    chord_clip = track_samples()[25 * RATE : 26 * RATE]  # a second inside the chord
    found = mr.identify_audd(mr.wav_bytes(chord_clip), audd_handle(recogniser))
    assert found == dict(title="The Chord", artist="Made Up Band", url=None)
    assert b"test-token-0123456789" in Recogniser.bodies[-1] and b"RIFF" in Recogniser.bodies[-1]


def test_identify_audd_says_when_the_service_refuses(monkeypatch):
    server = serve(Refuser, monkeypatch)
    try:
        with pytest.raises(mr.RunError, match="HTTP 500"):
            mr.identify_audd(mr.wav_bytes(np.zeros(RATE)), audd_handle(f"http://127.0.0.1:{server.server_port}/"))
    finally:
        server.shutdown()
        server.server_close()


def test_the_query_budget_stops_the_planner_over_real_http(track, recogniser):
    out = mr.run(audd_handle(recogniser) | dict(max_queries=1), dict(path=track))
    assert (
        out["queried"] == 1 and Recogniser.asked == 1 and len(out["hits"]) == 1
    )  # the first, most-music window names the chord
