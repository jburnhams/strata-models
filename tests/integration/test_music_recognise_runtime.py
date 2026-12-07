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
