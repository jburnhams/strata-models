"""The diarize worker with the real ffmpeg: the clip every engine is given (16 kHz mono), and one track per voice from the source's own sound
(its rate and channels, the clip's length, silent outside the voice's padded turns). The engine is stood in for (the models live in their
own venvs; tests/gpu runs them); the whole job runs, so the WAV the engine reads is the real one."""

import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import diarize as D  # noqa: E402
from protocol import ParamError  # noqa: E402


@pytest.fixture
def video(tmp_path):
    """Ten seconds of a 48 kHz stereo tone (left 300 Hz, right 500 Hz) in an MP4 with a picture, like a digitised tape."""
    path = str(tmp_path / "tape.mp4")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=gray:s=64x48:r=25:d=10",
            "-f", "lavfi", "-i", "sine=f=300:r=48000:d=10",
            "-f", "lavfi", "-i", "sine=f=500:r=48000:d=10",
            "-filter_complex", "[1:a][2:a]join=inputs=2:channel_layout=stereo[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-c:a", "flac", "-strict", "-2", "-shortest", path,
        ],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture
def engine(monkeypatch):
    seen = {}

    def fake(wav, hints):
        a, rate = sf.read(wav)
        seen.update(rate=rate, shape=a.shape, seconds=len(a) / rate)
        return [(0.5, 2.0, "x"), (3.0, 4.0, "y"), (5.0, 6.0, "x")]

    D.M.clear()
    D.M.update(key="m", engine="pyannote", opts={}, device="cpu", version="fake")
    monkeypatch.setitem(D.RUN, "pyannote", fake)
    return seen


def test_the_engine_gets_the_clip_as_16k_mono_and_tracks_keep_the_source_sound(video, engine, tmp_path):
    r = D.run(dict(path=video, clip=[2.0, 9.0], tracks=True, out_dir=str(tmp_path / "out")))
    assert engine["rate"] == 16000 and len(engine["shape"]) == 1 and engine["seconds"] == pytest.approx(7.0, abs=0.05)
    assert [(t["start"], t["end"], t["speaker"]) for t in r["turns"]] == [
        (2.5, 4.0, "S1"),
        (5.0, 6.0, "S2"),
        (7.0, 8.0, "S1"),
    ]
    assert [t["speaker"] for t in r["tracks"]] == ["S1", "S2"]
    s1, rate = sf.read(r["tracks"][0]["path"])
    assert rate == 48000 and s1.shape[1] == 2 and len(s1) / rate == pytest.approx(7.0, abs=0.05)

    def level(a, t0, t1):  # seconds in the clip
        return float(np.sqrt((a[int(t0 * rate) : int(t1 * rate)] ** 2).mean()))

    assert (
        level(s1, 1.0, 1.9) > 0.05 and level(s1, 5.2, 5.8) > 0.05
    )  # S1's turns (2.5-4 and 7-8 in the file) are heard (lavfi sine: amplitude 1/8, RMS 0.088)
    assert level(s1, 0.0, 0.3) == 0 and level(s1, 2.3, 4.7) == 0  # and nothing else, past the pad and fade
    assert level(s1[:, 1:], 1.0, 1.9) > 0.05  # both channels kept
    s2, _ = sf.read(r["tracks"][1]["path"])
    assert level(s2, 3.1, 3.9) > 0.05 and level(s2, 1.0, 1.9) == 0
    assert os.path.basename(r["tracks"][0]["path"]) == "tape-2s-S1.flac"


def test_a_file_without_sound_is_the_jobs_fault(tmp_path, engine):
    silent = str(tmp_path / "pic.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x48:r=25:d=2",
            "-c:v",
            "libx264",
            silent,
        ],
        check=True,
    )
    with pytest.raises(ParamError, match="could not read the sound"):
        D.run(dict(path=silent))
    with pytest.raises(ParamError, match="no audio stream"):
        D.write_tracks(silent, None, [dict(start=0, end=1, speaker="S1")], str(tmp_path), 0.1, 0.02)


def test_a_second_job_on_the_same_file_keeps_the_first_jobs_tracks(video, engine, tmp_path):
    out = str(tmp_path / "out")
    first = D.run(dict(path=video, clip=[2.0, 9.0], tracks=True, out_dir=out))["tracks"][0]["path"]
    before = os.path.getmtime(first), os.path.getsize(first)
    second = D.run(dict(path=video, clip=[2.0, 9.0], tracks=True, out_dir=out, pad_s=0.5))["tracks"][0]["path"]
    assert second != first and (os.path.getmtime(first), os.path.getsize(first)) == before


def test_the_first_audio_stream_is_heard_even_when_a_later_one_is_wider(tmp_path, engine):
    """A stereo 300 Hz track first, then a 5.1 silent one, neither marked default: ffmpeg left alone takes the 5.1."""
    path = str(tmp_path / "two.mkv")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=f=300:r=48000:d=4",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=5.1:d=4",
            "-filter_complex", "[0:a]pan=stereo|c0=c0|c1=c0[s]",
            "-map", "[s]", "-map", "1:a", "-t", "4", "-c:a", "flac",
            "-disposition:a:0", "0", "-disposition:a:1", "0", path,
        ],
        check=True,
    )  # fmt: skip
    r = D.run(dict(path=path, tracks=True, out_dir=str(tmp_path / "out")))
    assert engine["rate"] == 16000 and engine["seconds"] == pytest.approx(4.0, abs=0.05)
    a, rate = sf.read(r["tracks"][0]["path"])
    assert a.shape[1] == 2 and float(np.sqrt((a[int(0.6 * rate) : int(1.9 * rate)] ** 2).mean())) > 0.05
