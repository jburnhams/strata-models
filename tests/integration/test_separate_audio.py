"""Integration tests for workers/separate_audio.py with real ffmpeg and soundfile (engine mocked)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import separate_audio as SA  # noqa: E402
from protocol import ParamError  # noqa: E402


@pytest.fixture
def audio_file(tmp_path):
    """Four seconds of 48 kHz mono tone saved as FLAC."""
    path = str(tmp_path / "scene.flac")
    t = np.arange(4 * 48000, dtype=np.float32) / 48000.0
    sig = (0.25 * np.sin(2 * np.pi * 300 * t) + 0.15 * np.sin(2 * np.pi * 700 * t)).astype(np.float32)
    sf.write(path, sig, 48000, subtype="PCM_24", format="FLAC")
    return path


def test_real_ffmpeg_decode_and_lossless_stem_reconstruction(audio_file, tmp_path, monkeypatch):
    def fake_engine(mix):
        return dict(
            speech=(mix * 0.5).astype(np.float32),
            music=(mix * 0.3).astype(np.float32),
            sfx=(mix * 0.15).astype(np.float32),
        )

    SA.M.clear()
    SA.M.update(key="tiger-dnr", engine="tiger", opts={}, device="cpu", version="fake")
    monkeypatch.setitem(SA.RUN, "tiger", fake_engine)

    out_dir = str(tmp_path / "stems")
    r1 = SA.run({"path": audio_file, "clip": [0.5, 2.5], "out_dir": out_dir})
    r2 = SA.run({"path": audio_file, "clip": [0.5, 2.5], "out_dir": out_dir})
    # Each job writes into its own folder so concurrent/repeated runs never overwrite each other
    assert os.path.dirname(r1["stems"]["speech"]) != os.path.dirname(r2["stems"]["speech"])

    assert r1["duration"] == pytest.approx(2.0, abs=0.01)
    assert set(r1["stems"]) == {"speech", "music", "sfx", "residual"}

    mix = SA.decode_mono(audio_file, clip=(0.5, 2.5), rate=48000)
    rebuilt = sum(sf.read(r1["stems"][k], dtype="float32")[0] for k in ("speech", "music", "sfx", "residual"))
    assert len(rebuilt) == len(mix)
    assert np.max(np.abs(mix - rebuilt)) < 1e-4


def test_file_without_audio_raises_param_error(tmp_path, monkeypatch):
    silent = str(tmp_path / "silent.mp4")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=10:d=1", silent],
        check=True,
    )
    SA.M.clear()
    SA.M.update(key="tiger-dnr", engine="tiger", opts={}, device="cpu", version="fake")
    with pytest.raises(ParamError, match="ffmpeg could not decode"):
        SA.run({"path": silent, "out_dir": str(tmp_path / "out")})
