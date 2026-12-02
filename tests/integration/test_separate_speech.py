"""Integration tests for workers/separate_speech.py with real ffmpeg and soundfile (engine mocked)."""

import os
import sys

import numpy as np
import pytest
import soundfile as sf

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import separate_speech as SS  # noqa: E402


def test_real_ffmpeg_decode_and_per_job_output_folders(tmp_path, monkeypatch):
    path = str(tmp_path / "overlap.flac")
    t = np.arange(2 * 16000, dtype=np.float32) / 16000.0
    sig = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    sf.write(path, sig, 16000, subtype="PCM_24", format="FLAC")

    SS.M.clear()
    SS.M.update(key="speech-passthrough", engine="passthrough", opts={}, device="cpu", version="fake")
    out_dir = str(tmp_path / "out")
    r1 = SS.run({"path": path, "clip": [0.25, 1.25], "out_dir": out_dir})
    r2 = SS.run({"path": path, "clip": [0.25, 1.25], "out_dir": out_dir})
    assert os.path.dirname(r1["sources"][0]) != os.path.dirname(r2["sources"][0])
    assert r1["duration"] == pytest.approx(1.0, abs=0.01)
    y0, sr = sf.read(r1["sources"][0], dtype="float32")
    assert sr == 16000 and len(y0) == pytest.approx(16000, abs=20)
