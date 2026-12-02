"""Unit tests for overlapping speech separation (PIT) metrics in stratamodels.evals.metrics."""

import numpy as np

from stratamodels.evals import metrics as M


def test_pit_metrics_handle_swapped_order_and_passthrough(tmp_path, monkeypatch):
    t = np.arange(3200, dtype=np.float32) / 16000.0
    s0 = 0.3 * np.sin(2 * np.pi * 250 * t).astype(np.float32)
    s1 = 0.3 * np.sin(2 * np.pi * 650 * t).astype(np.float32)
    mix = (s0 + s1).astype(np.float32)

    arrays = {}
    for name, arr in [("mix", mix), ("r0", s0), ("r1", s1), ("e0", s1), ("e1", s0)]:
        p = tmp_path / f"{name}.flac"
        p.write_bytes(b"x")
        arrays[str(p)] = arr

    M._ss_scores_cached.cache_clear()
    monkeypatch.setattr(M, "_decode_sep_wav", lambda path, rate=M.SS_RATE: arrays.get(path))

    item = {
        "input": {"path": str(tmp_path / "mix.flac")},
        "reference": {"sources": [str(tmp_path / "r0.flac"), str(tmp_path / "r1.flac")]},
    }
    # Swapped output order (e0=s1, e1=s0) must still score >50 dB via PIT
    swapped = {"sources": [str(tmp_path / "e0.flac"), str(tmp_path / "e1.flac")], "seconds": 0.5, "duration": 2.0}
    assert M.METRICS["pit_si_sdr"].score(item, swapped, None) > 50.0
    assert M.METRICS["min_si_sdr"].score(item, swapped, None) > 50.0
    assert M.METRICS["pit_si_sdri"].score(item, swapped, None) > 50.0
    assert M.METRICS["crosstalk_db"].score(item, swapped, None) < -40.0
    assert M.METRICS["ss_rtf"].score(item, swapped, None) == 0.25

    # Passthrough baseline (both tracks = mix) must score ~0 dB SI-SDRi and ~0 dB crosstalk
    pass_out = {"sources": [str(tmp_path / "mix.flac"), str(tmp_path / "mix.flac")], "seconds": 0.1, "duration": 2.0}
    assert abs(M.METRICS["pit_si_sdri"].score(item, pass_out, None)) < 1e-3
    assert abs(M.METRICS["crosstalk_db"].score(item, pass_out, None)) < 0.1
    assert M.METRICS["pit_si_sdr"].score(item, pass_out, "err") is None
    # Non-swapped order + malformed item paths
    aligned = {"sources": [str(tmp_path / "e1.flac"), str(tmp_path / "e0.flac")], "seconds": 0.5, "duration": 2.0}
    assert M.METRICS["pit_si_sdr"].score(item, aligned, None) > 50.0
    assert M.ss_scores({}, {}, None) is None
