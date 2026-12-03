"""Unit tests for audio stem separation metrics in stratamodels.evals.metrics."""

import numpy as np

from stratamodels.evals import metrics as M


def test_si_sdr_and_speech_leak():
    t = np.arange(4800, dtype=np.float32) / 48000.0
    speech = 0.3 * np.sin(2 * np.pi * 300 * t).astype(np.float32)
    sfx = 0.2 * np.sin(2 * np.pi * 700 * t).astype(np.float32)

    # Perfect recovery (even scaled by 2x, since SI-SDR is scale-invariant)
    assert M._si_sdr(speech * 2.0, speech) > 50.0
    # Silent prediction floors cleanly at SEP_SILENCE_FLOOR_DB
    assert M._si_sdr(np.zeros_like(speech), speech) == M.SEP_SILENCE_FLOOR_DB
    # Silent reference or empty input returns None
    assert M._si_sdr(speech, np.zeros_like(speech)) is None
    assert M._si_sdr(np.array([], np.float32), speech) is None

    # Orthogonal SFX has negligible speech leakage; leaking full speech scores ~0 dB
    assert M._speech_leak_db(sfx, speech) < -40.0
    assert abs(M._speech_leak_db(sfx + speech, speech) - 0.0) < 0.1
    assert M._speech_leak_db(sfx, np.zeros_like(speech)) is None
    assert M._speech_leak_db(np.array([], np.float32), speech) is None


def test_decode_sep_wav_and_error_paths(monkeypatch):
    import subprocess

    samples = np.array([0.2, -0.4], dtype=np.float32)
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=samples.tobytes(), stderr=b"")
    )
    assert np.allclose(M._decode_sep_wav("x.flac"), samples)
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"err")
    )
    assert M._decode_sep_wav("x.flac") is None
    assert M._sep_rtf({}, {}, "err") is None
    assert M._sep_rtf({}, {"seconds": 1.0, "duration": 0.0}, None) is None
    assert M.sep_scores({}, {}, None) is None


def test_sep_scores_and_registered_metrics(tmp_path, monkeypatch):
    t = np.arange(4800, dtype=np.float32) / 48000.0
    speech = 0.3 * np.sin(2 * np.pi * 300 * t).astype(np.float32)
    music = 0.2 * np.sin(2 * np.pi * 500 * t).astype(np.float32)
    sfx = 0.1 * np.sin(2 * np.pi * 900 * t).astype(np.float32)
    mix = (speech + music + sfx).astype(np.float32)
    residual = np.zeros_like(mix)

    arrays = {}
    for name, arr in [
        ("mix", mix),
        ("ref_speech", speech),
        ("ref_music", music),
        ("ref_sfx", sfx),
        ("est_speech", speech),
        ("est_music", music),
        ("est_sfx", sfx),
        ("est_res", residual),
    ]:
        p = tmp_path / f"{name}.flac"
        p.write_bytes(b"x")
        arrays[str(p)] = arr

    M._sep_scores_cached.cache_clear()
    monkeypatch.setattr(M, "_decode_sep_wav", lambda path, rate=M.SEP_RATE: arrays.get(path))

    item = {
        "input": {"path": str(tmp_path / "mix.flac")},
        "reference": {
            "speech": str(tmp_path / "ref_speech.flac"),
            "music": str(tmp_path / "ref_music.flac"),
            "sfx": str(tmp_path / "ref_sfx.flac"),
            "active": ["speech", "music", "sfx"],
        },
    }
    output = {
        "stems": {
            "speech": str(tmp_path / "est_speech.flac"),
            "music": str(tmp_path / "est_music.flac"),
            "sfx": str(tmp_path / "est_sfx.flac"),
            "residual": str(tmp_path / "est_res.flac"),
        },
        "seconds": 3.0,
        "duration": 12.0,
    }

    for key in ("mean_si_sdr", "speech_si_sdr", "music_si_sdr", "sfx_si_sdr"):
        assert M.METRICS[key].score(item, output, None) > 50.0
    assert M.METRICS["speech_leak_sfx"].score(item, output, None) < -40.0
    assert M.METRICS["speech_leak_music"].score(item, output, None) < -40.0
    assert M.METRICS["recon_snr"].score(item, output, None) > 100.0
    assert M.METRICS["sep_rtf"].score(item, output, None) == 0.25
    assert M.METRICS["mean_si_sdr"].score(item, output, "failed") is None
