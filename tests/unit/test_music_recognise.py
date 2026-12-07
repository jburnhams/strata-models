"""The music-recognise runtime's planner and backends (stratamodels/runtimes/musicrecognise.py): which windows are asked first, what a
backend's answer means, and the AudD call over real HTTP to a local server that speaks AudD's answer shape. The ffmpeg path and the
whole job on a real track are in tests/integration/test_music_recognise_runtime.py."""

import os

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


# The unit suite makes no network calls: no test here sends a clip. The endpoint is never reached, and the HTTP cases
# (AudD's answers, a refusal, a down service, the planner over real HTTP) are in tests/integration/test_music_recognise_runtime.py.
NO_SERVER = "http://127.0.0.1:9/"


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


def test_identify_audd_without_a_key_names_where_to_put_it(monkeypatch, tmp_path):
    monkeypatch.delenv("AUDD_API_TOKEN", raising=False)
    monkeypatch.setenv("STRATAMODELS_SECRETS", str(tmp_path / "none.env"))
    with pytest.raises(keys.MissingKey, match="AUDD_API_TOKEN"):
        mr.identify_audd(mr.wav_bytes(tone(1.0)), handle(NO_SERVER))


def model(**options) -> Model:
    return Model(key="m", runtime="music-recognise", name="m", roles=("music-recognise",), vram_gb=0.0, options=options)


def test_load_refuses_an_unknown_backend_and_a_missing_shazamio_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: "/usr/bin/ffmpeg")
    with pytest.raises(RunError, match="backend must be one of"):
        mr.load(model(backend="dejavu"), str(tmp_path))
    with pytest.raises(RunError, match="not set up at .*recognise"):
        mr.load(model(backend="shazamio", venv="recognise"), str(tmp_path))
    ok = mr.load(model(backend="audd"), str(tmp_path))  # no key needed to load: a job names the missing key itself
    assert ok["backend"] == "audd" and ok["python"] is None


@pytest.mark.parametrize("bad", [-1, float("inf"), float("nan")])
def test_load_refuses_a_negative_or_non_finite_pause(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(mr, "binary", lambda option=None: "/usr/bin/ffmpeg")
    with pytest.raises(RunError, match="pause_s must be"):
        mr.load(model(backend="audd", pause_s=bad), str(tmp_path))


def test_load_without_ffmpeg_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: None)
    with pytest.raises(RunError, match="ffmpeg is not installed"):
        mr.load(model(backend="audd"), str(tmp_path))


def test_run_refuses_a_missing_track_and_a_bad_bound():
    with pytest.raises(RunError, match="no such track"):
        mr.run(handle(NO_SERVER), dict(path="/no/such/track.mp3"))
    with pytest.raises(RunError, match="window_s must be from"):
        mr.run(handle(NO_SERVER), dict(path=__file__, window_s=30))
    with pytest.raises(RunError, match="must be a number"):
        mr.run(handle(NO_SERVER), dict(path=__file__, max_queries="many"))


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


def test_listen_checks_its_bounds_before_asking():
    with pytest.raises(RunError, match="max_queries must be from"):
        mr.listen(tone(5.0), handle(NO_SERVER), dict(max_queries=0))
    with pytest.raises(RunError, match="min_coverage must be from"):
        mr.settings(handle(NO_SERVER), dict(min_coverage=1.5))


def test_a_track_with_no_music_asks_nothing():
    out = mr.listen(noise(30.0), handle(NO_SERVER), dict())
    assert out["queried"] == 0 and out["music_s"] == 0.0 and out["hits"] == []


def test_load_finds_the_shazamio_venv_python(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "binary", lambda option=None: "/usr/bin/ffmpeg")

    def venv(name: str) -> str:
        python = oslib.venv_python(str(tmp_path / "venvs" / name))
        os.makedirs(os.path.dirname(python), exist_ok=True)
        open(python, "w").close()
        return python

    recognise, other, explicit = venv("recognise"), venv("other"), venv("explicit")
    assert mr.load(model(backend="shazamio"), str(tmp_path))["python"] == recognise  # no venv named: the default
    assert mr.load(model(backend="shazamio", worker="other"), str(tmp_path))["python"] == other  # a worker folder
    assert mr.load(model(backend="shazamio", venv="explicit"), str(tmp_path))["python"] == explicit  # venv wins


def test_binary_takes_the_option_path_else_the_ffmpeg_on_the_path(tmp_path, monkeypatch):
    exe = tmp_path / "ffmpeg-custom"
    exe.write_text("")
    assert mr.binary(str(exe)) == str(exe)
    assert mr.binary("no-such-command-xyz") is None
    monkeypatch.setattr(mr.shutil, "which", lambda name: f"/opt/{name}")
    assert mr.binary() == "/opt/ffmpeg"


def test_run_names_a_missing_music_stem_before_decoding():
    with pytest.raises(RunError, match="no such music stem"):
        mr.run(handle(NO_SERVER), dict(path=__file__, music="/no/such/stem.flac"))


def test_an_empty_track_has_no_music_blocks():
    assert mr.music_blocks(np.zeros(10)).size == 0


def test_the_query_budget_is_capped_at_thirty_and_unload_has_nothing_to_free():
    with pytest.raises(RunError, match="max_queries must be from"):
        mr.settings(handle(NO_SERVER), dict(max_queries=31))
    assert mr.settings(handle(NO_SERVER), dict(max_queries=30))["max_queries"] == 30
    assert mr.unload(handle(NO_SERVER)) is None


def test_the_recognition_services_are_catalogued_as_leaving_the_machine():
    from stratamodels import routing

    cat = routing.Catalogue.load()
    for name in ("audd", "shazamio"):
        backend = cat.backends[name]
        assert backend.kind == "api" and backend.leaves, name  # a private job never goes to them


def knows_the_chord(clip: bytes, handle: dict, tmp: str) -> dict | None:
    """A stand-in for the recognition service (an external, so a fake here): it names only a clip that is the chord."""
    import io
    import wave

    with wave.open(io.BytesIO(clip), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / RATE)
    tone_bins = sum(spectrum[np.argmin(np.abs(freqs - f))] for f in (440.0, 660.0, 880.0))
    return dict(title="The Chord", artist="Made Up Band", url=None) if tone_bins > 0.5 * spectrum.sum() else None


def test_listen_asks_the_music_first_and_names_each_song_once():
    # 40 s: 10 s of noise, 20 s of the chord, 10 s of noise
    samples = np.concatenate([noise(10.0), tone(20.0), noise(10.0, seed=2)])
    out = mr.listen(samples, handle(NO_SERVER), dict(path="x"), recognise=knows_the_chord)
    assert out["duration"] == pytest.approx(40.0, abs=0.01)
    # the chord runs 10-30 s; only the window 12-24 s is all chord, so it is the one the stand-in names
    assert [h["start"] for h in out["hits"]] == [12.0]
    assert out["queried"] < out["windows"] and out["skipped"] > 0
    assert out["music_s"] == pytest.approx(20.0, abs=0.2) and out["named_music_s"] == pytest.approx(12.0, abs=0.2)
    assert all(h["title"] == "The Chord" and h["backend"] == "audd" for h in out["hits"])


def test_listen_stops_at_the_query_budget():
    calls: list[int] = []

    def never_matches(clip, handle, tmp):
        calls.append(1)
        return None

    out = mr.listen(tone(30.0), handle(NO_SERVER), dict(path="x", max_queries=3), recognise=never_matches)
    assert out["queried"] == 3 and len(calls) == 3 and out["hits"] == []


def test_listen_pauses_between_clips_only(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(mr.time, "sleep", waits.append)
    mr.listen(tone(30.0), handle(NO_SERVER, pause_s=15.0), dict(path="x", max_queries=3), recognise=lambda *a: None)
    assert waits == [15.0, 15.0]  # none before the first clip or after the last


def test_a_supplied_recogniser_is_used_even_when_it_is_falsy():
    class FalsyRecogniser:
        def __bool__(self) -> bool:
            return False

        def __call__(self, clip, handle, tmp):
            return dict(title="Stand-in", artist="", url=None)

    out = mr.listen(tone(20.0), handle(NO_SERVER), dict(path="x"), recognise=FalsyRecogniser())
    assert out["hits"] and all(h["title"] == "Stand-in" for h in out["hits"])
