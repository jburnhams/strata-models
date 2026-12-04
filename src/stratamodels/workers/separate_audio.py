"""Split a soundtrack into speech, music, sound effects (sfx) and a lossless residual stem (role `separate-audio`).

Asked for 2026-12-02 for strata-reels and strata-360: isolate music, SFX/ambience and speech before diarizing/identifying speakers so the
final edit can recombine components at arbitrary levels (and reconstruct the original mix cleanly via `speech + music + sfx + residual`).

Four engines across isolated venvs (scripts/setup_worker_venv.sh separate-tiger | separate-bandit | separate-demucs | clearvoice):
  tiger        TIGER-DnR (JusperLee/TIGER-DnR, ICLR 2025, Apache-2.0, 44.1 kHz, 4M params): proven in strata-360 (audio/background.py);
               three sub-models (dialog, effect, music) in one 17 MB checkpoint. Baseline.
  bandit       BandIt v2 (kwatcharasupat/bandit-v2, MIT, 48 kHz, Zenodo 12701995 DnR v3 checkpoints: multi / eng): generalized bandsplit
               network built specifically for 3-stem cinematic audio source separation (speech, music, effects).
  demucs-dfn3  2-stage cascade: Demucs htdemucs_ft (44.1 kHz) pulls out music (drums + bass + other), then DeepFilterNet3 (48 kHz) pulls
               speech out of (mix - music), leaving the remainder as sfx.
  mossformer2  2-stem denoiser baseline (ClearerVoice MossFormer2_SE_48K in the existing `clearvoice` venv): speech = denoised,
               sfx = mix - speech, music = silence. Measures what true 3-stem CASS buys over a speech denoiser.

Every engine takes the first audio stream (`-map 0:a:0 -vn`) decoded to 48 kHz mono float32 and writes 24-bit lossless 48 kHz mono FLACs
so `speech + music + sfx + residual == mix` sample-for-sample.

params:
  path     any file ffmpeg reads (first audio stream)
  clip     optional [start, end] seconds (default the whole file)
  stems    optional subset of ["speech", "music", "sfx", "residual"] (default all four)
  out_dir  set by the runtime (<data>/generated/<date>/); stems go in a per-job folder inside it
Answer: {stems: {speech?, music?, sfx?, residual?}, levels_db: {mix, speech, music, sfx, residual}, duration, sample_rate, clip, engine,
device, seconds, model}."""

import math
import os
import re
import subprocess
import sys
import tempfile
import time
import types

from protocol import ParamError, serve

OUT_RATE = 48000
TIGER_RATE = 44100
TIGER_WINDOW_S = 12.0
TIGER_HOP_S = 6.0
FIRST_AUDIO = ("-map", "0:a:0", "-vn")
ALL_STEMS = ("speech", "music", "sfx", "residual")
ENGINES = ("tiger", "bandit", "demucs-dfn3", "mossformer2")
M = {}


def decode_mono(path, clip=None, rate=OUT_RATE, run=subprocess.run):
    """First audio stream as mono float32 at `rate` Hz."""
    import numpy as np

    clip_args = ["-ss", f"{clip[0]:.3f}", "-to", f"{clip[1]:.3f}"] if clip else []
    p = run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *clip_args,
            "-i",
            path,
            *FIRST_AUDIO,
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-",
        ],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        err = p.stderr.decode(errors="replace").strip()[-300:] or "no audio in the clip"
        raise ParamError(f"ffmpeg could not decode {path}: {err}")
    return np.frombuffer(p.stdout, np.float32).copy()


def resample_to(x, sr_in, sr_out, target_len=None):
    """Polyphase rational resample from sr_in to sr_out, matched to target_len when given."""
    import numpy as np

    x = np.asarray(x, np.float32).reshape(-1)
    if sr_in != sr_out and len(x) > 0:
        from scipy.signal import resample_poly

        g = math.gcd(sr_in, sr_out)
        x = resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    if target_len is not None:
        x = x[:target_len] if len(x) >= target_len else np.pad(x, (0, target_len - len(x)))
    return x


def rms_db(x):
    """RMS level in dBFS, floored at -120.0 for silence."""
    import numpy as np

    if len(x) == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))
    return round(max(-120.0, 20.0 * math.log10(r + 1e-12)), 2)


def _install_tiger_shims(src):
    """Python 3.12 removed distutils.version.LooseVersion; look2hear.{utils,layers,models}.__init__ pull in unused training/stft deps."""
    if "distutils" not in sys.modules:
        try:
            import distutils.version  # noqa: F401
        except ImportError:
            d = types.ModuleType("distutils")
            dv = types.ModuleType("distutils.version")
            dv.LooseVersion = lambda v: v
            d.version = dv
            sys.modules["distutils"] = d
            sys.modules["distutils.version"] = dv
    for sub in ("utils", "layers", "models"):
        pk = types.ModuleType(f"look2hear.{sub}")
        pk.__path__ = [os.path.join(src, "look2hear", sub)]
        sys.modules[f"look2hear.{sub}"] = pk


def load(model, models_dir):
    opts = model.get("options") or {}
    engine = opts.get("engine")
    if engine not in ENGINES:
        raise ValueError(f"options.engine must be one of {', '.join(ENGINES)}: {engine!r}")
    M.clear()
    M.update(key=model["key"], engine=engine, opts=opts, models_dir=models_dir)

    if engine == "tiger":
        import torch

        src = os.path.join(models_dir, "src", "tiger")
        if src not in sys.path:
            sys.path.insert(0, src)
        _install_tiger_shims(src)
        from look2hear.models.tiger_dnr import TIGERDNR

        device = torch.device("cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu")
        net = TIGERDNR.from_pretrained(model["name"]).eval().to(device)
        M.update(net=net, device=device.type, version=f"tiger-dnr (torch {torch.__version__})")

    elif engine == "bandit":
        import torch
        import yaml

        src = os.path.join(models_dir, "src", "bandit-v2")
        if src not in sys.path:
            sys.path.insert(0, src)
        ckpt = os.path.join(models_dir, opts["checkpoint"])
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"BandIt v2 checkpoint missing: {ckpt} (run scripts/setup_worker_venv.sh separate-bandit)"
            )
        from src.models.bandit.bandit import Bandit
        from src.system.inference_handler import StandardTensorChunkedInferenceHandler

        with open(os.path.join(src, "configs", "models", "bandit-mus64.yaml")) as f:
            mkw = yaml.safe_load(f)["kwargs"]
        net = Bandit(stems=["speech", "music", "sfx"], fs=OUT_RATE, **mkw)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        net.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu")
        net.to(device).eval()
        handler = StandardTensorChunkedInferenceHandler(
            chunk_size_seconds=float(opts.get("chunk_s", 8.0)),
            hop_size_seconds=float(opts.get("hop_s", 1.0)),
            inference_batch_size=int(opts.get("batch_size", 4)),
            fs=OUT_RATE,
        ).to(device)
        M.update(net=net, handler=handler, device=device.type, version=f"bandit-v2 ({os.path.basename(ckpt)})")

    elif engine == "demucs-dfn3":
        import torch
        from demucs.pretrained import get_model
        from df.enhance import init_df

        device = torch.device("cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu")
        demucs_name = opts.get("demucs_model", "htdemucs_ft")
        dmodel = get_model(demucs_name).eval().to(device)
        df_model, df_state, _ = init_df(post_filter=False, log_level="WARNING")
        M.update(
            dmodel=dmodel,
            df_model=df_model,
            df_state=df_state,
            device=device.type,
            version=f"demucs {demucs_name} + deepfilternet3",
        )

    else:  # mossformer2 (reuses existing clearvoice venv)
        import torch
        from clearvoice import ClearVoice

        device = "cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu"
        cv_name = opts.get("clearvoice_model", "MossFormer2_SE_48K")
        # ClearVoice downloads and reads its weights at ./checkpoints/<name>: use <models>/audio/clearvoice, not CWD
        home, cwd = os.path.join(models_dir, "audio", "clearvoice"), os.getcwd()
        os.makedirs(home, exist_ok=True)
        os.chdir(home)
        try:
            cv = ClearVoice(task="speech_enhancement", model_names=[cv_name])
        finally:
            os.chdir(cwd)
        M.update(cv=cv, device=device, version=f"clearvoice {cv_name}")

    return dict(engine=M["version"], device=M["device"])


# ---- engine implementations: each takes 48 kHz mono float32 `mix`, returns dict(speech, music, sfx) at 48 kHz ----


def run_tiger(mix):
    import torch

    net = M["net"]
    dev = M["device"]
    n = len(mix)
    x44 = resample_to(mix, OUT_RATE, TIGER_RATE)
    t = torch.from_numpy(x44)[None, None].to(dev)
    with torch.inference_mode():
        # TIGERDNR holds three specialised sub-models: dialog[2], effect[1], music[0]
        speech44 = net.wav_chunk_inference(net.dialog, t, target_length=TIGER_WINDOW_S, hop_length=TIGER_HOP_S)[2]
        sfx44 = net.wav_chunk_inference(net.effect, t, target_length=TIGER_WINDOW_S, hop_length=TIGER_HOP_S)[1]
        music44 = net.wav_chunk_inference(net.music, t, target_length=TIGER_WINDOW_S, hop_length=TIGER_HOP_S)[0]
    return dict(
        speech=resample_to(speech44.reshape(-1).cpu().numpy(), TIGER_RATE, OUT_RATE, n),
        music=resample_to(music44.reshape(-1).cpu().numpy(), TIGER_RATE, OUT_RATE, n),
        sfx=resample_to(sfx44.reshape(-1).cpu().numpy(), TIGER_RATE, OUT_RATE, n),
    )


# BandIt's chunked handler keeps every chunk's output for the whole input on the GPU (`_tensor_forward` appends per batch,
# then cats and folds on device), so VRAM grew with the length of the file: a 21-minute tape asked for 10 GiB on a 12 GB card
# (2026-12-04, four separate-audio jobs from strata-reels failed). Run the model on overlapping windows instead, move each
# window's stems to the CPU, and overlap-add them with linear crossfades, so VRAM stays bounded by one window.
BANDIT_WINDOW_S = 120.0
BANDIT_OVERLAP_S = 4.0


def _bandit_once(mix):
    import numpy as np
    import torch

    dev = M["device"]
    n = len(mix)
    t = torch.from_numpy(np.ascontiguousarray(mix, np.float32))[None, None, :].to(dev)
    with torch.inference_mode():
        out = M["handler"](t, M["net"])
    est = out["estimates"]
    return {k: est[k]["audio"][0, 0].cpu().numpy()[:n] for k in ("speech", "music", "sfx")}


def run_bandit(mix):
    import numpy as np

    mix = np.asarray(mix, np.float32).reshape(-1)
    n = len(mix)
    win = int(BANDIT_WINDOW_S * OUT_RATE)
    if n <= win:
        out = _bandit_once(mix)
        return {k: resample_to(out[k], OUT_RATE, OUT_RATE, n) for k in ("speech", "music", "sfx")}

    overlap = min(int(BANDIT_OVERLAP_S * OUT_RATE), win // 4)
    acc = {k: np.zeros(n, np.float32) for k in ("speech", "music", "sfx")}
    wsum = np.zeros(n, np.float32)
    step = win - overlap
    start = 0
    while True:
        end = min(start + win, n)
        seg = _bandit_once(mix[start:end])
        length = end - start
        w = np.ones(length, np.float32)
        if start > 0:  # fade in over the overlap shared with the previous window
            w[:overlap] = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float32)[1:-1]
        if end < n:  # fade out over the overlap shared with the next window
            w[length - overlap :] = np.linspace(1.0, 0.0, overlap + 2, dtype=np.float32)[1:-1]
        for k in acc:
            acc[k][start:end] += resample_to(seg[k], OUT_RATE, OUT_RATE, length) * w
        wsum[start:end] += w
        torch_cuda_free()
        if end >= n:
            break
        start += step
    den = np.maximum(wsum, 1e-6)
    return {k: (acc[k] / den).astype(np.float32) for k in acc}


def torch_cuda_free():
    """Return cached VRAM to the driver between windows so the next window gets the same room."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_demucs_dfn3(mix):
    import numpy as np
    import torch
    from demucs.apply import apply_model
    from df.enhance import enhance

    dmodel = M["dmodel"]
    dev = M["device"]
    n = len(mix)
    sr_d = int(dmodel.samplerate)
    x_d = resample_to(mix, OUT_RATE, sr_d)
    # Demucs expects (batch=1, channels=2, samples)
    stereo = torch.from_numpy(np.stack([x_d, x_d], axis=0))[None].to(dev)
    with torch.inference_mode():
        sources = apply_model(dmodel, stereo, shifts=1, split=True, overlap=0.25, progress=False)[0]
    # sources order is dmodel.sources, e.g. ['drums', 'bass', 'other', 'vocals']
    music_idx = [i for i, name in enumerate(dmodel.sources) if name != "vocals"]
    music_d = sources[music_idx].sum(dim=0).mean(dim=0).cpu().numpy()
    music = resample_to(music_d, sr_d, OUT_RATE, n)
    non_music = (mix - music).astype(np.float32)
    speech_t = enhance(M["df_model"], M["df_state"], torch.from_numpy(non_music)[None])
    speech = resample_to(speech_t.reshape(-1).cpu().numpy(), OUT_RATE, OUT_RATE, n)
    sfx = (non_music - speech).astype(np.float32)
    return dict(speech=speech, music=music, sfx=sfx)


def run_mossformer2(mix):
    import numpy as np
    import soundfile as sf

    n = len(mix)
    with tempfile.TemporaryDirectory(prefix="stratamodels-sep-cv-") as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, "out.wav")
        sf.write(src, mix, OUT_RATE, subtype="PCM_16")
        out = M["cv"](input_path=src, online_write=False)
        M["cv"].write(out, output_path=dst)
        y, sr = sf.read(dst, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    speech = resample_to(y, sr, OUT_RATE, n)
    sfx = (mix - speech).astype(np.float32)
    music = np.zeros(n, np.float32)
    return dict(speech=speech, music=music, sfx=sfx)


RUN = {
    "tiger": run_tiger,
    "bandit": run_bandit,
    "demucs-dfn3": run_demucs_dfn3,
    "mossformer2": run_mossformer2,
}


def check(params):
    """Validate job params -> (path, clip, stems)."""
    known = {"path", "clip", "stems", "out_dir"}
    unknown = set(params) - known
    if unknown:
        raise ParamError(f"unknown params: {sorted(unknown)}")
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such file: {path!r}")
    clip = params.get("clip")
    if clip is not None:
        if not isinstance(clip, (list, tuple)) or len(clip) != 2:
            raise ParamError(f"clip must be [start, end] in seconds: {clip!r}")
        clip = (float(clip[0]), float(clip[1]))
        if not 0 <= clip[0] < clip[1]:
            raise ParamError(f"clip must be [start, end] with 0 <= start < end: {clip!r}")
    stems = params.get("stems")
    if stems is None:
        stems = list(ALL_STEMS)
    else:
        if not isinstance(stems, list) or not stems or not all(isinstance(s, str) and s in ALL_STEMS for s in stems):
            raise ParamError(f"stems must be a non-empty subset of {list(ALL_STEMS)}: {stems!r}")
        stems = list(dict.fromkeys(stems))
    return path, clip, stems


def write_stems(path, clip, tracks, wanted, out_dir):
    """Write requested stems as 24-bit 48 kHz mono FLACs in a per-job directory."""
    import numpy as np
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:60]
    span = f"-{clip[0]:.0f}s" if clip else ""
    job_dir = tempfile.mkdtemp(prefix=f"{stem}{span}-", dir=out_dir)
    out = {}
    for name in wanted:
        dest = os.path.join(job_dir, f"{stem}{span}-{name}.flac")
        sf.write(dest, np.clip(tracks[name], -1.0, 1.0), OUT_RATE, subtype="PCM_24", format="FLAC")
        out[name] = dest
    return out


def bound_stems(mix, speech, music, sfx):
    """Clip stems into [-1, 1] and compute `residual = mix - (speech + music + sfx)` while preserving the unclipped decoded mix
    (exact lossless reconstruction for any mix within [-4, 4], i.e. up to +12 dBFS of float32 overshoot). If any sample's residual
    exceeds [-1, 1], pull the three stems toward `m4 = clip(mix / 4, -1, 1)` so all four stems stay in [-1, 1] and sum to `mix`."""
    import numpy as np

    m = np.asarray(mix, np.float32)
    s = np.clip(np.asarray(speech, np.float32), -1.0, 1.0)
    mu = np.clip(np.asarray(music, np.float32), -1.0, 1.0)
    fx = np.clip(np.asarray(sfx, np.float32), -1.0, 1.0)
    res = (m - s - mu - fx).astype(np.float32)
    over = np.abs(res) > 1.0
    if np.any(over):
        m4 = np.clip(m[over] / 4.0, -1.0, 1.0).astype(np.float32)
        abs_m4 = np.abs(m4)
        denom = np.maximum(np.abs(res[over]) - abs_m4, 1e-6)
        w = np.clip((1.0 - abs_m4) / denom, 0.0, 1.0).astype(np.float32)
        s = s.copy()
        mu = mu.copy()
        fx = fx.copy()
        s[over] = (1.0 - w) * m4 + w * s[over]
        mu[over] = (1.0 - w) * m4 + w * mu[over]
        fx[over] = (1.0 - w) * m4 + w * fx[over]
        res = (m - s - mu - fx).astype(np.float32)
    return dict(speech=s, music=mu, sfx=fx, residual=res)


def run(params):
    path, clip, wanted = check(params)
    t0 = time.monotonic()
    mix = decode_mono(path, clip, OUT_RATE)
    raw = RUN[M["engine"]](mix)
    tracks = bound_stems(mix, raw["speech"], raw["music"], raw["sfx"])
    out_dir = params.get("out_dir") or os.path.join(os.path.dirname(os.path.abspath(path)), "stems")
    written = write_stems(path, clip, tracks, wanted, out_dir)
    levels = {"mix": rms_db(mix), **{k: rms_db(tracks[k]) for k in ALL_STEMS}}
    return dict(
        stems=written,
        levels_db=levels,
        duration=round(len(mix) / OUT_RATE, 3),
        sample_rate=OUT_RATE,
        clip=list(clip) if clip else None,
        engine=M["version"],
        device=M["device"],
        seconds=round(time.monotonic() - t0, 3),
        model=M["key"],
    )


if __name__ == "__main__":
    serve(load, run)
