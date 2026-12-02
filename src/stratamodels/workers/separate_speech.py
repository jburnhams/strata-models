"""Separate overlapping speakers into individual mono tracks (role `separate-speech`).

Asked for 2026-12-02 as Stage 2 of the audio decomposition pipeline for strata-reels: Stage 1 (`separate-audio`) isolates speech from music
and SFX; Stage 2 separates overlapping speech windows so each speaker's FLAC contains only that speaker instead of crosstalk from time-masking.

Four neural engines + passthrough baseline, all reusing existing worker venvs (no new venvs required):
  passthrough   Copies the input mix to both outputs (what diarize.py's time-masking does on overlap windows today). Baseline.
  mossformer2   ClearerVoice-Studio `MossFormer2_SS_16K` (16 kHz, Apache-2.0, venv `clearvoice`).
  sepformer     SpeechBrain `SepformerSeparation` (`sepformer-whamr16k` at 16 kHz or `sepformer-wsj02mix` at 8 kHz, Apache-2.0, venv `speaker`).
  tiger         TIGER speech separation (`JusperLee/TIGER-speech`, ICLR 2025, 16 kHz EchoSet, Apache-2.0, venv `separate-tiger`).

Every engine takes the first audio stream (`-map 0:a:0 -vn`) decoded to 16 kHz mono float32 and writes 24-bit lossless 16 kHz mono FLACs
into a per-job directory under `out_dir`.

params:
  path     any file ffmpeg reads (first audio stream)
  clip     optional [start, end] seconds (default the whole file)
  out_dir  set by the runtime (<data>/generated/<date>/); separated sources go in a per-job folder inside it
Answer: {sources: [path0, path1], levels_db: {mix, sources: [db0, db1]}, duration, sample_rate, clip, engine, device, seconds, model}."""

import math
import os
import re
import subprocess
import sys
import tempfile
import time
import types

from protocol import ParamError, serve

OUT_RATE = 16000
FIRST_AUDIO = ("-map", "0:a:0", "-vn")
ENGINES = ("passthrough", "mossformer2", "sepformer", "tiger")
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

    if engine == "passthrough":
        M.update(device="cpu", version="passthrough (time-mask baseline)")

    elif engine == "mossformer2":
        import torch
        from clearvoice import ClearVoice

        device = "cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu"
        cv_name = opts.get("clearvoice_model", "MossFormer2_SS_16K")
        # ClearVoice downloads and reads its weights at ./checkpoints/<name>: use <models>/audio/clearvoice, not CWD
        home, cwd = os.path.join(models_dir, "audio", "clearvoice"), os.getcwd()
        os.makedirs(home, exist_ok=True)
        os.chdir(home)
        try:
            cv = ClearVoice(task="speech_separation", model_names=[cv_name])
        finally:
            os.chdir(cwd)
        M.update(cv=cv, device=device, version=f"clearvoice {cv_name}")

    elif engine == "sepformer":
        import torch
        from speechbrain.inference.separation import SepformerSeparation

        device = "cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu"
        savedir = os.path.join(models_dir, "speechbrain", model["name"].replace("/", "--"))
        net = SepformerSeparation.from_hparams(
            source=model["name"],
            savedir=savedir,
            run_opts={"device": device},
        )
        native_sr = int(opts.get("native_rate", OUT_RATE))
        M.update(net=net, native_sr=native_sr, device=device, version=f"speechbrain {model['name']} ({native_sr} Hz)")

    else:  # tiger
        import torch

        src = os.path.join(models_dir, "src", "tiger")
        if src not in sys.path:
            sys.path.insert(0, src)
        _install_tiger_shims(src)
        from look2hear.models.tiger import TIGER

        device = torch.device("cuda" if torch.cuda.is_available() and opts.get("device") != "cpu" else "cpu")
        net = TIGER.from_pretrained(model["name"]).eval().to(device)
        M.update(net=net, device=device.type, version=f"tiger-speech (torch {torch.__version__})")

    return dict(engine=M["version"], device=M["device"])


# ---- engine implementations: each takes 16 kHz mono float32 `mix`, returns [src0, src1] at 16 kHz ----


def run_passthrough(mix):
    return [mix.copy(), mix.copy()]


def run_mossformer2(mix):
    import numpy as np
    import soundfile as sf

    n = len(mix)
    with tempfile.TemporaryDirectory(prefix="stratamodels-ss-cv-") as tmp:
        src = os.path.join(tmp, "in.wav")
        sf.write(src, np.clip(mix, -1.0, 1.0), OUT_RATE, subtype="PCM_16")
        out = M["cv"](input_path=src, online_write=False)
        # ClearVoice speech_separation returns list/array of separated waveforms (s0, s1) or dict
        if isinstance(out, dict):
            out = next(iter(out.values()))
        if isinstance(out, list) and len(out) == 1 and isinstance(out[0], (list, tuple, np.ndarray)):
            arr = np.asarray(out[0], np.float32)
        else:
            arr = np.asarray(out, np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 2:
            # shape (2, T) or (T, 2)
            s_list = [arr[0], arr[1]] if arr.shape[0] == 2 else [arr[:, 0], arr[:, 1]]
        else:
            # fallback: use cv.write which writes *_s1.wav, *_s2.wav
            dst = os.path.join(tmp, "out.wav")
            M["cv"].write(out, output_path=dst)
            s_list = []
            for k in (1, 2):
                cand = os.path.join(tmp, f"out_s{k}.wav")
                if os.path.isfile(cand):
                    y, sr = sf.read(cand, dtype="float32")
                    s_list.append(resample_to(y, sr, OUT_RATE, n))
            if len(s_list) < 2:
                raise RuntimeError(f"unexpected MossFormer2_SS output shape: {arr.shape}")
    return [resample_to(s, OUT_RATE, OUT_RATE, n) for s in s_list[:2]]


def run_sepformer(mix):
    import torch

    net = M["net"]
    native_sr = M["native_sr"]
    dev = M["device"]
    n = len(mix)
    x = resample_to(mix, OUT_RATE, native_sr)
    t = torch.from_numpy(x)[None, :].to(dev)
    with torch.inference_mode():
        est = net.separate_batch(t)  # (1, T, n_src)
    est_np = est[0].cpu().numpy()
    # scale-match each source back near mix peak (SepFormer outputs unit-variance normalised tracks)
    mix_rms = float((x**2).mean() ** 0.5) + 1e-8
    out = []
    for k in range(2):
        s = est_np[:, k]
        s_rms = float((s**2).mean() ** 0.5) + 1e-8
        if s_rms > 1.0:
            s = s * (mix_rms / s_rms)
        out.append(resample_to(s, native_sr, OUT_RATE, n))
    return out


def run_tiger(mix):
    import torch

    net = M["net"]
    dev = M["device"]
    n = len(mix)
    t = torch.from_numpy(mix)[None, None, :].to(dev)
    with torch.inference_mode():
        est = net(t)  # (1, 2, T)
    est_np = est[0].cpu().numpy()
    return [resample_to(est_np[k], OUT_RATE, OUT_RATE, n) for k in range(2)]


RUN = {
    "passthrough": run_passthrough,
    "mossformer2": run_mossformer2,
    "sepformer": run_sepformer,
    "tiger": run_tiger,
}


def check(params):
    known = {"path", "clip", "out_dir"}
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
    return path, clip


def write_sources(path, clip, sources, out_dir):
    """Write separated speaker sources as 24-bit 16 kHz mono FLACs in a per-job directory."""
    import numpy as np
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:60]
    span = f"-{clip[0]:.0f}s" if clip else ""
    job_dir = tempfile.mkdtemp(prefix=f"{stem}{span}-", dir=out_dir)
    out = []
    for i, arr in enumerate(sources):
        dest = os.path.join(job_dir, f"{stem}{span}-src{i}.flac")
        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        if peak > 1.0:
            arr = arr / peak
        sf.write(dest, arr, OUT_RATE, subtype="PCM_24", format="FLAC")
        out.append(dest)
    return out


def run(params):
    path, clip = check(params)
    t0 = time.monotonic()
    mix = decode_mono(path, clip, OUT_RATE)
    sources = RUN[M["engine"]](mix)
    out_dir = params.get("out_dir") or os.path.join(os.path.dirname(os.path.abspath(path)), "speech_sources")
    written = write_sources(path, clip, sources, out_dir)
    return dict(
        sources=written,
        levels_db={"mix": rms_db(mix), "sources": [rms_db(s) for s in sources]},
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
