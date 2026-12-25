"""A sound effect made from words (role `sound-effect`), for the sounds of 3D assets (threedee, the Quake 2 monsters): a venv-worker (see
stratamodels/runtimes/worker.py), one venv per engine because they pin different torches and transformers.

  moss          MOSS-SoundEffect v2.0 (OpenMOSS, Apache-2.0), venv `sfx-moss`: 48 kHz mono; it always denoises 30 s and crops to the length asked
  stable-audio  Stable Audio 3 Small SFX (Stability AI Community License, gated on Hugging Face), venv `sfx-stable-audio`: 44.1 kHz, its two
                channels averaged to one

The sound is mono (a game places it in the room itself) and written as 32-bit float WAV with the model's own level, nothing normalised or
clipped, so `peak` over 1.0 says it would clip as integer audio and a tiny `rms_db` says it came out silent.

params: prompt (words), seconds (MIN_SECONDS to MAX_SECONDS, default 3), seed (default 0: the same words and seed give the same sound), steps
and cfg_scale (default the model's options, then its authors' values).
Answer: {path, seconds, sample_rate, seed, steps, cfg_scale, peak, rms_db, vram_peak_gb, generate_s}."""

import math
import os
import time
import uuid

from protocol import ParamError, serve

ENGINES = {"moss": dict(steps=100, cfg_scale=4.0), "stable-audio": dict(steps=8, cfg_scale=1.0)}
MIN_SECONDS, MAX_SECONDS = 0.5, 30.0
MAX_STEPS = 500
M = {}


def hf_token(environ=os.environ, home=os.path.expanduser("~")):
    """HF_TOKEN, else the token `hf auth login` saved: the runtime moves HF_HOME to <models>/hf (as workers/diarize.py)."""
    if environ.get("HF_TOKEN"):
        return environ["HF_TOKEN"]
    for path in (
        environ.get("HF_TOKEN_PATH"),
        os.path.join(environ.get("HF_HOME") or "", "token"),
        os.path.join(home, ".cache", "huggingface", "token"),
    ):
        if path and os.path.isfile(path):
            with open(path) as f:
                if t := f.read().strip():
                    return t
    return None


def load(model, models_dir):
    opts = model.get("options") or {}
    engine = opts.get("engine", "moss")
    if engine not in ENGINES:
        raise ValueError(f"options.engine must be one of {', '.join(ENGINES)}: {engine!r}")
    if token := hf_token():
        os.environ["HF_TOKEN"] = token
    os.environ.setdefault(
        "PYTORCH_ALLOC_CONF", "expandable_segments:True"
    )  # before torch starts: less fragmentation near the card's limit
    os.environ.setdefault(
        "TORCHDYNAMO_DISABLE", "1"
    )  # MOSS wraps its DiT in torch.compile: minutes on the first call, and it fails on some setups
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("sound-effect needs a CUDA GPU")
    M.clear()
    if engine == "moss":
        from moss_soundeffect_v2 import MossSoundEffectPipeline

        pipe = MossSoundEffectPipeline.from_pretrained(
            model["name"], torch_dtype=torch.bfloat16, device="cpu"
        )  # fit_moss puts on the card what belongs there
        sample_rate = pipe.sample_rate
        fit_moss(pipe, torch)
    else:
        from stable_audio_3 import StableAudioModel

        pipe = StableAudioModel.from_pretrained(opts.get("checkpoint", "small-sfx"), device="cuda")
        sample_rate = int(pipe.model.sample_rate)
    M.update(
        engine=engine,
        pipe=pipe,
        sample_rate=sample_rate,
        defaults={k: opts.get(k, v) for k, v in ENGINES[engine].items()},
    )
    return dict(engine=engine, sample_rate=sample_rate)


def fit_moss(pipe, torch):
    """As its authors load it, MOSS does not fit a 12 GB card (2026-12-25: out of memory on an RTX 3060, loading and generating). Their loader
    leaves the DiT in float32, so it is loaded in host memory and its floating weights go to bfloat16 (the complex rotary frequencies must
    stay as they are, which `.to(dtype)` would not do) before it moves to the card; and the 3.4 GB text encoder is only needed to read the
    prompt, so it waits in host memory and visits the card for that."""
    pipe.transformer._apply(lambda t: t.to(torch.bfloat16) if t.is_floating_point() else t)
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    pipe.engine.device = "cuda"  # where the pipeline makes its noise and sends the prompt
    encoder, encode = pipe.text_encoder, pipe.prompter.encode_prompt

    def encode_on_card(*a, **kw):
        encoder.to("cuda")
        try:
            return encode(*a, **kw)
        finally:
            encoder.to("cpu")
            torch.cuda.empty_cache()

    pipe.prompter.encode_prompt = encode_on_card
    torch.cuda.empty_cache()


def number(params, name, default, low, high, kind=float):
    raw = params.get(name)
    if raw is None:
        return kind(default)
    try:
        value = kind(raw)
    except (TypeError, ValueError, OverflowError):
        raise ParamError(f"{name} must be a number: {raw!r}")
    if not low <= value <= high:
        raise ParamError(f"{name} must be between {low} and {high}: {raw!r}")
    return value


def request(params, defaults):
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ParamError("params need a prompt: the sound in words")
    if not params.get("out_dir"):
        raise ParamError("no out_dir")
    return dict(
        prompt=prompt.strip(),
        seconds=number(params, "seconds", 3.0, MIN_SECONDS, MAX_SECONDS),
        seed=number(params, "seed", 0, 0, 2**31 - 1, int),
        steps=number(params, "steps", defaults["steps"], 1, MAX_STEPS, int),
        cfg_scale=number(params, "cfg_scale", defaults["cfg_scale"], 0.0, 30.0),
    )


def generate(engine, pipe, r):
    """(channels, samples) float32 numpy, as the engine made it."""
    if engine == "moss":
        audio = pipe(
            prompt=r["prompt"],
            seconds=r["seconds"],
            num_inference_steps=r["steps"],
            cfg_scale=r["cfg_scale"],
            seed=r["seed"],
        )
    else:
        audio = pipe.generate(
            prompt=r["prompt"], duration=r["seconds"], steps=r["steps"], cfg_scale=r["cfg_scale"], seed=r["seed"]
        )
    a = audio.float().cpu().numpy()
    while a.ndim > 2:
        a = a[0]  # the first of the batch
    return a[None] if a.ndim == 1 else a


def run(params):
    import numpy as np
    import soundfile as sf
    import torch

    r = request(params, M["defaults"])
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    mono = generate(M["engine"], M["pipe"], r).mean(axis=0)
    took = time.time() - t
    if not mono.size or not np.isfinite(mono).all():
        raise RuntimeError("the model made no sound (empty or not finite)")
    os.makedirs(params["out_dir"], exist_ok=True)
    path = os.path.join(params["out_dir"], f"sfx-{uuid.uuid4().hex[:12]}.wav")
    sf.write(path, mono, M["sample_rate"], subtype="FLOAT")
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return dict(
        path=path,
        seconds=round(mono.size / M["sample_rate"], 3),
        sample_rate=M["sample_rate"],
        seed=r["seed"],
        steps=r["steps"],
        cfg_scale=r["cfg_scale"],
        peak=round(float(np.abs(mono).max()), 4),
        rms_db=round(20 * math.log10(max(rms, 1e-10)), 1),
        vram_peak_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        generate_s=round(took, 2),
    )


if __name__ == "__main__":
    serve(load, run)
