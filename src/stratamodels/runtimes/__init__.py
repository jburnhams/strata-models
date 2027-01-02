"""Runtimes: how a kind of model is loaded, run and freed. Each is a module with three functions:

    load(model, models_dir) -> handle        model is a registry.Model; weights go under models_dir/<runtime>/
    run(handle, params) -> result            params and result are JSON (inputs are file paths: everything is on this machine)
    unload(handle)                           free its GPU memory

Heavy libraries are imported inside `load`, so the service starts (and its tests run) without them; `available()` says which are installed."""

import importlib

RUNTIMES = {
    "fake": "stratamodels.runtimes.fake",
    "insightface": "stratamodels.runtimes.faces",
    "sd-cpp": "stratamodels.runtimes.sdcpp",
    "open-clip": "stratamodels.runtimes.clip",
    "face-kind": "stratamodels.runtimes.facekind",
    "venv-worker": "stratamodels.runtimes.worker",
    "llama-server": "stratamodels.runtimes.llama",
    "llama-embed": "stratamodels.runtimes.llamaembed",
    "recorded": "stratamodels.runtimes.recorded",
    "tesseract": "stratamodels.runtimes.tesseract",
    "ffmpeg-scenes": "stratamodels.runtimes.scenes",
    "face-tracks": "stratamodels.runtimes.facetracks",
    "page-build": "stratamodels.runtimes.pagebuild",
    "colour-estimate": "stratamodels.runtimes.colourestimate",
    "colour-transfer": "stratamodels.runtimes.colourtransfer",
    "colour-set-match": "stratamodels.runtimes.coloursetmatch",
    "camera-motion": "stratamodels.runtimes.cameramotion",
    "fontfit": "stratamodels.runtimes.fontfit",
    "ocr-fix": "stratamodels.runtimes.ocrfix",
    "claude-api": "stratamodels.runtimes.claude",
    "gemini-api": "stratamodels.runtimes.gemini",
    "nvidia-nim": "stratamodels.runtimes.nim",
    "groq-api": "stratamodels.runtimes.groq",
    "anyapi-api": "stratamodels.runtimes.anyapi",
    "meta-api": "stratamodels.runtimes.meta",
    "subq-api": "stratamodels.runtimes.subq",
    "cloudflare-api": "stratamodels.runtimes.cloudflare",
    "cloudflare-embed": "stratamodels.runtimes.cloudflareembed",
    "opencode-api": "stratamodels.runtimes.opencodeapi",
    "subq-decide": "stratamodels.runtimes.subqdecide",
    "gemini-decide": "stratamodels.runtimes.geminidecide",
    "llama-decide": "stratamodels.runtimes.llamadecide",
    "liquid-decide": "stratamodels.runtimes.liquiddecide",
    "vercel-api": "stratamodels.runtimes.vercel",
    "openrouter-api": "stratamodels.runtimes.openrouter",
    "openrouter-decide": "stratamodels.runtimes.openrouterdecide",
    "image-kind": "stratamodels.runtimes.imagekind",
    "nsfw": "stratamodels.runtimes.nsfw",
    "vectorise": "stratamodels.runtimes.vectorise",
    "svg-draw": "stratamodels.runtimes.svgdraw",
    "music-recognise": "stratamodels.runtimes.musicrecognise",
    "codex-cli": "stratamodels.runtimes.subscription",
    "opencode-cli": "stratamodels.runtimes.subscription",
    "pangram-mcp": "stratamodels.runtimes.pangram",
}
NEEDS = {
    "fake": (),
    "insightface": ("insightface", "onnxruntime", "cv2"),
    "sd-cpp": ("huggingface_hub",),
    "open-clip": ("open_clip", "torch"),
    "face-kind": ("open_clip", "torch"),
    "venv-worker": (),
    "llama-server": ("huggingface_hub",),
    "llama-embed": ("huggingface_hub", "numpy"),
    "recorded": (),
    "tesseract": (),
    "ffmpeg-scenes": (),
    "face-tracks": ("insightface", "onnxruntime", "cv2", "scipy"),
    "page-build": ("reportlab", "pypdfium2"),
    "colour-estimate": (),
    "colour-transfer": (),
    "colour-set-match": (),
    "camera-motion": ("cv2", "numpy"),
    "fontfit": (),
    "ocr-fix": (),
    "claude-api": ("anthropic",),
    "gemini-api": (),
    "nvidia-nim": (),
    "groq-api": (),
    "anyapi-api": (),
    "meta-api": (),
    "subq-api": (),
    "cloudflare-api": (),
    "cloudflare-embed": (),
    "opencode-api": (),
    "subq-decide": (),
    "gemini-decide": (),
    "llama-decide": ("huggingface_hub",),
    "liquid-decide": (),
    "vercel-api": (),
    "openrouter-api": (),
    "openrouter-decide": (),
    "nsfw": ("timm", "torch"),
    "image-kind": (),  # engine clip loads open_clip and torch (the gpu group) when a model asks for it
    "vectorise": ("vtracer", "resvg_py"),
    "svg-draw": ("huggingface_hub",),
    "music-recognise": (
        "numpy",
    ),  # ffmpeg is checked in available(); the audd key and the shazamio venv when a job loads
    "codex-cli": (),
    "opencode-cli": (),
    "pangram-mcp": (),
}  # venv-worker: its libraries are in the model's own venv (checked when it loads)


class RunError(ValueError):
    """The job's params are wrong for this runtime (a missing file, an unknown option): the job fails, the model stays loaded."""


def get(name):
    if name not in RUNTIMES:
        raise KeyError(f"no runtime {name!r}")
    return importlib.import_module(RUNTIMES[name])


LLAMA_BINARY = "the llama-server binary (llama.cpp)"


def missing_for(model, missing):
    """What `model` lacks of `missing` (available()'s answer): its runtime's, except that a llama.cpp model with its own `build` needs that
    binary and not the common one."""
    got = list(missing.get(model.runtime) or [])
    build = (model.options or {}).get("build")
    if not build or not model.runtime.startswith("llama"):
        return got
    import os

    from stratamodels import settings
    from stratamodels.runtimes import llama

    got = [x for x in got if x != LLAMA_BINARY]
    if not os.path.isfile(llama.binary(settings.models_dir(), build)):
        got.append(f"llama.cpp build {build}")
    return got


def available():
    """{runtime: list of missing Python modules} (an empty list means it can run here)."""
    out = {}
    for name, mods in NEEDS.items():
        missing = []
        for m in mods:
            try:
                importlib.import_module(m)
            except Exception:
                missing.append(m)
        out[name] = missing
    import os

    from stratamodels import settings
    from stratamodels.runtimes import sdcpp

    if not os.path.isfile(sdcpp.binary(settings.models_dir())):
        out["sd-cpp"] = out["sd-cpp"] + ["the sd-cli binary (stable-diffusion.cpp)"]
    from stratamodels.runtimes import llama

    if not os.path.isfile(llama.binary(settings.models_dir())):
        out["llama-server"] = out["llama-server"] + [LLAMA_BINARY]
        out["llama-decide"] = out["llama-decide"] + [LLAMA_BINARY]
        out["svg-draw"] = out["svg-draw"] + [LLAMA_BINARY]
    from stratamodels import keys
    from stratamodels.runtimes import tesseract

    for rt, provider in (
        ("claude-api", "claude"),
        ("nvidia-nim", "nim"),
        ("groq-api", "groq"),
        ("anyapi-api", "anyapi"),
        ("meta-api", "meta"),
        ("subq-api", "subq"),
        ("opencode-api", "opencode"),
        ("subq-decide", "subq"),
        ("liquid-decide", "liquid"),
        ("cloudflare-api", "cloudflare"),
        ("cloudflare-api", "cloudflare-account"),
        ("cloudflare-embed", "cloudflare"),
        ("cloudflare-embed", "cloudflare-account"),
        ("vercel-api", "vercel"),
        ("openrouter-api", "openrouter"),
        ("openrouter-decide", "openrouter"),
    ):
        if not keys.have(provider):
            out[rt] = out[rt] + [f"the key {keys.NAMES[provider]} ({keys.path()})"]
    if not (keys.have("gemini") or keys.have("gemini-free")):
        for rt in ("gemini-api", "gemini-decide"):
            out[rt] = out[rt] + [f"the key GEMINI_FREE_API_KEY or GEMINI_API_KEY ({keys.path()})"]
    if not tesseract.binary():
        out["tesseract"] = out["tesseract"] + ["the tesseract command (Tesseract 5)"]
    from stratamodels.runtimes import vectorise

    if not vectorise.binary():
        out["vectorise"] = out["vectorise"] + ["the potrace command (potrace 1.16)"]
    from stratamodels.runtimes import subscription

    for (
        rt,
        cli,
    ) in (
        subscription.CLIS.items()
    ):  # signed in is not checked here: it would run the CLI (the call says so when it is not)
        if not subscription.binary(cli):
            out[rt] = out[rt] + [f"the {cli} command, signed in to the plan"]
    from stratamodels.runtimes import musicrecognise

    if not musicrecognise.binary():
        out["music-recognise"] = out["music-recognise"] + ["the ffmpeg command"]
    from stratamodels.runtimes import scenes

    if not scenes.binary():
        out["ffmpeg-scenes"] = out["ffmpeg-scenes"] + ["the ffmpeg command"]
        out["face-tracks"] = out["face-tracks"] + ["the ffmpeg command"]
    return out
