"""Models that run in a Python of their own: a long-lived worker process in a separate virtual environment, spoken to in JSON lines.

Some models pin libraries the service cannot share (Chatterbox wants torch 2.6, Qwen3-TTS a newer transformers than the service's): each gets
its own venv, `<models>/venvs/<venv>` (made by `scripts/setup_worker_venv.sh NAME`), and a worker script from `stratamodels/workers/`
that needs nothing from this package. The worker loads the model once and keeps it on the card until the scheduler unloads it (the process
ends, so its memory is really freed; the worker's GPU memory counts as the service's own, see gpu.query).

models.toml options (besides the worker's own, passed through on load):
  worker   the script in stratamodels/workers/ (without .py), e.g. "tts"
  venv     the venv's folder name under <models>/venvs/, or an absolute path (default: the worker's name)
  timeout_s  how long one job may run before the worker is stopped (default 1800)
  cpu_threads  the most CPU threads its maths may use (OMP/MKL/OpenBLAS/torch, and onnxruntime where the worker builds the session):
               a CPU model left to take every core starves the CPU half of the GPU ones (2026-11-30: Kokoro at 15 of 16 cores made a
               Qwen-Image edit, whose encoders run on the CPU, take 15 minutes)
  memory_max_gb  host RAM the worker and its children may use, no swap (Linux: a systemd user scope); over it they alone are killed

Protocol, one JSON object per line: the service writes {"op": "load", "model": <registry model as JSON>, "models_dir": ...} once, then
{"op": "run", "params": {...}} per job; the worker answers each with {"ok": true, "result": ...} or {"ok": false, "error": "...", "params":
true when the job's params were wrong (the model stays loaded)}. Anything the worker prints goes to stderr, which is kept in
<models>/venvs/<venv>.log, so stdout carries only answers.

Outputs: a job's files go where the runtime says (`out_dir` is added to the params: <data>/generated/<YYYY-MM-DD>/), so the web app can
serve them like generated pictures."""

import contextlib
import datetime
import json
import os
import subprocess
import sys
import threading

from strata_python import oslib

from stratamodels import settings
from stratamodels.runtimes import RunError

DEFAULT_TIMEOUT_S = 1800.0
WORKERS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workers")


def python_of(model, models_dir):
    venv = model.options.get("venv") or model.options.get("worker")
    root = venv if os.path.isabs(str(venv)) else os.path.join(models_dir, "venvs", str(venv))
    return root, oslib.venv_python(root)


def cuda_libs(root):
    """The venv's own NVIDIA library folders (nvidia/*/lib of the pip wheels), first on the worker's library path: libraries that load CUDA by
    name (CTranslate2, onnxruntime) find the venv's versions, never the service's (which may be another CUDA major version)."""
    import glob

    return sorted(glob.glob(os.path.join(root, "lib", "python3*", "site-packages", "nvidia", "*", "lib")))


class Worker:
    """One worker process. `ask` sends a request and waits for its answer (one at a time: the scheduler runs one job per model at a time; the lock keeps it so)."""

    def __init__(self, cmd, log_path, env=None, popen=subprocess.Popen):
        self.log = open(log_path, "a", buffering=1)
        self.p = popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=env
        )
        self.lock = threading.Lock()

    def ask(self, msg, timeout=1800):
        with self.lock:
            try:
                self.p.stdin.write(json.dumps(msg) + "\n")
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                raise RuntimeError(f"the worker has stopped (exit {self.p.poll()}); its log is {self.log.name}")
            box = {}
            t = threading.Thread(target=lambda: box.setdefault("line", self.p.stdout.readline()), daemon=True)
            t.start()
            t.join(timeout)
            if t.is_alive():
                self.close()
                raise RuntimeError(f"the worker took more than {timeout} s; stopped")
            line = box.get("line") or ""
            if not line:
                raise RuntimeError(f"the worker has stopped (exit {self.p.poll()}); its log is {self.log.name}")
            try:
                return json.loads(line)
            except ValueError:
                raise RuntimeError(f"the worker answered something that is not JSON: {line[:200]!r}")

    def close(self):
        try:
            if self.p.poll() is None:
                try:
                    self.p.stdin.write(json.dumps(dict(op="quit")) + "\n")
                    self.p.stdin.flush()
                    self.p.wait(10)
                except (OSError, subprocess.TimeoutExpired, ValueError):
                    self.p.kill()
                    self.p.wait(10)
        finally:
            for f in (self.p.stdin, self.p.stdout):
                with contextlib.suppress(OSError, ValueError):
                    f and f.close()  # a worker that died leaves a broken pipe: nothing to flush
            self.log.close()


def capped(cmd, memory_max_gb, env=None, which=None, platform=None):
    """`cmd` in a systemd user scope of its own with MemoryMax and no swap, when models.toml gives options.memory_max_gb (Linux with a user
    systemd): a worker (and the CLIs it starts) that outgrows it is killed by the kernel on its own, and the job fails, instead of the whole
    service being killed by systemd-oomd (2026-11-14: FlashVSR+ Base held 20+ GB of host RAM). Elsewhere, or without a user bus, as it is."""
    import shutil

    if not memory_max_gb:
        return cmd
    platform = platform or sys.platform
    run = (which or shutil.which)("systemd-run")
    runtime = (env or os.environ).get("XDG_RUNTIME_DIR")
    if not platform.startswith("linux") or not run or not runtime or not os.path.exists(os.path.join(runtime, "bus")):
        return cmd
    gb = float(memory_max_gb)
    return [
        run,
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        "-p",
        f"MemoryMax={gb:g}G",
        "-p",
        "MemorySwapMax=0",
        "--",
        *cmd,
    ]


def load(model, models_dir, popen=subprocess.Popen):
    name = model.options.get("worker")
    if not name:
        raise RunError(f"model {model.key} names no worker in models.toml (options.worker)")
    script = os.path.join(WORKERS, f"{name}.py")
    if not os.path.isfile(script):
        raise RunError(f"no worker script {script}")
    root, exe = python_of(model, models_dir)
    if not os.path.isfile(exe):
        raise RunError(
            f"the venv for {model.key} is not set up: no {exe} (run scripts/setup_worker_venv.sh {os.path.basename(root)})"
        )
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=os.environ.get("HF_HOME") or os.path.join(models_dir, "hf"))
    own = (
        os.path.realpath(sys.prefix) + os.sep
    )  # the service's venv: its CUDA libraries must not reach a worker that brings its own
    inherited = [
        p
        for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if p and not os.path.realpath(p).startswith(own)
    ]
    env["LD_LIBRARY_PATH"] = os.pathsep.join([*cuda_libs(root), *inherited])
    if model.options.get("cpu_threads"):
        n = str(int(model.options["cpu_threads"]))
        env.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n)
    # Run as a script (not -I or -P): Python puts the script's folder on sys.path, which is how workers import workers/protocol.py.
    w = Worker(capped([exe, "-u", script], model.options.get("memory_max_gb"), env), root + ".log", env, popen)
    r = w.ask(dict(op="load", model=model.to_json(), models_dir=models_dir))
    if not r.get("ok"):
        w.close()
        raise RunError(f"{model.key} could not load: {r.get('error')}")
    # how long one job may take before the worker is stopped: models.toml options.timeout_s (default 30 min); a model that processes whole
    # videos frame by frame (SwinIR, the video diffusion engines) needs hours, not the half hour that suits speech or a picture
    timeout = float(model.options.get("timeout_s") or DEFAULT_TIMEOUT_S)
    return dict(key=model.key, worker=w, info=r.get("result") or {}, timeout_s=timeout)


def run(handle, params):
    out_dir = os.path.join(settings.data_dir(), "generated", datetime.date.today().isoformat())
    os.makedirs(out_dir, exist_ok=True)
    r = handle["worker"].ask(
        dict(op="run", params={**params, "out_dir": out_dir}), timeout=handle.get("timeout_s", DEFAULT_TIMEOUT_S)
    )
    if r.get("ok"):
        return r.get("result")
    if r.get("params"):
        raise RunError(r.get("error") or "bad params")
    raise RuntimeError(
        r.get("error") or "the worker failed"
    )  # the scheduler unloads the model (ends the worker) and loads it fresh next time


def unload(handle):
    w = handle.pop("worker", None)
    if w:
        w.close()
