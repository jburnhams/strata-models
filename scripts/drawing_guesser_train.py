"""Retrain strata-pen's in-browser drawing guesser on this machine's GPU, under a lease from the running service.

    uv run python scripts/drawing_guesser_train.py --pen <strata-pen checkout> [--captured <folder>] [--count 5000] [--epochs 20]

The model and its trainer are strata-pen's (`tools/train_recognisers.py`: the same drawing code as the browser, so
the two cannot drift); this fetches Google's Quick, Draw! drawings (CC BY 4.0), takes the lease and runs it, which
writes `web/src/recognise/models/drawings*.json` into that checkout. Commit them there. Use a checkout or worktree
that is not the deployed app.

`--captured` is our own drawings: one `<thing>.ndjson` per thing, lines of Quick, Draw!'s simplified shape
(`{"recognized": true, "drawing": [[xs, ys], ...]}`). The things must be ones Quick, Draw! has. They are private:
they stay on this machine. About 80 minutes on an RTX 3060 at the defaults (15 of them drawing the pictures on the CPU).
"""

import argparse
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))
import strata_models_client as sm

CATEGORIES = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
DRAWINGS = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
BYTES = 4_000_000  # of each thing's file: enough for --count 5000


def fetch(folder: Path, name: str) -> None:
    """The first BYTES of one thing's drawings, cut at the last whole line; a file already there is kept."""
    path = folder / f"{name}.ndjson"
    if path.exists():
        return
    request = urllib.request.Request(
        DRAWINGS + urllib.parse.quote(name) + ".ndjson", headers={"Range": f"bytes=0-{BYTES - 1}"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 3:
                raise
    part = path.with_suffix(".part")
    part.write_bytes(data[: data.rfind(b"\n") + 1])
    part.replace(path)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--pen", type=Path, required=True)
    args.add_argument("--captured", type=Path)
    args.add_argument("--data", type=Path, default=Path.home() / "models" / "drawing-guesser" / "quickdraw")
    args.add_argument("--count", type=int, default=5000)
    args.add_argument("--epochs", type=int, default=20)
    given = args.parse_args()
    trainer = given.pen.resolve() / "tools" / "train_recognisers.py"
    if not trainer.is_file():
        args.error(f"no {trainer}")
    if given.captured and not given.captured.is_dir():
        args.error(f"no folder {given.captured}")

    given.data.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(CATEGORIES, timeout=60) as response:
        names = [n for n in response.read().decode().splitlines() if n]
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda n: fetch(given.data, n), names))

    command = ["uv", "run", str(trainer), "drawings", "--quickdraw", str(given.data.resolve())]
    command += ["--count", str(given.count), "--epochs", str(given.epochs)]
    if given.captured:
        command += ["--captured", str(given.captured.resolve())]
    with sm.gpu_lease("strata-pen", vram_gb=4, note="train drawing guesser", required=True):
        sys.exit(subprocess.run(command, cwd=given.pen).returncode)


if __name__ == "__main__":
    main()
