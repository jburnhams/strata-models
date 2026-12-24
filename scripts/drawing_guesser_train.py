"""Retrain strata-pen's drawing guessers (the browser's and its server's) on this machine's GPU, under a lease.

    uv run python scripts/drawing_guesser_train.py --pen <strata-pen checkout> [--children <folder>] [--captured <folder>]

The models and their trainer are strata-pen's (`tools/train_guesser.py`; its `docs/guessing-models.md` has the data,
licences and results). This takes the lease and runs `train_guesser.py all`, which fetches Google's Quick, Draw!
drawings (CC BY 4.0, 7 GB) into --data, writes `web/src/recognise/models/drawings*.json` into that checkout (commit
them there) and `guesser.onnx` with its labels into `<data>/export/`. Use a checkout or worktree that is not the
deployed app. About four hours on an RTX 3060, at low priority so other GPU work goes first.

`--captured` is our own drawings: one `<thing>.ndjson` per thing, lines of Quick, Draw!'s simplified shape
(`{"recognized": true, "drawing": [[xs, ys], ...]}`). The things must be ones Quick, Draw! has. They are private:
they stay on this machine. `--children` takes the CSVs of Long et al.'s children's drawings, which are treated as
non-commercial: read the licence note in strata-pen before publishing anything trained with them.
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))
import strata_models_client as sm


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--pen", type=Path, required=True)
    args.add_argument("--children", type=Path)
    args.add_argument("--captured", type=Path)
    args.add_argument("--data", type=Path, default=Path.home() / "models" / "drawing-guesser")
    given = args.parse_args()
    trainer = given.pen.resolve() / "tools" / "train_guesser.py"
    if not trainer.is_file():
        args.error(f"no {trainer}")

    command = ["uv", "run", str(trainer), "all", "--data", str(given.data.resolve())]
    for name, folder in (("--children", given.children), ("--captured", given.captured)):
        if folder:
            if not folder.is_dir():
                args.error(f"no folder {folder}")
            command += [name, str(folder.resolve())]
    with sm.gpu_lease("strata-pen", vram_gb=6, note="train drawing guessers", priority="low", required=True):
        sys.exit(subprocess.run(command, cwd=given.pen).returncode)


if __name__ == "__main__":
    main()
