"""The colour-transfer eval: the dataset builder (another source's frames carry the look, the answer is this source's with it), the metric and what a
real colour-transfer run scores on it. Pictures are synthetic with known looks, so the right ordering is known: a method must beat the cube that
moves nothing, and keeping luma must beat matching it on a look that changes only colour."""

import importlib.util
import os

import numpy as np
import pytest
from PIL import Image

from stratamodels.evals import colour as K
from stratamodels.evals import metrics as M
from stratamodels.registry import Model
from stratamodels.runtimes import colourtransfer as T

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("colourlooks", os.path.join(ROOT, "scripts", "evals", "colour_looks.py"))
assert spec and spec.loader
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def picture(folder, name, seed):
    rng = np.random.default_rng(seed)
    base = np.clip(
        np.tile(np.linspace(0.05, 0.9, 96, dtype=np.float32), (72, 1))
        + rng.uniform(-0.04, 0.04, (72, 96)).astype(np.float32),
        0,
        1,
    )
    a = np.clip(
        base[..., None] * rng.uniform(0.85, 1.15, (72, 96, 3)).astype(np.float32) * (1.0, 0.55, 0.8)[seed - 1], 0, 1
    )  # three exposures, so a reference of another scene differs in lightness
    os.makedirs(folder, exist_ok=True)
    Image.fromarray((a * 255).round().astype(np.uint8)).save(os.path.join(folder, name))


@pytest.fixture
def dataset(tmp_path):
    src = tmp_path / "clean"
    for i in range(3):
        picture(str(src / "indoor"), f"p{i}.png", i + 1)
    return B.build(str(src), "looks-test", count=1, size=96)


def model():
    return Model(
        key="m", runtime="colour-transfer", name="n", roles=("colour-transfer",), vram_gb=0.0, options={"size": 96}
    )


def test_the_builder_pairs_each_source_with_the_next_ones_look(dataset):
    assert len(dataset.items) == 3 * len(K.LOOKS)
    it = next(i for i in dataset.items if i["id"].startswith("indoor-p0-png") and i["tags"]["kind"] == "warm")
    assert it["reference"]["reference_source"] == "indoor-p1-png"
    assert it["tags"]["content"] == "indoor"
    truth = np.asarray(Image.open(it["reference"]["truth"][0]), np.float32) / 255
    src = np.asarray(Image.open(it["input"]["source"][0]), np.float32) / 255
    assert (
        np.abs(truth - K.apply_look(src, "warm")).max() < 0.01
    )  # the answer is the footage with the look put on directly


def test_one_source_is_refused(tmp_path):
    picture(str(tmp_path / "c"), "only.png", 1)
    with pytest.raises(SystemExit, match="two sources"):
        B.build(str(tmp_path / "c"), "one", count=1, size=96)


def test_a_method_beats_the_cube_that_moves_nothing_and_keep_beats_match_on_a_colour_look(dataset, tmp_path):
    metric = M.METRICS["colour_transfer_de"]
    h = T.load(model(), "/x")

    def score(kind, **params):
        out = []
        for n, it in enumerate(i for i in dataset.items if i["tags"]["kind"] == kind):
            ans = T.run(
                h,
                dict(
                    **it["input"],
                    out_dir=str(tmp_path / f"{kind}-{sorted(params.items())!s}-{n}".replace("'", "")[:60]),
                    **params,
                ),
            )
            out.append(metric.score(it, ans, None))
        return float(np.mean(out))

    none = score("warm", max_shift=0.001)
    keep = score("warm", method="mkl", luma="keep")
    match = score("warm", method="mkl", luma="match")
    assert keep < none * 0.6
    assert (
        keep < match
    )  # the reference is another scene: matching its lightness is harm for a look that only moves colour


def test_an_unreadable_cube_or_error_scores_none(dataset):
    metric = M.METRICS["colour_transfer_de"]
    it = dataset.items[0]
    assert metric.score(it, {"cube": "/no/such.cube"}, None) is None
    assert metric.score(it, {}, None) is None
    assert metric.score(it, {"cube": "x"}, "boom") is None
