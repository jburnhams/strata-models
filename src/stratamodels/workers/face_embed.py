"""Identity embeddings of faces already found (role `face-embed`): one worker, several recognisers, so an eval can compare them on the same
faces. A face is `{path, box?, kps?}`; it is aligned to 112x112 on its 5 landmarks (the ArcFace template, as `face_judge.py` does), embedded,
and answered as `{faces: [{bbox, embedding, norm?}], model}` so the face metrics (`verification_auc`, `tar_at_far1`, ...) read it as they
read the `faces` role's output.

Engines (model option `engine`):
  - `onnx`: an InsightFace recognition network (`weights`, relative to the models folder; buffalo_l's `w600k_r50.onnx`, antelopev2's
    `glintr100.onnx`), run with onnxruntime on CUDA when it has it.
  - `adaface`: AdaFace IR-101 through `face_judge.py` (also answers the pre-normalisation `norm`).

Run in the `face-judge` venv (scripts/setup_worker_venv.sh face-judge), which has torch for AdaFace and onnxruntime for the rest."""

import os

import face_judge as FJ
from protocol import serve

M: dict = {}


def load(model, models_dir):
    opts = model.get("options") or {}
    engine = str(opts.get("engine") or "onnx")
    M.clear()
    M["engine"] = engine
    M["name"] = model.get("key") or model.get("name") or engine
    if engine == "adaface":
        info = FJ.load(model, models_dir)
        M["device"] = info["device"]
        return info
    if engine != "onnx":
        raise RuntimeError(f"unknown engine {engine!r}")
    try:
        import torch  # noqa: F401  # loads the CUDA 12 libraries onnxruntime's CUDA provider looks for (the venv has them from torch's wheels)
    except ImportError:
        pass
    import onnxruntime as ort

    weights = FJ._resolve_path(opts.get("weights"), models_dir, "")
    if not os.path.isfile(weights):
        raise RuntimeError(f"recognition weights not found at {weights}")
    have = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have]
    M["session"] = ort.InferenceSession(weights, providers=providers)
    M["input"] = M["session"].get_inputs()[0].name
    M["device"] = (
        "cuda" if M["session"].get_providers()[0] == "CUDAExecutionProvider" else "cpu"
    )  # what it got, not what it asked for
    return dict(device=M["device"], engine=engine, weights=os.path.basename(weights))


def onnx_tensor(crops):
    """Aligned 112x112 BGR crops -> RGB, `(x - 127.5) / 127.5`, NCHW float32 (InsightFace's recognition input)."""
    import numpy as np

    arr = np.stack(crops, axis=0)[:, :, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(np.transpose((arr - 127.5) / 127.5, (0, 3, 1, 2)))


def embed_onnx(crops):
    import numpy as np

    out = M["session"].run(None, {M["input"]: onnx_tensor(crops)})[0].astype(np.float64)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return [(out[i].tolist(), None) for i in range(len(crops))]


def run(params):
    items = FJ._items(params)
    by_path: dict = {}
    for idx, (path, kps, box) in enumerate(items):
        by_path.setdefault(path, []).append((idx, kps, box))
    crops: list = [None] * len(items)
    for path, group in by_path.items():
        bgr = FJ.read_bgr(path)
        for idx, kps, box in group:
            crops[idx] = FJ.align_face(bgr, kps=kps, box=box)
        del bgr
    embed = FJ.embed_batch if M.get("engine") == "adaface" else embed_onnx
    results = []
    for start in range(0, len(crops), FJ.BATCH):
        for emb, norm in embed(crops[start : start + FJ.BATCH]):
            results.append((emb, norm))
    faces = []
    for (emb, norm), (_, _, box) in zip(results, items, strict=True):
        f = dict(embedding=emb)
        if box:  # no box, no bbox: the metrics count a face they cannot place as not found
            f["bbox"] = list(box)
        if norm is not None:
            f["norm"] = norm
        faces.append(f)
    if "items" in params:
        return dict(items=[dict(faces=[f]) for f in faces], model=M.get("name"), device=M.get("device"))
    return dict(faces=faces, model=M.get("name"), device=M.get("device"))


if __name__ == "__main__":
    serve(load, run)
