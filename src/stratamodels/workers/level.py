"""How level a photograph is (role `photo-level`): GeoCalib (Veicht et al., ECCV 2024; cvg/GeoCalib, Apache-2.0, weights CC-BY-4.0)
reads the direction of gravity from one picture, in its own venv (`scripts/setup_worker_venv.sh geocalib`).

run params: {"path": p} or {"paths": [p, ...]} (at most 500). Each answer, in degrees:
  roll              GeoCalib's own roll of the camera
  roll_uncertainty  how unsure it is of it; over about 1.5 the estimate is not worth showing (strata-stills' measure, 2026-12-26)
  turn              what to rotate the picture by to level it, positive anticlockwise (-roll: the sign of cv2 and of Lightroom's CropAngle)
A list answers {"items": [...]}, one per path in order; a picture that cannot be read is {"error": ...} in its place.
"""

import math
import os

from protocol import ParamError, serve

M: dict = {}


def load(model: dict, models_dir: str) -> dict:
    import torch
    from geocalib import GeoCalib

    weights = os.path.join(models_dir, "geocalib", "pinhole.tar")
    if not os.path.isfile(weights):
        raise RuntimeError(f"GeoCalib weights not found at {weights}; run scripts/setup_worker_venv.sh geocalib")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    M.update(net=GeoCalib(weights=weights).to(device).eval(), device=device)
    return {"device": device}


def _image(path):
    """The picture as GeoCalib takes it: 3 x h x w floats in 0..1, upright by its EXIF orientation."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    except OSError as e:  # missing, or not a picture
        raise ParamError(f"cannot read {path}: {e}") from e
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def _level(path):
    img = _image(path).to(M["device"])
    out = M["net"].calibrate(img)
    roll = math.degrees(float(out["gravity"].roll.reshape(-1)[0]))
    unc = math.degrees(float(out["roll_uncertainty"].reshape(-1)[0]))
    return {"roll": round(roll, 3), "roll_uncertainty": round(unc, 3), "turn": round(-roll, 3)}


def run(params: dict) -> dict:
    paths = params.get("paths")
    if paths is None:
        path = params.get("path")
        if not isinstance(path, str) or not path:
            raise ParamError("path or paths is required")
        return _level(path)
    if not isinstance(paths, list) or len(paths) > 500 or not all(isinstance(p, str) and p for p in paths):
        raise ParamError("paths must be a list of at most 500 file paths")
    items = []
    for p in paths:
        try:
            items.append(_level(p))
        except ParamError as e:
            items.append({"error": str(e)})
    return {"items": items}


if __name__ == "__main__":
    serve(load, run)
