"""Run a model over a long input in overlapping windows and put the answers back together (the common pattern of the workers).

A model that holds its whole input on the GPU (or whose output is as long as its input) cannot take a long file in one go: BandIt's
chunked handler keeps every chunk's output on the device, so a 21-minute tape needed ~10 GiB. Cut the input into windows that share
`overlap` samples with their neighbours, run each window on its own, and add the answers together with a linear crossfade across the
shared part, dividing by the weight each sample received, so the joins leave no seam and no gain step. Only one window is on the
device at a time, and the caller keeps the answers on the CPU.

Standalone like protocol.py (numpy only): a worker script imports it with `import tiling` from its own folder.

    out = run_1d(mix, lambda seg: {"speech": model(seg), "music": ...}, size=120 * 48000, overlap=4 * 48000, after=empty_cache)
"""

import numpy as np


def spans(n, size, overlap):
    """(start, end) windows covering 0..n: each `size` long except possibly the last (which ends at n), and each shares exactly
    `overlap` samples with the next, so no window repeats most of its neighbour's work."""
    if size <= 0 or n <= size:
        return [(0, n)]
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in [0, size): {overlap} vs {size}")
    step = size - overlap
    out = []
    s = 0
    while True:
        out.append((s, min(s + size, n)))
        if s + size >= n:
            return out
        s += step


def scaled_outer(wh, ww, scale):
    """The 2-D weight of a tile whose model output is `scale` times its input: outer(wh, ww) with each sample repeated scale x scale."""
    import numpy as np

    w = np.outer(np.asarray(wh, np.float32), np.asarray(ww, np.float32))
    return np.kron(w, np.ones((int(scale), int(scale)), np.float32))


def weights(length, overlap, fade_in, fade_out):
    """Per-sample weight for one window: 1, ramping linearly from 0 over `overlap` samples at a side that has a neighbour."""
    w = np.ones(length, np.float32)
    ov = min(int(overlap), length // 2)
    if ov > 0 and fade_in:
        w[:ov] = np.linspace(0.0, 1.0, ov + 2, dtype=np.float32)[1:-1]
    if ov > 0 and fade_out:
        w[length - ov :] = np.minimum(w[length - ov :], np.linspace(1.0, 0.0, ov + 2, dtype=np.float32)[1:-1])
    return w


def run_1d(x, fn, size, overlap, after=None):
    """`fn(window) -> {name: array of the window's length}` over `x` (1-D) in windows; returns {name: float32 array of len(x)}.

    `after()` runs between windows (for example torch.cuda.empty_cache) so each window starts with the room the last one left."""
    x = np.asarray(x, np.float32).reshape(-1)
    n = len(x)
    if n <= size or size <= 0:
        return {k: np.asarray(v, np.float32).reshape(-1)[:n] for k, v in fn(x).items()}
    ov = min(int(overlap), size // 4)
    acc = {}
    wsum = np.zeros(n, np.float32)
    parts = spans(n, size, ov)
    for i, (s, e) in enumerate(parts):
        out = fn(x[s:e])
        w = weights(e - s, ov, fade_in=i > 0, fade_out=i < len(parts) - 1)
        for k, v in out.items():
            v = np.asarray(v, np.float32).reshape(-1)
            if len(v) != e - s:
                raise ValueError(f"window {s}:{e} answered {len(v)} samples for {k!r}, expected {e - s}")
            if k not in acc:
                acc[k] = np.zeros(n, np.float32)
            acc[k][s:e] += v * w
        wsum[s:e] += w
        if after is not None:
            after()
    den = np.maximum(wsum, 1e-6)
    return {k: (a / den).astype(np.float32) for k, a in acc.items()}
