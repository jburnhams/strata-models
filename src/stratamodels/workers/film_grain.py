"""Film grain on finished frames (numpy only), for the video worker's `grain` engine and the `film-grain-look` eval.

The question the eval asks: what makes grain on clean, restored video look like film and not like noise added in an editor? Three
renderers, from the naive one to the physical one, so a judge can say which differences are worth their cost. All take one RGB frame
(float32, 0..1, display-encoded) and a seed, and return the same: the grain is monochrome (it changes brightness, not colour, as
a black-and-white grain or a luma-only plug-in does), so colour stays what the picture had.

  gauss    white Gaussian noise added to luma, the same everywhere: what ffmpeg's `noise` does. The baseline.
  shaped   the noise blurred to a grain size (so it has a texture and not a hiss) and scaled in linear light by the Boolean model's variance
           for the light there: none in clipped white or black, the most in bright mid-tones, which in display values is a grain that
           fades into the highlights and shows in the shadows, as film's does. Cheap: one blur and a multiply.
  boolean  Newson et al. 2017 ("Realistic film grain rendering", IPOL 2017/192), the model Lesné et al.'s neural renderer
           (Computer Graphics Forum 2025) learns to imitate: disc-shaped grains of radius `size` dropped by a Poisson process
           whose density follows the picture's light (so the mean comes back right), each pixel the share of Monte Carlo samples
           that land on a grain. Exact, slow (seconds a frame): the reference the cheaper two are judged against.

`strength` is the standard deviation of the grain in 0..255 display values on mid grey (gauss and shaped); the boolean model's
strength comes from `size` and `blur`, so its calibration is read off the eval's `luma_noise`. Frames are independent: film grain is
a new random pattern at every frame, so a seed per frame (`seed * 1_000_003 + frame`) and nothing carried between frames.

Written fresh from the paper; Lesné et al.'s code is licensed for academic research only, so none of it is used here."""

import numpy as np

METHODS = ("gauss", "shaped", "boolean")

# Luma weights (Rec. 709, the HD finish these clips end in) and the display transfer used for the physical model's light.
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
_EPS = 1e-4

# The boolean model counts at most this many grains in a cell. With the cell as big as a grain the mean count is -ln(1 - u) / pi: 0.7 at
# u = 0.9, 1.5 at u = 0.99 (94 % of cells at three or fewer) and 2.9 at u = 0.9999 (66 % at three or fewer). The cap leaves the coverage a
# little under u there (1.38 against 1.47 at u = 0.99, 2.30 against 2.93 at u = 0.9999 grains a cell), which darkens the brightest
# highlights by about 0.001 to 0.003 in linear light before the strength scaling: far below the grain itself (CodeRabbit on #269).
_MAX_GRAINS = 3


def _rng(seed):
    return np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)


def luma(rgb):
    return rgb @ _LUMA


def _gaussian_kernel(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gblur(a, sigma):
    """A separable Gaussian blur of a 2-D array (edges reflected); sigma 0 returns it as it is."""
    if sigma <= 0:
        return a
    k = _gaussian_kernel(sigma)
    r = len(k) // 2
    out = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    out = sum(w * out[:, i : i + a.shape[1]] for i, w in enumerate(k))
    out = np.pad(out, ((r, r), (0, 0)), mode="reflect")
    return sum(w * out[i : i + a.shape[0], :] for i, w in enumerate(k)).astype(np.float32)


def srgb_to_linear(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def boolean_sd(u):
    """The Boolean model's standard deviation of a pixel's coverage, up to a constant, at light `u` (linear, 0..1): variance
    (1 - u) * -ln(1 - u) (the share left uncovered times the grain density), so 0 in black and in white, the most in bright mid-tones."""
    u = np.clip(u, _EPS, 1 - _EPS)
    return np.sqrt((1 - u) * -np.log1p(-u)).astype(np.float32)


def _add_luma(rgb, delta):
    """Move the picture's brightness by `delta` (display values, per pixel) without touching its colour, and keep it in range."""
    return np.clip(rgb + delta[..., None], 0.0, 1.0)


def gauss(rgb, seed, strength=4.0, **_):
    n = _rng(seed).standard_normal(rgb.shape[:2], dtype=np.float32)
    return _add_luma(rgb, n * (strength / 255.0))


def shaped(rgb, seed, strength=4.0, size=0.8, **_):
    """`size` is the grain's blur in pixels (sigma of the Gaussian the noise goes through): 0.5 is fine, 1.5 coarse. The noise is added in
    linear light at the Boolean model's amplitude for the light there, scaled so its display value has `strength` on mid grey."""
    y = luma(rgb)
    n = _rng(seed).standard_normal(y.shape, dtype=np.float32)
    n = gblur(n, size)
    sd = float(n.std())
    n = n / sd if sd > 0 else n  # unit variance whatever the blur: `strength` means the same at every size
    u = srgb_to_linear(y)
    mid = float(srgb_to_linear(np.float32(0.5)))
    slope = (
        float(linear_to_srgb(np.float32(mid + 1e-3))) - float(linear_to_srgb(np.float32(mid - 1e-3)))
    ) / 2e-3  # display per light, at mid grey
    amp = (strength / 255.0) / slope / float(boolean_sd(np.float32(mid)))
    out = linear_to_srgb(u + n * boolean_sd(u) * amp)
    return _add_luma(rgb, out - y)


# --- the Boolean model ---------------------------------------------------------------------------------------------------------------------
def _hash(ci, cj, salt, seed):
    """A uint32 hash of a cell and a salt (an integer mix: the same cell gives the same grains, whichever pixel looks at it)."""
    h = (
        ci.astype(np.uint32) * np.uint32(0x9E3779B1)
        ^ cj.astype(np.uint32) * np.uint32(0x85EBCA77)
        ^ np.uint32((salt * 0xC2B2AE3D + seed) & 0xFFFFFFFF)
    )
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x2C1B3C6D)
    h ^= h >> np.uint32(12)
    h *= np.uint32(0x297A2D39)
    h ^= h >> np.uint32(15)
    return h


def _uniform(ci, cj, salt, seed):
    return (_hash(ci, cj, salt, seed) >> np.uint32(8)).astype(np.float32) / np.float32(1 << 24)


def _poisson_cdf_count(mean, u):
    """A Poisson count, at most _MAX_GRAINS, by inverting the CDF at the uniform `u` (vectorised: no loop over cells)."""
    count = np.zeros(mean.shape, np.int8)
    term = np.exp(-mean)
    cdf = term.copy()
    for k in range(1, _MAX_GRAINS + 1):
        count += (u > cdf).astype(np.int8)
        term = term * mean / k
        cdf = cdf + term
    return count


def _boolean_grid(y, seed, size, blur, samples, scale):
    """The Boolean model's departure from the light it was given, on the grain grid: coverage minus u, in linear light."""
    h, w = y.shape
    gh, gw = -(-h // scale), -(-w // scale)
    # the light the grain has to reproduce, on the grain grid: the mean of the pixels it covers, in linear light
    pad = np.pad(srgb_to_linear(y), ((0, gh * scale - h), (0, gw * scale - w)), mode="edge")
    u = np.clip(pad.reshape(gh, scale, gw, scale).mean(axis=(1, 3)), 0.0, 1.0 - _EPS)
    lam = -np.log1p(-u) / (np.pi * size * size)  # grains per unit area that cover a share u of the plane
    delta = size  # the cell is as big as a grain: only the 3 x 3 cells round a sample can hold a grain that reaches it
    s32 = int(seed) & 0xFFFFFFFF
    rng = _rng(seed + 1)
    cov = np.empty((gh, gw), np.float32)
    rows = max(1, int(2_000_000 // (gw * samples * 9)))  # a chunk of rows at a time keeps the working set near 100 MB
    xs = np.arange(gw, dtype=np.float32) + 0.5
    for r0 in range(0, gh, rows):
        r1 = min(gh, r0 + rows)
        ys = np.arange(r0, r1, dtype=np.float32)[:, None, None] + 0.5
        px = xs[None, :, None] + blur * rng.standard_normal((r1 - r0, gw, samples), dtype=np.float32)
        py = ys + blur * rng.standard_normal((r1 - r0, gw, samples), dtype=np.float32)
        ci0 = np.floor(px / delta).astype(np.int64)
        cj0 = np.floor(py / delta).astype(np.int64)
        covered = np.zeros(px.shape, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ci, cj = ci0 + di, cj0 + dj
                # the light at the cell, read from the grain grid at the cell's centre (clamped at the picture's edge)
                cx = np.clip(((ci + 0.5) * delta).astype(np.int64), 0, gw - 1)
                cy = np.clip(((cj + 0.5) * delta).astype(np.int64), 0, gh - 1)
                mean = (lam[cy, cx] * delta * delta).astype(np.float32)
                n = _poisson_cdf_count(mean, _uniform(ci, cj, 0, s32))
                for k in range(_MAX_GRAINS):
                    gx = (ci + _uniform(ci, cj, 2 * k + 1, s32)) * delta
                    gy = (cj + _uniform(ci, cj, 2 * k + 2, s32)) * delta
                    covered |= (n > k) & ((px - gx) ** 2 + (py - gy) ** 2 <= size * size)
        cov[r0:r1] = covered.mean(
            axis=2
        )  # the share of samples a grain covers: Newson's pixel, whose mean is u by construction
    return cov - u


def _boolean_noise(y, seed, size, blur, samples, scale, device="cpu"):
    """The grid's departure from the light, enlarged to the picture. `device` "cpu" is numpy; "cuda" (or any torch device) is
    film_grain_torch, the same model on the card."""
    h, w = y.shape
    if device == "cpu":
        grid = _boolean_grid(y, seed, size, blur, samples, scale)
    else:
        import film_grain_torch  # (needs torch: the video worker's venv has it, the unit suite's does not)

        grid = film_grain_torch.boolean_grid(y, seed, size, blur, samples, scale, device=device)
    noise = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)[:h, :w]
    if scale > 1:
        noise = gblur(noise, 0.5 * scale)  # the enlargement's blocks softened to grain, not to squares
    return noise


def boolean(rgb, seed, strength=4.0, size=0.5, blur=0.5, samples=16, scale=3, device="cpu", **_):
    """Newson's pixel-wise Monte Carlo. `size` is the grain radius and `blur` the sigma of the sampling window, both in pixels of the
    grain grid (a grain of radius `size` that is wide beside `blur` is a clump the eye sees; a small one is fine hiss); `scale` renders
    the grain on a grid `scale` times coarser than the picture and enlarges it (grain is as big as it is, and it costs `scale` squared
    less); `samples` is the number of Monte Carlo points per pixel (more is smoother and slower). The model's own contrast is far
    more than a restoration wants, so `strength` (std in 0..255 on mid grey, as the other two) scales the departure from the light:
    measured once on a mid-grey patch at the same settings."""
    y = luma(rgb)
    noise = _boolean_noise(y, seed, size, blur, samples, scale, device)
    patch = np.full((96, 96), 0.5, np.float32)
    ref = _boolean_noise(patch, 1234567, size, blur, samples, scale, device)
    lin = srgb_to_linear(patch)
    unit = float((linear_to_srgb(np.clip(lin + ref, 0, 1)) - patch).std())
    amount = (strength / 255.0) / unit if unit > 0 else 0.0
    out = linear_to_srgb(srgb_to_linear(y) + amount * noise)
    return _add_luma(rgb, out - y)


def grain_step(method, rgb, seed, params):
    """One frame through `method` (see the module's description); `params` carries strength, size, blur, samples, scale."""
    if method not in METHODS:
        raise ValueError(f"grain method is {', '.join(METHODS)}, not {method!r}")
    keep = {k: v for k, v in params.items() if k in ("strength", "size", "blur", "samples", "scale", "device")}
    return {"gauss": gauss, "shaped": shaped, "boolean": boolean}[method](rgb, seed, **keep)
