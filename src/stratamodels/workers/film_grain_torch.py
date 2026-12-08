"""The Boolean grain model of film_grain.py on a torch device (the card, or the CPU for a test): the same algorithm, per-pixel arithmetic, hashing
and lookups, so a full-resolution frame takes seconds on the card where numpy takes minutes. Kept apart from film_grain.py, which is numpy only
and covered by the unit suite; this one needs torch (the video worker's venv has it) and is covered by tests/gpu.

The grain is a different pattern from numpy's for the same seed (torch's generator is not numpy's) with the same statistics: the cell hash is
identical, the Monte Carlo sample positions are not. Written fresh from Newson et al. 2017, like film_grain.py."""

import math

import torch

_MASK = 0xFFFFFFFF
_MAX_GRAINS = 3  # as film_grain._MAX_GRAINS
_EPS = 1e-4
_ELEMENTS = 8_000_000  # a chunk of rows is about this many (pixel, sample) pairs: ~1 GB of working set on the card


def _srgb_to_linear(x):
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _hash(ci, cj, salt, seed):
    """film_grain._hash on int64 tensors: products wrap in 64 bits, which keeps the low 32 that the mask keeps, so the result is the same."""
    h = ((ci & _MASK) * 0x9E3779B1) ^ ((cj & _MASK) * 0x85EBCA77) ^ ((salt * 0xC2B2AE3D + seed) & _MASK)
    h = (h & _MASK) ^ ((h & _MASK) >> 15)
    h = ((h * 0x2C1B3C6D) & _MASK) ^ (((h * 0x2C1B3C6D) & _MASK) >> 12)
    h = ((h * 0x297A2D39) & _MASK) ^ (((h * 0x297A2D39) & _MASK) >> 15)
    return h


def _uniform(ci, cj, salt, seed):
    return (_hash(ci, cj, salt, seed) >> 8).float() / float(1 << 24)


def _count(mean, u):
    count = torch.zeros_like(mean, dtype=torch.int8)
    term = torch.exp(-mean)
    cdf = term.clone()
    for k in range(1, _MAX_GRAINS + 1):
        count += (u > cdf).to(torch.int8)
        term = term * mean / k
        cdf = cdf + term
    return count


def boolean_grid(y, seed, size, blur, samples, scale, device="cuda"):
    """Coverage minus light on the grain grid, (ceil(h / scale), ceil(w / scale)) float32 numpy, from `y` (h x w display luma, numpy)."""
    h, w = y.shape
    gh, gw = -(-h // scale), -(-w // scale)
    with torch.no_grad():
        lin = _srgb_to_linear(torch.from_numpy(y).to(device))
        lin = torch.nn.functional.pad(lin[None, None], (0, gw * scale - w, 0, gh * scale - h), mode="replicate")[0, 0]
        u = lin.reshape(gh, scale, gw, scale).mean(dim=(1, 3)).clamp(0.0, 1.0 - _EPS)
        lam = -torch.log1p(-u) / (math.pi * size * size)
        delta = size
        s32 = int(seed) & _MASK
        gen = torch.Generator(device=device)
        gen.manual_seed(s32 + 1)
        cov = torch.empty((gh, gw), dtype=torch.float32, device=device)
        rows = max(1, _ELEMENTS // (gw * samples * 9))
        xs = torch.arange(gw, dtype=torch.float32, device=device) + 0.5
        for r0 in range(0, gh, rows):
            r1 = min(gh, r0 + rows)
            ys = torch.arange(r0, r1, dtype=torch.float32, device=device)[:, None, None] + 0.5
            px = xs[None, :, None] + blur * torch.randn((r1 - r0, gw, samples), generator=gen, device=device)
            py = ys + blur * torch.randn((r1 - r0, gw, samples), generator=gen, device=device)
            ci0 = torch.floor(px / delta).long()
            cj0 = torch.floor(py / delta).long()
            covered = torch.zeros(px.shape, dtype=torch.bool, device=device)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ci, cj = ci0 + di, cj0 + dj
                    cx = ((ci + 0.5) * delta).long().clamp(0, gw - 1)
                    cy = ((cj + 0.5) * delta).long().clamp(0, gh - 1)
                    mean = lam[cy, cx] * delta * delta
                    n = _count(mean, _uniform(ci, cj, 0, s32))
                    for k in range(_MAX_GRAINS):
                        gx = (ci + _uniform(ci, cj, 2 * k + 1, s32)) * delta
                        gy = (cj + _uniform(ci, cj, 2 * k + 2, s32)) * delta
                        covered |= (n > k) & ((px - gx) ** 2 + (py - gy) ** 2 <= size * size)
            cov[r0:r1] = covered.float().mean(dim=2)
        return (cov - u).cpu().numpy()
