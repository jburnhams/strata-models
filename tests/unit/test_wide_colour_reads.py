"""A photo tagged with a wider colour space (Display P3 here) reaches the models in sRGB."""

import base64
import io
import struct

import numpy as np
import pytest
from PIL import Image

from stratamodels.runtimes import clip, cloud, imagekind, nsfw


def srgb_curve(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def profile(colorants: tuple[tuple[float, float, float], ...], gamma: float | None = None) -> bytes:
    """A minimal matrix ICC profile: the given primaries, with a plain gamma or (None) sRGB's curve as a table."""

    def xyz(x: float, y: float, z: float) -> bytes:
        return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(v * 65536) for v in (x, y, z)))

    if gamma:
        curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(gamma * 256))
    else:
        curve = b"curv\0\0\0\0" + struct.pack(
            ">I1024H", 1024, *(round(srgb_curve(i / 1023) * 65535) for i in range(1024))
        )
    desc = b"desc\0\0\0\0" + struct.pack(">I", 3) + b"XY\0" + bytes(78)
    tags = [(b"desc", desc), (b"wtpt", xyz(0.9642, 1.0, 0.8249))]
    tags += [(n, xyz(*c)) for n, c in zip((b"rXYZ", b"gXYZ", b"bXYZ"), colorants, strict=True)]
    tags += [(n, curve) for n in (b"rTRC", b"gTRC", b"bTRC")]
    offset, table, body = 128 + 4 + 12 * len(tags), b"", b""
    for name, data in tags:
        data += bytes(-len(data) % 4)
        table += name + struct.pack(">II", offset + len(body), len(data))
        body += data
    head = bytearray(128)
    head[0:4] = struct.pack(">I", offset + len(body))
    head[8:12] = struct.pack(">I", 0x02400000)
    head[12:24] = b"mntrRGB XYZ "
    head[36:40] = b"acsp"
    head[68:80] = struct.pack(">3i", 63190, 65536, 54061)
    return bytes(head) + struct.pack(">I", len(tags)) + table + body


P3 = ((0.5151, 0.2412, -0.0011), (0.2920, 0.6922, 0.0419), (0.1571, 0.0666, 0.7841))  # D50-adapted colorants


@pytest.fixture
def p3(tmp_path):
    """A flat orange tagged Display P3, and the same picture untagged: in sRGB the tagged one is redder."""
    paths = []
    for name, extra in (("p3.jpg", {"icc_profile": profile(P3)}), ("plain.jpg", {})):
        Image.new("RGB", (64, 48), (200, 100, 60)).save(tmp_path / name, quality=95, **extra)
        paths.append(str(tmp_path / name))
    return paths


def _redder(tagged, plain):
    return tagged[..., 0].mean() - plain[..., 0].mean() > 5


def test_clip_reads_in_srgb(p3):
    assert _redder(*(clip._read_rgb(p).astype(np.float32) for p in p3))


def test_nsfw_prepares_in_srgb(p3):
    handle = dict(size=32, transform=None, mean=0.0, std=1.0)
    a, b = (nsfw._prepare(handle, p).transpose(1, 2, 0) * 255 for p in p3)
    assert _redder(a, b)


def test_imagekind_reads_in_srgb(p3):
    assert _redder(*(imagekind._read(p).astype(np.float32) for p in p3))


def test_the_copy_sent_to_a_cloud_model_is_in_srgb(p3, monkeypatch):
    monkeypatch.setattr(cloud, "MAX_B64", 0)  # force the re-encoded copy
    a, b = (
        np.asarray(Image.open(io.BytesIO(base64.b64decode(cloud.encode(p)[1]))).convert("RGB"), np.float32) for p in p3
    )
    assert _redder(a, b)
