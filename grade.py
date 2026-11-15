"""Give a camera JPG the site's film look and export it at web size.

Run: uv run --with pillow --with numpy grade.py <original.jpg> <photos/NN.jpg> [more pairs...]
"""
import sys

import numpy as np
from PIL import Image, ImageOps

LONG_EDGE = 2400
MAX_GAIN = 1.8  # a night frame must stay a night frame


def grade(src, dst):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((LONG_EDGE, LONG_EDGE), Image.LANCZOS)
    x = np.asarray(im, dtype=np.float32) / 255
    h, w, _ = x.shape

    # Exposure: stretch the tones so that each frame uses the full range.
    luma = x @ np.float32([0.299, 0.587, 0.114])
    lo, hi = np.percentile(luma, [0.5, 99.5])
    x = np.clip((x - lo) * min(1 / max(hi - lo, 1e-3), MAX_GAIN), 0, 1)

    # Contrast: an S-curve, then lifted blacks as on a print.
    x += 0.55 * (x * x * (3 - 2 * x) - x)
    x = 0.035 + 0.965 * x

    # Colour: less saturation, cool shadows, warm highlights.
    luma = (x @ np.float32([0.299, 0.587, 0.114]))[..., None]
    x = luma + 0.82 * (x - luma)
    x += (1 - luma) ** 2 * np.float32([-0.015, 0.008, 0.03])
    x += luma**2 * np.float32([0.03, 0.012, -0.03])

    # Vignette and grain. The seed is fixed so that a second export is identical.
    yy, xx = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    x *= (1 - 0.16 * np.clip(xx**2 + yy**2 - 0.35, 0, None))[..., None]
    x += np.random.default_rng(0).normal(0, 0.028, (h, w, 1)).astype(np.float32)

    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    assert max(out.size) <= LONG_EDGE
    out.save(dst, quality=84, optimize=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, __doc__
    for src, dst in zip(args[::2], args[1::2]):
        grade(src, dst)
        print(dst)
