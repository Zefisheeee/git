#!/usr/bin/env python3
"""Generate a small set of synthetic sample images into data/samples/.

DDPM needs *some* training images, but downloading a real dataset isn't
required to demonstrate or test the pipeline. This script deterministically
(seeded) draws simple shapes on colored backgrounds instead, so the repo is
fully self-contained and offline.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "samples"

SHAPES = ("circle", "square", "triangle", "stripes", "gradient", "rings")


def random_color(rng: np.random.Generator) -> tuple:
    return tuple(int(v) for v in rng.integers(40, 256, size=3))


def draw_shape(shape: str, size: int, rng: np.random.Generator) -> Image.Image:
    bg = random_color(rng)
    fg = random_color(rng)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    margin = size // 6
    box = (margin, margin, size - margin, size - margin)

    if shape == "circle":
        draw.ellipse(box, fill=fg)
    elif shape == "square":
        draw.rectangle(box, fill=fg)
    elif shape == "triangle":
        draw.polygon([(size // 2, margin), (margin, size - margin), (size - margin, size - margin)], fill=fg)
    elif shape == "stripes":
        stripe_width = max(2, size // 8)
        for x in range(0, size, stripe_width * 2):
            draw.rectangle((x, 0, x + stripe_width, size), fill=fg)
    elif shape == "gradient":
        arr = np.linspace(np.array(bg), np.array(fg), num=size).astype(np.uint8)
        arr = np.tile(arr[:, None, :], (1, size, 1))
        img = Image.fromarray(arr, mode="RGB")
    elif shape == "rings":
        for i, r in enumerate(range(margin, size // 2, max(2, size // 12))):
            color = fg if i % 2 == 0 else bg
            cx, cy = size // 2, size // 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=max(1, size // 32))
    else:
        raise ValueError(f"unknown shape: {shape}")

    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    for i in range(args.num_images):
        shape = SHAPES[i % len(SHAPES)]
        img = draw_shape(shape, args.image_size, rng)
        img.save(args.out_dir / f"sample_{i:03d}_{shape}.png")

    print(f"wrote {args.num_images} sample images to {args.out_dir}")


if __name__ == "__main__":
    main()
