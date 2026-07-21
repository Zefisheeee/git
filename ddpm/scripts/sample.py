#!/usr/bin/env python3
"""Generate images from a trained DDPM checkpoint and save them as a grid PNG."""

import argparse
import pickle
import sys
from pathlib import Path

import jax
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ddpm import UNet, make_schedule, sample  # noqa: E402
from ddpm.dataset import unnormalize_to_uint8  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def save_grid(images: np.ndarray, path: Path, cols: int = 4) -> None:
    n, h, w, c = images.shape
    rows = (n + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    for idx, img in enumerate(images):
        r, col = divmod(idx, cols)
        grid[r * h : (r + 1) * h, col * w : (col + 1) * w] = img
    Image.fromarray(grid).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "model.pkl")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "samples_output.png")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.checkpoint, "rb") as f:
        ckpt = pickle.load(f)

    model = UNet(**ckpt["model_config"])
    schedule = make_schedule(**ckpt["schedule_config"])

    rng = jax.random.PRNGKey(args.seed)
    images = sample(
        schedule,
        model.apply,
        ckpt["params"],
        image_size=ckpt["image_size"],
        rng=rng,
        batch_size=args.num_samples,
        channels=model.image_channels,
    )

    uint8_images = unnormalize_to_uint8(images)
    save_grid(uint8_images, args.out)
    print(f"saved {args.num_samples} samples to {args.out}")


if __name__ == "__main__":
    main()
