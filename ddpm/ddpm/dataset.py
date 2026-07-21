"""Loads the sample images shipped in data/samples/ into a single jnp array.

No dataset download required: this repo ships a handful of small synthetic
PNGs (see scripts/make_sample_data.py) that stand in for a real training set
and are also used as fixtures by the test suite.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def list_image_paths(data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    return sorted(p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_image(path: str | Path, image_size: int) -> np.ndarray:
    """Load one image, resize to (image_size, image_size), and scale to [-1, 1]."""
    img = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr * 2.0 - 1.0


def load_dataset(data_dir: str | Path, image_size: int = 32) -> jnp.ndarray:
    """Load every sample image into one NHWC array in [-1, 1]."""
    paths = list_image_paths(data_dir)
    if not paths:
        raise FileNotFoundError(f"no images found in {data_dir}; run scripts/make_sample_data.py first")
    images = np.stack([load_image(p, image_size) for p in paths], axis=0)
    return jnp.asarray(images)


def unnormalize_to_uint8(images: jnp.ndarray) -> np.ndarray:
    """Inverse of the [-1, 1] scaling above, for saving samples as images."""
    images = jnp.clip((images + 1.0) / 2.0, 0.0, 1.0)
    return np.asarray(images * 255.0, dtype=np.uint8)
