import jax.numpy as jnp
import numpy as np

from ddpm.dataset import list_image_paths, load_dataset, unnormalize_to_uint8


def test_sample_images_present(sample_data_dir):
    paths = list_image_paths(sample_data_dir)
    assert len(paths) > 0, "expected sample images in data/samples (run scripts/make_sample_data.py)"
    assert all(p.suffix.lower() == ".png" for p in paths)


def test_load_dataset_shape_and_range(sample_data_dir):
    images = load_dataset(sample_data_dir, image_size=32)
    n = len(list_image_paths(sample_data_dir))

    assert images.shape == (n, 32, 32, 3)
    assert images.dtype == jnp.float32
    assert float(images.min()) >= -1.0 - 1e-5
    assert float(images.max()) <= 1.0 + 1e-5


def test_unnormalize_round_trip(sample_data_dir):
    images = load_dataset(sample_data_dir, image_size=16)
    uint8_images = unnormalize_to_uint8(images)

    assert uint8_images.dtype == np.uint8
    assert uint8_images.shape == images.shape
    assert uint8_images.min() >= 0 and uint8_images.max() <= 255
