import jax
import jax.numpy as jnp

from ddpm import UNet, make_schedule, p_losses, p_sample_loop, q_sample
from ddpm.dataset import load_dataset


def test_q_sample_shape_and_dtype(sample_data_dir, rng):
    images = load_dataset(sample_data_dir, image_size=16)[:4]
    schedule = make_schedule(timesteps=50, schedule="linear")

    t = jnp.zeros((images.shape[0],), dtype=jnp.int32)
    noise = jax.random.normal(rng, images.shape)
    x_t = q_sample(schedule, images, t, noise)

    assert x_t.shape == images.shape
    assert x_t.dtype == images.dtype


def test_q_sample_at_t0_is_close_to_original(sample_data_dir, rng):
    """With tiny beta_0, x_t at t=0 should barely differ from x_0."""
    images = load_dataset(sample_data_dir, image_size=16)[:2]
    schedule = make_schedule(timesteps=50, schedule="linear")

    t = jnp.zeros((images.shape[0],), dtype=jnp.int32)
    noise = jax.random.normal(rng, images.shape)
    x_t = q_sample(schedule, images, t, noise)

    assert float(jnp.abs(x_t - images).mean()) < 0.5


def test_p_losses_is_finite_scalar(sample_data_dir, rng):
    images = load_dataset(sample_data_dir, image_size=16)[:4]
    schedule = make_schedule(timesteps=50, schedule="linear")
    model = UNet(image_channels=3, base_channels=8, channel_mults=(1, 2))

    init_rng, t_rng, noise_rng = jax.random.split(rng, 3)
    params = model.init(init_rng, images, jnp.zeros((images.shape[0],), dtype=jnp.int32))["params"]

    t = jax.random.randint(t_rng, (images.shape[0],), 0, 50)
    noise = jax.random.normal(noise_rng, images.shape)
    loss = p_losses(schedule, model.apply, params, images, t, noise)

    assert loss.shape == ()
    assert bool(jnp.isfinite(loss))


def test_p_sample_loop_produces_correct_shape(sample_data_dir, rng):
    """End-to-end reverse sampling with a tiny model/schedule, sized for a fast test."""
    images = load_dataset(sample_data_dir, image_size=16)
    schedule = make_schedule(timesteps=5, schedule="linear")
    model = UNet(image_channels=3, base_channels=8, channel_mults=(1, 2))

    init_rng, sample_rng = jax.random.split(rng)
    params = model.init(init_rng, images[:1], jnp.zeros((1,), dtype=jnp.int32))["params"]

    generated = p_sample_loop(schedule, model.apply, params, shape=(2, 16, 16, 3), rng=sample_rng)

    assert generated.shape == (2, 16, 16, 3)
    assert bool(jnp.all(jnp.isfinite(generated)))
