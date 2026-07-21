import jax
import jax.numpy as jnp

from ddpm import UNet


def test_unet_forward_shape_preserved(rng):
    model = UNet(image_channels=3, base_channels=8, channel_mults=(1, 2, 4))
    x = jnp.zeros((2, 32, 32, 3))
    t = jnp.array([0, 5], dtype=jnp.int32)

    params = model.init(rng, x, t)["params"]
    out = model.apply({"params": params}, x, t)

    assert out.shape == x.shape


def test_unet_handles_odd_number_of_levels(rng):
    model = UNet(image_channels=1, base_channels=4, channel_mults=(1, 2))
    x = jnp.zeros((1, 16, 16, 1))
    t = jnp.array([3], dtype=jnp.int32)

    params = model.init(rng, x, t)["params"]
    out = model.apply({"params": params}, x, t)

    assert out.shape == x.shape


def test_unet_output_depends_on_timestep(rng):
    model = UNet(image_channels=3, base_channels=8, channel_mults=(1, 2))
    x = jax.random.normal(rng, (1, 16, 16, 3))
    params = model.init(rng, x, jnp.array([0], dtype=jnp.int32))["params"]

    out_t0 = model.apply({"params": params}, x, jnp.array([0], dtype=jnp.int32))
    out_t_late = model.apply({"params": params}, x, jnp.array([99], dtype=jnp.int32))

    assert not bool(jnp.allclose(out_t0, out_t_late))
