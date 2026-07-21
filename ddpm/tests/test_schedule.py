import jax.numpy as jnp
import pytest

from ddpm import make_schedule


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
def test_schedule_shapes(schedule_name):
    schedule = make_schedule(timesteps=100, schedule=schedule_name)
    assert schedule.betas.shape == (100,)
    assert schedule.alphas_cumprod.shape == (100,)
    assert schedule.sqrt_alphas_cumprod.shape == (100,)
    assert schedule.sqrt_one_minus_alphas_cumprod.shape == (100,)


def test_betas_in_valid_range():
    schedule = make_schedule(timesteps=100, schedule="linear")
    assert bool(jnp.all(schedule.betas > 0))
    assert bool(jnp.all(schedule.betas < 1))


def test_alphas_cumprod_is_monotonically_decreasing():
    schedule = make_schedule(timesteps=100, schedule="linear")
    diffs = jnp.diff(schedule.alphas_cumprod)
    assert bool(jnp.all(diffs <= 0))


def test_no_nans():
    for name in ["linear", "cosine"]:
        schedule = make_schedule(timesteps=200, schedule=name)
        for field in schedule:
            assert bool(jnp.all(jnp.isfinite(field)))


def test_unknown_schedule_raises():
    with pytest.raises(ValueError):
        make_schedule(timesteps=10, schedule="not-a-schedule")
