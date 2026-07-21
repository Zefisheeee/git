"""Core DDPM math: noise schedule, forward (q) process, and reverse (p) sampling.

Follows Ho et al. 2020 (https://arxiv.org/abs/2006.11239) with the
epsilon-prediction parameterization and a fixed-variance reverse process.
Pure JAX: the schedule is a small pytree of jnp arrays, and every function
below is a plain (jit-able) function rather than a stateful object.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class DiffusionSchedule(NamedTuple):
    betas: jnp.ndarray
    alphas_cumprod: jnp.ndarray
    sqrt_alphas_cumprod: jnp.ndarray
    sqrt_one_minus_alphas_cumprod: jnp.ndarray
    sqrt_recip_alphas: jnp.ndarray
    posterior_variance: jnp.ndarray


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> jnp.ndarray:
    return jnp.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> jnp.ndarray:
    steps = timesteps + 1
    t = jnp.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = jnp.cos((t + s) / (1 + s) * jnp.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return jnp.clip(betas, 1e-4, 0.9999)


def make_schedule(timesteps: int = 1000, schedule: str = "linear") -> DiffusionSchedule:
    if schedule == "linear":
        betas = linear_beta_schedule(timesteps)
    elif schedule == "cosine":
        betas = cosine_beta_schedule(timesteps)
    else:
        raise ValueError(f"unknown schedule: {schedule}")

    alphas = 1.0 - betas
    alphas_cumprod = jnp.cumprod(alphas)
    alphas_cumprod_prev = jnp.concatenate([jnp.ones((1,)), alphas_cumprod[:-1]])

    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    return DiffusionSchedule(
        betas=betas,
        alphas_cumprod=alphas_cumprod,
        sqrt_alphas_cumprod=jnp.sqrt(alphas_cumprod),
        sqrt_one_minus_alphas_cumprod=jnp.sqrt(1.0 - alphas_cumprod),
        sqrt_recip_alphas=jnp.sqrt(1.0 / alphas),
        posterior_variance=posterior_variance,
    )


def _extract(values: jnp.ndarray, t: jnp.ndarray, x_shape: tuple) -> jnp.ndarray:
    """Gather per-timestep scalars in `values` at indices `t`, then reshape
    to broadcast against a batch of images with shape `x_shape`."""
    out = jnp.take(values, t)
    return out.reshape((x_shape[0],) + (1,) * (len(x_shape) - 1))


def q_sample(schedule: DiffusionSchedule, x_start: jnp.ndarray, t: jnp.ndarray, noise: jnp.ndarray) -> jnp.ndarray:
    """Sample x_t from x_0 in closed form: x_t = sqrt(a_bar_t) x_0 + sqrt(1 - a_bar_t) eps."""
    sqrt_alphas_cumprod_t = _extract(schedule.sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = _extract(schedule.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise


def p_losses(schedule: DiffusionSchedule, apply_fn, params, x_start: jnp.ndarray, t: jnp.ndarray, noise: jnp.ndarray) -> jnp.ndarray:
    """Simple noise-prediction training objective (L_simple from the paper)."""
    x_noisy = q_sample(schedule, x_start, t, noise)
    predicted_noise = apply_fn({"params": params}, x_noisy, t)
    return jnp.mean((predicted_noise - noise) ** 2)


def p_sample(schedule: DiffusionSchedule, apply_fn, params, x: jnp.ndarray, t: jnp.ndarray, t_index: int, rng: jax.Array) -> jnp.ndarray:
    """One reverse diffusion step: p(x_{t-1} | x_t)."""
    betas_t = _extract(schedule.betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = _extract(schedule.sqrt_one_minus_alphas_cumprod, t, x.shape)
    sqrt_recip_alphas_t = _extract(schedule.sqrt_recip_alphas, t, x.shape)

    predicted_noise = apply_fn({"params": params}, x, t)
    model_mean = sqrt_recip_alphas_t * (x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)

    if t_index == 0:
        return model_mean

    posterior_variance_t = _extract(schedule.posterior_variance, t, x.shape)
    noise = jax.random.normal(rng, x.shape)
    return model_mean + jnp.sqrt(posterior_variance_t) * noise


def p_sample_loop(schedule: DiffusionSchedule, apply_fn, params, shape: tuple, rng: jax.Array) -> jnp.ndarray:
    """Full reverse process from pure noise x_T down to x_0."""
    timesteps = schedule.betas.shape[0]
    batch_size = shape[0]

    rng, init_rng = jax.random.split(rng)
    img = jax.random.normal(init_rng, shape)

    for i in reversed(range(timesteps)):
        rng, step_rng = jax.random.split(rng)
        t = jnp.full((batch_size,), i, dtype=jnp.int32)
        img = p_sample(schedule, apply_fn, params, img, t, i, step_rng)

    return img


def sample(schedule: DiffusionSchedule, apply_fn, params, image_size: int, rng: jax.Array, batch_size: int = 16, channels: int = 3) -> jnp.ndarray:
    return p_sample_loop(schedule, apply_fn, params, (batch_size, image_size, image_size, channels), rng)
