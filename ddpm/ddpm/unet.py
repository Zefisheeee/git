"""A small time-conditioned UNet used as the noise-prediction network eps_theta(x_t, t).

Built with Flax linen. Images are NHWC (Flax/JAX's default conv layout).
"""

import math

import jax.numpy as jnp
from flax import linen as nn


def _num_groups(channels: int, max_groups: int = 8) -> int:
    """Largest group count <= max_groups that evenly divides channels.

    GroupNorm requires num_groups to divide the channel count, which a fixed
    group count of 8 can't guarantee for small/odd channel widths (e.g. tests
    using base_channels=4).
    """
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalPositionEmbeddings(nn.Module):
    """Transformer-style sinusoidal embedding of the scalar timestep."""

    dim: int

    @nn.compact
    def __call__(self, time: jnp.ndarray) -> jnp.ndarray:
        half_dim = self.dim // 2
        freqs = jnp.exp(jnp.arange(half_dim) * -(math.log(10000) / (half_dim - 1)))
        args = time.astype(jnp.float32)[:, None] * freqs[None, :]
        return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


class ResidualBlock(nn.Module):
    """Conv block with GroupNorm + SiLU, injecting the timestep embedding as a bias."""

    out_channels: int

    @nn.compact
    def __call__(self, x: jnp.ndarray, time_emb: jnp.ndarray) -> jnp.ndarray:
        in_channels = x.shape[-1]

        h = nn.GroupNorm(num_groups=_num_groups(in_channels))(x)
        h = nn.silu(h)
        h = nn.Conv(self.out_channels, kernel_size=(3, 3), padding="SAME")(h)

        time_bias = nn.Dense(self.out_channels)(time_emb)
        h = h + time_bias[:, None, None, :]

        h = nn.GroupNorm(num_groups=_num_groups(self.out_channels))(h)
        h = nn.silu(h)
        h = nn.Conv(self.out_channels, kernel_size=(3, 3), padding="SAME")(h)

        if in_channels != self.out_channels:
            x = nn.Conv(self.out_channels, kernel_size=(1, 1))(x)
        return h + x


class Downsample(nn.Module):
    channels: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.Conv(self.channels, kernel_size=(4, 4), strides=(2, 2), padding="SAME")(x)


class Upsample(nn.Module):
    channels: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.ConvTranspose(self.channels, kernel_size=(4, 4), strides=(2, 2), padding="SAME")(x)


class UNet(nn.Module):
    """Small UNet: downsample path, bottleneck, upsample path with skip connections.

    Sized for the tiny (32x32-ish) sample images in this repo, not for
    production-scale image generation. The up-path mirrors the down-path
    levels in reverse, so channel counts and resolutions (including for the
    deepest, non-downsampled level) line up.
    """

    image_channels: int = 3
    base_channels: int = 64
    channel_mults: tuple = (1, 2, 4)
    time_emb_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray, timestep: jnp.ndarray) -> jnp.ndarray:
        t = SinusoidalPositionEmbeddings(self.base_channels)(timestep)
        t = nn.Dense(self.time_emb_dim)(t)
        t = nn.silu(t)
        t = nn.Dense(self.time_emb_dim)(t)

        x = nn.Conv(self.base_channels, kernel_size=(3, 3), padding="SAME")(x)

        dims = [self.base_channels] + [self.base_channels * m for m in self.channel_mults]
        num_levels = len(dims) - 1

        skips = []
        for i in range(num_levels):
            out_ch = dims[i + 1]
            is_last = i == num_levels - 1
            x = ResidualBlock(out_ch)(x, t)
            x = ResidualBlock(out_ch)(x, t)
            skips.append(x)
            if not is_last:
                x = Downsample(out_ch)(x)

        x = ResidualBlock(dims[-1])(x, t)
        x = ResidualBlock(dims[-1])(x, t)

        for i in reversed(range(num_levels)):
            in_ch, out_ch = dims[i], dims[i + 1]
            needs_upsample = i != num_levels - 1
            if needs_upsample:
                x = Upsample(out_ch)(x)
            skip = skips.pop()
            x = jnp.concatenate([x, skip], axis=-1)
            x = ResidualBlock(in_ch)(x, t)
            x = ResidualBlock(in_ch)(x, t)

        x = nn.GroupNorm(num_groups=_num_groups(self.base_channels))(x)
        x = nn.silu(x)
        x = nn.Conv(self.image_channels, kernel_size=(3, 3), padding="SAME")(x)
        return x
