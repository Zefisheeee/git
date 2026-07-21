#!/usr/bin/env python3
"""Train the DDPM noise-prediction UNet on the sample images in data/samples/."""

import argparse
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ddpm import UNet, make_schedule, p_losses  # noqa: E402
from ddpm.dataset import load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def create_train_state(rng, model: UNet, image_size: int, learning_rate: float) -> train_state.TrainState:
    dummy_x = jnp.zeros((1, image_size, image_size, model.image_channels))
    dummy_t = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(rng, dummy_x, dummy_t)["params"]
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


@jax.jit
def train_step(state: train_state.TrainState, schedule, batch: jnp.ndarray, rng: jax.Array):
    t_rng, noise_rng = jax.random.split(rng)
    timesteps = schedule.betas.shape[0]
    t = jax.random.randint(t_rng, (batch.shape[0],), 0, timesteps)
    noise = jax.random.normal(noise_rng, batch.shape)

    def loss_fn(params):
        return p_losses(schedule, state.apply_fn, params, batch, t, noise)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "samples")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "model.pkl")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images = load_dataset(args.data_dir, image_size=args.image_size)
    print(f"loaded {images.shape[0]} images of size {images.shape[1]}x{images.shape[2]}")

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)

    model = UNet(image_channels=3, base_channels=args.base_channels)
    schedule = make_schedule(timesteps=args.timesteps, schedule=args.schedule)
    state = create_train_state(init_rng, model, args.image_size, args.learning_rate)

    num_images = images.shape[0]
    for epoch in range(args.epochs):
        rng, shuffle_rng = jax.random.split(rng)
        perm = jax.random.permutation(shuffle_rng, num_images)
        epoch_loss = 0.0
        num_batches = 0

        start = time.time()
        for i in range(0, num_images, args.batch_size):
            batch_idx = perm[i : i + args.batch_size]
            batch = images[batch_idx]
            rng, step_rng = jax.random.split(rng)
            state, loss = train_step(state, schedule, batch, step_rng)
            epoch_loss += float(loss)
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"epoch {epoch + 1}/{args.epochs}  loss={avg_loss:.4f}  ({time.time() - start:.1f}s)")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with open(args.checkpoint, "wb") as f:
        pickle.dump(
            {
                "params": state.params,
                "model_config": {
                    "image_channels": model.image_channels,
                    "base_channels": model.base_channels,
                    "channel_mults": model.channel_mults,
                    "time_emb_dim": model.time_emb_dim,
                },
                "schedule_config": {"timesteps": args.timesteps, "schedule": args.schedule},
                "image_size": args.image_size,
            },
            f,
        )
    print(f"saved checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
