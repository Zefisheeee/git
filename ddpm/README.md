# ddpm

A small, from-scratch implementation of Denoising Diffusion Probabilistic
Models (DDPM, [Ho et al. 2020](https://arxiv.org/abs/2006.11239)) in JAX,
using Flax (linen) for the UNet and Optax for optimization.

The repo is self-contained: instead of depending on a downloaded dataset,
[scripts/make_sample_data.py](scripts/make_sample_data.py) deterministically
generates a small set of synthetic shape images into
[data/samples/](data/samples/). Those same images are committed to the repo
and used both to smoke-test training and as fixtures in the test suite.

## Layout

```
ddpm/
  diffusion.py   # beta schedule, forward (q) process, reverse (p) sampling
  unet.py        # time-conditioned UNet (Flax linen)
  dataset.py     # loads data/samples/*.png into a normalized array
scripts/
  make_sample_data.py  # generates the synthetic sample images
  train.py             # trains the UNet as a noise predictor
  sample.py            # runs the reverse process to generate new images
data/samples/    # committed sample images used for training + tests
tests/           # pytest suite, uses data/samples/ as real fixtures
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (optional) regenerate or expand the sample images
python scripts/make_sample_data.py --num-images 32

# train the noise-prediction model
python scripts/train.py --epochs 50

# generate images from the trained checkpoint
python scripts/sample.py --num-samples 8
```

## Tests

```bash
pytest tests/
```

## How it works

- **Forward process (`q`)**: fixed Gaussian noising schedule; `q_sample`
  produces `x_t` from `x_0` in closed form.
- **Reverse process (`p`)**: the UNet predicts the noise `eps` added to `x_t`;
  `p_sample_loop` iteratively denoises from pure Gaussian noise back to an
  image.
- **Training objective**: `L_simple`, the mean-squared error between the
  true and predicted noise (`p_losses`).

Everything in `ddpm/diffusion.py` is plain, jit-able functions operating on a
`DiffusionSchedule` namedtuple of precomputed schedule arrays, rather than a
stateful class — idiomatic for JAX.
