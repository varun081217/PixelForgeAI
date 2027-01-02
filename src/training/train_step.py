
import jax
import jax.numpy as jnp
import optax

from src.diffusion.noise_scheduler import add_noise
from src.training.losses import noise_prediction_loss


def train_step(
    model,
    params,
    optimizer,
    opt_state,
    clean_images,
    token_ids,
    timesteps,
    alpha_bars,
    rng
):
    rng, noise_rng = jax.random.split(rng)

    noise = jax.random.normal(
        noise_rng,
        clean_images.shape
    )

    noisy_images = add_noise(
        clean_images,
        timesteps,
        noise,
        alpha_bars
    )

    def loss_fn(params):
        predicted_noise = model.apply(
            {"params": params},
            noisy_images,
            token_ids,
            timesteps
        )

        return noise_prediction_loss(
            predicted_noise,
            noise
        )

    loss, grads = jax.value_and_grad(loss_fn)(params)

    updates, opt_state = optimizer.update(
        grads,
        opt_state,
        params
    )

    params = optax.apply_updates(params, updates)

    return params, opt_state, loss, rng


def make_jitted_train_step(model, optimizer):

    @jax.jit
    def compiled_step(
        params,
        opt_state,
        clean_images,
        token_ids,
        timesteps,
        alpha_bars,
        rng
    ):

        rng, noise_rng = jax.random.split(rng)

        noise = jax.random.normal(
            noise_rng,
            clean_images.shape
        )

        noisy_images = add_noise(
            clean_images,
            timesteps,
            noise,
            alpha_bars
        )

        def loss_fn(params):
            predicted_noise = model.apply(
                {"params": params},
                noisy_images,
                token_ids,
                timesteps
            )

            return noise_prediction_loss(
                predicted_noise,
                noise
            )

        loss, grads = jax.value_and_grad(loss_fn)(params)

        updates, opt_state = optimizer.update(
            grads,
            opt_state,
            params
        )

        params = optax.apply_updates(params, updates)

        return params, opt_state, loss, rng

    return compiled_step
