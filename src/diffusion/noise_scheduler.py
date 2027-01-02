
import jax.numpy as jnp


def create_noise_schedule(
    num_timesteps=1000,
    beta_start=0.0001,
    beta_end=0.02
):

    betas = jnp.linspace(
        beta_start,
        beta_end,
        num_timesteps
    )

    alphas = 1.0 - betas
    alpha_bars = jnp.cumprod(alphas)

    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars
    }


def add_noise(clean_images, timesteps, noise, alpha_bars):

    # Get cumulative alpha for each image's timestep
    alpha_bar_t = alpha_bars[timesteps]

    # Reshape for broadcasting across image dimensions
    alpha_bar_t = alpha_bar_t.reshape(-1, 1, 1, 1)

    # Apply forward diffusion equation
    noisy_images = (
        jnp.sqrt(alpha_bar_t) * clean_images
        +
        jnp.sqrt(1.0 - alpha_bar_t) * noise
    )

    return noisy_images
