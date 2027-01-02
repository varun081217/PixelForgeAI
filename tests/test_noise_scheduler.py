
import jax
import jax.numpy as jnp

from src.diffusion.noise_scheduler import (
    create_noise_schedule,
    add_noise
)


def test_noise_schedule_shapes():
    schedule = create_noise_schedule()

    assert schedule["betas"].shape == (1000,)
    assert schedule["alphas"].shape == (1000,)
    assert schedule["alpha_bars"].shape == (1000,)


def test_noise_schedule_values():
    schedule = create_noise_schedule()

    assert jnp.all(schedule["betas"] > 0)
    assert jnp.all(schedule["betas"] < 1)
    assert jnp.all(schedule["alphas"] > 0)
    assert jnp.all(schedule["alpha_bars"] > 0)

    assert jnp.all(
        jnp.diff(schedule["alpha_bars"]) < 0
    )


def test_add_noise_shape_and_finite_values():
    schedule = create_noise_schedule()

    clean_images = jnp.ones((4, 128, 128, 3))
    noise = jax.random.normal(
        jax.random.PRNGKey(42),
        clean_images.shape
    )

    timesteps = jnp.array([0, 100, 500, 999])

    noisy_images = add_noise(
        clean_images,
        timesteps,
        noise,
        schedule["alpha_bars"]
    )

    assert noisy_images.shape == clean_images.shape
    assert jnp.all(jnp.isfinite(noisy_images))


def test_add_noise_matches_formula():
    schedule = create_noise_schedule()

    clean_images = jnp.ones((2, 8, 8, 3))
    noise = jnp.zeros_like(clean_images)

    timesteps = jnp.array([0, 999])

    noisy_images = add_noise(
        clean_images,
        timesteps,
        noise,
        schedule["alpha_bars"]
    )

    expected = jnp.sqrt(
        schedule["alpha_bars"][timesteps]
    ).reshape(-1, 1, 1, 1) * clean_images

    assert jnp.allclose(noisy_images, expected)
