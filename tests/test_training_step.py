
import jax
import jax.numpy as jnp
import optax

from src.training.train_step import train_step
from src.diffusion.noise_scheduler import create_noise_schedule


class DummyModel:

    def apply(self, variables, images, token_ids, timesteps):
        return images * variables["params"]["scale"]


def test_training_step_updates_parameters():

    model = DummyModel()

    params = {
        "scale": jnp.array(0.5)
    }

    optimizer = optax.adamw(learning_rate=1e-4)
    opt_state = optimizer.init(params)

    clean_images = jnp.ones((2, 8, 8, 3))
    token_ids = jnp.ones((2, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 500])

    schedule = create_noise_schedule()

    new_params, new_opt_state, loss, rng = train_step(
        model,
        params,
        optimizer,
        opt_state,
        clean_images,
        token_ids,
        timesteps,
        schedule["alpha_bars"],
        jax.random.PRNGKey(42)
    )

    assert jnp.isfinite(loss)
    assert not jnp.allclose(
        params["scale"],
        new_params["scale"]
    )


def test_training_step_returns_finite_loss():

    model = DummyModel()

    params = {"scale": jnp.array(0.5)}

    optimizer = optax.adamw(learning_rate=1e-4)
    opt_state = optimizer.init(params)

    images = jnp.ones((1, 8, 8, 3))
    tokens = jnp.ones((1, 128), dtype=jnp.int32)
    timesteps = jnp.array([500])

    schedule = create_noise_schedule()

    _, _, loss, _ = train_step(
        model,
        params,
        optimizer,
        opt_state,
        images,
        tokens,
        timesteps,
        schedule["alpha_bars"],
        jax.random.PRNGKey(123)
    )

    assert jnp.isfinite(loss)
