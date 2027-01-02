
import jax
import jax.numpy as jnp
import optax

from src.training.train_step import make_jitted_train_step
from src.diffusion.noise_scheduler import create_noise_schedule


class DummyModel:

    def apply(self, variables, images, token_ids, timesteps):
        return images * variables["params"]["scale"]


def test_jitted_train_step():

    model = DummyModel()

    params = {
        "scale": jnp.array(0.5)
    }

    optimizer = optax.adamw(learning_rate=1e-4)
    opt_state = optimizer.init(params)

    schedule = create_noise_schedule()

    compiled_step = make_jitted_train_step(
        model,
        optimizer
    )

    images = jnp.ones((2, 8, 8, 3))
    tokens = jnp.ones((2, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 500])

    new_params, new_opt_state, loss, rng = compiled_step(
        params,
        opt_state,
        images,
        tokens,
        timesteps,
        schedule["alpha_bars"],
        jax.random.PRNGKey(42)
    )

    loss.block_until_ready()

    assert jnp.isfinite(loss)
    assert not jnp.allclose(
        params["scale"],
        new_params["scale"]
    )

    assert new_opt_state is not None
    assert rng is not None
