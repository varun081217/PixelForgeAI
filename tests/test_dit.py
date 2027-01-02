
import jax
import jax.numpy as jnp

from src.models.dit import DiT


def test_dit_initialization():

    model = DiT()

    images = jnp.zeros((2, 128, 128, 3))
    token_ids = jnp.ones((2, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 500])

    variables = model.init(
        jax.random.PRNGKey(42),
        images,
        token_ids,
        timesteps
    )

    assert "params" in variables


def test_dit_output_shape():

    model = DiT()

    images = jnp.zeros((2, 128, 128, 3))
    token_ids = jnp.ones((2, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 500])

    variables = model.init(
        jax.random.PRNGKey(42),
        images,
        token_ids,
        timesteps
    )

    output = model.apply(
        variables,
        images,
        token_ids,
        timesteps
    )

    assert output.shape == (2, 128, 128, 3)


def test_dit_output_is_finite():

    model = DiT()

    images = jnp.zeros((2, 128, 128, 3))
    token_ids = jnp.ones((2, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 500])

    variables = model.init(
        jax.random.PRNGKey(42),
        images,
        token_ids,
        timesteps
    )

    output = model.apply(
        variables,
        images,
        token_ids,
        timesteps
    )

    assert jnp.all(jnp.isfinite(output))


def test_dit_different_batch_sizes():

    model = DiT()

    images = jnp.zeros((1, 128, 128, 3))
    token_ids = jnp.ones((1, 128), dtype=jnp.int32)
    timesteps = jnp.array([250])

    variables = model.init(
        jax.random.PRNGKey(42),
        images,
        token_ids,
        timesteps
    )

    images = jnp.zeros((3, 128, 128, 3))
    token_ids = jnp.ones((3, 128), dtype=jnp.int32)
    timesteps = jnp.array([100, 250, 500])

    output = model.apply(
        variables,
        images,
        token_ids,
        timesteps
    )

    assert output.shape == (3, 128, 128, 3)
