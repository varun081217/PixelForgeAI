
import jax
import jax.numpy as jnp

from src.diffusion.timestep_embedding import TimestepEmbedding


def test_timestep_embedding_output_shape():

    timesteps = jnp.array([0, 100, 500, 999])

    model = TimestepEmbedding(
        hidden_dim=384,
        frequency_dim=256
    )

    variables = model.init(
        jax.random.PRNGKey(42),
        timesteps
    )

    output = model.apply(variables, timesteps)

    assert output.shape == (4, 384)


def test_timestep_embedding_finite_values():

    timesteps = jnp.array([0, 250, 500, 999])

    model = TimestepEmbedding()

    variables = model.init(
        jax.random.PRNGKey(42),
        timesteps
    )

    output = model.apply(variables, timesteps)

    assert bool(jnp.all(jnp.isfinite(output)))


def test_odd_frequency_dimension():

    timesteps = jnp.array([0, 100, 999])

    model = TimestepEmbedding(
        hidden_dim=384,
        frequency_dim=255
    )

    variables = model.init(
        jax.random.PRNGKey(42),
        timesteps
    )

    output = model.apply(variables, timesteps)

    assert output.shape == (3, 384)


def test_different_timesteps_produce_different_embeddings():

    timesteps = jnp.array([0, 500, 999])

    model = TimestepEmbedding()

    variables = model.init(
        jax.random.PRNGKey(42),
        timesteps
    )

    output = model.apply(variables, timesteps)

    assert not bool(jnp.allclose(output[0], output[1]))
    assert not bool(jnp.allclose(output[1], output[2]))
