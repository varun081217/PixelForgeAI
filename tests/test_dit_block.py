
import jax
import jax.numpy as jnp

from src.models.dit_block import DiTBlock


def test_dit_block_output_shape():

    model = DiTBlock()

    x = jnp.ones((2, 256, 384))
    text = jnp.ones((2, 128, 256))
    timestep = jnp.ones((2, 384))
    mask = jnp.ones((2, 128), dtype=bool)

    variables = model.init(
        jax.random.PRNGKey(0),
        x, text, timestep, mask
    )

    output = model.apply(
        variables,
        x, text, timestep, mask
    )

    assert output.shape == (2, 256, 384)


def test_dit_block_zero_initialization():

    model = DiTBlock()

    x = jax.random.normal(
        jax.random.PRNGKey(1), (2, 256, 384)
    )

    text = jnp.ones((2, 128, 256))
    timestep = jnp.ones((2, 384))
    mask = jnp.ones((2, 128), dtype=bool)

    variables = model.init(
        jax.random.PRNGKey(2),
        x, text, timestep, mask
    )

    output = model.apply(
        variables,
        x, text, timestep, mask
    )

    assert jnp.allclose(output, x, atol=1e-6)


def test_dit_block_finite_values():

    model = DiTBlock()

    x = jnp.ones((2, 256, 384))
    text = jnp.ones((2, 128, 256))
    timestep = jnp.ones((2, 384))
    mask = jnp.ones((2, 128), dtype=bool)

    variables = model.init(
        jax.random.PRNGKey(3),
        x, text, timestep, mask
    )

    output = model.apply(
        variables,
        x, text, timestep, mask
    )

    assert jnp.all(jnp.isfinite(output))
