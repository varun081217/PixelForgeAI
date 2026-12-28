
import jax
import jax.numpy as jnp

from src.models.text_encoder import TextEncoder


def test_text_encoder_output_shape():

    tokens = jnp.ones((2, 128), dtype=jnp.int32)

    model = TextEncoder()

    variables = model.init(
        jax.random.key(0),
        tokens
    )

    output = model.apply(
        variables,
        tokens
    )

    assert output.shape == (2, 128, 256)


def test_text_encoder_finite_values():

    tokens = jnp.ones((2, 128), dtype=jnp.int32)

    model = TextEncoder()

    variables = model.init(
        jax.random.key(1),
        tokens
    )

    output = model.apply(
        variables,
        tokens
    )

    assert jnp.isfinite(output).all()


def test_text_encoder_parameter_count():

    tokens = jnp.ones((1, 128), dtype=jnp.int32)

    model = TextEncoder()

    variables = model.init(
        jax.random.key(2),
        tokens
    )

    parameter_count = sum(
        x.size
        for x in jax.tree_util.tree_leaves(variables["params"])
    )

    assert parameter_count == 3258624
