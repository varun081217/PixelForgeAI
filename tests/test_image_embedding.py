
import jax
import jax.numpy as jnp

from src.models.image_embedding import ImagePatchEmbedding


def test_image_embedding_output_shape():

    model = ImagePatchEmbedding()

    images = jnp.ones((2, 128, 128, 3))

    variables = model.init(
        jax.random.PRNGKey(0),
        images
    )

    output = model.apply(variables, images)

    assert output.shape == (2, 256, 384)


def test_image_embedding_finite_values():

    model = ImagePatchEmbedding()

    images = jax.random.normal(
        jax.random.PRNGKey(1),
        (2, 128, 128, 3)
    )

    variables = model.init(
        jax.random.PRNGKey(2),
        images
    )

    output = model.apply(variables, images)

    assert jnp.all(jnp.isfinite(output))
