
import jax.numpy as jnp


def noise_prediction_loss(predicted_noise, target_noise):
    """
    Calculate MSE between predicted noise and actual noise.
    """

    loss = jnp.mean(
        jnp.square(predicted_noise - target_noise)
    )

    return loss
