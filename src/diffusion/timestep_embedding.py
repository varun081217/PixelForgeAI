
import jax.numpy as jnp
import flax.linen as nn


class TimestepEmbedding(nn.Module):

    hidden_dim: int = 384
    frequency_dim: int = 256

    @nn.compact
    def __call__(self, timesteps):

        timesteps = jnp.asarray(
            timesteps,
            dtype=jnp.float32
        )

        half_dim = self.frequency_dim // 2

        frequencies = jnp.exp(
            -jnp.log(10000.0)
            * jnp.arange(half_dim, dtype=jnp.float32)
            / max(half_dim - 1, 1)
        )

        angles = (
            timesteps[:, None]
            * frequencies[None, :]
        )

        embeddings = jnp.concatenate(
            [jnp.sin(angles), jnp.cos(angles)],
            axis=-1
        )

        if self.frequency_dim % 2 == 1:
            embeddings = jnp.pad(
                embeddings,
                ((0, 0), (0, 1))
            )

        x = nn.Dense(self.hidden_dim * 4)(embeddings)

        x = nn.silu(x)

        x = nn.Dense(self.hidden_dim)(x)

        return x
