
import jax.numpy as jnp
import flax.linen as nn


class DiTBlock(nn.Module):

    hidden_dim: int = 384
    num_heads: int = 6
    mlp_ratio: int = 4

    @nn.compact
    def __call__(self, x, text_features, timestep_embedding, text_mask=None):

        text_features = nn.Dense(
            self.hidden_dim,
            name="text_projection"
        )(text_features)

        modulation = nn.Dense(
            9 * self.hidden_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="adaLN_modulation"
        )(nn.silu(timestep_embedding))

        (
            shift_sa, scale_sa, gate_sa,
            shift_ca, scale_ca, gate_ca,
            shift_mlp, scale_mlp, gate_mlp
        ) = jnp.split(modulation, 9, axis=-1)

        normalized = nn.LayerNorm(
            epsilon=1e-6,
            name="norm1"
        )(x)

        normalized = normalized * (1 + scale_sa[:, None, :]) + shift_sa[:, None, :]

        attention = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            out_features=self.hidden_dim,
            name="self_attention"
        )(normalized)

        x = x + gate_sa[:, None, :] * attention

        normalized = nn.LayerNorm(
            epsilon=1e-6,
            name="norm2"
        )(x)

        normalized = normalized * (1 + scale_ca[:, None, :]) + shift_ca[:, None, :]

        mask = None

        if text_mask is not None:
            mask = text_mask[:, None, None, :].astype(bool)

        cross_attention = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            out_features=self.hidden_dim,
            name="cross_attention"
        )(
            inputs_q=normalized,
            inputs_kv=text_features,
            mask=mask
        )

        x = x + gate_ca[:, None, :] * cross_attention

        normalized = nn.LayerNorm(
            epsilon=1e-6,
            name="norm3"
        )(x)

        normalized = normalized * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]

        mlp = nn.Dense(
            self.hidden_dim * self.mlp_ratio,
            name="mlp_in"
        )(normalized)

        mlp = nn.gelu(mlp)

        mlp = nn.Dense(
            self.hidden_dim,
            name="mlp_out"
        )(mlp)

        x = x + gate_mlp[:, None, :] * mlp

        return x
