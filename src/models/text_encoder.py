
import jax.numpy as jnp
import flax.linen as nn


class TokenEmbedding(nn.Module):

    vocab_size: int = 259
    hidden_dim: int = 256
    max_length: int = 128

    @nn.compact
    def __call__(self, token_ids):

        token_embeddings = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.hidden_dim
        )(token_ids)

        position_embeddings = self.param(
            "position_embeddings",
            nn.initializers.normal(stddev=0.02),
            (1, self.max_length, self.hidden_dim)
        )

        embeddings = token_embeddings + position_embeddings

        return embeddings


class TransformerBlock(nn.Module):

    hidden_dim: int = 256
    num_heads: int = 4
    mlp_dim: int = 1024

    @nn.compact
    def __call__(self, x, attention_mask):

        # Multi-head self-attention
        normalized = nn.LayerNorm()(x)

        attention_output = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            out_features=self.hidden_dim,
        )(
            normalized,
            mask=attention_mask
        )

        x = x + attention_output

        # Feed-forward network
        normalized = nn.LayerNorm()(x)

        mlp_output = nn.Dense(self.mlp_dim)(normalized)
        mlp_output = nn.gelu(mlp_output)
        mlp_output = nn.Dense(self.hidden_dim)(mlp_output)

        x = x + mlp_output

        return x


class TextEncoder(nn.Module):

    vocab_size: int = 259
    hidden_dim: int = 256
    max_length: int = 128
    num_layers: int = 4
    num_heads: int = 4
    mlp_dim: int = 1024

    @nn.compact
    def __call__(self, token_ids):

        # Create padding mask
        valid_tokens = token_ids != 0

        attention_mask = nn.make_attention_mask(
            valid_tokens,
            valid_tokens,
            dtype=jnp.bool_
        )

        # Token and positional embeddings
        x = TokenEmbedding(
            vocab_size=self.vocab_size,
            hidden_dim=self.hidden_dim,
            max_length=self.max_length
        )(token_ids)

        # Transformer layers
        for i in range(self.num_layers):

            x = TransformerBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                mlp_dim=self.mlp_dim,
                name=f"transformer_block_{i}"
            )(x, attention_mask)

        # Final normalization
        x = nn.LayerNorm()(x)

        return x
