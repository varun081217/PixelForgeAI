
import jax.numpy as jnp
import flax.linen as nn

from src.models.image_embedding import ImagePatchEmbedding
from src.models.text_encoder import TextEncoder
from src.models.dit_block import DiTBlock
from src.diffusion.timestep_embedding import TimestepEmbedding


class DiT(nn.Module):

    image_size: int = 128
    patch_size: int = 8
    hidden_dim: int = 384
    text_hidden_dim: int = 256
    vocab_size: int = 259
    max_text_length: int = 128
    num_blocks: int = 8
    num_heads: int = 6

    @nn.compact
    def __call__(self, images, token_ids, timesteps):

        # 1. Convert image into patch tokens
        x = ImagePatchEmbedding(
            image_size=self.image_size,
            patch_size=self.patch_size,
            hidden_dim=self.hidden_dim,
            name="image_embedding"
        )(images)

        # 2. Encode text tokens
        text_features = TextEncoder(
            vocab_size=self.vocab_size,
            hidden_dim=self.text_hidden_dim,
            max_length=self.max_text_length,
            name="text_encoder"
        )(token_ids)

        # 3. Create text padding mask
        text_mask = token_ids != 0

        # 4. Encode diffusion timesteps
        timestep_embedding = TimestepEmbedding(
            hidden_dim=self.hidden_dim,
            name="timestep_embedding"
        )(timesteps)

        # 5. Process image tokens through DiT blocks
        for i in range(self.num_blocks):

            x = DiTBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                name=f"dit_block_{i}"
            )(
                x,
                text_features,
                timestep_embedding,
                text_mask
            )

        # 6. Final normalization
        x = nn.LayerNorm(
            epsilon=1e-6,
            name="final_norm"
        )(x)

        # 7. Predict noise for every image patch
        patch_output_dim = self.patch_size * self.patch_size * 3

        x = nn.Dense(
            patch_output_dim,
            name="final_projection"
        )(x)

        # 8. Convert patch tokens back into an image
        batch_size = x.shape[0]
        grid_size = self.image_size // self.patch_size

        x = x.reshape(
            batch_size,
            grid_size,
            grid_size,
            self.patch_size,
            self.patch_size,
            3
        )

        x = jnp.transpose(
            x,
            (0, 1, 3, 2, 4, 5)
        )

        x = x.reshape(
            batch_size,
            self.image_size,
            self.image_size,
            3
        )

        return x
