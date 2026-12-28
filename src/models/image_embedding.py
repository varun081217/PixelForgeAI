import flax.linen as nn


class ImagePatchEmbedding(nn.Module):

    image_size: int = 128
    patch_size: int = 8
    hidden_dim: int = 384

    @nn.compact
    def __call__(self, images):

        x = nn.Conv(
            features=self.hidden_dim,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            name="patch_projection"
        )(images)

        batch_size = x.shape[0]

        x = x.reshape(
            batch_size,
            -1,
            self.hidden_dim
        )

        position_embeddings = self.param(
            "position_embeddings",
            nn.initializers.normal(stddev=0.02),
            (
                1,
                (self.image_size // self.patch_size) ** 2,
                self.hidden_dim
            )
        )

        return x + position_embeddings
