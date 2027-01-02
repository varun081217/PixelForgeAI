
import os
import numpy as np
from PIL import Image


def load_batch(
    indices,
    metadata,
    token_array,
    image_dir,
    rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    batch_images = []
    batch_tokens = []

    for index in indices:
        record = metadata[index]

        caption_index = int(
            rng.integers(0, len(record["captions"]))
        )

        image_path = os.path.join(
            image_dir,
            record["image"]
        )

        image = Image.open(image_path).convert("RGB")

        image_array = (
            np.asarray(image, dtype=np.float32) / 127.5
        ) - 1.0

        tokens = token_array[index, caption_index]

        batch_images.append(image_array)
        batch_tokens.append(tokens)

    return (
        np.stack(batch_images),
        np.stack(batch_tokens)
    )


def batch_iterator(
    metadata,
    token_array,
    image_dir,
    batch_size=4,
    shuffle=True,
    drop_last=True,
    seed=None
):
    rng = np.random.default_rng(seed)

    indices = np.arange(len(metadata))

    if shuffle:
        rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]

        if drop_last and len(batch_indices) < batch_size:
            break

        yield load_batch(
            batch_indices,
            metadata,
            token_array,
            image_dir,
            rng=rng
        )
