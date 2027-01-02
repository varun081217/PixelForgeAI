
import numpy as np
from PIL import Image

from src.data.dataloader import load_batch, batch_iterator


def create_test_dataset(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    metadata = []
    tokens = np.zeros((10, 5, 128), dtype=np.int32)

    for i in range(10):
        filename = f"image_{i}.jpg"

        image = Image.new("RGB", (128, 128), color=(i * 20, 100, 150))
        image.save(image_dir / filename)

        metadata.append({
            "image": filename,
            "captions": [f"Caption {j}" for j in range(5)]
        })

        tokens[i, :, :] = i + 1

    return metadata, tokens, str(image_dir)


def test_load_batch_shapes(tmp_path):
    metadata, tokens, image_dir = create_test_dataset(tmp_path)

    images, batch_tokens = load_batch(
        [0, 1, 2, 3],
        metadata,
        tokens,
        image_dir,
        rng=np.random.default_rng(42)
    )

    assert images.shape == (4, 128, 128, 3)
    assert batch_tokens.shape == (4, 128)
    assert images.dtype == np.float32
    assert batch_tokens.dtype == np.int32


def test_batch_iterator_drop_last(tmp_path):
    metadata, tokens, image_dir = create_test_dataset(tmp_path)

    batches = list(batch_iterator(
        metadata, tokens, image_dir,
        batch_size=4,
        shuffle=False,
        drop_last=True,
        seed=42
    ))

    assert [len(images) for images, _ in batches] == [4, 4]


def test_batch_iterator_keep_last(tmp_path):
    metadata, tokens, image_dir = create_test_dataset(tmp_path)

    batches = list(batch_iterator(
        metadata, tokens, image_dir,
        batch_size=4,
        shuffle=False,
        drop_last=False,
        seed=42
    ))

    assert [len(images) for images, _ in batches] == [4, 4, 2]


def test_batch_iterator_reproducibility(tmp_path):
    metadata, tokens, image_dir = create_test_dataset(tmp_path)

    batches1 = list(batch_iterator(
        metadata, tokens, image_dir,
        batch_size=4, seed=42
    ))

    batches2 = list(batch_iterator(
        metadata, tokens, image_dir,
        batch_size=4, seed=42
    ))

    for (images1, tokens1), (images2, tokens2) in zip(batches1, batches2):
        np.testing.assert_array_equal(images1, images2)
        np.testing.assert_array_equal(tokens1, tokens2)
