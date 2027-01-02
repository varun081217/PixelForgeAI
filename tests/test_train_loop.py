
import jax
import jax.numpy as jnp
import numpy as np
import optax

from PIL import Image

from src.training.train_loop import train_one_epoch
from src.diffusion.noise_scheduler import create_noise_schedule


class DummyModel:

    def apply(self, variables, images, token_ids, timesteps):
        return images * variables["params"]["scale"]


def test_train_one_epoch(tmp_path):

    model = DummyModel()

    params = {
        "scale": jnp.array(0.5)
    }

    optimizer = optax.adamw(learning_rate=1e-4)
    opt_state = optimizer.init(params)

    image_dir = tmp_path / "images"
    image_dir.mkdir()

    metadata = []

    for i in range(4):

        filename = f"image_{i}.jpg"

        image = np.full(
            (8, 8, 3),
            fill_value=100 + i * 20,
            dtype=np.uint8
        )

        Image.fromarray(image).save(image_dir / filename)

        metadata.append({
            "image": filename,
            "captions": ["A sample image"]
        })

    token_array = np.ones(
        (4, 1, 128),
        dtype=np.int32
    )

    schedule = create_noise_schedule()

    new_params, new_opt_state, average_loss, rng = train_one_epoch(
        model=model,
        params=params,
        optimizer=optimizer,
        opt_state=opt_state,
        metadata=metadata,
        token_array=token_array,
        image_dir=str(image_dir),
        alpha_bars=schedule["alpha_bars"],
        rng=jax.random.PRNGKey(42),
        batch_size=2,
        seed=42
    )

    assert np.isfinite(average_loss)
    assert average_loss >= 0

    assert not jnp.allclose(
        params["scale"],
        new_params["scale"]
    )

    assert rng is not None
    assert new_opt_state is not None


def test_train_one_epoch_raises_without_batches(tmp_path):

    model = DummyModel()

    params = {"scale": jnp.array(0.5)}

    optimizer = optax.adamw(learning_rate=1e-4)
    opt_state = optimizer.init(params)

    image_dir = tmp_path / "images"
    image_dir.mkdir()

    metadata = [{
        "image": "image.jpg",
        "captions": ["A sample image"]
    }]

    token_array = np.ones((1, 1, 128), dtype=np.int32)

    schedule = create_noise_schedule()

    try:
        train_one_epoch(
            model=model,
            params=params,
            optimizer=optimizer,
            opt_state=opt_state,
            metadata=metadata,
            token_array=token_array,
            image_dir=str(image_dir),
            alpha_bars=schedule["alpha_bars"],
            rng=jax.random.PRNGKey(42),
            batch_size=2,
            seed=42
        )
        assert False, "Expected ValueError was not raised"

    except ValueError as error:
        assert "No training batches" in str(error)
