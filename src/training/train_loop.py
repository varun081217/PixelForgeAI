
import jax
import jax.numpy as jnp

from src.data.dataloader import batch_iterator
from src.training.train_step import make_jitted_train_step


def train_one_epoch(
    model,
    params,
    optimizer,
    opt_state,
    metadata,
    token_array,
    image_dir,
    alpha_bars,
    rng,
    batch_size=4,
    seed=None
):

    compiled_step = make_jitted_train_step(
        model,
        optimizer
    )

    batches = batch_iterator(
        metadata=metadata,
        token_array=token_array,
        image_dir=image_dir,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        seed=seed
    )

    total_loss = 0.0
    num_batches = 0

    for images, tokens in batches:

        clean_images = jnp.asarray(
            images,
            dtype=jnp.float32
        )

        token_ids = jnp.asarray(
            tokens,
            dtype=jnp.int32
        )

        rng, timestep_rng = jax.random.split(rng)

        timesteps = jax.random.randint(
            timestep_rng,
            shape=(clean_images.shape[0],),
            minval=0,
            maxval=len(alpha_bars)
        )

        params, opt_state, loss, rng = compiled_step(
            params,
            opt_state,
            clean_images,
            token_ids,
            timesteps,
            alpha_bars,
            rng
        )

        loss.block_until_ready()

        total_loss += float(loss)
        num_batches += 1

    if num_batches == 0:
        raise ValueError("No training batches were generated.")

    average_loss = total_loss / num_batches

    return params, opt_state, average_loss, rng
