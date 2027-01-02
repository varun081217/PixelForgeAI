
import optax


def create_optimizer(
    learning_rate=1e-4,
    weight_decay=1e-4,
    max_grad_norm=1.0
):
    optimizer = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adamw(
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
    )

    return optimizer
