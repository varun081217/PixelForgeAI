
import os
from flax import serialization


def save_checkpoint(path, params, opt_state, epoch, rng):

    checkpoint = {
        "params": params,
        "opt_state": opt_state,
        "epoch": epoch,
        "rng": rng
    }

    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = serialization.to_bytes(checkpoint)

    with open(path, "wb") as file:
        file.write(data)


def load_checkpoint(path, target):

    with open(path, "rb") as file:
        data = file.read()

    return serialization.from_bytes(target, data)
