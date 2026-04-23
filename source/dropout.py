import numpy as np


def create_dropout_mask(shape, dropout_rate):
    if dropout_rate <= 0.0 or dropout_rate >= 1.0:
        return None
    mask = (np.random.rand(*shape) > dropout_rate).astype(np.float32)
    mask /= (1.0 - dropout_rate)
    return mask
