import numpy as np


def l2_regularization_gradient(weights, l2_lambda, n):
    if l2_lambda <= 0.0:
        return [np.zeros_like(w) for w in weights]
    return [(l2_lambda / n) * w for w in weights]


def l1_regularization_gradient(weights, l1_lambda, n):
    if l1_lambda <= 0.0:
        return [np.zeros_like(w) for w in weights]
    return [(l1_lambda / n) * np.sign(w) for w in weights]


def regularization_loss(weights, l1_lambda, l2_lambda, n):
    loss = 0.0
    if l2_lambda > 0.0:
        loss += 0.5 * (l2_lambda / n) * sum(np.sum(w ** 2) for w in weights)
    if l1_lambda > 0.0:
        loss += (l1_lambda / n) * sum(np.sum(np.abs(w)) for w in weights)
    return loss
