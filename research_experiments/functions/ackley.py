import numpy as np


def ackley_func(x):
    """
    Ackley function.

    f(x) = -20 exp(-0.2 sqrt(sum(x_i^2) / n)) - exp(sum(cos(2 pi x_i)) / n) + 20 + e

    Computed in the numerically stable form f(x) = -20 expm1(-0.2 r) - e expm1(-d), with r = sqrt(sum(x_i^2) / n) and
    d = mean(2 sin^2(pi x_i)) = mean(1 - cos(2 pi x_i)): the same function, but the usual form subtracts numbers close to 20 + e, so
    near the optimum its value is only a multiple of the spacing of doubles at 20 (3.6e-15), and its cosine part reads exactly 0 for
    every point closer than about 1e-8 per variable.

    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    r = np.sqrt(np.sum(x ** 2) / n)
    d = np.sum(2.0 * np.sin(np.pi * x) ** 2) / n
    return float(-20.0 * np.expm1(-0.2 * r) - np.e * np.expm1(-d))
