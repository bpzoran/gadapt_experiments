import numpy as np


def griewank_func(x):
    """
    Griewank function.

    f(x) = sum(x_i^2) / 4000 - prod(cos(x_i / sqrt(i))) + 1

    1 - prod(cos(t_i)) is computed in the numerically stable form -expm1(sum(log1p(-2 sin^2(t_i / 2)))) when every cosine is positive
    (always the case near the optimum): the same value, but the usual form subtracts numbers close to 1, so near the optimum its value
    is only a multiple of the spacing of doubles at 1 (1.1e-16), and it reads exactly 0 for every point closer than about 1e-8 per
    variable. With a negative cosine (far from the optimum, where there is no cancellation) the usual form is used.

    Global minimum: f(x) = 0 at x_i = 0
    """
    x = np.asarray(x, dtype=float)
    t = x / np.sqrt(np.arange(1, len(x) + 1))
    sum_sq = np.sum(x ** 2) / 4000.0
    cosines = np.cos(t)
    if np.all(cosines > 0.0):
        one_minus_prod = -np.expm1(np.sum(np.log1p(-2.0 * np.sin(t / 2.0) ** 2)))
    else:
        one_minus_prod = 1.0 - np.prod(cosines)
    return float(sum_sq + one_minus_prod)
