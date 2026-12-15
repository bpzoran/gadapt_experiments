import numpy as np


def rastrigin_terms(x):
    """
    The terms of the Rastrigin function, x_i^2 + 10 * (1 - cos(2 * pi * x_i)), written as x_i^2 + 20 * sin^2(pi * x_i).

    The two forms are the same function (1 - cos(2t) = 2 sin^2(t)), but the usual one, 10 n + sum(x_i^2 - 10 cos(2 pi x_i)),
    subtracts two numbers close to 10 n: near the optimum its value is only a multiple of the spacing of doubles at 10 n
    (2.8e-14 for n = 20), and it reads exactly 0 for every point closer than about 2e-9 per variable. The sine form has no such
    cancellation, so the cost keeps decreasing down to the optimum, with full relative precision.
    """
    x = np.asarray(x, dtype=float)
    return x**2 + 20.0 * np.sin(np.pi * x) ** 2


def rastrigin_func(x):
    """Rastrigin function (in the numerically stable form, see rastrigin_terms). The optimum is 0 at x = 0."""
    return float(np.sum(rastrigin_terms(x)))
