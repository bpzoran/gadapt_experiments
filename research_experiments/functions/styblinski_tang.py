import numpy as np


def _optimum_per_variable() -> float:
    """The minimiser of the one-variable term: the root of g'(a) = 0.5 (4 a^3 - 32 a + 5) = 0 near -2.9035, to full precision."""
    a = -2.903534
    for _ in range(8):
        a -= (4.0 * a ** 3 - 32.0 * a + 5.0) / (12.0 * a ** 2 - 32.0)
    return a


# the optimum x_i of every variable (about -2.903534027771)
STYBLINSKI_TANG_OPTIMUM_X = _optimum_per_variable()
# the minimum of the original function per variable (about -39.16616570377142); the function below has its minimum subtracted
STYBLINSKI_TANG_MINIMUM_PER_VARIABLE = float(0.5 * (STYBLINSKI_TANG_OPTIMUM_X ** 4 - 16.0 * STYBLINSKI_TANG_OPTIMUM_X ** 2
                                                    + 5.0 * STYBLINSKI_TANG_OPTIMUM_X))


def styblinski_tang_func(x):
    """
    Styblinski–Tang function, shifted by its minimum so that the global minimum is 0.

    The usual function is 0.5 * sum(x_i^4 - 16*x_i^2 + 5*x_i), with the minimum -39.16617 * n at x_i = a = -2.903534. This one is
    that function minus its minimum, computed in the exact factorised form

        f(x) = 0.5 * sum((x_i - a)^2 * (x_i^2 + 2 a x_i + 3 a^2 - 16))

    (a is a double root of each term minus its minimum, since g'(a) = 0). The landscape is the same, but a value close to the
    minimum keeps its full relative precision: written as the usual function, it would be a number close to -39.17 * n, whose
    resolution (1.1e-13 for n = 20) is the smallest gap to the optimum that could be measured. The second factor is at least
    2 a^2 - 16 > 0, so f >= 0 everywhere.

    Domain: x_i in [-5, 5]
    Global minimum: f(x) = 0 at x_i = a (STYBLINSKI_TANG_OPTIMUM_X). Results of earlier versions (the usual form) have the minimum
    -39.16617 * n; utils/data_aggregation.resolve_optimum tells them apart by their negative values.
    """
    x = np.asarray(x, dtype=float)
    a = STYBLINSKI_TANG_OPTIMUM_X
    return float(0.5 * np.sum((x - a) ** 2 * (x ** 2 + 2.0 * a * x + 3.0 * a ** 2 - 16.0)))
