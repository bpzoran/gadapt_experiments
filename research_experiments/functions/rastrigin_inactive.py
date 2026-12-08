import zlib
from functools import lru_cache

import numpy as np

# the share of the variables that affect the cost (at least one variable does)
ACTIVE_SHARE = 0.2


@lru_cache(maxsize=None)
def active_variables(number_of_variables: int) -> np.ndarray:
    """
    The indices of the variables that affect the cost: scattered over all the variables, and the same in every run and process for a
    given number of variables (the seed is zlib.crc32, not hash(), which is randomised per process).
    """
    rng = np.random.default_rng(zlib.crc32(f"rastrigin_inactive-{number_of_variables}".encode()))
    count = max(1, round(ACTIVE_SHARE * number_of_variables))
    return np.sort(rng.choice(number_of_variables, size=count, replace=False))


def rastrigin_inactive_func(x):
    """Rastrigin function of the active variables only; the other variables have no effect. The optimum is 0."""
    x = np.asarray(x)
    z = x[active_variables(len(x))]
    return 10 * len(z) + np.sum(z**2 - 10 * np.cos(2 * np.pi * z))
