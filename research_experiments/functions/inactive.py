"""
Inactive variables for the scalable benchmark functions (setting inactive_variables_share, default 0 = none).

With a share s > 0, only k = round((1 - s) n) of the n variables (at least 2) enter the function; the others have no effect on the cost:

    g(x) = f_k(x[active])

f_k is the k-variable function, with its function_transform when one is set (shift and rotation act on the active variables only, so a
rotation does not make an inactive variable active). The bounds, the number of variables of the problem and the evaluation budget stay
those of n variables; the optimum f* is that of the k-variable function.

The positions of the active variables are scattered and part of the problem: they come from a deterministic seed per (function, n), so
every strategy and every run optimises the same function.

Use case 17 (rastrigin_inactive_func) has inactive variables of its own and is not changed by the setting.
"""
from __future__ import annotations

import re
import zlib
from typing import Callable, Sequence

import numpy as np

MINIMUM_ACTIVE_VARIABLES = 2  # Rosenbrock, Schwefel 1.2 and Expanded Schaffer F6 combine neighbouring variables

# the word that the setting adds to the name of an experiment, e.g. "inactive80" for a share of 0.8
_PREFIX_RE = re.compile(r"\binactive(\d+(?:\.\d+)?)\b", re.IGNORECASE)


def active_count(number_of_variables: int, inactive_share: float) -> int:
    """How many of the variables stay active."""
    count = max(MINIMUM_ACTIVE_VARIABLES, round((1.0 - inactive_share) * number_of_variables))
    return min(count, number_of_variables)


def active_variables(function_name: str, number_of_variables: int, inactive_share: float) -> np.ndarray:
    """The (sorted) positions of the active variables of a function."""
    rng = np.random.default_rng(zlib.crc32(f"inactive-{function_name}-{number_of_variables}".encode()))
    count = active_count(number_of_variables, inactive_share)
    return np.sort(rng.choice(number_of_variables, size=count, replace=False))


def inactive_prefix(inactive_share: float) -> str:
    return f"inactive{round(100 * inactive_share, 4):g}"


def active_count_from_name(experiment_name: str, number_of_variables: int) -> int:
    """The number of variables that enter the function of an experiment, as its name says (all of them without the prefix)."""
    match = _PREFIX_RE.search(experiment_name)
    return active_count(number_of_variables, float(match[1]) / 100) if match else number_of_variables


class InactiveVariablesFunction:
    """g(x) = f(x[active]). A module-level class, so that it can be pickled."""

    def __init__(self, active_function: Callable, inactive_share: float, active: Sequence[int]):
        self.active_function = active_function
        self.active = np.asarray(active, dtype=int)
        self.__name__ = f"{inactive_prefix(inactive_share)} {active_function.__name__}"

    def __call__(self, x):
        return self.active_function(np.asarray(x, dtype=float)[self.active])
