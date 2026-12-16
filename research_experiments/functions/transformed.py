"""
Shifted and rotated variants of the scalable benchmark functions, constructed the way CEC and BBOB construct theirs:

    f_T(x) = f( R (x - o) + x_base* )

- o        shift vector: the new location of the global optimum, inside the search box;
- R        random orthogonal rotation matrix (identity when not rotated);
- x_base*  the optimum of the original function, so that f_T(o) = f*.

All the transformable functions have their global minimum over the whole real space at x_base* (per variable), so the
optimum value f* is unchanged by the transformation, and the known optimum used for the gap plots
(utils/data_aggregation.known_optimum) stays valid.

Beale, Booth and Himmelblau (two variables, Himmelblau has four optima) and the trigonometric use cases are not transformed.

The instance (o and R) is part of the problem: it is generated once per (function, number of variables) from a deterministic
seed, saved in research_experiments/functions/transforms/<function>_<n>.npz and loaded from there, so every strategy and every
run optimises the same function. Run

    python -m research_experiments.functions.transformed

to (re)generate the published instances for 2, 7, 20, 30 and 50 variables; other numbers of variables are generated on first use.
"""
from __future__ import annotations

import os
import zlib
from typing import Callable, Optional, Sequence

import numpy as np

from research_experiments.functions.styblinski_tang import STYBLINSKI_TANG_OPTIMUM_X

# function name -> x_base*, the optimum of the original function per variable
TRANSFORMABLE_FUNCTIONS: dict[str, float] = {
    "sphere_func": 0.0,
    "rastrigin_func": 0.0,
    "ackley_func": 0.0,
    "griewank_func": 0.0,
    "rosenbrock_func": 1.0,
    "styblinski_tang_func": STYBLINSKI_TANG_OPTIMUM_X,  # -2.903534027771...
    "schwefel_1_2_func": 0.0,
    "expanded_schaffer_f6_func": 0.0,
    "high_conditioned_elliptic_func": 0.0,
    "levy_func": 1.0,
    "rastrigin_inactive_func": 0.0,
}

# the functions that get inactive variables with inactive_variables_share > 0 (rastrigin_inactive_func already has its own)
FUNCTIONS_WITH_OPTIONAL_INACTIVE_VARIABLES = tuple(name for name in TRANSFORMABLE_FUNCTIONS if name != "rastrigin_inactive_func")

# the bounds of the use cases of these functions; used only to generate the published instances
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "sphere_func": (-5.12, 5.12),
    "rastrigin_func": (-5.12, 5.12),
    "ackley_func": (-4.0, 4.0),
    "griewank_func": (-50.0, 50.0),
    "rosenbrock_func": (0.5, 1.5),
    "styblinski_tang_func": (-5.0, 5.0),
    "schwefel_1_2_func": (-100.0, 100.0),
    "expanded_schaffer_f6_func": (-100.0, 100.0),
    "high_conditioned_elliptic_func": (-100.0, 100.0),
    "levy_func": (-10.0, 10.0),
    "rastrigin_inactive_func": (-5.12, 5.12),
}

PUBLISHED_NUMBERS_OF_VARIABLES = (2, 7, 20, 30, 50)

# the shift lies in the central 60% of the bounds of each variable
SHIFT_MARGIN = 0.2

TRANSFORMS_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transforms")

_TRANSFORM_PREFIX = {"shifted": "shifted", "rotated": "rotated", "shifted_rotated": "shifted rotated"}


def transform_prefix(function_transform: str) -> str:
    """The words a transform adds to the name of a function: "shifted rotated" for "shifted_rotated"."""
    return _TRANSFORM_PREFIX[function_transform]


class TransformedFunction:
    """f_T(x) = f(R (x - o) + x_base*). A module-level class, so that it can be pickled."""

    def __init__(self, base_function: Callable, base_name: str, function_transform: str,
                 shift: np.ndarray, rotation: np.ndarray, x_base: float):
        self.base_function = base_function
        self.function_transform = function_transform
        self.shift = np.asarray(shift, dtype=float)
        self.rotation = np.asarray(rotation, dtype=float)
        self.x_base = float(x_base)
        # keeps the name of the base function (known_optimum recognises it) and adds the transform, so the output files of
        # different transforms never overwrite each other
        self.__name__ = f"{transform_prefix(function_transform)} {base_name}"

    def __call__(self, x):
        z = self.rotation @ (np.asarray(x, dtype=float) - self.shift) + self.x_base
        return self.base_function(z)


def instance_seed(function_name: str, number_of_variables: int) -> int:
    """Deterministic seed of an instance (zlib.crc32, not hash(), which is randomised per process)."""
    return zlib.crc32(f"{function_name}-{number_of_variables}".encode())


def random_rotation(rng: np.random.Generator, n: int) -> np.ndarray:
    """A random orthogonal matrix with determinant +1: QR of a standard-normal matrix, with the signs of R's diagonal corrected."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def generate_instance(function_name: str, number_of_variables: int, lows: Sequence[float], highs: Sequence[float]) -> dict:
    """The random shift (uniform in the central 60% of the bounds of each variable) and rotation of an instance."""
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    seed = instance_seed(function_name, number_of_variables)
    rng = np.random.default_rng(seed)
    u = rng.random(number_of_variables)
    shift = lows + (SHIFT_MARGIN + (1.0 - 2.0 * SHIFT_MARGIN) * u) * (highs - lows)
    rotation = random_rotation(rng, number_of_variables)
    return {"shift": shift, "rotation": rotation, "low": lows, "high": highs, "seed": np.int64(seed)}


def instance_path(function_name: str, number_of_variables: int, directory: Optional[str] = None) -> str:
    return os.path.join(directory or TRANSFORMS_DIRECTORY, f"{function_name}_{number_of_variables}.npz")


def load_or_create_instance(function_name: str, number_of_variables: int, lows: Sequence[float], highs: Sequence[float],
                            directory: Optional[str] = None) -> dict:
    """The instance (shift and rotation) of a function: loaded from its file, or generated and saved if the file does not exist."""
    path = instance_path(function_name, number_of_variables, directory)
    if os.path.exists(path):
        with np.load(path) as data:
            instance = {key: data[key] for key in data.files}
    else:
        instance = generate_instance(function_name, number_of_variables, lows, highs)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, **instance)
        except OSError:
            pass  # the instance is deterministic, so it is the same when it cannot be saved
    return instance


def check_shift_in_bounds(shift: np.ndarray, lows: np.ndarray, highs: np.ndarray, source: str) -> None:
    margin = SHIFT_MARGIN * (highs - lows)
    if np.any(shift < lows + margin - 1e-12) or np.any(shift > highs - margin + 1e-12):
        raise ValueError(f"The shift {source} is not inside the central 60% of the bounds of the variables")


def make_transformed_function(function: Callable, function_name: str, function_transform: str,
                              bounds: Sequence[tuple[float, float]],
                              instance_directory: Optional[str] = None) -> TransformedFunction:
    """
    The transformed variant of `function` (which is the function `function_name` or a wrapper of it) for the given bounds.

    "shifted" is the random shift with R = I; "rotated" is the random rotation around the original optimum (o = x_base*, which
    must be inside the bounds); "shifted_rotated" is both.
    """
    if function_transform not in _TRANSFORM_PREFIX:
        raise ValueError(f"function_transform must be one of {', '.join(_TRANSFORM_PREFIX)} to transform a function")
    if function_name not in TRANSFORMABLE_FUNCTIONS:
        raise ValueError(f"{function_name} cannot be transformed; the transformable functions are {', '.join(TRANSFORMABLE_FUNCTIONS)}")
    x_base = TRANSFORMABLE_FUNCTIONS[function_name]
    n = len(bounds)
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    instance = load_or_create_instance(function_name, n, lows, highs, instance_directory)
    rotation = np.asarray(instance["rotation"], dtype=float)
    if rotation.shape != (n, n):
        raise ValueError(f"The instance of {function_name} with {n} variables has a {rotation.shape} rotation matrix")

    if function_transform == "shifted":
        shift, rotation = np.asarray(instance["shift"], dtype=float), np.eye(n)
    elif function_transform == "rotated":
        shift = np.full(n, x_base)  # the landscape is rotated around the original optimum, which stays where it was
        if np.any(shift < lows) or np.any(shift > highs):
            raise ValueError(f"The optimum x_base* = {x_base} of {function_name} is outside the bounds "
                             f"[{lows.min()}, {highs.max()}], so the function cannot be rotated around it")
    else:
        shift = np.asarray(instance["shift"], dtype=float)
    if function_transform != "rotated":
        check_shift_in_bounds(shift, lows, highs, f"of {function_name} with {n} variables")
    return TransformedFunction(function, function_name, function_transform, shift, rotation, x_base)


def generate_published_instances(directory: Optional[str] = None, numbers_of_variables: Sequence[int] = PUBLISHED_NUMBERS_OF_VARIABLES) -> list[str]:
    """Writes (overwrites) the instance files of all transformable functions."""
    directory = directory or TRANSFORMS_DIRECTORY
    os.makedirs(directory, exist_ok=True)
    paths = []
    for function_name, (low, high) in DEFAULT_BOUNDS.items():
        for n in numbers_of_variables:
            instance = generate_instance(function_name, n, [low] * n, [high] * n)
            path = instance_path(function_name, n, directory)
            np.savez(path, **instance)
            paths.append(path)
    return paths


if __name__ == "__main__":
    written = generate_published_instances()
    print(f"Wrote {len(written)} instance files to {TRANSFORMS_DIRECTORY}")
