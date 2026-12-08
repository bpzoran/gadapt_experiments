"""
Which configuration an algorithm uses for a function.

The settings --gadapt_config, --cmaes_config, --scipy_de_config, --pygad_random_config and --pygad_adaptive_config name a configuration, or
"auto" (the default). With "auto" the configuration is chosen for every function separately, and each of these is used only if the algorithm
has it:

    separable_functions      a SEPARABLE function (Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic, Levy, Rastrigin with
                             inactive variables) that is not rotated
    non_separable_functions  a non-separable scalable function (Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6) that is not
                             rotated (GAdapt, SciPy DE and PyGAD have one; CMA-ES does not)
    rotated_functions        any of these ten functions that is rotated (GAdapt, SciPy DE and PyGAD have one; CMA-ES does not)

Every other case runs with the algorithm's usual configuration (DEFAULT_CONFIGS). A configuration named explicitly (a module name or the path
of a .py file) is used for all the functions, as before.

A function is separable only while its variables are not mixed: with function_transform rotated or shifted_rotated the functions are not
separable any more, so they do not get the separable configurations; nor the non_separable_functions configurations, since those were tuned
for shifted functions.
"""
from __future__ import annotations

AUTO = "auto"
SEPARABLE_CONFIG = "separable_functions"
NON_SEPARABLE_CONFIG = "non_separable_functions"
ROTATED_CONFIG = "rotated_functions"

# the cost functions (by __name__) of the separable use cases: 4 Sphere, 6 Rastrigin, 11 Styblinski-Tang, 15 High-Conditioned Elliptic, 16 Levy,
# 17 Rastrigin with inactive variables
SEPARABLE_FUNCTIONS = frozenset({
    "sphere_func", "rastrigin_func", "styblinski_tang_func", "high_conditioned_elliptic_func", "levy_func",
    "rastrigin_inactive_func",
})

# the cost functions (by __name__) of the non-separable scalable use cases: 5 Rosenbrock, 7 Ackley, 8 Griewank, 13 Schwefel 1.2, 14 Expanded Schaffer F6
NON_SEPARABLE_FUNCTIONS = frozenset({
    "rosenbrock_func", "ackley_func", "griewank_func", "schwefel_1_2_func", "expanded_schaffer_f6_func",
})

# the transforms that keep a separable function separable (the function may be shifted, but not rotated)
SEPARABLE_TRANSFORMS = frozenset({"none", "shifted"})

# the usual configuration of each algorithm: what "auto" gives to a function for which the algorithm has no configuration of its own
DEFAULT_CONFIGS = {"gadapt": "all_functions", "cmaes": "none", "scipy_de": "none", "pygad_random": "none", "pygad_adaptive": "none"}


def is_auto(setting: str | None) -> bool:
    return str(setting).strip().lower() == AUTO


def is_separable(function_name: str, effective_transform: str) -> bool:
    """Whether the function, as it is optimized (its transform), is separable."""
    return function_name in SEPARABLE_FUNCTIONS and effective_transform in SEPARABLE_TRANSFORMS


def is_non_separable(function_name: str, effective_transform: str) -> bool:
    """Whether the function is one of the non-separable scalable functions, as it is optimized (not rotated)."""
    return function_name in NON_SEPARABLE_FUNCTIONS and effective_transform in SEPARABLE_TRANSFORMS


def resolve_config(setting: str, algorithm: str, available: list[str], function_name: str, effective_transform: str) -> tuple[str, str]:
    """
    The configuration that `algorithm` ("gadapt", "cmaes" or "scipy_de") uses for the function, and why.
    `available` are the names of the configurations of that algorithm. A setting other than "auto" is returned as it is.
    """
    if not is_auto(setting):
        return setting, f"chosen with the setting ({setting})"
    if is_separable(function_name, effective_transform) and SEPARABLE_CONFIG in available:
        return SEPARABLE_CONFIG, f"auto: {function_name} is separable"
    if is_non_separable(function_name, effective_transform) and NON_SEPARABLE_CONFIG in available:
        return NON_SEPARABLE_CONFIG, f"auto: {function_name} is not separable"
    if function_name in SEPARABLE_FUNCTIONS | NON_SEPARABLE_FUNCTIONS and effective_transform not in SEPARABLE_TRANSFORMS:
        if ROTATED_CONFIG in available:
            return ROTATED_CONFIG, f"auto: {function_name} is rotated"
        return DEFAULT_CONFIGS[algorithm], f"auto: the usual configuration, {function_name} is rotated"
    return DEFAULT_CONFIGS[algorithm], f"auto: the usual configuration for {function_name}"
