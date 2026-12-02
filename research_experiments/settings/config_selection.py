"""
Which configuration an algorithm uses for a function.

The settings --gadapt_config, --cmaes_config and --scipy_de_config name a configuration, or "auto" (the default). With "auto" the
configuration is chosen for every function separately: a SEPARABLE function (Sphere, Rastrigin, Styblinski-Tang, High-Conditioned
Elliptic, Levy) that is not rotated runs with the `separable_functions` configuration of the algorithm, if the algorithm has one; every
other function runs with the algorithm's usual configuration (DEFAULT_CONFIGS). A configuration named explicitly (a module name or the
path of a .py file) is used for all the functions, as before.

A function is separable only while its variables are not mixed: with function_transform rotated or shifted_rotated the functions are not
separable any more, so they do not get the separable configurations.
"""
from __future__ import annotations

AUTO = "auto"
SEPARABLE_CONFIG = "separable_functions"

# the cost functions (by __name__) of the separable use cases: 4 Sphere, 6 Rastrigin, 11 Styblinski-Tang, 15 High-Conditioned Elliptic, 16 Levy
SEPARABLE_FUNCTIONS = frozenset({
    "sphere_func", "rastrigin_func", "styblinski_tang_func", "high_conditioned_elliptic_func", "levy_func",
})

# the transforms that keep a separable function separable (the function may be shifted, but not rotated)
SEPARABLE_TRANSFORMS = frozenset({"none", "shifted"})

# the configuration of each algorithm that "auto" gives to the functions that are not separable (or that are rotated)
DEFAULT_CONFIGS = {"gadapt": "all_functions", "cmaes": "none", "scipy_de": "none"}


def is_auto(setting: str | None) -> bool:
    return str(setting).strip().lower() == AUTO


def is_separable(function_name: str, effective_transform: str) -> bool:
    """Whether the function, as it is optimized (its transform), is separable."""
    return function_name in SEPARABLE_FUNCTIONS and effective_transform in SEPARABLE_TRANSFORMS


def resolve_config(setting: str, algorithm: str, available: list[str], function_name: str, effective_transform: str) -> tuple[str, str]:
    """
    The configuration that `algorithm` ("gadapt", "cmaes" or "scipy_de") uses for the function, and why.
    `available` are the names of the configurations of that algorithm. A setting other than "auto" is returned as it is.
    """
    if not is_auto(setting):
        return setting, f"chosen with the setting ({setting})"
    if is_separable(function_name, effective_transform) and SEPARABLE_CONFIG in available:
        return SEPARABLE_CONFIG, f"auto: {function_name} is separable"
    return DEFAULT_CONFIGS[algorithm], f"auto: the usual configuration, {function_name} is " + (
        "rotated" if function_name in SEPARABLE_FUNCTIONS else "not separable")
