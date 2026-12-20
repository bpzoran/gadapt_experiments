"""
Which configuration an algorithm uses for a function.

The settings --gadapt_config, --cmaes_config, --scipy_de_config, --pygad_random_config and --pygad_adaptive_config name a configuration, or
"auto" (the default). With "auto" the configuration is chosen for every function separately, and each of these is used only if the algorithm
has it:

    separable_functions      a SEPARABLE function (Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic, Levy) that is not
                             rotated
    non_separable_functions  a non-separable scalable function (Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6) that is not
                             rotated (GAdapt, SciPy DE and PyGAD have one; CMA-ES does not)
    rotated_functions        any of these ten functions that is rotated (GAdapt, SciPy DE and PyGAD have one; CMA-ES does not)

Every other case runs with the algorithm's usual configuration (DEFAULT_CONFIGS).

A configuration may have a variant tuned for one number of variables, named with the suffix _<n>d (e.g. separable_functions_20d, tuned
for 20 variables and the budget of 10,000 evaluations per variable). A function with n variables gets that variant instead of the
configuration, if the algorithm has it, both with "auto" and when the configuration is named (--gadapt_config separable_functions with 20
variables runs separable_functions_20d). With "auto" the variant is used even if the algorithm has no configuration of the group itself
(CMA-ES has non_separable_functions_20d and rotated_functions_20d but no non_separable_functions or rotated_functions); a function with a
number of variables that has no variant keeps the configuration. This holds for any number of variables: adding the module <name>_50d.py to
an algorithm's configuration package is enough for the functions with 50 variables to use it. A variant named explicitly
(separable_functions_20d) and the path of a .py file are used as they are, for every number of variables.

A function is separable only while its variables are not mixed: with function_transform rotated or shifted_rotated the functions are not
separable any more, so they do not get the separable configurations; nor the non_separable_functions configurations, since those were tuned
for shifted functions.
"""
from __future__ import annotations

AUTO = "auto"
SEPARABLE_CONFIG = "separable_functions"
NON_SEPARABLE_CONFIG = "non_separable_functions"
ROTATED_CONFIG = "rotated_functions"

# the cost functions (by __name__) of the separable use cases: 4 Sphere, 6 Rastrigin, 11 Styblinski-Tang, 15 High-Conditioned Elliptic, 16 Levy
SEPARABLE_FUNCTIONS = frozenset({
    "sphere_func", "rastrigin_func", "styblinski_tang_func", "high_conditioned_elliptic_func", "levy_func",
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


def dimension_variant(name: str, number_of_variables: int) -> str:
    """The name of the variant of a configuration tuned for `number_of_variables` variables."""
    return f"{name}_{int(number_of_variables)}d"


def resolve_config(setting: str, algorithm: str, available: list[str], function_name: str, effective_transform: str,
                   number_of_variables: int | None = None) -> tuple[str, str]:
    """
    The configuration that `algorithm` ("gadapt", "cmaes", "scipy_de", "pygad_random" or "pygad_adaptive") uses for the function, and why.
    `available` are the names of the configurations of that algorithm. A setting other than "auto" is returned as it is.
    `number_of_variables`: the variant of the chosen configuration for this number of variables (<name>_<n>d) is used instead of it, if
    the algorithm has one; this applies to "auto" and to a configuration named in `available` (not to a path or "none").
    """
    if is_auto(setting):
        group = _group(function_name, effective_transform)
        if group is not None and number_of_variables is not None:
            variant = dimension_variant(group[0], number_of_variables)
            if variant in available:   # also when the algorithm has no configuration of the group itself (CMA-ES: non_separable_functions_20d, rotated_functions_20d)
                return variant, f"auto: {function_name} {group[1]}, and has {int(number_of_variables)} variables"
        name, why = _resolve_auto(algorithm, available, function_name, effective_transform)
    else:
        name, why = setting, f"chosen with the setting ({setting})"
        if name not in available:
            # the algorithm may have only the variant for this number of variables (CMA-ES: rotated_functions_20d, no rotated_functions)
            if number_of_variables is not None and dimension_variant(name, number_of_variables) in available:
                return dimension_variant(name, number_of_variables), f"{why}, and has {int(number_of_variables)} variables"
            return name, why  # a path, "none" or an unknown name: used as it is
    if number_of_variables is not None and dimension_variant(name, number_of_variables) in available:
        return dimension_variant(name, number_of_variables), f"{why}, and has {int(number_of_variables)} variables"
    return name, why


def _group(function_name: str, effective_transform: str) -> tuple[str, str] | None:
    """The configuration of the group of functions the function belongs to (whether the algorithm has it or not), and the reason."""
    if is_separable(function_name, effective_transform):
        return SEPARABLE_CONFIG, "is separable"
    if is_non_separable(function_name, effective_transform):
        return NON_SEPARABLE_CONFIG, "is not separable"
    if function_name in SEPARABLE_FUNCTIONS | NON_SEPARABLE_FUNCTIONS:
        return ROTATED_CONFIG, "is rotated"
    return None


def _resolve_auto(algorithm: str, available: list[str], function_name: str, effective_transform: str) -> tuple[str, str]:
    if is_separable(function_name, effective_transform) and SEPARABLE_CONFIG in available:
        return SEPARABLE_CONFIG, f"auto: {function_name} is separable"
    if is_non_separable(function_name, effective_transform) and NON_SEPARABLE_CONFIG in available:
        return NON_SEPARABLE_CONFIG, f"auto: {function_name} is not separable"
    if function_name in SEPARABLE_FUNCTIONS | NON_SEPARABLE_FUNCTIONS and effective_transform not in SEPARABLE_TRANSFORMS:
        if ROTATED_CONFIG in available:
            return ROTATED_CONFIG, f"auto: {function_name} is rotated"
        return DEFAULT_CONFIGS[algorithm], f"auto: the usual configuration, {function_name} is rotated"
    return DEFAULT_CONFIGS[algorithm], f"auto: the usual configuration for {function_name}"
