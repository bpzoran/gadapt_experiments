"""
Configurations of SciPy Differential Evolution. A configuration is a Python module in this package (or any .py file) that defines
`SCIPY_DE_PARAMETERS`, a dict with the five parameters that were optimized:

    popsize         the population is popsize x the number of variables (at least 5 members), an integer
    strategy        the DE strategy of scipy.optimize.differential_evolution, e.g. best1exp
    mutation_low    the dither range of the mutation factor F is (mutation_low, mutation_high)
    mutation_high
    recombination   the crossover probability CR

The run files (`run`, `run.ps1`) and the command line choose one, with `--scipy_de_config <name or path to a .py file>`.

The default, `--scipy_de_config auto`, gives the `separable_functions` configuration to the separable functions (not rotated), the
`non_separable_functions` configuration to Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (not rotated), the
`rotated_functions` configuration to the rotated functions and no configuration to the others (see config_selection). Without a configuration (`--scipy_de_config none`) DE uses the common settings: a population of `--population_size` // number of
variables times the number of variables, `--scipy_de_strategy`, mutation (0.5, 1) and recombination 0.7. With a configuration, all of them
are replaced for SciPy DE only; the other strategies keep using the common population size. A configuration does not name the functions to
run: the functions are chosen by the run file (`USE_CASES`) or the command line (`--usecase`).

Available configurations (the names of the modules of this package):

    all_functions         optimized for the six scalable functions together, shifted (use cases 4 5 6 7 8 11)
    separable_functions   optimized for the separable functions: Sphere, Rastrigin, Styblinski-Tang (use cases 4 6 11)
    separable_functions_20d  the separable functions (use cases 4 6 11 15 16) with 20 variables and 2,000 evaluations per variable;
                          used instead of separable_functions (by auto, or when it is named) when the function has 20 variables
    separable_functions_2d  the separable functions (use cases 4 6 11 15 16) with 2 variables and 2,000 evaluations per variable;
                          used instead of separable_functions (by auto, or when it is named) when the function has 2 variables
    non_separable_functions  optimized for the non-separable functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6 (use cases 5 7 8 13 14)
    non_separable_functions_20d  the non-separable functions (use cases 5 7 8 13 14) with 20 variables and 2,000 evaluations per variable;
                          used instead of non_separable_functions (by auto, or when it is named) when the function has 20 variables
    non_separable_functions_2d  the non-separable functions (use cases 5 7 8 13 14) with 2 variables and 2,000 evaluations per variable;
                          used instead of non_separable_functions (by auto, or when it is named) when the function has 2 variables
    rotated_functions     optimized for the shifted and rotated functions, all six scalable ones (use cases 4 5 6 7 8 11)
    rotated_functions_20d  the ten scalable functions, shifted and rotated (use cases 4 5 6 7 8 11 13 14 15 16), with 20 variables and
                          2,000 evaluations per variable; used instead of rotated_functions (by auto, or when it is named) when the
                          function has 20 variables
    rotated_functions_2d  the ten scalable functions, shifted and rotated (use cases 4 5 6 7 8 11 13 14 15 16), with 2 variables and
                          2,000 evaluations per variable; used instead of rotated_functions (by auto, or when it is named) when the
                          function has 2 variables

Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 13-16) were added after the parameters were optimized.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
from typing import Any

PARAMETERS = ("popsize", "strategy", "mutation_low", "mutation_high", "recombination")

NO_CONFIG = "none"

STRATEGIES = ("best1bin", "best1exp", "rand1bin", "rand1exp", "rand2bin", "rand2exp", "best2bin", "best2exp",
              "randtobest1bin", "randtobest1exp", "currenttobest1bin", "currenttobest1exp")


def available_scipy_de_configs() -> list[str]:
    """The names of the configurations that are part of the project."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))


def is_no_config(name_or_path: str) -> bool:
    return str(name_or_path).strip().lower() in ("", NO_CONFIG)


def _load_module(name_or_path: str):
    if name_or_path.endswith(".py") or os.sep in name_or_path or "/" in name_or_path:
        path = os.path.abspath(name_or_path)
        if not os.path.isfile(path):
            raise ValueError(f"SciPy DE configuration file not found: {name_or_path}")
        spec = importlib.util.spec_from_file_location(f"scipy_de_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    if name_or_path not in available_scipy_de_configs():
        raise ValueError(f"Unknown SciPy DE configuration '{name_or_path}'. Available: {', '.join(available_scipy_de_configs())}, "
                         f"or '{NO_CONFIG}'; or give the path of a .py file that defines SCIPY_DE_PARAMETERS")
    return importlib.import_module(f"{__name__}.{name_or_path}")


def load_scipy_de_config(name_or_path: str) -> dict[str, Any] | None:
    """The SciPy DE parameters of the configuration, checked; None for 'none' (the common settings are used)."""
    if is_no_config(name_or_path):
        return None
    module = _load_module(name_or_path)
    parameters = getattr(module, "SCIPY_DE_PARAMETERS", None)
    if not isinstance(parameters, dict):
        raise ValueError(f"SciPy DE configuration '{name_or_path}' must define SCIPY_DE_PARAMETERS, a dict")
    missing = [p for p in PARAMETERS if p not in parameters]
    unknown = sorted(set(parameters) - set(PARAMETERS))
    if missing or unknown:
        raise ValueError(f"SciPy DE configuration '{name_or_path}': "
                         + (f"missing parameters {missing}. " if missing else "")
                         + (f"unknown parameters {unknown} (allowed: {', '.join(PARAMETERS)})." if unknown else ""))
    popsize = parameters["popsize"]
    if isinstance(popsize, bool) or not isinstance(popsize, int) or popsize < 1:
        raise ValueError(f"SciPy DE configuration '{name_or_path}': popsize must be an integer of at least 1")
    if parameters["strategy"] not in STRATEGIES:
        raise ValueError(f"SciPy DE configuration '{name_or_path}': strategy must be one of {', '.join(STRATEGIES)}")
    for name in ("mutation_low", "mutation_high"):
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
            raise ValueError(f"SciPy DE configuration '{name_or_path}': {name} must be a number between 0 and 2")
    if parameters["mutation_low"] > parameters["mutation_high"]:
        raise ValueError(f"SciPy DE configuration '{name_or_path}': mutation_low must not be greater than mutation_high")
    recombination = parameters["recombination"]
    if isinstance(recombination, bool) or not isinstance(recombination, (int, float)) or not 0 <= recombination <= 1:
        raise ValueError(f"SciPy DE configuration '{name_or_path}': recombination must be a number between 0 and 1")
    return dict(parameters)
