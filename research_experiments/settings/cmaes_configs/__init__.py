"""
Configurations of CMA-ES. A configuration is a Python module in this package (or any .py file) that defines `CMAES_PARAMETERS`, a dict
with the two parameters that were optimized: `population_size` and `sigma_fraction` (the initial standard deviation, as a fraction of the
range of the variables). The run files (`run`, `run.ps1`) and the command line choose one, with `--cmaes_config <name or path to a .py file>`.

The default, `--cmaes_config auto`, gives the `separable_functions` configuration to the separable functions (not rotated) and no configuration
to the others (see config_selection); with 20 variables, `separable_functions_20d`, `non_separable_functions_20d` (not rotated) and `rotated_functions_20d`. Without a configuration (`--cmaes_config none`) CMA-ES uses the common settings: `--population_size` and `--cmaes_sigma_fraction`.
With a configuration, it replaces these two settings for CMA-ES only; the other strategies keep using the common population size.
Unlike the GAdapt configurations, a CMA-ES configuration does not name the functions to run: the functions are chosen by the run file
(`USE_CASES`) or the command line (`--usecase`).

Available configurations (the names of the modules of this package):

    separable_functions   optimized for the separable functions: Sphere, Rastrigin, Styblinski-Tang (use cases 4 6 11, plus 15 16, added later)
    separable_functions_20d  the separable functions (use cases 4 6 11 15 16) with 20 variables and 2,000 evaluations per variable;
                          used instead of separable_functions (by auto, or when it is named) when the function has 20 variables
    separable_functions_2d  the separable functions (use cases 4 6 11 15 16) with 2 variables and 2,000 evaluations per variable;
                          used instead of separable_functions (by auto, or when it is named) when the function has 2 variables
    non_separable_functions_20d  the non-separable functions (use cases 5 7 8 13 14) with 20 variables and 2,000 evaluations per
                          variable; chosen by auto when the function has 20 variables (there is no non_separable_functions)
    non_separable_functions_2d  the non-separable functions (use cases 5 7 8 13 14) with 2 variables and 2,000 evaluations per
                          variable; chosen by auto when the function has 2 variables (there is no non_separable_functions)
    rotated_functions_20d  the ten scalable functions, shifted and rotated (use cases 4 5 6 7 8 11 13 14 15 16), with 20 variables and
                          2,000 evaluations per variable; chosen by auto when the function has 20 variables (there is no rotated_functions)
    rotated_functions_2d  the ten scalable functions, shifted and rotated (use cases 4 5 6 7 8 11 13 14 15 16), with 2 variables and
                          2,000 evaluations per variable; chosen by auto when the function has 2 variables (there is no rotated_functions)
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
from typing import Any

PARAMETERS = ("population_size", "sigma_fraction")

NO_CONFIG = "none"


def available_cmaes_configs() -> list[str]:
    """The names of the configurations that are part of the project."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))


def is_no_config(name_or_path: str) -> bool:
    return str(name_or_path).strip().lower() in ("", NO_CONFIG)


def _load_module(name_or_path: str):
    if name_or_path.endswith(".py") or os.sep in name_or_path or "/" in name_or_path:
        path = os.path.abspath(name_or_path)
        if not os.path.isfile(path):
            raise ValueError(f"CMA-ES configuration file not found: {name_or_path}")
        spec = importlib.util.spec_from_file_location(f"cmaes_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    if name_or_path not in available_cmaes_configs():
        raise ValueError(f"Unknown CMA-ES configuration '{name_or_path}'. Available: {', '.join(available_cmaes_configs())}, "
                         f"or '{NO_CONFIG}'; or give the path of a .py file that defines CMAES_PARAMETERS")
    return importlib.import_module(f"{__name__}.{name_or_path}")


def load_cmaes_config(name_or_path: str) -> dict[str, Any] | None:
    """The CMA-ES parameters of the configuration, checked; None for 'none' (the common settings are used)."""
    if is_no_config(name_or_path):
        return None
    module = _load_module(name_or_path)
    parameters = getattr(module, "CMAES_PARAMETERS", None)
    if not isinstance(parameters, dict):
        raise ValueError(f"CMA-ES configuration '{name_or_path}' must define CMAES_PARAMETERS, a dict")
    missing = [p for p in PARAMETERS if p not in parameters]
    unknown = sorted(set(parameters) - set(PARAMETERS))
    if missing or unknown:
        raise ValueError(f"CMA-ES configuration '{name_or_path}': "
                         + (f"missing parameters {missing}. " if missing else "")
                         + (f"unknown parameters {unknown} (allowed: {', '.join(PARAMETERS)})." if unknown else ""))
    population_size, sigma_fraction = parameters["population_size"], parameters["sigma_fraction"]
    if isinstance(population_size, bool) or not isinstance(population_size, int) or population_size < 2:
        raise ValueError(f"CMA-ES configuration '{name_or_path}': population_size must be an integer of at least 2")
    if isinstance(sigma_fraction, bool) or not isinstance(sigma_fraction, (int, float)) or sigma_fraction <= 0:
        raise ValueError(f"CMA-ES configuration '{name_or_path}': sigma_fraction must be a positive number")
    return dict(parameters)
