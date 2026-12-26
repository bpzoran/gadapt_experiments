"""
Configurations of PyGAD with ADAPTIVE mutation. A configuration is a Python module in this package (or any .py file) that defines
`PYGAD_PARAMETERS`, a dict with the optimized parameters (see pygad_config_loader for the list). The run files (`run`, `run.ps1`) and
the command line choose one, with `--pygad_adaptive_config <name or path to a .py file>`.

The default, `--pygad_adaptive_config auto`, gives the `separable_functions` configuration to the separable functions (not rotated), the
`non_separable_functions` configuration to Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (not rotated), the
`rotated_functions` configuration to the rotated functions, each if the configuration exists, and the common settings to the others
(see config_selection). A configuration replaces the population size, the
elitism, the parents, the parent selection, the crossover and the mutation probability for PyGAD with adaptive mutation only. A configuration does
not name the functions to run: the functions are chosen by the run file (`USE_CASES`) or the command line (`--usecase`).

A function with n variables gets the module `<name>_<n>d` instead of `<name>` where it exists (with 20 variables `separable_functions_20d`
instead of `separable_functions`, `non_separable_functions_20d` instead of `non_separable_functions` and `rotated_functions_20d` instead of
`rotated_functions`; with 2 variables `separable_functions_2d`, `non_separable_functions_2d` and `rotated_functions_2d`, tuned for 2
variables and 2,000 evaluations per variable), whether auto chose it or it was named.

Available configurations (the names of the modules of this package): see the table in the README.
"""
from __future__ import annotations

from typing import Any

from research_experiments.settings import pygad_config_loader as loader

KIND = "adaptive"


def available_pygad_adaptive_configs() -> list[str]:
    """The names of the configurations that are part of the project."""
    return loader.available_configs(__path__)


def load_pygad_adaptive_config(name_or_path: str) -> dict[str, Any] | None:
    """The PyGAD parameters of the configuration, checked; None for 'none' (the common settings are used)."""
    return loader.load_pygad_config(name_or_path, KIND, __name__, __path__)
