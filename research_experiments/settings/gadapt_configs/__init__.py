"""
Configurations of GAdapt with diversity mutation. A configuration is a Python module in this package (or any .py file) that defines
`GADAPT_PARAMETERS`, a dict with the GAdapt parameters of the strategy "diversity mutation". The run files (`run`, `run.ps1`) and the
command line choose one, with `--gadapt_config <name or path to a .py file>`.

A configuration may also define `USE_CASES`, the list of use cases (functions) that it is meant for, e.g. [4, 6, 11]. They are the
functions that run when the run file (`USE_CASES`) or the command line (`--usecase`) does not say which ones to run; the run file and the
command line always override them. Without `USE_CASES` in the configuration (and in the run file) all the use cases run.

The default, `--gadapt_config auto`, gives the `separable_functions` configuration to the separable functions and
`non_separable_functions` to the non-separable ones (not rotated), `rotated_functions` to the rotated functions and `all_functions` to the
others (see config_selection).

Available configurations (the names of the modules of this package):

    all_functions         optimized for all ten scalable benchmark functions together (use cases 4 5 6 7 8 11 13 14 15 16), shifted
    separable_functions   optimized for the five separable functions: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic, Levy
                          (use cases 4 6 11 15 16), shifted
    separable_functions_20d  the same functions with 20 variables and 2,000 evaluations per variable; chosen instead of
                          separable_functions (by auto, or when separable_functions is named) when the function has 20 variables
    separable_functions_2d  the same functions with 2 variables and 2,000 evaluations per variable; chosen instead of
                          separable_functions (by auto, or when separable_functions is named) when the function has 2 variables
    non_separable_functions  optimized for the five non-separable functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6
                          (use cases 5 7 8 13 14), shifted
    non_separable_functions_20d  the same functions with 20 variables and 2,000 evaluations per variable; chosen instead of
                          non_separable_functions (by auto, or when non_separable_functions is named) when the function has 20 variables (needs gadapt >= 0.6.13)
    non_separable_functions_50d  the same functions with 50 variables and 2,000 evaluations per variable; chosen instead of
                          non_separable_functions (by auto, or when non_separable_functions is named) when the function has 50 variables (needs gadapt >= 0.6.13)
    non_separable_functions_2d  the same functions with 2 variables and 2,000 evaluations per variable; chosen instead of
                          non_separable_functions (by auto, or when non_separable_functions is named) when the function has 2 variables
    rotated_functions     optimized for the shifted and rotated functions, all ten scalable ones (use cases 4 5 6 7 8 11 13 14 15 16)
    rotated_functions_20d  the same functions with 20 variables and 2,000 evaluations per variable; chosen instead of
                          rotated_functions (by auto, or when rotated_functions is named) when the function has 20 variables (needs gadapt >= 0.6.13)
    rotated_functions_50d  the same functions with 50 variables and 2,000 evaluations per variable; chosen instead of
                          rotated_functions (by auto, or when rotated_functions is named) when the function has 50 variables (needs gadapt >= 0.6.13)
    rotated_functions_2d  the same functions with 2 variables and 2,000 evaluations per variable; chosen instead of
                          rotated_functions (by auto, or when rotated_functions is named) when the function has 2 variables


Every configuration sets all the TUNED_PARAMETERS (a missing or a misspelled one is an error; `population_mutation` and
`candidate_solution_mutation` may be replaced by `population_mutation_rate` and `candidate_solution_mutation_rate` of gadapt >= 0.6); the options of FIXED_OPTIONS and
OPTIONAL_OPTIONS may be left out. A FIXED_OPTIONS option that is left out takes the value below; an OPTIONAL_OPTIONS option that is left
out takes the default of GAdapt itself (it is not passed). The configurations of this package set every option explicitly, so that they
say exactly what GAdapt does. The configuration replaces the
common population size, elitism and mutation-percentage settings (--population_size, --keep_elitism_percentage, ...) for GAdapt
with diversity mutation only; the other strategies keep using the common settings.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
from typing import Any

# the ten parameters that every configuration sets; "population_mutation" and "candidate_solution_mutation" (gadapt < 0.6, deprecated since
# 0.6.0) may be replaced by their successors, see REPLACED_PARAMETERS
TUNED_PARAMETERS = (
    "population_size",
    "keep_elitism_percentage",
    "percentage_of_mutation_candidate_solutions",
    "percentage_of_mutation_decision_variables",
    "population_mutation",
    "candidate_solution_mutation",
    "decision_variable_mutation",
    "crossover_probability",
    "immigration_number",
    "crossover",
)

# gadapt >= 0.6.0 splits a mutation operator list into a rate and a selection option; a configuration sets either the old parameter or
# the new rate (and optionally the selection), never both
REPLACED_PARAMETERS = {
    "population_mutation": ("population_mutation_rate", "population_mutation_selection"),
    "candidate_solution_mutation": ("candidate_solution_mutation_rate", "candidate_solution_mutation_selection"),
}

# options that were not optimized; a configuration may set them, otherwise these values are used
FIXED_OPTIONS: dict[str, Any] = dict(
    parent_selection="roulette_wheel",
    ensure_unique_individuals=False,
    mutation_focus_generations=None,
)

# options that were optimized in the later, larger search space (gadapt_hyperparameter_optimization, --search-space full and full2); the names are
# those of the arguments of gadapt.ga.GA. When a configuration leaves one out, GAdapt uses its own default.
OPTIONAL_OPTIONS = (
    "number_of_crossover_parents",     # how many of the elite candidate solutions are parents; -1 = all of them
    "parent_diversity_mutation_candidate_solution_sampling",
    "must_mutate_for_same_parents",
    "variable_columnar_diversity_mutation_decision_variable_sampling",
    "normal_distribution_mutation_min_std_dev",
    "normal_distribution_mutation_max_std_dev",
    "normal_distribution_mutation_min_std_dev_decay_generations",  # replaces the --normal_distribution_... setting, when the configuration sets it
    "mutation_focus_exploration_probability",
    "crossover_min_probability",
    "crossover_max_probability",
    "saturation_to_reset",             # gadapt >= 0.5.7: after this many generations without a better minimal cost the bounds are narrowed, None = off
    # gadapt >= 0.6.0 (the rate and the selection of the mutation are separate options; see REPLACED_PARAMETERS)
    "population_mutation_rate",
    "population_mutation_selection",
    "candidate_solution_mutation_rate",
    "candidate_solution_mutation_selection",
    "crossover_probability_method",     # "fixed" or an adaptive method
    "crossover_blx_alpha",             # with crossover "blx"
    # gadapt >= 0.6.1
    "parent_pool",                     # "survivors" (default) or "evaluated": the candidate solutions the parents are chosen from
    # gadapt >= 0.6.2
    "adaptive_step_random_probability",  # with decision_variable_mutation "adaptive_step": the share of values drawn anywhere in the range
    # gadapt >= 0.6.7
    "adaptive_step_min_success_rate",  # with "adaptive_step": its target success rate follows the cost diversity, down to this value; None = off
    # gadapt >= 0.6.10
    "learned_coordinates_probability",  # how often a mutated candidate solution uses the learned coordinates (continuous variables); 0 = off
    # gadapt >= 0.6.12
    "same_parents_tolerance",          # with the "same_parents" selection: parents this close (0 to 1) count as the same
    # gadapt >= 0.6.13
    "directional_diversity_probability",  # how often a mutated candidate solution is created by the directional diversity; 0 = off
)

DEFAULT_GADAPT_CONFIG = "all_functions"


def available_gadapt_configs() -> list[str]:
    """The names of the configurations that are part of the project."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))


def _load_module(name_or_path: str):
    if name_or_path.endswith(".py") or os.sep in name_or_path or "/" in name_or_path:
        path = os.path.abspath(name_or_path)
        if not os.path.isfile(path):
            raise ValueError(f"GAdapt configuration file not found: {name_or_path}")
        spec = importlib.util.spec_from_file_location(f"gadapt_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    if name_or_path not in available_gadapt_configs():
        raise ValueError(f"Unknown GAdapt configuration '{name_or_path}'. Available: {', '.join(available_gadapt_configs())}; "
                         f"or give the path of a .py file that defines GADAPT_PARAMETERS")
    return importlib.import_module(f"{__name__}.{name_or_path}")


def load_gadapt_config(name_or_path: str) -> dict[str, Any]:
    """The GAdapt parameters of the configuration: the tuned parameters and the fixed options, checked."""
    module = _load_module(name_or_path)
    parameters = getattr(module, "GADAPT_PARAMETERS", None)
    if not isinstance(parameters, dict):
        raise ValueError(f"GAdapt configuration '{name_or_path}' must define GADAPT_PARAMETERS, a dict")
    both = [old for old, new in REPLACED_PARAMETERS.items() if old in parameters and any(n in parameters for n in new)]
    if both:
        raise ValueError(f"GAdapt configuration '{name_or_path}' sets both {both} and their replacements "
                         f"{[REPLACED_PARAMETERS[o] for o in both]}; set one of them")
    missing = [p for p in TUNED_PARAMETERS if p not in parameters
               and not (p in REPLACED_PARAMETERS and REPLACED_PARAMETERS[p][0] in parameters)]
    unknown = sorted(set(parameters) - set(TUNED_PARAMETERS) - set(FIXED_OPTIONS) - set(OPTIONAL_OPTIONS))
    if missing or unknown:
        raise ValueError(f"GAdapt configuration '{name_or_path}': "
                         + (f"missing parameters {missing}. " if missing else "")
                         + (f"unknown parameters {unknown} (allowed: {', '.join(TUNED_PARAMETERS + tuple(FIXED_OPTIONS) + OPTIONAL_OPTIONS)})." if unknown else ""))
    return {**FIXED_OPTIONS, **parameters}


def load_gadapt_use_cases(name_or_path: str) -> list[int] | None:
    """The use cases of the configuration (`USE_CASES`), or None when it does not define them."""
    use_cases = getattr(_load_module(name_or_path), "USE_CASES", None)
    if use_cases is None:
        return None
    if (not isinstance(use_cases, (list, tuple)) or not use_cases
            or not all(isinstance(u, int) and not isinstance(u, bool) and u > 0 for u in use_cases)):
        raise ValueError(f"GAdapt configuration '{name_or_path}': USE_CASES must be a non-empty list of use case numbers, e.g. [4, 6, 11]")
    return list(use_cases)
