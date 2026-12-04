"""
The loading and checking of PyGAD configurations, shared by the two packages `pygad_random_configs` (PyGAD with random mutation) and
`pygad_adaptive_configs` (PyGAD with adaptive mutation).

A configuration is a Python module (or any .py file) that defines `PYGAD_PARAMETERS`, a dict with the parameters that were optimized:

    population_size          number of solutions in the population (sol_per_pop)
    keep_elitism_percentage  the elite: this percentage of the population is kept unchanged in the next generation (keep_elitism),
                             at least 1 solution and at most population_size - 1
    parents_percentage       the pool of parents: this percentage of the population mates (num_parents_mating), at least 2 solutions
    parent_selection         roulette_wheel (ranks, as in GAdapt), sss (steady state: the best), rank, tournament or random
    k_tournament             the tournament size (only for parent_selection "tournament"; default 3)
    crossover_type           blend (the blending crossover of the experiments), single_point, two_points, uniform or scattered
    blend_alpha              alpha of the blending crossover (only for blend; default 0.5)
    crossover_probability    probability that a solution takes part in a built-in crossover (not for blend; default 1)
    mutation_probability     random mutation: the probability that a gene of an offspring is replaced by a random value within its bounds
    mutation_probability_low_quality, mutation_probability_high_quality
                             adaptive mutation: the same probability for the offspring that are worse / not worse than the average
                             fitness of the population (a generation costs twice as many evaluations as with random mutation)

The parameters that do not matter for the chosen operators may be left out. Without a configuration (`none`) PyGAD uses the common
settings: --population_size, --keep_elitism_percentage (which is also the number of parents), --pygad_parent_selection, the blending
crossover, and --pygad_random_mutation_probability or --pygad_adaptive_mutation_probabilities.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
from typing import Any

PARENT_SELECTIONS = ("roulette_wheel", "sss", "rank", "tournament", "random")
CROSSOVERS = ("blend", "single_point", "two_points", "uniform", "scattered")
MUTATION_PARAMETERS = {"random": ("mutation_probability",),
                       "adaptive": ("mutation_probability_low_quality", "mutation_probability_high_quality")}
REQUIRED = ("population_size", "keep_elitism_percentage", "parents_percentage", "parent_selection", "crossover_type")
OPTIONAL_DEFAULTS = {"k_tournament": 3, "blend_alpha": 0.5, "crossover_probability": 1.0}

NO_CONFIG = "none"


def parameter_names(kind: str) -> tuple[str, ...]:
    return REQUIRED + tuple(OPTIONAL_DEFAULTS) + MUTATION_PARAMETERS[kind]


def is_no_config(name_or_path: str) -> bool:
    return str(name_or_path).strip().lower() in ("", NO_CONFIG)


def available_configs(package_path) -> list[str]:
    """The names of the configurations that are part of a package."""
    return sorted(m.name for m in pkgutil.iter_modules(package_path) if not m.name.startswith("_"))


def _load_module(name_or_path: str, package_name: str, package_path, kind: str):
    if name_or_path.endswith(".py") or os.sep in name_or_path or "/" in name_or_path:
        path = os.path.abspath(name_or_path)
        if not os.path.isfile(path):
            raise ValueError(f"PyGAD ({kind} mutation) configuration file not found: {name_or_path}")
        spec = importlib.util.spec_from_file_location(f"pygad_{kind}_config_{os.path.splitext(os.path.basename(path))[0]}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    names = available_configs(package_path)
    if name_or_path not in names:
        raise ValueError(f"Unknown PyGAD ({kind} mutation) configuration '{name_or_path}'. Available: {', '.join(names) or 'none yet'}, "
                         f"or '{NO_CONFIG}'; or give the path of a .py file that defines PYGAD_PARAMETERS")
    return importlib.import_module(f"{package_name}.{name_or_path}")


def _number(label: str, name: str, value, low: float, high: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"PyGAD configuration '{label}': {name} must be a number between {low:g} and {high:g}")


def load_pygad_config(name_or_path: str, kind: str, package_name: str, package_path) -> dict[str, Any] | None:
    """The PyGAD parameters of the configuration (checked, with the defaults of the optional ones); None for 'none'."""
    if is_no_config(name_or_path):
        return None
    module = _load_module(name_or_path, package_name, package_path, kind)
    parameters = getattr(module, "PYGAD_PARAMETERS", None)
    if not isinstance(parameters, dict):
        raise ValueError(f"PyGAD configuration '{name_or_path}' must define PYGAD_PARAMETERS, a dict")
    allowed = parameter_names(kind)
    required = REQUIRED + MUTATION_PARAMETERS[kind]
    missing = [p for p in required if p not in parameters]
    unknown = sorted(set(parameters) - set(allowed))
    if missing or unknown:
        raise ValueError(f"PyGAD ({kind} mutation) configuration '{name_or_path}': "
                         + (f"missing parameters {missing}. " if missing else "")
                         + (f"unknown parameters {unknown} (allowed: {', '.join(allowed)})." if unknown else ""))
    c = {**OPTIONAL_DEFAULTS, **parameters}
    population = c["population_size"]
    if isinstance(population, bool) or not isinstance(population, int) or population < 2:
        raise ValueError(f"PyGAD configuration '{name_or_path}': population_size must be an integer of at least 2")
    _number(name_or_path, "keep_elitism_percentage", c["keep_elitism_percentage"], 0, 100)
    _number(name_or_path, "parents_percentage", c["parents_percentage"], 0, 100)
    if c["parent_selection"] not in PARENT_SELECTIONS:
        raise ValueError(f"PyGAD configuration '{name_or_path}': parent_selection must be one of {', '.join(PARENT_SELECTIONS)}")
    if c["crossover_type"] not in CROSSOVERS:
        raise ValueError(f"PyGAD configuration '{name_or_path}': crossover_type must be one of {', '.join(CROSSOVERS)}")
    if isinstance(c["k_tournament"], bool) or not isinstance(c["k_tournament"], int) or c["k_tournament"] < 1:
        raise ValueError(f"PyGAD configuration '{name_or_path}': k_tournament must be an integer of at least 1")
    _number(name_or_path, "blend_alpha", c["blend_alpha"], 0, 10)
    _number(name_or_path, "crossover_probability", c["crossover_probability"], 0, 1)
    for name in MUTATION_PARAMETERS[kind]:
        _number(name_or_path, name, c[name], 0, 1)
    return c


def counts(c: dict[str, Any]) -> tuple[int, int, int]:
    """(population, elite, parents) of a configuration: the number of solutions that are kept, and that mate, in a population."""
    population = int(c["population_size"])
    elite = min(max(1, round(float(c["keep_elitism_percentage"]) / 100 * population)), population - 1)
    parents = min(max(2, round(float(c["parents_percentage"]) / 100 * population)), population)
    return population, elite, parents


def pygad_options(c: dict[str, Any], kind: str, blend_crossover, parent_selection) -> dict[str, Any]:
    """
    The arguments of pygad.GA that a configuration sets: population, parents, elite, parent selection, crossover and the mutation
    probability. `blend_crossover` is the blending crossover function of the experiments, `parent_selection` the function that turns the
    name of a parent selection into the value of parent_selection_type (the roulette wheel of the experiments is a function).
    """
    population, elite, parents = counts(c)
    blend = c["crossover_type"] == "blend"
    options = dict(sol_per_pop=population, keep_elitism=elite, num_parents_mating=parents,
                   parent_selection_type=parent_selection(c["parent_selection"]), K_tournament=int(c["k_tournament"]),
                   crossover_type=blend_crossover if blend else c["crossover_type"],
                   crossover_probability=None if blend else float(c["crossover_probability"]))
    if kind == "random":
        options["mutation_probability"] = float(c["mutation_probability"])
    else:
        low, high = sorted((float(c["mutation_probability_low_quality"]), float(c["mutation_probability_high_quality"])), reverse=True)
        options["mutation_probability"] = [low, high]
    return options
