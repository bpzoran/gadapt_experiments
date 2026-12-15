"""
A text file that describes one execution of the experiments: `experiment_description.txt` in the folder of the execution
(results/<timestamp>/). It says what was run (the command), which functions were executed, when it started and ended, and all the
parameters, the ones given on the command line and the default ones.

The file is written when the execution starts (with the end time "not finished yet") and written again when it ends, with the end time,
the duration and the status: completed, failed (with the error) or interrupted. A failure to write the file never stops the experiment.
"""
from __future__ import annotations

import datetime
import os
import platform
import re
import shlex
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from research_experiments.functions.transformed import TRANSFORMABLE_FUNCTIONS
from research_experiments.settings.cmaes_configs import available_cmaes_configs, load_cmaes_config
from research_experiments.settings.config_selection import resolve_config
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.settings.gadapt_configs import available_gadapt_configs, load_gadapt_config
from research_experiments.settings.pygad_adaptive_configs import available_pygad_adaptive_configs, load_pygad_adaptive_config
from research_experiments.settings.pygad_random_configs import available_pygad_random_configs, load_pygad_random_config
from research_experiments.settings.scipy_de_configs import available_scipy_de_configs, load_scipy_de_config

DESCRIPTION_FILE_NAME = "experiment_description.txt"
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_FOLDER_SETTINGS = ("csv_path", "results_path", "plot_path")  # the folders of the execution are created when it starts
_PACKAGES = ("gadapt", "pygad", "scipy", "numpy", "cmaes", "pandas", "matplotlib")
_USE_CASES_DIR = Path(__file__).resolve().parent.parent


def session_directory() -> Path | None:
    """The folder of the execution (the parent of the csv folder created by init_logging), or None before logging is initialized."""
    csv_path = ExperimentGASettings().csv_path
    return Path(csv_path).parent if csv_path else None


def _use_cases() -> list[dict]:
    """The use cases of the project (use_case_NN_*.py): number, title, name of the cost function, ENABLED. Read from the source text."""
    found = []
    for path in sorted(_USE_CASES_DIR.glob("use_case_*.py")):
        match = re.match(r"use_case_(\d+)_", path.name)
        if not match:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        title = re.search(r'^TITLE\s*=\s*["\'](.+?)["\']', text, re.MULTILINE)
        enabled = re.search(r"^ENABLED\s*=\s*(True|False)", text, re.MULTILINE)
        function = re.search(r"^from research_experiments\.functions\.\w+ import (\w+_func)\b", text, re.MULTILINE)
        found.append(dict(number=int(match.group(1)), file=path.name,
                          title=title.group(1) if title else path.stem,
                          function=function.group(1) if function else "",
                          enabled=not enabled or enabled.group(1) == "True"))
    return sorted(found, key=lambda u: u["number"])


def _executed_use_cases(use_cases_setting) -> list[dict]:
    """The use cases that run: those named in the settings, or all the enabled ones; each marked with whether it is enabled."""
    wanted = None if use_cases_setting is None else {int(u) for u in use_cases_setting}
    return [u for u in _use_cases() if (u["number"] in wanted if wanted is not None else u["enabled"])]


def _git_state() -> str:
    try:
        cwd = Path(__file__).resolve().parent
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        if commit.returncode != 0:
            return "not a git repository"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=5)
        return commit.stdout.strip() + (" (with uncommitted changes)" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _versions() -> list[str]:
    lines = [f"python {platform.python_version()} on {platform.platform()}"]
    for package in _PACKAGES:
        try:
            lines.append(f"{package} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{package} (not installed)")
    return lines


def _format_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return str(value)


def _parameters(settings: ExperimentGASettings, given: set[str]) -> list[tuple[str, str, str]]:
    """(name, value, source) of every setting: "command line" when it was given on the command line, otherwise "default"."""
    rows = []
    for name, attribute in vars(type(settings)).items():
        if not isinstance(attribute, property) or name.startswith("_"):
            continue
        try:
            value = getattr(settings, name)
        except Exception as error:  # a setting that cannot be read is reported, not hidden
            value = f"<cannot be read: {error}>"
        source = "command line" if name in given else ("created for this execution" if name in _FOLDER_SETTINGS else "default")
        rows.append((name, _format_value(value), source))
    return rows


def _configurations(settings: ExperimentGASettings, use_cases: list[dict]) -> tuple[list[str], list[str]]:
    """
    The configuration (see config_selection) that every enabled algorithm uses for every function, and the parameters of each
    configuration used (they replace the common settings, such as population_size, for that algorithm only).
    """
    algorithms = []
    if settings.gadapt_diversity_mutation_enabled:
        algorithms.append(("GAdapt", "gadapt", settings.gadapt_config, available_gadapt_configs(), load_gadapt_config))
    if settings.cmaes_enabled:
        algorithms.append(("CMA-ES", "cmaes", settings.cmaes_config, available_cmaes_configs(), load_cmaes_config))
    if settings.scipy_de_enabled:
        algorithms.append(("SciPy DE", "scipy_de", settings.scipy_de_config, available_scipy_de_configs(), load_scipy_de_config))
    if settings.pygad_random_mutation_enabled:
        algorithms.append(("PyGAD random", "pygad_random", settings.pygad_random_config, available_pygad_random_configs(),
                           load_pygad_random_config))
    if settings.pygad_adaptive_mutation_enabled:
        algorithms.append(("PyGAD adaptive", "pygad_adaptive", settings.pygad_adaptive_config, available_pygad_adaptive_configs(),
                           load_pygad_adaptive_config))
    lines = []
    used = {}  # (label, configuration name) -> loader, in the order first used
    for use_case in use_cases:
        function = use_case["function"]
        transform = settings.function_transform if function in TRANSFORMABLE_FUNCTIONS else "none"
        chosen = []
        for label, key, setting, available, loader in algorithms:
            try:
                # the configuration may depend on the number of variables (a variant <name>_<n>d tuned for n variables)
                names = {n: resolve_config(setting, key, available, function, transform, n)[0] for n in settings.variable_numbers}
                for name in names.values():
                    used.setdefault((label, name), loader)
                if len(set(names.values())) == 1:
                    chosen.append(f"{label}: {next(iter(names.values()))}")
                else:
                    chosen.append(f"{label}: " + ", ".join(f"{name} ({n} variables)" for n, name in names.items()))
            except Exception as error:
                chosen.append(f"{label}: <{error}>")
        lines.append(f"  {use_case['number']:>2} {use_case['title']:<34} (transform {transform}): " + "; ".join(chosen))
    parameters = []
    for (label, name), loader in used.items():
        try:
            values = loader(name)
        except Exception as error:
            parameters.append(f"  {label} '{name}': <{error}>")
            continue
        if not values:
            parameters.append(f"  {label} '{name}': no configuration; the common parameters below are used")
            continue
        parameters.append(f"  {label} '{name}':")
        width = max(len(k) for k in values)
        parameters += [f"      {k:<{width}} = {_format_value(v)}" for k, v in values.items()]
    return lines, parameters


def build_description(started: datetime.datetime, ended: datetime.datetime | None, status: str, command: str,
                      given: set[str], use_case_source: str | None) -> str:
    settings = ExperimentGASettings()
    session = session_directory()
    use_cases = _executed_use_cases(settings.use_cases)
    out = ["EXPERIMENT RUN DESCRIPTION", "=" * 26, ""]
    out += [f"Folder        : {session}" if session else "Folder        : (not created)",
            f"Start time    : {started.strftime(_TIME_FORMAT)}",
            f"End time      : {ended.strftime(_TIME_FORMAT) if ended else 'not finished yet'}"]
    if ended:
        out.append(f"Duration      : {str(ended - started).split('.')[0]}")
    out += [f"Status        : {status}", f"Working dir   : {os.getcwd()}", f"Code version  : git {_git_state()}", "",
            "COMMAND", "-------", command, ""]
    out += ["FUNCTIONS EXECUTED", "------------------",
            f"Use cases: " + (" ".join(str(u["number"]) for u in use_cases) or "none")
            + (f" (from {use_case_source})" if use_case_source else (" (all the enabled ones)" if settings.use_cases is None else " (settings)"))]
    out += [f"  {u['number']:>2} {u['title']:<34} {u['function']}" for u in use_cases]
    out += [f"Variable numbers: {_format_value(settings.variable_numbers)}; function transform: {settings.function_transform}; "
            f"share of inactive variables: {settings.inactive_variables_share:g}; "
            f"runs per strategy: {settings.num_runs}"]
    if settings.budget_mode != "generations":
        out.append("Evaluation budget: " + ", ".join(f"{n} variables: {settings.get_evaluation_budget(n)}" for n in settings.variable_numbers))
    out += ["", "STRATEGIES", "----------"]
    for label, enabled in (("GAdapt with diversity mutation", settings.gadapt_diversity_mutation_enabled),
                           ("GAdapt with random mutation", settings.gadapt_random_mutation_enabled),
                           ("PyGAD with adaptive mutation", settings.pygad_adaptive_mutation_enabled),
                           ("PyGAD with random mutation", settings.pygad_random_mutation_enabled),
                           ("SciPy differential evolution", settings.scipy_de_enabled),
                           ("CMA-ES", settings.cmaes_enabled)):
        out.append(f"  {label:<32} {'enabled' if enabled else 'disabled'}")
    out += ["", "CONFIGURATION USED PER FUNCTION (the settings gadapt_config, cmaes_config, scipy_de_config, pygad_*_config; 'auto' chooses per function)",
            "-" * 100]
    per_function, configuration_parameters = _configurations(settings, use_cases)
    out += per_function
    out += ["", "PARAMETERS OF THE CONFIGURATIONS USED (they replace the common parameters below, such as population_size, for that algorithm)",
            "-" * 100] + configuration_parameters
    out += ["", "COMMON PARAMETERS (all settings; source: given on the command line, or the default of the program; an algorithm with a",
            "configuration uses the configuration's values instead)",
            "-" * 100]
    rows = _parameters(settings, given)
    width = max(len(name) for name, _, _ in rows)
    out += [f"  {name:<{width}} = {value}   [{source}]" for name, value, source in rows]
    out += ["", "SOFTWARE", "--------"] + [f"  {line}" for line in _versions()]
    return "\n".join(out) + "\n"


class RunDescription:
    """Writes the description file of an execution at its start and again at its end."""

    def __init__(self, given: set[str], use_case_source: str | None):
        self._started = datetime.datetime.now()
        self._given = given
        self._use_case_source = use_case_source
        self._command = "python " + shlex.join(sys.argv)
        self._file = (session_directory() or Path(".")) / DESCRIPTION_FILE_NAME
        self._text = ""

    def _write(self, text: str):
        try:
            self._file.write_text(text, encoding="utf-8")
        except Exception as error:  # the description must never stop the experiment
            print(f"WARNING: the experiment description could not be written to {self._file}: {error}")

    def start(self):
        """Writes the description with the settings as they are now (the settings change while the use cases run)."""
        try:
            self._text = build_description(self._started, None, "running", self._command, self._given, self._use_case_source)
        except Exception as error:
            self._text = f"EXPERIMENT RUN DESCRIPTION\n\nThe description could not be built: {error}\nCommand: {self._command}\n"
        self._write(self._text)

    def finish(self, status: str = "completed"):
        """Writes the same description again with the end time, the duration and the status."""
        ended = datetime.datetime.now()
        text = self._text.replace("End time      : not finished yet",
                                  f"End time      : {ended.strftime(_TIME_FORMAT)}\nDuration      : {str(ended - self._started).split('.')[0]}", 1)
        text = text.replace("Status        : running", f"Status        : {status}", 1)
        self._write(text)
