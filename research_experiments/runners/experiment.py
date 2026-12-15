import importlib.metadata
import inspect
import math
import sys
from collections.abc import Callable
from typing import Optional

import gadapt

import numpy as np
import pygad

from gadapt.ga import GA

from research_experiments.plugins.pygad.pygad_blending_crossover import blend_crossover_pygad
from research_experiments.plugins.pygad.pygad_roulette_wheel_selection import get_pygad_parent_selection
from research_experiments.utils import csv_writter
from research_experiments.utils.budget import (EARLY_WINDOW_SHARE, RunRecord, aggregate_on_grid, budget_panel_title,
                                               grid_for_traces, resample_runs)
from research_experiments.utils.data_aggregation import aggregate_convergence, aggregate_gap_convergence, resolve_optimum, GAP_FLOOR
from research_experiments.utils.exp_logging import log_message_info
from research_experiments.runners.gadapt_experiment import execute_gadapt_experiment
from research_experiments.runners.pygad_experiment import execute_pygad_experiment
from research_experiments.runners.scipy_de_experiment import execute_scipy_de_experiment
from research_experiments.runners.cmaes_experiment import execute_cmaes_experiment
from research_experiments.functions.inactive import (MINIMUM_ACTIVE_VARIABLES, InactiveVariablesFunction, active_count,
                                                   active_variables, inactive_prefix)
from research_experiments.functions.transformed import (FUNCTIONS_WITH_OPTIONAL_INACTIVE_VARIABLES, TRANSFORMABLE_FUNCTIONS, make_transformed_function,
                                                        transform_prefix)
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings
from research_experiments.settings.cmaes_configs import available_cmaes_configs
from research_experiments.settings.config_selection import resolve_config
from research_experiments.settings.gadapt_configs import available_gadapt_configs, load_gadapt_config
from research_experiments.settings.pygad_adaptive_configs import available_pygad_adaptive_configs, load_pygad_adaptive_config
from research_experiments.settings.pygad_config_loader import pygad_options
from research_experiments.settings.pygad_random_configs import available_pygad_random_configs, load_pygad_random_config
from research_experiments.settings.scipy_de_configs import available_scipy_de_configs
from research_experiments.utils.experiment_utils import transform_function_string, get_fitness_range, summarize_ga, \
    number_of_generations_for_performance_check
from research_experiments.utils.plot_fitness_per_generation import plot_convergence_curve

def _installed_gadapt_version() -> str:
    try:
        return importlib.metadata.version("gadapt")
    except importlib.metadata.PackageNotFoundError:
        return "(version unknown)"


# GAdapt stops a run after this many seconds (default 600 s), which would silently cut long runs with many variables
GADAPT_BUDGET_TIMEOUT_SECONDS = 10 ** 7


class Experiment:

    def __init__(self, f: Callable, args_bounds: list[dict[str, float]] = None, experiment_name = None) -> None:
        self._args_bounds = None
        self.args_bounds_list = []
        self._arg_bounds = None
        self.f = f
        self._base_f = f  # f is replaced by its transformed variant when function_transform is set
        self._effective_transform = "none"
        if args_bounds is None:
            args_bounds = []
        self.args_bounds = args_bounds
        self.app_settings = ExperimentGASettings()
        if experiment_name is None or experiment_name == "":
            experiment_name = f.__name__
        self._experiment_name = experiment_name
        self._base_experiment_name = experiment_name

    @property
    def experiment_name(self) -> str:
        """The name of the experiment, which also names all output files. It says which termination was used (the
        stagnation rule or the evaluation budget), so that budget runs never overwrite stagnation runs."""
        number_of_variables = len(self._args_bounds)
        budget = self.app_settings.get_evaluation_budget(number_of_variables)
        if budget is not None:
            return self._experiment_name + f" ({number_of_variables} variables, budget = {budget} evaluations)"
        return self._experiment_name + f" ({number_of_variables} variables, saturation = {self.app_settings.saturation_criteria})"

    @property
    def args_bounds(self) -> list:
        return self._arg_bounds

    @args_bounds.setter
    def args_bounds(self, value: list):
        if value not in self.args_bounds_list: # Only add if not already present
            self.args_bounds_list.append(value)

    def fill_args_with_same_values(self, low: float, high: float,  number_of_args: int | list[int] = 0, step: Optional[float] = None) -> None:
        self.args_bounds_list = []
        if number_of_args == 0 or number_of_args is None:
            number_of_args = ExperimentGASettings().variable_numbers
        if isinstance(number_of_args, int):
            bounds = {"low": low, "high": high, **({"step": step} if step is not None else {})}
            self.args_bounds = [bounds.copy() for _ in range(number_of_args)]
        elif isinstance(number_of_args, list):
            number_of_args = list(set(number_of_args) & set(self.app_settings.variable_numbers))
            if len(number_of_args) == 0:
                return
            self.args_bounds_list = []
            for num_of_args in number_of_args:
                bounds = {"low": low, "high": high, **({"step": step} if step is not None else {})}
                arg_bounds = [bounds.copy() for _ in range(num_of_args)]
                self.args_bounds_list.append(arg_bounds)


    def fill_gadapt_with_args(self, ga: GA) -> None:
        for ab in self._args_bounds:
            step = ab.get("step")
            low = ab.get("low")
            high = ab.get("high")
            ga.add(min_value=low, max_value=high, step=step)


    # Define fitness function
    def fitness_func(self, ga_instance, solution, solution_idx):
        return 0 - self.f(solution)

    def _apply_function_transform(self) -> None:
        """
        Sets the cost function (self.f) and the name of the experiment for the current bounds: the original function, or
        - with function_transform != "none" - its shifted and/or rotated variant, so that every strategy optimises the
        same transformed function. The bounds themselves stay unchanged. The functions that cannot be transformed run as
        they are. With inactive_variables_share > 0 only a part of the variables enters the (transformed) function, see
        functions/inactive.py.
        """
        function_name = getattr(self._base_f, "__name__", "")
        self.f, self._experiment_name, self._effective_transform = self._base_f, self._base_experiment_name, "none"
        bounds = [(ab.get("low"), ab.get("high")) for ab in self._args_bounds]
        active = self._active_variables(function_name, len(bounds))
        if active is not None:
            bounds = [bounds[i] for i in active]
        self._transform_function(function_name, bounds)
        if active is not None:
            share = self.app_settings.inactive_variables_share
            self.f = InactiveVariablesFunction(self.f, share, active)
            self._experiment_name = f"{inactive_prefix(share)} {self._experiment_name}"
            log_message_info(f"{self._experiment_name} ({len(self._args_bounds)} variables): {len(active)} active, at positions "
                             f"{', '.join(str(i) for i in active)}; the other variables have no effect")

    def _active_variables(self, function_name: str, number_of_variables: int) -> Optional[np.ndarray]:
        """The positions of the active variables, or None when all the variables of this experiment are active."""
        share = self.app_settings.inactive_variables_share
        if share == 0:
            return None
        if function_name not in FUNCTIONS_WITH_OPTIONAL_INACTIVE_VARIABLES:
            log_message_info(f"inactive_variables_share = {share:g} is not applied to {self._base_experiment_name}: only "
                             f"{', '.join(FUNCTIONS_WITH_OPTIONAL_INACTIVE_VARIABLES)} get inactive variables.")
            return None
        if active_count(number_of_variables, share) == number_of_variables:
            log_message_info(f"inactive_variables_share = {share:g} leaves no inactive variable among {number_of_variables} "
                             f"(at least {MINIMUM_ACTIVE_VARIABLES} are active). Running {self._base_experiment_name} unchanged.")
            return None
        return active_variables(function_name, number_of_variables, share)

    def _transform_function(self, function_name: str, bounds: list) -> None:
        """Applies function_transform to the function of the variables that have the given bounds."""
        function_transform = self.app_settings.function_transform
        if function_transform == "none":
            return
        if function_name not in TRANSFORMABLE_FUNCTIONS:
            log_message_info(f"function_transform = {function_transform} is not applied to {self._base_experiment_name}: only "
                             f"{', '.join(TRANSFORMABLE_FUNCTIONS)} are transformed. Running the untransformed function.")
            return
        transformed = make_transformed_function(self._base_f, function_name, function_transform, bounds)
        self.f = transformed
        self._experiment_name = f"{transform_prefix(function_transform)} {self._base_experiment_name}"
        self._effective_transform = function_transform
        log_message_info(f"{self._experiment_name} ({len(bounds)} variables): optimum o = "
                         f"{np.array2string(transformed.shift[:5], precision=4)}{' ...' if len(bounds) > 5 else ''}"
                         f"{', rotation R random orthogonal' if function_transform != 'shifted' else ''}")

    def execute_experiment(self):
        for args_bounds in self.args_bounds_list:
            self._args_bounds = args_bounds
            self._apply_function_transform()
            if self.app_settings.budget_mode != "generations":
                # no stagnation rule in the budget modes, so the saturation criteria are not repeated
                log_message_info(f"Executing experiment: {self.experiment_name} with args bounds: {args_bounds} "
                                 f"and evaluation budget: {self.app_settings.get_evaluation_budget(len(args_bounds))}")
                self._execute_single_experiment()
                continue
            for saturation_criteria in self.app_settings.saturation_criterias:
                self.app_settings.saturation_criteria = saturation_criteria
                log_message_info(f"Executing experiment: {self.experiment_name} with args bounds: {args_bounds} and saturation criteria: {saturation_criteria}")
                self._execute_single_experiment()

    def _gadapt_termination(self, budget: Optional[int]) -> dict:
        """GAdapt options that end a run: the stagnation rule + the generation cap, or the evaluation budget."""
        if budget is None:
            return dict(exit_check="min_cost",
                        max_attempt_no=self.app_settings.saturation_criteria,
                        number_of_generations=self.app_settings.number_of_generations)
        # no max_attempt_no and no number_of_generations; the timeout is large because the default (600 s) would
        # silently cut long runs with many variables
        return dict(exit_check="evaluations", max_evaluations=budget, timeout=GADAPT_BUDGET_TIMEOUT_SECONDS)

    def _create_gadapt(self, budget: Optional[int], **options) -> GA:
        if budget is not None and "max_evaluations" not in inspect.signature(GA.__init__).parameters:
            raise RuntimeError(
                "The evaluation-budget modes need a GAdapt release with exit_check=\"evaluations\" and max_evaluations "
                f"(gadapt {_installed_gadapt_version()} is installed in {sys.executable}; it does not have them). "
                "Install gadapt>=0.5.6 in that environment: pip install -r requirements.txt")
        if options.get("saturation_to_reset") is not None and "saturation_to_reset" not in inspect.signature(GA.__init__).parameters:
            raise RuntimeError(
                f"The GAdapt configuration sets saturation_to_reset, which needs gadapt>=0.5.7 (gadapt {_installed_gadapt_version()} is "
                f"installed in {sys.executable}). Install it in that environment: pip install -r requirements.txt")
        for option, release in (("adaptive_step_random_probability", "0.6.2"), ("parent_pool", "0.6.1"),
                                ("population_mutation_rate", "0.6.0")):
            if options.get(option) is not None and option not in inspect.signature(GA.__init__).parameters:
                raise RuntimeError(
                    f"The GAdapt configuration sets {option}, which needs gadapt>={release} (gadapt {_installed_gadapt_version()} is "
                    f"installed in {sys.executable}). Install it in that environment: pip install -r requirements.txt")
        # the common settings; a strategy may replace any of them through options
        parameters = dict(population_size=self.app_settings.population_size,
                          percentage_of_mutation_candidate_solutions=self.app_settings.percentage_of_mutation_candidate_solutions,
                          percentage_of_mutation_decision_variables=self.app_settings.percentage_of_mutation_decision_variables,
                          keep_elitism_percentage=self.app_settings.keep_elitism_percentage,
                          **self._gadapt_termination(budget))
        parameters.update(options)
        return GA(cost_function=self.f, **parameters)

    def _create_pygad(self, budget: Optional[int], parent_selection_type, pygad_parameters: Optional[dict] = None,
                      mutation_kind: str = "random", **options):
        """
        PyGAD with the common settings, or with the parameters of a PyGAD configuration (settings/pygad_*_configs), which replace the
        population size, elitism, parents, parent selection, crossover and mutation probability of this strategy only.
        """
        if budget is None:
            # the stagnation rule of the strategy; the generation cap is applied by the runner
            termination = dict(num_generations=1000, stop_criteria=f"saturate_{self.app_settings.saturation_criteria}")
        else:
            # no stagnation rule, and a generation count that never limits the run: the runner stops it from the
            # on_generation callback, when the next generation could exceed the budget
            termination = dict(num_generations=budget, stop_criteria=None)
        common = dict(num_parents_mating=round((self.app_settings.keep_elitism_percentage / 100) * self.app_settings.population_size),
                      parent_selection_type=parent_selection_type,
                      sol_per_pop=self.app_settings.population_size,
                      keep_elitism=round((self.app_settings.keep_elitism_percentage / 100) * self.app_settings.population_size),
                      crossover_type=blend_crossover_pygad)
        if pygad_parameters is not None:
            common.update(pygad_options(pygad_parameters, mutation_kind, blend_crossover_pygad, get_pygad_parent_selection))
            options.pop("mutation_probability", None)  # the configuration sets it
        ga = pygad.GA(num_genes=len(self._args_bounds),
                      gene_type=float,
                      gene_space=self._args_bounds,
                      fitness_func=self.fitness_func,
                      suppress_warnings=True,
                      **common,
                      **termination,
                      **options)
        if pygad_parameters is not None and pygad_parameters["crossover_type"] == "blend":
            ga.blend_alpha = float(pygad_parameters["blend_alpha"])  # read by the blending crossover of the experiments
        return ga

    def _execute_single_experiment(self):
        result_list = []
        runs: dict = {}
        final_results: dict = {}
        min_cost_per_generations_per_run_per_mutation_type: dict = {}
        average_generations: dict = {}
        records_per_strategy: dict[str, list[RunRecord]] = {}
        app_settings = ExperimentGASettings()
        number_of_variables = len(self._args_bounds)
        # the budget of cost-function evaluations, or None for the stagnation rule + generation cap
        budget = app_settings.get_evaluation_budget(number_of_variables)
        # the configuration of each algorithm for this function: a separable (not rotated) function gets the separable_functions
        # configuration of the algorithm, if it has one, or its variant for this number of variables (config_selection); a configuration
        # named in the settings is used as it is
        function_name = getattr(self._base_f, "__name__", "")
        gadapt_config, gadapt_why = resolve_config(app_settings.gadapt_config, "gadapt", available_gadapt_configs(), function_name, self._effective_transform, number_of_variables)
        cmaes_config, _ = resolve_config(app_settings.cmaes_config, "cmaes", available_cmaes_configs(), function_name, self._effective_transform, number_of_variables)
        scipy_de_config, _ = resolve_config(app_settings.scipy_de_config, "scipy_de", available_scipy_de_configs(), function_name, self._effective_transform, number_of_variables)
        pygad_random_config, random_why = resolve_config(app_settings.pygad_random_config, "pygad_random", available_pygad_random_configs(), function_name, self._effective_transform, number_of_variables)
        pygad_adaptive_config, adaptive_why = resolve_config(app_settings.pygad_adaptive_config, "pygad_adaptive", available_pygad_adaptive_configs(), function_name, self._effective_transform, number_of_variables)
        pygad_parent_selection_type = get_pygad_parent_selection(self.app_settings.pygad_parent_selection)

        # the optimization of each enabled strategy: (name, unit of its length, function that runs it)
        # run(records) returns (min cost per generation per run, average best cost, average cost after the first
        # n generations, average number of generations)
        strategies = []
        if self.app_settings.scipy_de_enabled:
            strategies.append(("differential evolution", "iterations", lambda records, name: execute_scipy_de_experiment(
                cost_function=self.f,
                bounds=[(ab.get("low"), ab.get("high")) for ab in self._args_bounds],
                optimization_name=name,
                result_list=result_list,
                run_records=records,
                budget=budget,
                config_name=scipy_de_config)))
        if self.app_settings.cmaes_enabled:
            strategies.append(("cma-es", "generations", lambda records, name: execute_cmaes_experiment(
                cost_function=self.f,
                bounds=[(ab.get("low"), ab.get("high")) for ab in self._args_bounds],
                optimization_name=name,
                result_list=result_list,
                run_records=records,
                budget=budget,
                config_name=cmaes_config)))
        if self.app_settings.pygad_random_mutation_enabled:
            ##### PyGAD OPTIMIZATION WITH RANDOM MUTATION ###############
            # Define min, max values, and steps for each parameter
            pygad_random_parameters = load_pygad_random_config(pygad_random_config)
            if pygad_random_parameters is not None:
                log_message_info(f"PyGAD random mutation uses the configuration '{pygad_random_config}' ({random_why}): "
                                 + ", ".join(f"{k}={v!r}" for k, v in pygad_random_parameters.items()))

            def get_random_mutation_ga_instance():
                return self._create_pygad(budget, pygad_parent_selection_type, pygad_parameters=pygad_random_parameters,
                                          mutation_kind="random",
                                          mutation_type="random",
                                          mutation_probability=self.app_settings.pygad_random_mutation_probability)
            strategies.append(("random mutation", "generations", lambda records, name: execute_pygad_experiment(
                get_random_mutation_ga_instance, name, result_list, app_settings.number_of_generations,
                run_records=records, budget=budget)))
        if self.app_settings.gadapt_random_mutation_enabled:
            ##### GADAPT OPTIMIZATION WITH RANDOM MUTATION ###############
            ga = self._create_gadapt(
                budget,
                population_mutation="cost_diversity, variable_columnar_diversity, parent_diversity, random",
                candidate_solution_mutation="variable_columnar_diversity",
                decision_variable_mutation="variable_columnar_diversity,cost_diversity,random",
                parent_selection="roulette_wheel",
                immigration_number=0,
                crossover_probability=0.5,
                crossover="blending, variable_columnar_diversity, cost_diversity",
                ensure_unique_individuals=False,
                normal_distribution_mutation_min_std_dev_decay_generations=self.app_settings.normal_distribution_mutation_min_std_dev_decay_generations,
                logging=False)

            # Addition of variables with specified ranges and steps
            self.fill_gadapt_with_args(ga)
            strategies.append(("random mutation", "generations", lambda records, name, ga=ga: execute_gadapt_experiment(
                ga, name, result_list, run_records=records, budget=budget)))
        if self.app_settings.gadapt_diversity_mutation_enabled:
            ##### GADAPT OPTIMIZATION WITH DIVERSITY MUTATION ###############
            # The parameters come from the GAdapt configuration chosen with --gadapt_config (settings/gadapt_configs): they replace
            # the common population size, elitism and mutation percentages for this strategy only.
            gadapt_parameters = load_gadapt_config(gadapt_config)
            log_message_info(f"GAdapt diversity mutation uses the configuration '{gadapt_config}' ({gadapt_why}): "
                             + ", ".join(f"{k}={v!r}" for k, v in gadapt_parameters.items()))
            # the decay of the minimum standard deviation: the configuration's value when it sets one, otherwise the common setting
            gadapt_parameters = {"normal_distribution_mutation_min_std_dev_decay_generations":
                                     self.app_settings.normal_distribution_mutation_min_std_dev_decay_generations,
                                 **gadapt_parameters}
            ga = self._create_gadapt(budget, **gadapt_parameters, logging=False)

            # Addition of variables with specified ranges and steps
            self.fill_gadapt_with_args(ga)
            strategies.append(("diversity mutation", "generations", lambda records, name, ga=ga: execute_gadapt_experiment(
                ga, name, result_list, run_records=records, budget=budget)))
        if self.app_settings.pygad_adaptive_mutation_enabled:
            ##### PYGAD OPTIMIZATION WITH ADAPTIVE MUTATION ###############
            pygad_adaptive_parameters = load_pygad_adaptive_config(pygad_adaptive_config)
            if pygad_adaptive_parameters is not None:
                log_message_info(f"PyGAD adaptive mutation uses the configuration '{pygad_adaptive_config}' ({adaptive_why}): "
                                 + ", ".join(f"{k}={v!r}" for k, v in pygad_adaptive_parameters.items()))

            def get_adaptive_mutation_ga_instance():
                return self._create_pygad(budget, pygad_parent_selection_type, pygad_parameters=pygad_adaptive_parameters,
                                          mutation_kind="adaptive",
                                          # probability of mutating a decision variable: for low-quality, and for high-quality solutions
                                          mutation_probability=list(self.app_settings.pygad_adaptive_mutation_probabilities),
                                          mutation_type="adaptive")
            strategies.append(("adaptive mutation", "generations", lambda records, name: execute_pygad_experiment(
                get_adaptive_mutation_ga_instance, name, result_list, app_settings.number_of_generations,
                run_records=records, budget=budget)))

        for mutation_type, unit, run_strategy in strategies:
            optimization_name = f"{self.experiment_name} - {mutation_type}"
            records: list[RunRecord] = []
            min_cost_per_generations_per_run, final_min_cost, mean_fitness_per_generation, average_number_of_generations = run_strategy(records, optimization_name)
            records_per_strategy[mutation_type] = records
            final_results.setdefault("Experiment", {})
            final_results["Experiment"]["Experiment name"] = transform_function_string(self._experiment_name)
            final_results["Experiment"]["Number of variables"] = number_of_variables
            if budget is not None:
                final_results["Experiment"]["Evaluation budget"] = budget
            else:
                final_results["Experiment"]["Saturation after generations"] = self.app_settings.saturation_criteria
            avg_number_of_generations_for_performance = number_of_generations_for_performance_check(
                average_number_of_generations, self.app_settings.percentage_of_generations_for_performance
            )
            final_results["Experiment"][mutation_type] = {
                "Average fitness": f"{final_min_cost:.10f}",
                f"Average fitness after {avg_number_of_generations_for_performance} {unit}": f"{mean_fitness_per_generation:.10f}",
                f"Average number of {unit}": f"{average_number_of_generations:.10f}",
            }
            if budget is None:
                runs[mutation_type] = aggregate_convergence(
                    min_cost_per_generations_per_run,
                    stat=self.app_settings.plot_stat,
                    band=self.app_settings.plot_band,
                )
            min_cost_per_generations_per_run_per_mutation_type[mutation_type] = min_cost_per_generations_per_run
            average_generations[mutation_type] = average_number_of_generations

        ######### FINAL RESULTS #############

        log_message_info("************Final results:************")
        for r in result_list:
            log_message_info(r)

        # Budget modes: every run is a best-so-far cost trace with the cumulative number of evaluations at each point;
        # the strategies are compared on a common grid of evaluation checkpoints (the best cost at or before each one).
        traces = {}
        grid = None
        grid_runs = {}
        if budget is not None:
            traces = {strategy: [(costs, record.eval_trace) for costs, record in zip(strategy_runs, records_per_strategy[strategy])]
                      for strategy, strategy_runs in min_cost_per_generations_per_run_per_mutation_type.items()}
            grid = grid_for_traces(traces, budget)
            grid_runs = {strategy: resample_runs(strategy_traces, grid) for strategy, strategy_traces in traces.items()}
            for strategy, strategy_runs in grid_runs.items():
                runs[strategy] = aggregate_on_grid(
                    aggregate_convergence(strategy_runs, stat=self.app_settings.plot_stat, band=self.app_settings.plot_band),
                    grid, traces[strategy])
            # the first n checkpoints of the grid that lie within the first 25% of the budget
            window = max(2, int(np.sum(grid <= EARLY_WINDOW_SHARE * budget)))
            ga_summary = summarize_ga(grid_runs, app_settings.percentage_of_generations_for_performance, performance_n=window)
            for strategy, metrics in ga_summary.items():
                # lengths in generations, as reported by the runners; the early window is a number of evaluations
                metrics["avg_generations"] = round(average_generations[strategy])
                metrics["avg_generations_for_performance"] = EARLY_WINDOW_SHARE * budget
        else:
            ga_summary = summarize_ga(min_cost_per_generations_per_run_per_mutation_type,
                                      app_settings.percentage_of_generations_for_performance)
        for strategy, metrics in ga_summary.items():
            records = records_per_strategy[strategy]
            metrics["avg_evaluations"] = float(np.mean([r.evaluations for r in records])) if budget is not None and records else math.nan
            metrics["avg_time_seconds"] = float(np.mean([r.time_seconds for r in records])) if records else math.nan
        if app_settings.log_to_file:
            csv_name = transform_function_string(self.experiment_name)
            csv_writter.aggregated_data_to_csv(runs, experiment_name=csv_name, x_name="evaluations" if budget is not None else "gen")
            csv_writter.runs_to_csv(min_cost_per_generations_per_run_per_mutation_type, experiment_name=csv_name,
                                    evaluation_traces={strategy: [record.eval_trace for record in records_per_strategy[strategy]]
                                                       for strategy in records_per_strategy} if budget is not None else None)
            csv_writter.run_stats_to_csv(records_per_strategy, experiment_name=csv_name, function_transform=self._effective_transform)
            csv_writter.export_ga_summary_to_csv(ga_summary, file_name=csv_name, experiment_name=transform_function_string(self._experiment_name), number_of_variables=number_of_variables,
                                                 saturation_generations=0 if budget is not None else self.app_settings.saturation_criteria,
                                                 budget_mode=app_settings.budget_mode, evaluation_budget=budget,
                                                 function_transform=self._effective_transform)
        if self.app_settings.plot_fitness:
            # Curves for the plot: every run contributes at every generation (stopped runs keep their
            # final value), expressed as gap to the optimum for a log axis.
            n_vars = number_of_variables
            f_star, f_star_known = resolve_optimum(self._experiment_name, min_cost_per_generations_per_run_per_mutation_type, n_vars)
            gap_label = "Gap to optimum f \u2212 f*" if f_star_known else "Gap to best found"
            if budget is not None:
                # evaluations on the x-axis, from 0 to the budget; the budget is shown in the title and as a line
                plot_runs = {
                    strategy: aggregate_on_grid(
                        aggregate_gap_convergence(strategy_runs, len(grid), f_star,
                                                  stat=self.app_settings.plot_stat, band=self.app_settings.plot_band),
                        grid, traces[strategy])
                    for strategy, strategy_runs in grid_runs.items()
                }
                plot_convergence_curve(agg=plot_runs,
                                       # average number of evaluations: a strategy's own line is drawn only if it is below the budget
                                       x0={strategy: m["avg_evaluations"] for strategy, m in ga_summary.items()},
                                       description=self.experiment_name,
                                       outdir=app_settings.plot_path,
                                       save=app_settings.log_to_file,
                                       basename=self.experiment_name,
                                       metrics_by_strategy=ga_summary,
                                       x_max=budget,
                                       gap_floor=GAP_FLOOR,
                                       gap_label=gap_label,
                                       budget=budget,
                                       panel_title=budget_panel_title(transform_function_string(self._experiment_name), n_vars, budget,
                                                                      app_settings.budget_mode, app_settings.evaluations_per_variable))
            else:
                x_max = app_settings.number_of_generations
                plot_runs = {
                    strategy: aggregate_gap_convergence(
                        strategy_runs, x_max, f_star,
                        stat=self.app_settings.plot_stat, band=self.app_settings.plot_band)
                    for strategy, strategy_runs in min_cost_per_generations_per_run_per_mutation_type.items()
                }
                plot_convergence_curve(agg=plot_runs,
                                       # average generations exactly as reported in final_results
                                       x0={strategy: m["avg_generations"] for strategy, m in ga_summary.items()},
                                       description=self.experiment_name,
                                       outdir=app_settings.plot_path,
                                       save=app_settings.log_to_file,
                                       basename=self.experiment_name,
                                       metrics_by_strategy=ga_summary,
                                       x_max=x_max,
                                       gap_floor=GAP_FLOOR,
                                       gap_label=gap_label)


def analyze_runs(runs: dict[str, dict[str, np.ndarray]]):
    all_uppers = np.concatenate([
        data["upper"] for data in runs.values() if len(data["upper"]) > 0
    ])
    all_lowers = np.concatenate([
        data["lower"] for data in runs.values() if len(data["lower"]) > 0
    ])
    lowest = np.min(all_lowers)
    highest = np.max(all_uppers)
    max_len = max(len(data["center"]) for data in runs.values())
    return lowest, highest, max_len
