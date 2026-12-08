import argparse
from typing import Callable

from research_experiments.utils.exp_logging import init_logging, log_message_info
from research_experiments.utils.run_description import RunDescription
from research_experiments.settings.experiment_ga_settings import ExperimentGASettings, BUDGET_MODES, FUNCTION_TRANSFORMS
from research_experiments.settings.config_selection import is_auto
from research_experiments.settings.gadapt_configs import DEFAULT_GADAPT_CONFIG, load_gadapt_use_cases

_logged_use_cases = [None]


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def run_experiment(experiment: Callable) -> None:
    parser = argparse.ArgumentParser(description="Run Genetic Algorithm Experiment")

    # Ints
    parser.add_argument("--population_size", type=int, help="Population size")
    parser.add_argument("--num_runs", type=int, help="Number of runs")
    parser.add_argument("--logging_step", type=int, help="Logging step")
    parser.add_argument("--saturation_criteria", type=int, help="Saturation criteria")
    parser.add_argument("--number_of_generations", type=int, help="Number of generations")
    parser.add_argument("--evaluations_per_variable", type=int,
                        help="Budget mode evaluations_per_variable: budget B = evaluations_per_variable x number of variables (default 10000)")
    parser.add_argument("--max_evaluations", type=int,
                        help="Budget mode fixed_evaluations: budget B = max_evaluations for every number of variables (default 20000)")
    parser.add_argument("--workers", type=int,
                        help="Number of worker processes that execute the runs of a strategy in parallel: 1 (default) one run after another, "
                             "0 one process per CPU. The results do not depend on it when --seed is set; the run times do")
    parser.add_argument("--seed", type=int,
                        help="Seed of run 0; run i of every strategy uses seed + i. Not set (unseeded runs) by default")

    # Floats
    parser.add_argument("--percentage_of_mutation_candidate_solutions", "--percentage_of_mutation_chromosomes", type=float,
                        help="Percentage of mutation candidate solutions (--percentage_of_mutation_chromosomes is the previous name)")
    parser.add_argument("--percentage_of_mutation_decision_variables", "--percentage_of_mutation_genes", type=float,
                        help="Percentage of mutation decision variables (--percentage_of_mutation_genes is the previous name)")
    parser.add_argument("--keep_elitism_percentage", type=float, help="Keep elitism percentage")
    parser.add_argument("--percentage_of_generations_for_performance", type=float, help="Percentage of generations for performance")

    # Bools
    parser.add_argument("--plot_fitness", type=str2bool, help="Plot fitness")
    parser.add_argument("--gadapt_random_mutation_enabled", type=str2bool, help="Gadapt random mutation enabled")
    parser.add_argument("--pygad_random_mutation_enabled", type=str2bool, help="Pygad random mutation enabled")
    parser.add_argument("--gadapt_diversity_mutation_enabled", type=str2bool, help="Gadapt diversity mutation enabled")
    parser.add_argument("--pygad_adaptive_mutation_enabled", type=str2bool, help="Pygad adaptive mutation enabled")
    parser.add_argument("--log_to_file", type=str2bool, help="Log to file")
    parser.add_argument("--scipy_de_enabled", type=str2bool, help="SciPy differential evolution enabled")
    parser.add_argument("--cmaes_enabled", type=str2bool, help="CMA-ES enabled")
    parser.add_argument("--cmaes_center_start", type=str2bool,
                        help="CMA-ES: start at the centre of the bounds (the old behaviour) instead of at a uniformly random point (default false)")

    parser.add_argument("--cmaes_sigma_fraction", type=float,
                        help="CMA-ES: the initial standard deviation, as a fraction of the range of the variables")
    parser.add_argument("--pygad_random_mutation_probability", type=float,
                        help="Mutation probability of PyGAD random mutation (0-1)")
    parser.add_argument("--pygad_adaptive_mutation_probabilities", type=float, nargs=2, metavar=("LOW_QUALITY", "HIGH_QUALITY"),
                        help="Mutation probabilities of PyGAD adaptive mutation (0-1): for low-quality and for high-quality solutions")

    parser.add_argument("--normal_distribution_mutation_min_std_dev_decay_generations", type=float,
                        help="GAdapt: the lower bound of the standard deviation of the normal distribution mutation is divided by 10 for every "
                             "such number of consecutive generations without an improvement of the minimal cost. Not set (off) by default")

    # Strings
    parser.add_argument("--pygad_parent_selection", type=str,
                        help="Parent selection of the PyGAD strategies: roulette_wheel (as in GAdapt), or a PyGAD type: sss, rws, sus, rank, random, tournament")
    parser.add_argument("--scipy_de_strategy", type=str, help="Strategy of SciPy Differential Evolution, e.g. best1exp")
    parser.add_argument("--function_transform", type=str, choices=FUNCTION_TRANSFORMS,
                        help="Transformation of the scalable benchmark functions (Sphere, Rastrigin, Ackley, Griewank, Rosenbrock, Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic, Levy, "
                             "Styblinski-Tang): none (default), shifted, rotated or shifted_rotated. The other use cases are not transformed")
    parser.add_argument("--inactive_variables_share", type=float,
                        help="Share of the variables of the scalable benchmark functions (those of --function_transform) that have no effect "
                             "on the cost, e.g. 0.8: a fifth of the variables, at least 2, are active. 0 (default): all variables are active. "
                             "The configurations and the evaluation budget do not change")
    parser.add_argument("--gadapt_config", type=str,
                        help="Configuration of GAdapt with diversity mutation: the name of a module of research_experiments/settings/"
                             "gadapt_configs (all_functions, separable_functions, non_separable_functions or rotated_functions), the path of a .py file that defines "
                             "GADAPT_PARAMETERS, or auto (the default: separable_functions for the separable functions Sphere, Rastrigin, "
                             "Styblinski-Tang, High-Conditioned Elliptic, Levy and Rastrigin with inactive variables and non_separable_functions for Rosenbrock, Ackley, Griewank, Schwefel 1.2 "
                             "and Expanded Schaffer F6, unless they are rotated, rotated_functions for the rotated functions, all_functions for the others). "
                             "It replaces the common population size, elitism and mutation percentages for that strategy")
    parser.add_argument("--cmaes_config", type=str,
                        help="Configuration of CMA-ES: the name of a module of research_experiments/settings/cmaes_configs "
                             "(separable_functions), the path of a .py file that defines CMAES_PARAMETERS, none (the common --population_size and "
                             "--cmaes_sigma_fraction), or auto (the default: separable_functions for the separable functions unless they "
                             "are rotated, none for the others). It replaces these two settings for CMA-ES only")
    parser.add_argument("--scipy_de_config", type=str,
                        help="Configuration of SciPy Differential Evolution: the name of a module of research_experiments/settings/"
                             "scipy_de_configs (all_functions, separable_functions, non_separable_functions, rotated_functions), the path of a .py file that "
                             "defines SCIPY_DE_PARAMETERS, none (the common --population_size and --scipy_de_strategy, "
                             "mutation (0.5, 1), recombination 0.7), or auto (the default: separable_functions for the separable functions, "
                             "non_separable_functions for Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, unless they are rotated, "
                             "rotated_functions for the rotated functions; none for the others). It replaces the population size, strategy, mutation and recombination for SciPy DE only")
    parser.add_argument("--pygad_random_config", type=str,
                        help="Configuration of PyGAD with random mutation: the name of a module of research_experiments/settings/"
                             "pygad_random_configs, the path of a .py file that defines PYGAD_PARAMETERS, none (the common settings: "
                             "--population_size, --keep_elitism_percentage, --pygad_parent_selection, --pygad_random_mutation_probability), or auto "
                             "(the default: separable_functions for the separable functions and non_separable_functions for Rosenbrock, "
                             "Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, unless they are rotated, rotated_functions for the rotated "
                             "functions, where the configuration exists; none for the others)")
    parser.add_argument("--pygad_adaptive_config", type=str,
                        help="Configuration of PyGAD with adaptive mutation: the name of a module of research_experiments/settings/"
                             "pygad_adaptive_configs, the path of a .py file that defines PYGAD_PARAMETERS, none (the common settings, with "
                             "--pygad_adaptive_mutation_probabilities), or auto (the default, as --pygad_random_config)")
    parser.add_argument("--budget_mode", type=str, choices=BUDGET_MODES,
                        help="Termination: generations (stagnation rule + generation cap, default), evaluations_per_variable "
                             "(B = evaluations_per_variable x variables) or fixed_evaluations (B = max_evaluations). "
                             "In the two budget modes there is no stagnation rule and no generation cap")
    parser.add_argument("--plot_stat", type=str, help="Plot stat")
    parser.add_argument("--plot_band", type=str, help="Plot band")
    parser.add_argument("--csv_path", type=str, help="CSV path")
    parser.add_argument("--results_path", type=str, help="Results path")
    parser.add_argument("--plot_path", type=str, help="Plot path")
    parser.add_argument("--base_output_dir", type=str, help="Base output directory for all output files")

    # Lists
    parser.add_argument("--variable_numbers", type=int, nargs='+', help="Variable numbers")
    parser.add_argument("--saturation_criterias", type=int, nargs='+', help="Saturation criterias")
    parser.add_argument("--usecase", type=str, nargs='+', help="Use cases")

    args, unknown = parser.parse_known_args()
    use_case_source = None

    app_settings = ExperimentGASettings()

    if args.population_size is not None: app_settings.population_size = args.population_size
    if args.num_runs is not None: app_settings.num_runs = args.num_runs
    if args.logging_step is not None: app_settings.logging_step = args.logging_step
    if args.saturation_criteria is not None: app_settings.saturation_criteria = args.saturation_criteria
    if args.number_of_generations is not None: app_settings.number_of_generations = args.number_of_generations
    if args.evaluations_per_variable is not None: app_settings.evaluations_per_variable = args.evaluations_per_variable
    if args.max_evaluations is not None: app_settings.max_evaluations = args.max_evaluations
    if args.seed is not None: app_settings.seed = args.seed
    if args.workers is not None: app_settings.workers = args.workers
    if args.budget_mode is not None: app_settings.budget_mode = args.budget_mode
    if args.gadapt_config is not None: app_settings.gadapt_config = args.gadapt_config
    if args.cmaes_config is not None: app_settings.cmaes_config = args.cmaes_config
    if args.scipy_de_config is not None: app_settings.scipy_de_config = args.scipy_de_config
    if args.pygad_random_config is not None: app_settings.pygad_random_config = args.pygad_random_config
    if args.pygad_adaptive_config is not None: app_settings.pygad_adaptive_config = args.pygad_adaptive_config
    if args.function_transform is not None: app_settings.function_transform = args.function_transform
    if args.inactive_variables_share is not None: app_settings.inactive_variables_share = args.inactive_variables_share
    if args.cmaes_center_start is not None: app_settings.cmaes_center_start = args.cmaes_center_start
    
    if args.percentage_of_mutation_candidate_solutions is not None: app_settings.percentage_of_mutation_candidate_solutions = args.percentage_of_mutation_candidate_solutions
    if args.percentage_of_mutation_decision_variables is not None: app_settings.percentage_of_mutation_decision_variables = args.percentage_of_mutation_decision_variables
    if args.normal_distribution_mutation_min_std_dev_decay_generations is not None: app_settings.normal_distribution_mutation_min_std_dev_decay_generations = args.normal_distribution_mutation_min_std_dev_decay_generations
    if args.pygad_random_mutation_probability is not None: app_settings.pygad_random_mutation_probability = args.pygad_random_mutation_probability
    if args.pygad_adaptive_mutation_probabilities is not None: app_settings.pygad_adaptive_mutation_probabilities = args.pygad_adaptive_mutation_probabilities
    if args.pygad_parent_selection is not None: app_settings.pygad_parent_selection = args.pygad_parent_selection
    if args.scipy_de_strategy is not None: app_settings.scipy_de_strategy = args.scipy_de_strategy
    if args.keep_elitism_percentage is not None: app_settings.keep_elitism_percentage = args.keep_elitism_percentage
    if args.percentage_of_generations_for_performance is not None: app_settings.percentage_of_generations_for_performance = args.percentage_of_generations_for_performance

    if args.plot_fitness is not None: app_settings.plot_fitness = args.plot_fitness
    if args.gadapt_diversity_mutation_enabled is not None: app_settings.gadapt_diversity_mutation_enabled = args.gadapt_diversity_mutation_enabled
    if args.gadapt_random_mutation_enabled is not None: app_settings.gadapt_random_mutation_enabled = args.gadapt_random_mutation_enabled
    if args.pygad_random_mutation_enabled is not None: app_settings.pygad_random_mutation_enabled = args.pygad_random_mutation_enabled
    if args.pygad_adaptive_mutation_enabled is not None: app_settings.pygad_adaptive_mutation_enabled = args.pygad_adaptive_mutation_enabled
    if args.log_to_file is not None: app_settings.log_to_file = args.log_to_file
    if args.scipy_de_enabled is not None: app_settings.scipy_de_enabled = args.scipy_de_enabled
    if args.cmaes_enabled is not None: app_settings.cmaes_enabled = args.cmaes_enabled
    if args.cmaes_sigma_fraction is not None: app_settings.cmaes_sigma_fraction = args.cmaes_sigma_fraction

    if args.plot_stat is not None: app_settings.plot_stat = args.plot_stat
    if args.plot_band is not None: app_settings.plot_band = args.plot_band
    if args.csv_path is not None: app_settings.csv_path = args.csv_path
    if args.results_path is not None: app_settings.results_path = args.results_path
    if args.plot_path is not None: app_settings.plot_path = args.plot_path
    if args.base_output_dir is not None: app_settings.base_output_dir = args.base_output_dir

    if args.variable_numbers is not None: app_settings.variable_numbers = args.variable_numbers
    if args.saturation_criterias is not None: app_settings.saturation_criterias = args.saturation_criterias
    if args.usecase is not None:
        use_cases = []
        for item in args.usecase:
            parts = item.replace('_', ' ').replace(',', ' ').split()
            use_cases.extend([int(p) for p in parts])
        app_settings.use_cases = use_cases
        use_case_source = "the command line or run file (--usecase)"
    elif app_settings.gadapt_diversity_mutation_enabled:
        # no functions were chosen: the functions of the GAdapt configuration, if it names any (otherwise all of them run)
        # with "auto" the functions of the usual configuration (the ten scalable ones; the separable ones are a subset)
        use_case_config = DEFAULT_GADAPT_CONFIG if is_auto(app_settings.gadapt_config) else app_settings.gadapt_config
        config_use_cases = load_gadapt_use_cases(use_case_config)
        if config_use_cases is not None:
            app_settings.use_cases = config_use_cases
            use_case_source = f"the GAdapt configuration '{use_case_config}'" + (" (auto)" if is_auto(app_settings.gadapt_config) else "")

    if "--mutation_ratio" in unknown:
        print("WARNING: --mutation_ratio was removed and is ignored. The mutation probabilities of the PyGAD strategies are set with "
              "--pygad_random_mutation_probability and --pygad_adaptive_mutation_probabilities.")

    app_settings.backup_settings()

    # the execution that creates the results folder also writes its description (experiment_description.txt); the use cases it runs
    # call run_experiment again, and they find the folder already created
    description = None
    if app_settings.csv_path is None:
        init_logging(log_to_file=app_settings.log_to_file, logging_dir=app_settings.base_output_dir or "")
        description = RunDescription(given={("use_cases" if name == "usecase" else name) for name, value in vars(args).items() if value is not None}, use_case_source=use_case_source)
        description.start()

    # the arguments are parsed again by the main() of every use case: the use cases are logged once
    message = (f"Use cases to run: {' '.join(str(u) for u in app_settings.use_cases)} (from {use_case_source})"
               if app_settings.use_cases is not None else "Use cases to run: all")
    if message != _logged_use_cases[0]:
        _logged_use_cases[0] = message
        log_message_info(message)

    if description is None:
        experiment()
        return
    try:
        experiment()
    except KeyboardInterrupt:
        description.finish("interrupted")
        raise
    except BaseException as error:
        description.finish(f"failed: {type(error).__name__}: {error}")
        raise
    description.finish("completed")
