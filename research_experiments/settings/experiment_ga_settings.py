# Parent selection types of the PyGAD strategies: "roulette_wheel" is the custom selection from
# research_experiments/plugins/pygad (as in GAdapt); the others are PyGAD's built-in types.
PYGAD_PARENT_SELECTIONS = ("roulette_wheel", "sss", "rws", "sus", "rank", "random", "tournament")

# Strategies of scipy.optimize.differential_evolution
SCIPY_DE_STRATEGIES = (
    "best1bin", "best1exp", "best2bin", "best2exp", "rand1bin", "rand1exp", "rand2bin", "rand2exp",
    "randtobest1bin", "randtobest1exp", "currenttobest1bin", "currenttobest1exp",
)


# Termination modes: "generations" is the stagnation rule (saturation_criteria) plus the generation cap
# (number_of_generations); the other two give every strategy the same budget of cost-function evaluations
# and no early-stop rule.
BUDGET_MODES = ("generations", "evaluations_per_variable", "fixed_evaluations")

# Transformation of the scalable benchmark functions, f_T(x) = f(R (x - o) + x_base*): "none" (the original function),
# "shifted" (R = I), "rotated" (o = x_base*) or "shifted_rotated". See research_experiments/functions/transformed.py.
FUNCTION_TRANSFORMS = ("none", "shifted", "rotated", "shifted_rotated")


class ExperimentGASettings:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ExperimentGASettings, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        population_size: int = 64,
        percentage_of_mutation_candidate_solutions: float = 60,
        percentage_of_mutation_decision_variables: float = 60,
        keep_elitism_percentage: float = 50.0,
        num_runs: int = 1000,
        logging_step: int = 50,
        percentage_of_generations_for_performance: float = 0.25,
        plot_fitness: bool = True,
        saturation_criteria: int = 20,
        number_of_generations: int = 600,
        gadapt_random_mutation_enabled: bool = False,
        pygad_random_mutation_enabled: bool = True,
        gadapt_diversity_mutation_enabled: bool = True,
        pygad_adaptive_mutation_enabled: bool = True,
        scipy_de_enabled: bool = True,
        pygad_parent_selection: str = "roulette_wheel",
        pygad_random_mutation_probability: float = 0.1,
        pygad_adaptive_mutation_probabilities=None,
        scipy_de_strategy: str = "best1exp",
        cmaes_enabled: bool = True,
        cmaes_sigma_fraction: float = 0.3,
        normal_distribution_mutation_min_std_dev_decay_generations=None,
        cmaes_center_start: bool = False,
        budget_mode: str = "generations",
        evaluations_per_variable: int = 10000,
        max_evaluations: int = 20000,
        seed: int | None = None,
        function_transform: str = "none",
        inactive_variables_share: float = 0.0,
        workers: int = 1,
        gadapt_config: str = "auto",
        cmaes_config: str = "auto",
        scipy_de_config: str = "auto",
        pygad_random_config: str = "auto",
        pygad_adaptive_config: str = "auto",
        log_to_file: bool = True,
        plot_stat = "mean",
        plot_band = "ci",
        variable_numbers=None,
        saturation_criterias=None,
        use_cases=None,
        csv_path: str = None,
        results_path: str = None,
        plot_path: str = None,
        result_path: str = None,
        base_output_dir: str = None,
    ):
        # Prevent reinitialization for the singleton
        if getattr(self, "_initialized", False):
            return
        if variable_numbers is None:
            variable_numbers = [2, 7, 20]
        if pygad_adaptive_mutation_probabilities is None:
            pygad_adaptive_mutation_probabilities = [0.6, 0.1]
        if saturation_criterias is None:
            saturation_criterias = [15]
        self._number_of_generations_ = number_of_generations
        self._population_size_ = None
        self._percentage_of_mutation_candidate_solutions_ = None
        self._percentage_of_mutation_decision_variables_ = None
        self._keep_elitism_percentage_ = None
        self._pygad_adaptive_mutation_enabled_ = None
        self._log_to_file_ = None
        self._gadapt_diversity_mutation_enabled_ = None
        self._pygad_random_mutation_enabled_ = None
        self._gadapt_random_mutation_enabled_ = None
        self._scipy_de_enabled_ = None
        self._saturation_criteria_ = None
        self._plot_fitness_ = None
        self._percentage_of_generations_for_performance_ = None
        self._logging_step_ = None
        self._num_runs_ = None
        self._use_cases_ = None
        self._pygad_parent_selection_ = None
        self._pygad_random_mutation_probability_ = None
        self._pygad_adaptive_mutation_probabilities_ = None
        self._scipy_de_strategy_ = None
        self._cmaes_enabled_ = None
        self._cmaes_sigma_fraction_ = None
        self._normal_distribution_mutation_min_std_dev_decay_generations_ = None
        self._cmaes_center_start_ = None
        self._budget_mode_ = None
        self._evaluations_per_variable_ = None
        self._max_evaluations_ = None
        self._seed_ = None
        self._function_transform_ = None
        self._inactive_variables_share_ = None
        self._workers_ = None
        self._gadapt_config_ = None
        self._cmaes_config_ = None
        self._scipy_de_config_ = None
        self._pygad_random_config_ = None
        self._pygad_adaptive_config_ = None

        self._population_size = population_size
        self._percentage_of_mutation_candidate_solutions = percentage_of_mutation_candidate_solutions
        self._percentage_of_mutation_decision_variables = percentage_of_mutation_decision_variables
        self._keep_elitism_percentage = keep_elitism_percentage
        self._num_runs = num_runs
        self._logging_step = logging_step
        self._percentage_of_generations_for_performance = percentage_of_generations_for_performance
        self._plot_fitness = plot_fitness
        self._saturation_criteria = saturation_criteria
        self._plot_stat = plot_stat
        self._plot_band = plot_band
        self._csv_path = csv_path
        self._results_path = results_path
        self._plot_path = plot_path
        self._result_path = result_path
        self._gadapt_random_mutation_enabled = gadapt_random_mutation_enabled
        self._number_of_generations = number_of_generations
        self._pygad_random_mutation_enabled = pygad_random_mutation_enabled
        self._gadapt_diversity_mutation_enabled = gadapt_diversity_mutation_enabled
        self._pygad_adaptive_mutation_enabled = pygad_adaptive_mutation_enabled
        self._scipy_de_enabled = scipy_de_enabled
        self._log_to_file = log_to_file
        self._variable_numbers = variable_numbers
        self._saturation_criterias = saturation_criterias
        self._use_cases = use_cases
        self._base_output_dir = base_output_dir
        self._pygad_parent_selection = pygad_parent_selection
        self._pygad_random_mutation_probability = pygad_random_mutation_probability
        self._pygad_adaptive_mutation_probabilities = pygad_adaptive_mutation_probabilities
        self._scipy_de_strategy = scipy_de_strategy
        self._cmaes_enabled = cmaes_enabled
        self._cmaes_sigma_fraction = cmaes_sigma_fraction
        self._normal_distribution_mutation_min_std_dev_decay_generations = normal_distribution_mutation_min_std_dev_decay_generations
        self.cmaes_center_start = cmaes_center_start
        self.budget_mode = budget_mode
        self.evaluations_per_variable = evaluations_per_variable
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.function_transform = function_transform
        self.inactive_variables_share = inactive_variables_share
        self.workers = workers
        self.gadapt_config = gadapt_config
        self.cmaes_config = cmaes_config
        self.scipy_de_config = scipy_de_config
        self.pygad_random_config = pygad_random_config
        self.pygad_adaptive_config = pygad_adaptive_config
        self.backup_settings()

        self._initialized = True

    def backup_settings(self):
        self._population_size_ = self.population_size
        self._percentage_of_mutation_candidate_solutions_ = self.percentage_of_mutation_candidate_solutions
        self._percentage_of_mutation_decision_variables_ = self.percentage_of_mutation_decision_variables
        self._keep_elitism_percentage_ = self.keep_elitism_percentage
        self._num_runs_ = self.num_runs
        self._logging_step_ = self.logging_step
        self._percentage_of_generations_for_performance_ = self.percentage_of_generations_for_performance
        self._plot_fitness_ = self.plot_fitness
        self._saturation_criteria_ = self.saturation_criteria
        self._number_of_generations_ = self.number_of_generations

        self._gadapt_random_mutation_enabled_ = self.gadapt_random_mutation_enabled
        self._pygad_random_mutation_enabled_ = self.pygad_random_mutation_enabled
        self._gadapt_diversity_mutation_enabled_ = self.gadapt_diversity_mutation_enabled
        self._pygad_adaptive_mutation_enabled_ = self.pygad_adaptive_mutation_enabled
        self._scipy_de_enabled_ = self.scipy_de_enabled
        self._log_to_file_ = self.log_to_file
        self._plot_stat_ = self.plot_stat
        self._plot_band_ = self.plot_band
        self._csv_path_ = self.csv_path
        self._results_path_ = self.results_path
        self._plot_path_ = self.plot_path
        self._variable_numbers_ = self.variable_numbers
        self._saturation_criterias_ = self.saturation_criterias
        self._use_cases_ = self.use_cases
        self._base_output_dir_ = self.base_output_dir
        self._pygad_parent_selection_ = self.pygad_parent_selection
        self._pygad_random_mutation_probability_ = self.pygad_random_mutation_probability
        self._pygad_adaptive_mutation_probabilities_ = self.pygad_adaptive_mutation_probabilities
        self._scipy_de_strategy_ = self.scipy_de_strategy
        self._cmaes_enabled_ = self.cmaes_enabled
        self._cmaes_sigma_fraction_ = self.cmaes_sigma_fraction
        self._normal_distribution_mutation_min_std_dev_decay_generations_ = self.normal_distribution_mutation_min_std_dev_decay_generations
        self._cmaes_center_start_ = self.cmaes_center_start
        self._budget_mode_ = self.budget_mode
        self._evaluations_per_variable_ = self.evaluations_per_variable
        self._max_evaluations_ = self.max_evaluations
        self._seed_ = self.seed
        self._function_transform_ = self.function_transform
        self._inactive_variables_share_ = self.inactive_variables_share
        self._workers_ = self.workers
        self._gadapt_config_ = self.gadapt_config
        self._cmaes_config_ = self.cmaes_config
        self._scipy_de_config_ = self.scipy_de_config
        self._pygad_random_config_ = self.pygad_random_config
        self._pygad_adaptive_config_ = self.pygad_adaptive_config

    def restore_settings(self):
        self.population_size = self._population_size_
        self.percentage_of_mutation_candidate_solutions = self._percentage_of_mutation_candidate_solutions_
        self.percentage_of_mutation_decision_variables = self._percentage_of_mutation_decision_variables_
        self.keep_elitism_percentage = self._keep_elitism_percentage_
        self.num_runs = self._num_runs_
        self.logging_step = self._logging_step_
        self.percentage_of_generations_for_performance = self._percentage_of_generations_for_performance_
        self.plot_fitness = self._plot_fitness_
        self.saturation_criteria = self._saturation_criteria_
        self.number_of_generations = self._number_of_generations_

        self.gadapt_random_mutation_enabled = self._gadapt_random_mutation_enabled_
        self.pygad_random_mutation_enabled = self._pygad_random_mutation_enabled_
        self.gadapt_diversity_mutation_enabled = self._gadapt_diversity_mutation_enabled_
        self.pygad_adaptive_mutation_enabled = self._pygad_adaptive_mutation_enabled_
        self.scipy_de_enabled = self._scipy_de_enabled_
        self.log_to_file = self._log_to_file_
        self.plot_stat = self._plot_stat_
        self.plot_band = self._plot_band_
        self.csv_path = self._csv_path_
        self.results_path = self._results_path_
        self.plot_path = self._plot_path_
        self.variable_numbers = self._variable_numbers_
        self.saturation_criterias = self._saturation_criterias_
        self.use_cases = self._use_cases_
        self.base_output_dir = self._base_output_dir_
        self.pygad_parent_selection = self._pygad_parent_selection_
        self.pygad_random_mutation_probability = self._pygad_random_mutation_probability_
        self.pygad_adaptive_mutation_probabilities = self._pygad_adaptive_mutation_probabilities_
        self.scipy_de_strategy = self._scipy_de_strategy_
        self.cmaes_enabled = self._cmaes_enabled_
        self.cmaes_sigma_fraction = self._cmaes_sigma_fraction_
        self.normal_distribution_mutation_min_std_dev_decay_generations = self._normal_distribution_mutation_min_std_dev_decay_generations_
        self.cmaes_center_start = self._cmaes_center_start_
        self.budget_mode = self._budget_mode_
        self.evaluations_per_variable = self._evaluations_per_variable_
        self.max_evaluations = self._max_evaluations_
        self.seed = self._seed_
        self.function_transform = self._function_transform_
        self.inactive_variables_share = self._inactive_variables_share_
        self.workers = self._workers_
        self.gadapt_config = self._gadapt_config_
        self.cmaes_config = self._cmaes_config_
        self.scipy_de_config = self._scipy_de_config_
        self.pygad_random_config = self._pygad_random_config_
        self.pygad_adaptive_config = self._pygad_adaptive_config_

    @property
    def population_size(self) -> int:
        return self._population_size

    @population_size.setter
    def population_size(self, value: int):
        if value <= 0:
            raise ValueError("population_size must be positive")
        self._population_size = value

    @property
    def percentage_of_mutation_candidate_solutions(self) -> float:
        return self._percentage_of_mutation_candidate_solutions

    @percentage_of_mutation_candidate_solutions.setter
    def percentage_of_mutation_candidate_solutions(self, value: float):
        if not (0.0 <= value <= 100.0):
            raise ValueError("percentage_of_mutation_candidate_solutions must be between 0 and 100")
        self._percentage_of_mutation_candidate_solutions = value

    @property
    def percentage_of_mutation_decision_variables(self) -> float:
        return self._percentage_of_mutation_decision_variables

    @percentage_of_mutation_decision_variables.setter
    def percentage_of_mutation_decision_variables(self, value: float):
        if not (0.0 <= value <= 100.0):
            raise ValueError("percentage_of_mutation_decision_variables must be between 0 and 100")
        self._percentage_of_mutation_decision_variables = value

    @property
    def keep_elitism_percentage(self) -> float:
        return self._keep_elitism_percentage

    @keep_elitism_percentage.setter
    def keep_elitism_percentage(self, value: float):
        if not (0.0 <= value <= 100.0):
            raise ValueError("keep_elitism_percentage must be between 0 and 100")
        self._keep_elitism_percentage = value

    @property
    def num_runs(self) -> int:
        return self._num_runs

    @num_runs.setter
    def num_runs(self, value: int):
        if value <= 0:
            raise ValueError("num_runs must be positive")
        self._num_runs = value

    @property
    def logging_step(self) -> int:
        return self._logging_step

    @logging_step.setter
    def logging_step(self, value: int):
        if value <= 0:
            raise ValueError("logging_step must be positive")
        self._logging_step = value

    @property
    def percentage_of_generations_for_performance(self) -> float:
        return self._percentage_of_generations_for_performance

    @percentage_of_generations_for_performance.setter
    def percentage_of_generations_for_performance(self, value: float):
        if value <= 0:
            raise ValueError("percentage_of_generations_for_performance must be positive")
        self._percentage_of_generations_for_performance = value

    @property
    def plot_fitness(self) -> bool:
        return self._plot_fitness

    @plot_fitness.setter
    def plot_fitness(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("plot_fitness must be a boolean")
        self._plot_fitness = value

    @property
    def saturation_criteria(self) -> int:
        return self._saturation_criteria

    @saturation_criteria.setter
    def saturation_criteria(self, value: int):
        if value <= 0:
            raise ValueError("saturation_criteria must be positive")
        self._saturation_criteria = value

    # --- new properties ---

    @property
    def gadapt_random_mutation_enabled(self) -> bool:
        return self._gadapt_random_mutation_enabled

    @gadapt_random_mutation_enabled.setter
    def gadapt_random_mutation_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("gadapt_random_mutation_enabled must be a boolean")
        self._gadapt_random_mutation_enabled = value

    @property
    def number_of_generations(self) -> int:
        return self._number_of_generations

    @number_of_generations.setter
    def number_of_generations(self, value: int):
        if not isinstance(value, int):
            raise ValueError("number_of_generations must be an integer")
        self._number_of_generations = value

    @property
    def scipy_de_enabled(self) -> bool:
        return self._scipy_de_enabled

    @scipy_de_enabled.setter
    def scipy_de_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("scipy_de_enabled must be a boolean")
        self._scipy_de_enabled = value

    @property
    def pygad_random_mutation_enabled(self) -> bool:
        return self._pygad_random_mutation_enabled

    @pygad_random_mutation_enabled.setter
    def pygad_random_mutation_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("pygad_random_mutation_enabled must be a boolean")
        self._pygad_random_mutation_enabled = value

    @property
    def gadapt_diversity_mutation_enabled(self) -> bool:
        return self._gadapt_diversity_mutation_enabled

    @gadapt_diversity_mutation_enabled.setter
    def gadapt_diversity_mutation_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("gadapt_diversity_mutation_enabled must be a boolean")
        self._gadapt_diversity_mutation_enabled = value

    @property
    def pygad_adaptive_mutation_enabled(self) -> bool:
        return self._pygad_adaptive_mutation_enabled

    @pygad_adaptive_mutation_enabled.setter
    def pygad_adaptive_mutation_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("pygad_adaptive_mutation_enabled must be a boolean")
        self._pygad_adaptive_mutation_enabled = value

    @property
    def log_to_file(self) -> bool:
        return self._log_to_file

    @log_to_file.setter
    def log_to_file(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("log_to_file must be a boolean")
        self._log_to_file = value

    @property
    def plot_stat(self) -> str:
        return self._plot_stat

    @plot_stat.setter
    def plot_stat(self, value: str):
        if not isinstance(value, str):
            raise ValueError("plot_stat must be a string")
        self._plot_stat = value

    @property
    def plot_band(self) -> str:
        return self._plot_band

    @property
    def csv_path(self) -> str:
        return self._csv_path

    @property
    def results_path(self) -> str:
        return self._results_path

    @property
    def plot_path(self) -> str:
        return self._plot_path

    @property
    def variable_numbers(self) -> list[int]:
        return self._variable_numbers

    @variable_numbers.setter
    def variable_numbers(self, value: list[int]):
        if not isinstance(value, list):
            raise ValueError("variable_numbers must be a list")
        self._variable_numbers = value

    @property
    def saturation_criterias(self) -> list[int]:
        return self._saturation_criterias

    @saturation_criterias.setter
    def saturation_criterias(self, value: list[int]):
        if not isinstance(value, list):
            raise ValueError("saturation_criterias must be a list")
        self._saturation_criterias = value

    @property
    def use_cases(self) -> list[int]:
        return self._use_cases

    @use_cases.setter
    def use_cases(self, value: list[int]):
        self._use_cases = value

    @property
    def base_output_dir(self) -> str:
        return self._base_output_dir

    @base_output_dir.setter
    def base_output_dir(self, value: str):
        self._base_output_dir = value

    @plot_band.setter
    def plot_band(self, value: str):
        if not isinstance(value, str):
            raise ValueError("plot_band must be a string")
        self._plot_band = value

    @csv_path.setter
    def csv_path(self, value: str):
        if not isinstance(value, str):
            raise ValueError("csv_path must be a string")
        self._csv_path = value

    @results_path.setter
    def results_path(self, value: str):
        if not isinstance(value, str):
            raise ValueError("results_path must be a string")
        self._results_path = value

    @plot_path.setter
    def plot_path(self, value: str):
        if not isinstance(value, str):
            raise ValueError("plot_path must be a string")
        self._plot_path = value

    # --- strategy-specific settings ---

    @property
    def pygad_parent_selection(self) -> str:
        return self._pygad_parent_selection

    @pygad_parent_selection.setter
    def pygad_parent_selection(self, value: str):
        if value not in PYGAD_PARENT_SELECTIONS:
            raise ValueError(f"pygad_parent_selection must be one of {', '.join(PYGAD_PARENT_SELECTIONS)}")
        self._pygad_parent_selection = value

    @property
    def pygad_random_mutation_probability(self) -> float:
        return self._pygad_random_mutation_probability

    @pygad_random_mutation_probability.setter
    def pygad_random_mutation_probability(self, value: float):
        if not (0.0 <= value <= 1.0):
            raise ValueError("pygad_random_mutation_probability must be between 0 and 1")
        self._pygad_random_mutation_probability = value

    @property
    def pygad_adaptive_mutation_probabilities(self) -> list[float]:
        """Mutation probabilities of PyGAD adaptive mutation: for low-quality, and for high-quality solutions."""
        return self._pygad_adaptive_mutation_probabilities

    @pygad_adaptive_mutation_probabilities.setter
    def pygad_adaptive_mutation_probabilities(self, value: list[float]):
        if len(value) != 2 or not all(0.0 <= v <= 1.0 for v in value):
            raise ValueError("pygad_adaptive_mutation_probabilities must be two values between 0 and 1: "
                             "for low-quality, and for high-quality solutions")
        self._pygad_adaptive_mutation_probabilities = list(value)

    @property
    def scipy_de_strategy(self) -> str:
        return self._scipy_de_strategy

    @scipy_de_strategy.setter
    def scipy_de_strategy(self, value: str):
        if value not in SCIPY_DE_STRATEGIES:
            raise ValueError(f"scipy_de_strategy must be one of {', '.join(SCIPY_DE_STRATEGIES)}")
        self._scipy_de_strategy = value

    @property
    def cmaes_enabled(self) -> bool:
        return self._cmaes_enabled

    @cmaes_enabled.setter
    def cmaes_enabled(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("cmaes_enabled must be a boolean")
        self._cmaes_enabled = value

    @property
    def cmaes_sigma_fraction(self) -> float:
        """Initial standard deviation of CMA-ES, as a fraction of the range of the variables."""
        return self._cmaes_sigma_fraction

    @cmaes_sigma_fraction.setter
    def cmaes_sigma_fraction(self, value: float):
        if not value > 0:
            raise ValueError("cmaes_sigma_fraction must be positive")
        self._cmaes_sigma_fraction = value

    @property
    def normal_distribution_mutation_min_std_dev_decay_generations(self):
        """GAdapt: None (the lower bound of the Gaussian mutation step is constant), or a number of generations."""
        return self._normal_distribution_mutation_min_std_dev_decay_generations

    @normal_distribution_mutation_min_std_dev_decay_generations.setter
    def normal_distribution_mutation_min_std_dev_decay_generations(self, value):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0):
            raise ValueError("normal_distribution_mutation_min_std_dev_decay_generations must be None or a positive number")
        self._normal_distribution_mutation_min_std_dev_decay_generations = value

    @property
    def cmaes_center_start(self) -> bool:
        """CMA-ES: start every run at the centre of the bounds (the old behaviour) instead of at a uniformly random point."""
        return self._cmaes_center_start

    @cmaes_center_start.setter
    def cmaes_center_start(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError("cmaes_center_start must be a boolean")
        self._cmaes_center_start = value

    # --- termination: stagnation rule or a common budget of cost-function evaluations ---

    @property
    def budget_mode(self) -> str:
        """"generations" (stagnation rule + generation cap), "evaluations_per_variable" or "fixed_evaluations"."""
        return self._budget_mode

    @budget_mode.setter
    def budget_mode(self, value: str):
        if value not in BUDGET_MODES:
            raise ValueError(f"budget_mode must be one of {', '.join(BUDGET_MODES)}")
        self._budget_mode = value

    @property
    def evaluations_per_variable(self) -> int:
        """Budget per decision variable in the "evaluations_per_variable" mode: B = evaluations_per_variable x variables."""
        return self._evaluations_per_variable

    @evaluations_per_variable.setter
    def evaluations_per_variable(self, value: int):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("evaluations_per_variable must be a positive integer")
        self._evaluations_per_variable = value

    @property
    def max_evaluations(self) -> int:
        """Budget in the "fixed_evaluations" mode: the same for every number of variables."""
        return self._max_evaluations

    @max_evaluations.setter
    def max_evaluations(self, value: int):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("max_evaluations must be a positive integer")
        self._max_evaluations = value

    @property
    def seed(self) -> int | None:
        """None (unseeded runs), or the seed of run 0; run i of every strategy uses seed + i."""
        return self._seed

    @seed.setter
    def seed(self, value: int | None):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < 2 ** 31)):
            raise ValueError("seed must be None or an integer between 0 and 2**31 - 1")
        self._seed = value

    @property
    def gadapt_config(self) -> str:
        """The configuration of GAdapt with diversity mutation: the name of a module of settings/gadapt_configs, a path of a .py file, or "auto"
        (the default: the separable_functions configuration for separable functions, non_separable_functions for the non-separable
        ones, rotated_functions for the rotated ones; all_functions for the others)."""
        return self._gadapt_config

    @gadapt_config.setter
    def gadapt_config(self, value: str):
        if not value or not str(value).strip():
            raise ValueError("gadapt_config must be the name of a GAdapt configuration or the path of a .py file")
        self._gadapt_config = str(value).strip()

    @property
    def cmaes_config(self) -> str:
        """The configuration of CMA-ES: the name of a module of settings/cmaes_configs, a path of a .py file, "none" (the common settings), or "auto" (the
        default: the separable_functions configuration for separable functions, the common settings for the others)."""
        return self._cmaes_config

    @cmaes_config.setter
    def cmaes_config(self, value: str):
        if value is None or not str(value).strip():
            value = "auto"
        self._cmaes_config = str(value).strip()

    @property
    def scipy_de_config(self) -> str:
        """The configuration of SciPy DE: the name of a module of settings/scipy_de_configs, a path of a .py file, "none" (the common settings), or "auto" (the
        default: the separable_functions configuration for separable functions, non_separable_functions for the non-separable
        ones, rotated_functions for the rotated ones, the common settings for the others)."""
        return self._scipy_de_config

    @scipy_de_config.setter
    def scipy_de_config(self, value: str):
        if value is None or not str(value).strip():
            value = "auto"
        self._scipy_de_config = str(value).strip()

    @property
    def pygad_random_config(self) -> str:
        """The configuration of PyGAD with random mutation: the name of a module of settings/pygad_random_configs, a path of a .py file, "none"
        (the common settings), or "auto" (the default: the separable_functions configuration for separable functions, non_separable_functions
        for the non-separable ones, rotated_functions for the rotated ones, if they exist; the common settings for the others)."""
        return self._pygad_random_config

    @pygad_random_config.setter
    def pygad_random_config(self, value: str):
        if value is None or not str(value).strip():
            value = "auto"
        self._pygad_random_config = str(value).strip()

    @property
    def pygad_adaptive_config(self) -> str:
        """The configuration of PyGAD with adaptive mutation: the name of a module of settings/pygad_adaptive_configs, a path of a .py file,
        "none" (the common settings), or "auto" (the default; see pygad_random_config)."""
        return self._pygad_adaptive_config

    @pygad_adaptive_config.setter
    def pygad_adaptive_config(self, value: str):
        if value is None or not str(value).strip():
            value = "auto"
        self._pygad_adaptive_config = str(value).strip()

    @property
    def function_transform(self) -> str:
        """"none", "shifted", "rotated" or "shifted_rotated": the transformation applied to the scalable benchmark functions."""
        return self._function_transform

    @function_transform.setter
    def function_transform(self, value: str):
        if value not in FUNCTION_TRANSFORMS:
            raise ValueError(f"function_transform must be one of {', '.join(FUNCTION_TRANSFORMS)}")
        self._function_transform = value

    @property
    def inactive_variables_share(self) -> float:
        """The share of the variables of the scalable benchmark functions that have no effect on the cost: 0 (default) none."""
        return self._inactive_variables_share

    @inactive_variables_share.setter
    def inactive_variables_share(self, value: float):
        if not 0 <= value < 1:
            raise ValueError("inactive_variables_share must be at least 0 and less than 1")
        self._inactive_variables_share = float(value)

    @property
    def workers(self) -> int:
        """Number of processes that execute the runs of a strategy: 1 (default) one after another, 0 one per CPU, n > 1 n processes."""
        return self._workers

    @workers.setter
    def workers(self, value: int):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("workers must be an integer >= 0 (1 = serial, 0 = one process per CPU)")
        self._workers = value

    def get_evaluation_budget(self, number_of_variables: int) -> int | None:
        """
        The budget B of cost-function evaluations for a problem with `number_of_variables` decision variables,
        or None in the "generations" mode (no budget). Every runner and every output takes the budget from here.
        """
        if self.budget_mode == "evaluations_per_variable":
            return self.evaluations_per_variable * number_of_variables
        if self.budget_mode == "fixed_evaluations":
            return self.max_evaluations
        return None

    def __repr__(self):
        return (
            f"ExperimentGASettings("
            f"population_size={self.population_size}, "
            f"percentage_of_mutation_candidate_solutions={self.percentage_of_mutation_candidate_solutions}, "
            f"percentage_of_mutation_decision_variables={self.percentage_of_mutation_decision_variables}, "
            f"keep_elitism_percentage={self.keep_elitism_percentage}, "
            f"num_runs={self.num_runs}, "
            f"logging_step={self.logging_step}, "
            f"percentage_of_generations_for_performance={self.percentage_of_generations_for_performance}, "
            f"plot_fitness={self.plot_fitness}, "
            f"saturation_criteria={self.saturation_criteria}, "
            f"gadapt_random_mutation_enabled={self.gadapt_random_mutation_enabled}, "
            f"number_of_generations={self.number_of_generations}, "
            f"pygad_random_mutation_enabled={self.pygad_random_mutation_enabled}, "
            f"gadapt_diversity_mutation_enabled={self.gadapt_diversity_mutation_enabled}, "
            f"pygad_adaptive_mutation_enabled={self.pygad_adaptive_mutation_enabled}, "
            f"scipy_de_enabled={self.scipy_de_enabled}, "
            f"log_to_file={self.log_to_file}, "
            f"plot_stat={self.plot_stat}, "
            f"plot_band={self.plot_band}, "
            f"csv_path={self.csv_path}, "
            f"results_path={self.results_path}, "
            f"plot_path={self.plot_path}, "
            f"variable_numbers={self.variable_numbers}, "
            f"saturation_criterias={self.saturation_criterias}, "
            f"use_cases={self.use_cases}, "
            f"pygad_parent_selection={self.pygad_parent_selection}, "
            f"pygad_random_mutation_probability={self.pygad_random_mutation_probability}, "
            f"pygad_adaptive_mutation_probabilities={self.pygad_adaptive_mutation_probabilities}, "
            f"scipy_de_strategy={self.scipy_de_strategy}, "
            f"cmaes_enabled={self.cmaes_enabled}, "
            f"cmaes_sigma_fraction={self.cmaes_sigma_fraction}, "
            f"normal_distribution_mutation_min_std_dev_decay_generations={self.normal_distribution_mutation_min_std_dev_decay_generations}, "
            f"cmaes_center_start={self.cmaes_center_start}, "
            f"budget_mode={self.budget_mode}, "
            f"evaluations_per_variable={self.evaluations_per_variable}, "
            f"max_evaluations={self.max_evaluations}, "
            f"seed={self.seed}, "
            f"function_transform={self.function_transform}, "
            f"inactive_variables_share={self.inactive_variables_share}, "
            f"gadapt_config={self.gadapt_config}, "
            f"cmaes_config={self.cmaes_config}, "
            f"scipy_de_config={self.scipy_de_config}, "
            f"pygad_random_config={self.pygad_random_config}, "
            f"pygad_adaptive_config={self.pygad_adaptive_config}, "
            f"workers={self.workers}"
            f")"
        )
