#Requires -Version 5.1
<#
==============================================================================
 MASTER SCRIPT (Windows / PowerShell)
==============================================================================
 Windows counterpart of the `run` bash script. It executes the same
 reproduction pipeline with the same defaults.

 Default Configuration (quick demo):
 - 10 runs
 - For paper replication use 1000 runs (approx. 4 hours): .\run.ps1 --num_runs 1000
 - Default population/mutation settings defined in research_experiment.py

 Usage:
   .\run.ps1
   .\run.ps1 --num_runs 1000
   .\run.ps1 --usecase 4 5

 If script execution is blocked by policy, run it without changing machine
 settings:
   powershell -ExecutionPolicy Bypass -File .\run.ps1
==============================================================================
#>

$ErrorActionPreference = 'Stop'

# --- Configuration ---
# Modify these variables to change the default behavior of the "Reproducible Run"

$NUM_RUNS = 10        # Default: 10 runs (quick demo). Use 1000 for paper replication: .\run.ps1 --num_runs 1000
$POP_SIZE = 64        # Default population size
$RESULTS_DIR = "results"
$BASE_OUTPUT_DIR = $RESULTS_DIR
$DIMENSIONS = @(2, 7, 20)   # Default dimensions to test
$SATURATION_CRITERIAS = @(20)
$KEEP_ELITISM_PERCENTAGE = 50     # Share of the best candidate solutions kept in the population (and used as mating parents)
$PERCENTAGE_OF_MUTATION_CANDIDATE_SOLUTIONS = 60
$PERCENTAGE_OF_MUTATION_DECISION_VARIABLES = 60
$PERCENTAGE_OF_GENERATIONS_FOR_PERFORMANCE = "0.25"   # Length of the early phase used by the REC metric
$NUMBER_OF_GENERATIONS = 600
$SCIPY_DE_ENABLED = "true"
$CMAES_ENABLED = "true"
$PYGAD_ADAPTIVE_MUTATION_ENABLED = "true"
$PYGAD_RANDOM_MUTATION_ENABLED = "true"
$GADAPT_DIVERSITY_MUTATION_ENABLED = "true"
$GADAPT_RANDOM_MUTATION_ENABLED = "false"

# --- GAdapt configuration and functions ---
# Configuration of GAdapt with diversity mutation (research_experiments\settings\gadapt_configs): all_functions (optimized for the
# ten scalable functions together), separable_functions (optimized for Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy), non_separable_functions
# (Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6) or rotated_functions
# (optimized for the shifted and rotated functions, --function_transform shifted_rotated), or the path of
# your own .py file that defines GADAPT_PARAMETERS (and, optionally, USE_CASES), or auto: every function gets its own configuration,
# the separable ones (Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic, Levy, unless --function_transform rotates them) separable_functions,
# the non-separable ones (Rosenbrock, Ackley, Griewank, Schwefel 1.2, Expanded Schaffer F6) non_separable_functions,
# the rotated functions (--function_transform rotated or shifted_rotated) rotated_functions, the others all_functions.
# With 20 variables the separable functions (not rotated) get separable_functions_20d instead, for all five algorithms, the non-separable
# ones non_separable_functions_20d (all five) and the rotated ones
# rotated_functions_20d (all five), tuned for 20 variables and 2000 evaluations per variable.
# With 2 variables the separable functions (not rotated) get separable_functions_2d (all five), the non-separable ones
# non_separable_functions_2d (all five) and the rotated ones rotated_functions_2d (all five), tuned for 2 variables and 2000
# evaluations per variable.
# With 50 variables GAdapt's non-separable functions get non_separable_functions_50d and the rotated ones rotated_functions_50d, tuned for
# 2000 evaluations per variable (chosen for every budget).
# In general, a function with n variables gets the <name>_<n>d module of the configuration (separable_functions_50d with 50 variables, ...)
# where the algorithm has one; without it, the module without the number of variables (separable_functions, ...).
# CMAES_CONFIG and SCIPY_DE_CONFIG below accept auto too (separable_functions for the separable functions, none for the others; SciPy DE: non_separable_functions for the non-separable ones, rotated_functions for the rotated ones).
$GADAPT_CONFIG = "auto"
# Use cases (functions) to run. Empty = the functions of the GAdapt configuration (all_functions and rotated_functions: 4 5 6 7 8 11 13 14 15 16,
# separable_functions: 4 6 11 15 16; all of them if the configuration names none). Set here, or with --usecase, they override the configuration.
# 4 Sphere, 5 Rosenbrock, 6 Rastrigin, 7 Ackley, 8 Griewank, 11 Styblinski-Tang, 13 Schwefel 1.2, 14 Expanded Schaffer F6, 15 High-Conditioned Elliptic, 16 Levy, 9 Beale, 10 Himmelblau, 12 Booth, 1-3 trigonometric.
# E.g. $USE_CASES = @(4, 6, 11)
$USE_CASES = @()

# --- Strategy-specific settings ---
$PYGAD_PARENT_SELECTION = "roulette_wheel"       # roulette_wheel (as in GAdapt), or a PyGAD type: sss, rws, sus, rank, random, tournament
$PYGAD_RANDOM_MUTATION_PROBABILITY = "0.1"
$PYGAD_ADAPTIVE_MUTATION_PROBABILITIES = @("0.6", "0.1")   # for low-quality and for high-quality solutions
$SCIPY_DE_STRATEGY = "best1exp"
# Configuration of SciPy DE (research_experiments\settings\scipy_de_configs): auto = separable_functions for the separable functions, non_separable_functions for
# Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6, rotated_functions for the rotated functions, none for the others; none = the common $POP_SIZE, $SCIPY_DE_STRATEGY and the fixed
# mutation (0.5, 1) and recombination 0.7, or all_functions / separable_functions / non_separable_functions / rotated_functions (optimized for the shifted functions, for
# Sphere, Rastrigin and Styblinski-Tang, for the non-separable functions, and for the shifted and rotated functions), or the path of your own .py file that defines
# SCIPY_DE_PARAMETERS. It replaces the population size, strategy, mutation and recombination for SciPy DE only. It does not choose the functions.
$SCIPY_DE_CONFIG = "auto"
$CMAES_SIGMA_FRACTION = "0.3"   # CMA-ES: initial standard deviation, as a fraction of the range of the variables
# Configuration of CMA-ES (research_experiments\settings\cmaes_configs): auto = separable_functions for the separable functions, none for the
# others; none = the common $POP_SIZE and $CMAES_SIGMA_FRACTION above, or
# separable_functions (population 143, sigma 0.1369: optimized for Sphere, Rastrigin and Styblinski-Tang), or the path of your own .py file
# that defines CMAES_PARAMETERS. It replaces the population size and sigma for CMA-ES only. It does not choose the functions ($USE_CASES does).
$CMAES_CONFIG = "auto"
# Configurations of PyGAD with random and with adaptive mutation (research_experiments\settings\pygad_random_configs, pygad_adaptive_configs):
# auto = the separable_functions configuration for the separable functions and the non_separable_functions configuration for Rosenbrock, Ackley,
# Griewank, Schwefel 1.2 and Expanded Schaffer F6 (both not rotated) and the rotated_functions configuration for the rotated functions, where the configuration exists, none for the others; none = the common $POP_SIZE,
# $KEEP_ELITISM_PERCENTAGE, $PYGAD_PARENT_SELECTION and the mutation probabilities above; separable_functions / non_separable_functions / rotated_functions
# (rotated: for --function_transform shifted_rotated), or the path of your own .py file that defines PYGAD_PARAMETERS. It replaces the population size,
# elitism, parents, parent selection, crossover and mutation probability for that PyGAD strategy only. It does not choose the functions.
$PYGAD_RANDOM_CONFIG = "auto"
$PYGAD_ADAPTIVE_CONFIG = "auto"
$NORMAL_DISTRIBUTION_MUTATION_MIN_STD_DEV_DECAY_GENERATIONS = ""   # GAdapt: empty = off (constant lower bound of the Gaussian mutation step). A number of generations enables the decay, e.g. 2.5

Write-Host "Starting Experiment with $NUM_RUNS runs..."

# --- Interpreter selection ---
# Prefer the project virtual environment if present, otherwise fall back to
# whatever `python` resolves to on PATH (e.g. an already-activated venv).
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $python = $venvPython
}
elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
}
else {
    throw "Python was not found. Install Python 3.12+ and ensure it is on PATH, or create a virtual environment in .venv"
}

# --- Execution ---
# Run from the repository root so relative paths (research_experiment.py,
# results/) resolve the same way they do for the bash script.
# The trailing @args forwards any extra arguments passed on the command line,
# e.g. .\run.ps1 --num_runs 5 --usecase 4

Push-Location $PSScriptRoot
$optionalArguments = @()
if ($NORMAL_DISTRIBUTION_MUTATION_MIN_STD_DEV_DECAY_GENERATIONS -ne "") {
    $optionalArguments += @("--normal_distribution_mutation_min_std_dev_decay_generations", $NORMAL_DISTRIBUTION_MUTATION_MIN_STD_DEV_DECAY_GENERATIONS)
}
if ($USE_CASES.Count -gt 0) {
    $optionalArguments += @("--usecase") + @($USE_CASES | ForEach-Object { [string]$_ })
}
try {
    & $python -u research_experiment.py `
        --num_runs $NUM_RUNS `
        --population_size $POP_SIZE `
        --base_output_dir $BASE_OUTPUT_DIR `
        --variable_numbers $DIMENSIONS `
        --saturation_criterias $SATURATION_CRITERIAS `
        --keep_elitism_percentage $KEEP_ELITISM_PERCENTAGE `
        --percentage_of_mutation_candidate_solutions $PERCENTAGE_OF_MUTATION_CANDIDATE_SOLUTIONS `
        --percentage_of_mutation_decision_variables $PERCENTAGE_OF_MUTATION_DECISION_VARIABLES `
        --percentage_of_generations_for_performance $PERCENTAGE_OF_GENERATIONS_FOR_PERFORMANCE `
        --number_of_generations $NUMBER_OF_GENERATIONS `
        --scipy_de_enabled $SCIPY_DE_ENABLED `
        --cmaes_enabled $CMAES_ENABLED `
        --pygad_adaptive_mutation_enabled $PYGAD_ADAPTIVE_MUTATION_ENABLED `
        --pygad_random_mutation_enabled $PYGAD_RANDOM_MUTATION_ENABLED `
        --gadapt_diversity_mutation_enabled $GADAPT_DIVERSITY_MUTATION_ENABLED `
        --gadapt_random_mutation_enabled $GADAPT_RANDOM_MUTATION_ENABLED `
        --pygad_parent_selection $PYGAD_PARENT_SELECTION `
        --pygad_random_mutation_probability $PYGAD_RANDOM_MUTATION_PROBABILITY `
        --pygad_adaptive_mutation_probabilities $PYGAD_ADAPTIVE_MUTATION_PROBABILITIES `
        --scipy_de_strategy $SCIPY_DE_STRATEGY `
        --scipy_de_config $SCIPY_DE_CONFIG `
        --cmaes_sigma_fraction $CMAES_SIGMA_FRACTION `
        --cmaes_config $CMAES_CONFIG `
        --pygad_random_config $PYGAD_RANDOM_CONFIG `
        --pygad_adaptive_config $PYGAD_ADAPTIVE_CONFIG `
        --gadapt_config $GADAPT_CONFIG `
        @optionalArguments `
        @args

    if ($LASTEXITCODE -ne 0) {
        throw "Experiment failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "Experiment complete. Results saved to $RESULTS_DIR"

<#
==============================================================================
 ARGUMENT REFERENCE
==============================================================================
 Use the arguments below to customize the run via command line or by editing
 the variables above.

 **Integers:**
   --population_size (default: 64)
   --num_runs (default: 1000)
   --logging_step (default: 50)
   --saturation_criteria (default: 20)
   --gadapt_config (default: "auto"; or all_functions, separable_functions, non_separable_functions, rotated_functions, or the path of a .py file that defines GADAPT_PARAMETERS)
   --cmaes_config (default: "auto"; or none = the common population size and sigma, separable_functions, or the path of a .py file that defines CMAES_PARAMETERS)
   --workers (default: 1; the runs are executed one after another. Parallel runs need fork, which Windows does not have)

 **Floats:**
   --percentage_of_mutation_candidate_solutions (default: 60)
   --percentage_of_mutation_decision_variables (default: 60)
   --pygad_random_mutation_probability (default: 0.1)
   --normal_distribution_mutation_min_std_dev_decay_generations (default: not set, off)
   --pygad_adaptive_mutation_probabilities (two floats: low-quality, high-quality solutions; default: (0.6 0.1))
   --keep_elitism_percentage (default: 50.0)
   --percentage_of_generations_for_performance (default: 0.25)

 **Booleans (true/false, 1/0):**
   --plot_fitness (default: True)
   --gadapt_random_mutation_enabled (default: False)
   --pygad_random_mutation_enabled (default: True)
   --gadapt_diversity_mutation_enabled (default: True)
   --pygad_adaptive_mutation_enabled (default: True)
   --cmaes_enabled (default: True)
 --log_to_file (default: True)

 **Strings:**
   --plot_stat (default: "mean")
   --plot_band (default: "ci")
   --pygad_parent_selection (default: "roulette_wheel"; or a PyGAD type: sss, rws, sus, rank, random, tournament)
   --scipy_de_strategy (default: "best1exp")
   --pygad_random_config, --pygad_adaptive_config (default: "auto"; or none = the common settings, separable_functions, non_separable_functions, rotated_functions, or the path of a .py file that defines PYGAD_PARAMETERS)
   --scipy_de_config (default: "auto"; or none = the common settings, all_functions, separable_functions, non_separable_functions, rotated_functions, or the path of a .py file that defines SCIPY_DE_PARAMETERS)
   --csv_path (default: None)
   --base_output_dir (default: None, the current directory)

 **Lists:**
   --variable_numbers (space-separated ints, default: (2 7 20))
   --saturation_criterias (space-separated ints, default: (15))
   --usecase (space-separated ints, e.g., "4 5")

 **Available Use Cases:**
   1. Separated Trig Arithmetic    7. Ackley
   2. Highly Coupled Trig          8. Griewank
   3. Moderately Coupled Trig      9. Beale
   4. Sphere                      10. Himmelblau
   5. Rosenbrock                  11. Styblinski Tang
   6. Rastrigin                   12. Booth
  13. Schwefel 1.2               14. Expanded Schaffer F6
   15. High Cond. Elliptic         16. Levy
==============================================================================
#>
