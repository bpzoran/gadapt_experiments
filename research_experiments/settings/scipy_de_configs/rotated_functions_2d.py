"""
SciPy differential evolution optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 2 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(4,000 evaluations). `--scipy_de_config auto` chooses it instead of rotated_functions when a rotated function runs with 2 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-all-2d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 30 random
start trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 4 runs per function and trial,
started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for
2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the
area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs
that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 38, the best of the
three configurations validated (-7.96 to -8.51).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.51 for this configuration, -7.50 for the 20-variable
configuration rotated_functions_20d (trial 118), -7.62 for the defaults of SciPy (best1bin, popsize 15), -4.03 for what auto chose for 2
variables before (rotated_functions) and -1.53 for the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1);
better than the baseline on all 10 functions (Wilcoxon p = 2.0e-03). Mean log10 gap per function:

    function                     baseline     20-var       library      auto 2-var   this
    Sphere                       -4.66        -9.67        -9.14        -6.44        -9.13
    Rastrigin                    +0.19        -4.43        -7.00        -0.64        -8.62
    Styblinski-Tang              -4.04        -9.51        -9.02        -6.18        -8.99
    High-Conditioned Elliptic    +3.03        -7.42        -8.62        +2.37        -8.66
    Levy                         -1.23        -9.38        -9.07        -7.88        -9.13
    Rosenbrock                   -2.91        -9.41        -9.20        -7.88        -9.21
    Ackley                       -2.00        -8.30        -8.82        -4.56        -8.80
    Griewank                     -1.02        -4.51        -2.67        -1.63        -7.82
    Schwefel 1.2                 -1.77        -8.79        -8.87        -5.93        -8.89
    Expanded Schaffer F6         -0.90        -3.61        -3.78        -1.54        -5.91   (median gap 4e-08: not solved in most runs)

A clear gain. This configuration solves nine of the ten functions in most runs, the rotated High-Conditioned Elliptic and Griewank
included, and gets close on Expanded Schaffer F6 (median gap 4e-8). What auto chose before (rotated_functions, popsize 1) leaves DE too
small a population with 2 variables; the 20-variable configuration is faster on Sphere, Styblinski-Tang and Levy but loses Rastrigin and
Griewank in many runs; the defaults of SciPy lose Griewank in most runs.

popsize 12, the rand1exp strategy, a mutation factor drawn from 0.48 to 0.63 and a high recombination of 0.95.

Not validated for other numbers of variables, other budgets. popsize is a multiplier of the number of variables.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=12,
    strategy="rand1exp",
    mutation_low=0.4821,
    mutation_high=0.6309,
    recombination=0.9483,
)
