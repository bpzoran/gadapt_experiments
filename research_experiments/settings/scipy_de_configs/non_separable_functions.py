"""
SciPy Differential Evolution optimized for the NON-SEPARABLE benchmark functions with 20 VARIABLES: Rosenbrock, Ackley, Griewank,
Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (40,000
evaluations). `--scipy_de_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-nonseparable-20d-2000-shifted-area of gadapt_hyperparameter_optimization, 30
random start trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 8 runs per function and
trial. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the area under its
convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run that does not reach 1e-8
keeps its final gap. This is trial 116, the best of the three configurations validated (-5.41 to -5.87). (The search with 10,000
evaluations per variable found nothing better than non_separable_functions, so there was no non_separable_functions_20d before.)

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -5.87 for this configuration, -4.86 for
non_separable_functions (currenttobest1bin, mutation (0.42, 0.81), recombination 0.39, popsize 1; tuned for 50 variables and 800
evaluations per variable, and what auto chose before), -5.40 for the baseline of the search (best1exp, mutation (0.5, 1), recombination
0.7, popsize 1) and -0.12 for the defaults of SciPy (best1bin, popsize 15). Mean log10 gap per function:

    function                      baseline     non_separable_functions     this configuration
    Rosenbrock                    -8.64        -4.42                       -8.67
    Ackley                        -8.74        -9.01                       -7.93
    Griewank                      -5.40        -6.88                       -5.41    (median about 0.004: mostly not solved)
    Schwefel 1.2                  -3.91        -4.59                       -8.17
    Expanded Schaffer F6          -0.30        +0.62                       +0.81    (about 6: not solved)

WEAK EVIDENCE. Against non_separable_functions it is better on 2 of the 5 functions (Rosenbrock and Schwefel 1.2, both solved here and
not there) and worse on 3 (Ackley, solved by both but slower here; Griewank, where a run either reaches 1e-8 or stops in a local minimum
near 0.01; Expanded Schaffer F6, solved by neither). Against the baseline of the search it is better on 3 functions and worse on 2
(Wilcoxon p = 1): the difference of the means is Schwefel 1.2. Each of the three validated configurations had currenttobest1bin, a
population of 2 or 3 x 20 and recombination near 0.8, so the gain on Schwefel 1.2 is a property of that region.

Not validated for other numbers of variables, other budgets or rotated functions; popsize is a multiplier of the number of variables. The
population differs from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=2,
    strategy="currenttobest1bin",
    mutation_low=0.3378,
    mutation_high=1.063,
    recombination=0.7520,
)
