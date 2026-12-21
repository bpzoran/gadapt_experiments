"""
SciPy Differential Evolution optimized for the NON-SEPARABLE benchmark functions with 2 VARIABLES: Rosenbrock, Ackley, Griewank, Schwefel
1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations).
`--scipy_de_config auto` chooses it instead of non_separable_functions when a non-separable function runs with 2 variables (see
config_selection); with other numbers of variables auto keeps non_separable_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-nonseparable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 30 random
start trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 8 runs per function and trial,
started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for
2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the
area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs
that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 39, the best of the
three configurations validated (-7.79 to -8.27).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -8.27 for this configuration, -3.89 for the 20-variable
configuration non_separable_functions_20d (trial 116), -7.59 for the defaults of SciPy (best1bin, popsize 15), -4.85 for what auto chose
for 2 variables before (non_separable_functions) and -1.33 for the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7,
popsize 1); better than the baseline on all 5 functions (Wilcoxon p = 0.062). Mean log10 gap per function:

    function                baseline     20-var       library      auto 2-var   this
    Rosenbrock              -2.27        -5.04        -9.15        -7.95        -9.31
    Ackley                  -0.65        -5.17        -8.81        -5.26        -9.09
    Griewank                -1.17        -3.09        -7.36        -2.73        -8.66
    Schwefel 1.2            -1.58        -4.10        -8.87        -5.28        -9.09
    Expanded Schaffer F6    -1.01        -2.04        -3.76        -3.03        -5.19   (median gap 4e-04: not solved in most runs)

A clear gain. This configuration solves Rosenbrock, Ackley, Griewank and Schwefel 1.2 in most runs, and gets closer than the others on
Expanded Schaffer F6 (median 4e-4). The configurations tuned for 20 and 50 variables (popsize 1) leave DE too small a population with 2
variables; the defaults of SciPy (popsize 15) solve four functions too, but more slowly and less often on Griewank. The other two validated
configurations (-8.20, -7.79) are close, so the broad features are what matters.

popsize 5, the currenttobest1bin strategy, a mutation factor drawn from 0.48 to 1.24 (dithering) and a recombination of 0.40.

Not validated for other numbers of variables, other budgets or rotated functions. popsize is a multiplier of the number of variables.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=5,
    strategy="currenttobest1bin",
    mutation_low=0.4806,
    mutation_high=1.24,
    recombination=0.4046,
)
