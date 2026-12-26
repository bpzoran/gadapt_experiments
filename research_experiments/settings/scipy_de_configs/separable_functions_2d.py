"""
SciPy Differential Evolution optimized for the SEPARABLE benchmark functions with 2 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with a budget of 2,000 evaluations per variable (4,000 evaluations).
`--scipy_de_config auto` chooses it instead of separable_functions when a separable function runs with 2 variables (see config_selection);
with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-separable-2d-2000-shifted-area of gadapt_hyperparameter_optimization, 30 random
start trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 8 runs per function and trial,
started from the best configurations validated with 20 variables (2,000 evaluations per variable) and from the configuration auto chose for
2 variables before. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to 1) is the
area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized), so of two runs
that both get there the faster one scores lower; a run that does not reach 1e-8 keeps its final gap. This is trial 133, the best of the
three configurations validated (-8.64 to -9.20).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -9.20 for this configuration, -1.62 for the 20-variable
configuration separable_functions_20d (trial 3), -8.95 for the defaults of SciPy (best1bin, popsize 15), -1.85 for a configuration tuned
for 50 variables (popsize 1, randtobest1bin, like separable_functions, which auto chose for 2 variables before; its mutation range and
recombination differ a little) and -2.48 for the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1); better
than the baseline on all 5 functions (Wilcoxon p = 0.062). The median gap of this configuration is below 1e-8 on every function. Mean log10
gap per function:

    function                     baseline     20-var       library      auto 2-var   this
    Sphere                       -4.66        -4.24        -9.14        -4.57        -9.58
    Rastrigin                    -0.57        -0.20        -8.75        +0.11        -8.24
    Styblinski-Tang              -2.82        -1.71        -9.02        -2.98        -9.45
    High-Conditioned Elliptic    +0.47        +3.12        -8.69        +3.55        -9.15
    Levy                         -4.84        -5.07        -9.13        -5.37        -9.57

The configurations tuned for 20 and 50 variables do not work with 2 variables: popsize is a multiplier of the number of variables, and
their popsize of 1 leaves DE a population far too small to search; they solve no function. This configuration solves every function in most
runs. It is faster than the defaults of SciPy on 4 of the 5 functions; on Rastrigin it stops in a local minimum in some runs (mean log10
-8.24 against -8.75 for the defaults, median below 1e-8 for both).

popsize 3, the currenttobest1bin strategy, a mutation factor drawn from 0.28 to 1.34 (dithering) and a recombination of 0.29.

Not validated for other numbers of variables, other budgets or rotated functions. popsize is a multiplier of the number of variables.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=3,
    strategy="currenttobest1bin",
    mutation_low=0.2773,
    mutation_high=1.336,
    recombination=0.285,
)
