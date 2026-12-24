"""
SciPy differential evolution optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with a budget of 2,000 evaluations per variable
(40,000 evaluations). `--scipy_de_config auto` chooses it instead of rotated_functions when a rotated function runs with 20 variables (see
config_selection); with other numbers of variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-all-20d-2000-shifted-rotated-area of gadapt_hyperparameter_optimization, 30
random start trials, scipy 1.17.1), with 4 runs per function and trial, started from the best configurations of the earlier search with
10,000 evaluations per variable. The score was the AREA score: a run that reaches a gap of 1e-8 counts as a gap of 1e-8 x A, where A (0 to
1) is the area under its convergence curve (the log10 of the best gap so far, clipped to [1e-8, 1e2], over the budget, normalized); a run
that does not reach 1e-8 keeps its final gap. This is trial 118, the best of the three configurations validated (-2.46 to -2.71).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (area) gap: -2.71 for this configuration, +0.43 for the
configuration it replaced (rand1bin, popsize 6, recombination 0.995: tuned for 10,000 evaluations per variable, it is far too slow with
2,000), -2.64 for the configuration tuned for 50 variables and 800 evaluations per variable (currenttobest1bin, mutation (0.48, 0.82),
recombination 0.41, popsize 1), -1.22 for the baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1) and
+0.37 for the defaults of SciPy (best1bin, popsize 15); better than the baseline on 8 of the 10 functions (Wilcoxon p = 0.020). Mean log10
gap per function:

    function                      baseline     50-variable configuration     this configuration
    Sphere                        -8.96        -9.21                         -9.06
    Rastrigin                     +1.79        +1.99                         +1.95    (about 90: not solved)
    Styblinski-Tang               +0.14        -0.69                         -1.68    (mostly not solved)
    High-Conditioned Elliptic     +6.75        +6.61                         +6.41    (not solved)
    Levy                          -1.40        -4.73                         -7.04
    Rosenbrock                    -2.13        -2.86                         -2.19    (not solved)
    Ackley                        -8.63        -8.98                         -8.83
    Griewank                      -3.52        -4.07                         -5.32
    Schwefel 1.2                  +2.88        -5.33                         -2.20    (solved in some runs)
    Expanded Schaffer F6          +0.87        +0.88                         +0.88    (about 7: not solved)

WEAK EVIDENCE against the 50-variable configuration, which is as good in the mean (-2.64): this one is better on Styblinski-Tang, Levy
and Griewank, that one on Schwefel 1.2 and Rosenbrock. All three validated configurations had currenttobest1bin, popsize 1 (a population
of 20) and a wide mutation range reaching above 1; at this budget a small population matters most.

Not validated for other numbers of variables, other budgets, or functions that are not rotated.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="currenttobest1bin",
    mutation_low=0.2173,
    mutation_high=1.284,
    recombination=0.3228,
)
