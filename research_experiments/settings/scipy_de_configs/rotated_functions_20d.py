"""
SciPy differential evolution optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable
functions (use cases 4 5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations
per variable (200,000 evaluations). `--scipy_de_config auto` chooses it instead of rotated_functions when a rotated function runs with 20
variables (see config_selection); with other numbers of variables auto keeps rotated_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-all-20d-shifted-rotated-target of gadapt_hyperparameter_optimization, 30 random
start trials, scipy 1.17.1), with 4 runs per function and trial. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8
after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in
10 % of the budget". This is trial 142, the best of the three configurations validated (-5.56 to -6.19). The trial drew the mutation range
as (0.7512, 0.4865); the runner of the search sorts it, so the range it ran with, and the one below, is (0.4865, 0.7512).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -6.19 for this configuration, -3.57 for the
baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1), -3.16 for the configuration tuned for 50 variables
and 800 evaluations per variable (currenttobest1bin, mutation (0.4756, 0.8191), recombination 0.415, popsize 1: close to rotated_functions,
which was not run itself) and -1.87 for the defaults of SciPy (best1bin, popsize 15). Mean log10 gap per function:

    function                      50-variable configuration     this configuration
    Sphere                        -9.61                         -8.29
    Rastrigin                     +1.87                         +1.88    (about 100: not solved)
    Styblinski-Tang               -0.79                         -8.17
    High-Conditioned Elliptic     +6.18                         -7.93
    Levy                          -4.89                         -8.22
    Rosenbrock                    -3.08                         -8.25
    Ackley                        -9.34                         -8.04
    Griewank                      -4.18                         -7.59
    Schwefel 1.2                  -8.59                         -8.16
    Expanded Schaffer F6          +0.84                         +0.89    (about 8: not solved)

Every function but Rastrigin and Expanded Schaffer F6 is solved (median gap below 1e-8). Against the 50-variable configuration the gain
is large on Styblinski-Tang, High-Conditioned Elliptic, Levy, Rosenbrock and Griewank; Sphere, Ackley and Schwefel 1.2 are solved a little
slower (a population of 6 x 20 instead of 1 x 20). Against the baseline of the search it is better on 5 functions and worse on 5
(Wilcoxon p = 0.32): the losses are small (slower solves), the gains large.

What matters is the recombination close to 1: with rotation the variables are coupled, and a trial vector that takes nearly all of its
variables from the mutant moves along the rotated axes. All three validated configurations had rand1bin, popsize 5 or 6 and recombination
above 0.97.

Not validated for other numbers of variables, other budgets, or functions that are not rotated.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=6,
    strategy="rand1bin",
    mutation_low=0.4865,
    mutation_high=0.7512,
    recombination=0.9951,
)
