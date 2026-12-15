"""
CMA-ES optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and
Levy (use cases 4 6 11 15 16), shifted, with the CEC standard budget of 10,000 evaluations per variable (200,000 evaluations).
`--cmaes_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables (see config_selection);
with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-separable-20d-shifted-target of gadapt_hyperparameter_optimization, 20 random start
trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 8 runs per function
and trial. At this budget most runs reach the 1e-8 floor of the gap, so the score was the FIXED-TARGET score: a run that reaches a gap of
1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. This is trial 84, the best of
the three configurations validated (the best trial of the search, trial 76, was worse than the common settings on fresh seeds).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -8.75 for this configuration, -8.00 for the
common settings (population 64, sigma 0.3), -8.12 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3) and -8.04
for separable_functions (tuned for 50 variables and 800 evaluations per variable); better than the common settings on all 5 functions
(Wilcoxon p = 0.0625, the smallest possible with 5 functions), but most of the gain is on Rastrigin:

    function                      common settings     this configuration
    Sphere                        -9.36               -9.67
    Rastrigin                     -3.37               -6.38    (mean gap 0.60 -> 0.20: still not solved in every run)
    Styblinski-Tang               -9.01               -9.05
    High-Conditioned Elliptic     -8.96               -9.12
    Levy                          -9.29               -9.56

Weak evidence: with two parameters and a small gain on four of the five functions, the result rests mainly on Rastrigin, where CMA-ES is
erratic (the third validated configuration, population 24 and sigma 0.16, reached only -3.21 there).

Not validated for other numbers of variables, other budgets or rotated functions. The population size differs from the common one
(--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=24,
    sigma_fraction=0.1415,
)
