"""
CMA-ES optimized for the benchmark functions when they are SHIFTED AND ROTATED, with 20 VARIABLES: the ten scalable functions (use cases 4
5 6 7 8 11 13 14 15 16, --function_transform shifted_rotated), with the CEC standard budget of 10,000 evaluations per variable (200,000
evaluations). `--cmaes_config auto` chooses it when a rotated function runs with 20 variables (see config_selection); CMA-ES has no
rotated_functions configuration, so with other numbers of variables auto keeps the common settings.

HOW IT WAS FOUND. A search of 100 trials (study cmaes-all-20d-shifted-rotated-target of gadapt_hyperparameter_optimization, 20 random
start trials, cmaes 0.13.1, IPOP restarts as in cmaes_experiment.py; only population_size and sigma_fraction were tuned), with 4 runs per
function and trial. The score was the FIXED-TARGET score: a run that reaches a gap of 1e-8 after t of its B evaluations counts as a gap of
1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus "solved in 10 % of the budget". This is trial 22, the best of
the three configurations validated (-7.58 to -7.89).

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -7.89 for this configuration, -7.48 for the
common settings (population 64, sigma 0.3), -7.71 for the defaults of the cmaes package (population 12 at 20 variables, sigma 0.3) and
-7.44 for the configuration tuned for 50 variables (population 44, sigma 0.39); better than the common settings on 9 of the 10 functions
(Wilcoxon p = 0.004):

    function                      common settings     this configuration
    Rastrigin                     -1.99               -3.95    (median gap 0.99 -> 0.50: still not solved in every run)
    Expanded Schaffer F6          +0.59               +0.66    (median gap about 4: not solved)
    the other eight               -8.97 to -9.36      -9.13 to -9.74 (all solved, about 2 times faster)

Most of the gain is on Rastrigin, where CMA-ES is erratic (the first validated configuration, population 17, reached only -0.70 there);
on the other functions the gain is speed, and the defaults of the cmaes package are nearly as fast.

Not validated for other numbers of variables, other budgets, or functions that are not rotated. The population size differs from the
common one (--population_size, 64), so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=20,
    sigma_fraction=0.2904,
)
