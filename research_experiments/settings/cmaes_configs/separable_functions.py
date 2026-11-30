"""
CMA-ES optimized for the SEPARABLE benchmark functions together: Sphere, Rastrigin and Styblinski-Tang (Rosenbrock, Ackley and Griewank
couple their variables and are not separable). The separable High-Conditioned Elliptic and Levy (use cases 15 and 16) were added to the
experiment afterwards and are not part of this optimization.

Found by gadapt_hyperparameter_optimization (study cmaes-separable-50d-shifted: one score for the three functions, 250 trials, cmaes 0.13.1,
only population_size and sigma_fraction were tuned), for shifted functions with 50 variables and a budget of 800 evaluations per variable
(IPOP restarts, as in cmaes_experiment.py). Validated on fresh seeds with 20 runs per function: the mean log10 gap fell from -1.69 (the common
settings, population 64 and sigma 0.3) to -2.69. The whole gain is on Styblinski-Tang (mean gap 35 -> 18); Sphere is at the 1e-8 floor in
both, and on Rastrigin the mean gap is worse (28 -> 48) although the mean of the log10 gaps is slightly better. Weak evidence: with three
functions the Wilcoxon test cannot be significant (p = 0.5).

A larger population with a smaller sigma suits these functions, which have many local optima. The same search for all six scalable
functions (shifted, or shifted and rotated) found nothing better than the common settings, so there is no CMA-ES configuration for them.

Not validated for other numbers of variables or other budgets. The population size differs from the common one (--population_size, 64),
so CMA-ES does not share its population size with the other strategies.
"""

CMAES_PARAMETERS = dict(
    population_size=143,
    sigma_fraction=0.1369,
)
