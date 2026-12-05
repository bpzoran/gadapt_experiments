"""
SciPy Differential Evolution optimized for the SHIFTED AND ROTATED benchmark functions, all six scalable ones: Sphere, Rosenbrock, Rastrigin,
Ackley, Griewank and Styblinski-Tang (use with --function_transform shifted_rotated). Schwefel 1.2, Expanded Schaffer F6, High-Conditioned
Elliptic and Levy (use cases 13-16) were added to the experiment afterwards and are not part of this optimization.
With `--scipy_de_config auto` (the default) every rotated function, those four included, gets this configuration.

Found by gadapt_hyperparameter_optimization (study scipy-de-all-functions-50d-shifted-rotated: one score for the six functions, 250 trials,
scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), for 50 variables and a budget of 800 evaluations per
variable. Validated on fresh seeds with 20 runs per function (the best of the top 3): the mean log10 gap fell from +0.29 (the common
settings: best1exp, mutation (0.5, 1), recombination 0.7, population 50) to -3.46, and all six functions improved (Wilcoxon p = 0.03). Mean
gaps: Rosenbrock 7.5 -> 0.03, Ackley 2.4 -> 1e-8, Griewank 0.21 -> 1.4e-3, Styblinski-Tang 276 -> 79, Rastrigin 446 -> 399 (hardly better),
Sphere 1.5e-4 -> 1e-8 (the Sphere is rotation-invariant).

Unlike the configuration for the separable functions, this one uses a high recombination probability (0.46): the rotated functions are not
separable, so DE has to change many variables together.

The search stopped at popsize = 1, the lowest value that was allowed (a population of 50 at 50 variables): a smaller population may be better.
Not validated for other numbers of variables or other budgets; popsize is a multiplier of the number of variables. The population differs
from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="currenttobest1bin",
    mutation_low=0.5418,
    mutation_high=0.6829,
    recombination=0.4557,
)
