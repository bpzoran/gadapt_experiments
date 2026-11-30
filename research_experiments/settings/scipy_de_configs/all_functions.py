"""
SciPy Differential Evolution optimized for the six scalable benchmark functions together: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank and
Styblinski-Tang. Schwefel 1.2, Expanded Schaffer F6, High-Conditioned Elliptic and Levy (use cases 13-16) were added to the experiment
afterwards and are not part of this optimization.

Found by gadapt_hyperparameter_optimization (study scipy-de-all-functions-50d: one score for the six functions, 250 trials, scipy 1.17.1;
popsize, strategy, the mutation range and recombination were tuned), for shifted functions with 50 variables and a budget of 800 evaluations
per variable. Validated on fresh seeds with 20 runs per function (the second best of the top 3, which was the best on fresh seeds): the mean
log10 gap fell from -1.84 (the common settings: best1exp, mutation (0.5, 1), recombination 0.7, population 50) to -4.88. Sphere, Ackley and
Griewank reach the 1e-8 floor (their mean gaps were 1.5e-4, 6.1e-3 and 1.4e-3), Rosenbrock 4.9e-2 -> 9.1e-3 and Styblinski-Tang 5.3e-3 -> 4.9.
Rastrigin got WORSE, both in mean gap (48 -> 131) and in the mean of its log10 gaps (+0.43). Weak evidence: the Wilcoxon test over six
functions gave p = 0.06 (five better, one worse).

The search stopped at popsize = 1, the lowest value that was allowed (a population of 50 at 50 variables): a smaller population may be better.
The same method for the separable functions and for the rotated functions gave different parameters: use separable_functions or
rotated_functions for those.

Not validated for other numbers of variables or other budgets; popsize is a multiplier of the number of variables. The population differs
from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="randtobest1bin",
    mutation_low=0.1212,
    mutation_high=1.004,
    recombination=0.1713,
)
