"""
SciPy Differential Evolution optimized for the SEPARABLE benchmark functions with 20 VARIABLES: Sphere, Rastrigin, Styblinski-Tang,
High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16), shifted, with the CEC standard budget of 10,000 evaluations per variable
(200,000 evaluations). `--scipy_de_config auto` chooses it instead of separable_functions when a separable function runs with 20 variables
(see config_selection); with other numbers of variables auto keeps separable_functions.

HOW IT WAS FOUND. A search of 150 trials (study scipy-de-separable-20d-shifted-target of gadapt_hyperparameter_optimization, 30 random start
trials, scipy 1.17.1; popsize, strategy, the mutation range and recombination were tuned), with 8 runs per function and trial. At this
budget nearly every good configuration reaches the 1e-8 floor of the gap, so the score was the FIXED-TARGET score: a run that reaches a gap
of 1e-8 after t of its B evaluations counts as a gap of 1e-8 x t / B; a run that does not keeps its final gap. A score of -9 is thus
"solved in 10 % of the budget". This is trial 36, the best of the three configurations validated.

VALIDATION on fresh seeds, 10 runs per function, the mean log10 of the (fixed-target) gap: -9.29 for this configuration, -8.12 for the
baseline of the search (best1exp, mutation (0.5, 1), recombination 0.7, popsize 1: a population of 20), -6.18 for the defaults of SciPy (best1bin,
popsize 15) and -5.80 for separable_functions (tuned for 50 variables and 800 evaluations per variable); better than the baseline on
all 5 functions (Wilcoxon p = 0.0625, the smallest possible with 5 functions). Every run of this configuration reached 1e-8. Mean gap
(final, not fixed-target) where the baseline did not reach 1e-8:

    function                      baseline            this configuration
    Rastrigin                     0.60                below 1e-8 (log10 -4.52 -> -9.20)
    Styblinski-Tang               1.41                below 1e-8 (log10 -8.24 -> -9.33)

On Sphere, High-Conditioned Elliptic and Levy both reach 1e-8; this configuration is not slower on any of them.

The recombination probability (0.33) is moderate, much higher than in separable_functions (0.056), and the strategy is rand1exp (the
exponential crossover changes a run of consecutive variables). The search stopped at popsize = 1, the lowest value allowed (a population of
20 at 20 variables): a smaller population may be better. The trial gave the mutation range as (0.529, 0.133); the
tuning runner puts the two ends in increasing order, so the validated runs used (0.133, 0.529), as written here.

Not validated for other numbers of variables, other budgets or rotated functions; popsize is a multiplier of the number of variables. The
population differs from the common one (--population_size, 64), so DE does not share its population size with the other strategies.
"""

SCIPY_DE_PARAMETERS = dict(
    popsize=1,
    strategy="rand1exp",
    mutation_low=0.1328,
    mutation_high=0.529,
    recombination=0.3265,
)
