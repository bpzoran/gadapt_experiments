"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the NON-SEPARABLE scalable benchmark functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14).

Found by gadapt_hyperparameter_optimization (study pygad-adaptive-nonseparable-50d-shifted: one score for the functions, 250 trials, pygad 3.5.0; the
population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the mutation probabilities were tuned),
for shifted functions with 50 variables and a budget of 800 evaluations per variable. Validated on fresh seeds with 20 runs per function
(the best of the top 3): the mean log10 gap fell from 1.77 (the common settings: population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability (0.6, 0.1)) to -0.74
(5 of 5 functions better, 0 worse; Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean gap to the optimum, the common settings -> this configuration (1e-8 is the floor of the score):

    Rosenbrock                   89.7 -> 0.245     
    Ackley                       3.28 -> 0.000762  
    Griewank                     1.38 -> 0.00197   
    Schwefel 1.2             7.99e+04 -> 2.55e+04  
    Exp. Schaffer F6               22 -> 18.5      

The mutation probability is much lower than the common one: replacing a gene by a random value in its whole range destroys an offspring, so
only a few genes may be replaced. The elite is larger (65 % against 50 %) and the mating pool smaller (39 % against 50 %) than the common ones. The mutation operator itself (replacement
by a uniform random value) is the one of the experiments; only its probability was tuned.
Not validated for other numbers of variables, other budgets or other transforms. The population (62) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=62,
    keep_elitism_percentage=64.73,
    parents_percentage=38.99,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5834,
    mutation_probability_low_quality=0.02976,
    mutation_probability_high_quality=0.002018,
)
