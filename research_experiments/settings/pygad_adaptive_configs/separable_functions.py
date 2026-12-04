"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the SEPARABLE scalable benchmark functions: Sphere, Rastrigin, Styblinski-Tang, High-Conditioned Elliptic and Levy (use cases 4 6 11 15 16).

Found by gadapt_hyperparameter_optimization (study pygad-adaptive-separable-50d-shifted: one score for the functions, 250 trials, pygad 3.5.0; the
population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the mutation probabilities were tuned),
for shifted functions with 50 variables and a budget of 800 evaluations per variable. Validated on fresh seeds with 20 runs per function
(the best of the top 3): the mean log10 gap fell from 2.88 (the common settings: population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability (0.6, 0.1)) to -2.41
(5 of 5 functions better, 0 worse; Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean gap to the optimum, the common settings -> this configuration (1e-8 is the floor of the score):

    Sphere                       16.1 -> 6.14e-05  
    Rastrigin                     371 -> 36.8      
    Styblinski-Tang               383 -> 0.00865   
    High-Cond. Elliptic       4.8e+06 -> 1.09      
    Levy                         24.2 -> 0.00491   

The mutation probability is much lower than the common one: replacing a gene by a random value in its whole range destroys an offspring, so
only a few genes may be replaced. The elite is larger (75 % against 50 %) and the mating pool smaller (35 % against 50 %) than the common ones. The mutation operator itself (replacement
by a uniform random value) is the one of the experiments; only its probability was tuned.
Not validated for other numbers of variables, other budgets or other transforms. The population (61) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=61,
    keep_elitism_percentage=75.41,
    parents_percentage=35.17,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5814,
    mutation_probability_low_quality=0.05213,
    mutation_probability_high_quality=0.002513,
)
