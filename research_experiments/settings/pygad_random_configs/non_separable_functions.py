"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the NON-SEPARABLE scalable benchmark functions: Rosenbrock, Ackley, Griewank, Schwefel 1.2 and Expanded Schaffer F6 (use cases 5 7 8 13 14).

Found by gadapt_hyperparameter_optimization (study pygad-random-nonseparable-50d-shifted: one score for the functions, 250 trials, pygad 3.5.0; the
population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the mutation probability were tuned),
for shifted functions with 50 variables and a budget of 800 evaluations per variable. Validated on fresh seeds with 20 runs per function
(the best of the top 3): the mean log10 gap fell from 1.67 (the common settings: population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability 0.1) to -2.26
(5 of 5 functions better, 0 worse; Wilcoxon p = 0.0625, the smallest possible with 5 functions). Mean gap to the optimum, the common settings -> this configuration (1e-8 is the floor of the score):

    Rosenbrock                   55.5 -> 0.0297    
    Ackley                       2.67 -> 3.81e-07  
    Griewank                     1.22 -> 0.00271   
    Schwefel 1.2             5.75e+04 -> 1.2e+04   
    Exp. Schaffer F6             21.4 -> 6.54      

The mutation probability is much lower than the common one: replacing a gene by a random value in its whole range destroys an offspring, so
only a few genes may be replaced. The elite is larger (71 % against 50 %) and the mating pool smaller (40 % against 50 %) than the common ones. The mutation operator itself (replacement
by a uniform random value) is the one of the experiments; only its probability was tuned.
Not validated for other numbers of variables, other budgets or other transforms. The population (58) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=58,
    keep_elitism_percentage=71.2,
    parents_percentage=39.53,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.6128,
    mutation_probability=0.002993,
)
