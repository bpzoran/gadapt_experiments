"""
PyGAD with random mutation (a gene of an offspring is replaced by a random value within its bounds), optimized for the ROTATED scalable benchmark functions: all ten scalable functions together.

Found by gadapt_hyperparameter_optimization (study pygad-random-all-50d-shifted-rotated: one score for the functions, 250 trials, pygad 3.5.0; the
population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the mutation probability were tuned),
for shifted and rotated functions with 50 variables and a budget of 800 evaluations per variable. Validated on fresh seeds with 20 runs per function
(the best of the top 3): the mean log10 gap fell from 2.41 (the common settings: population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability 0.1) to -0.53
(9 of 10 functions better, 1 worse; Wilcoxon p = 0.0039). Mean gap to the optimum, the common settings -> this configuration (1e-8 is the floor of the score):

    Sphere                       9.06 -> 1e-8      
    Rastrigin                     421 -> 235       
    Styblinski-Tang               399 -> 156       
    High-Cond. Elliptic      2.85e+08 -> 1.44e+07  
    Levy                         14.3 -> 1.72      
    Rosenbrock                   55.2 -> 0.0402    
    Ackley                       2.94 -> 1.67e-07  
    Griewank                     1.19 -> 3.58e-06  
    Schwefel 1.2             5.64e+04 -> 1.04e+04  
    Exp. Schaffer F6             22.3 -> 22.4      

The mutation probability is much lower than the common one: replacing a gene by a random value in its whole range destroys an offspring, so
only a few genes may be replaced. The elite is larger (67 % against 50 %) and the mating pool larger (56 % against 50 %) than the common ones. The mutation operator itself (replacement
by a uniform random value) is the one of the experiments; only its probability was tuned.
Not selected by `auto` (rotated functions use the common settings unless this configuration is named: --pygad_random_config rotated_functions).
Not validated for other numbers of variables, other budgets or other transforms. The population (80) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=80,
    keep_elitism_percentage=66.9,
    parents_percentage=55.9,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.5618,
    mutation_probability=0.002143,
)
