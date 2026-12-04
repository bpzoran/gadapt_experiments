"""
PyGAD with adaptive mutation (a probability for the offspring worse than the average fitness and one for the others), optimized for the ROTATED scalable benchmark functions: all ten scalable functions together.

Found by gadapt_hyperparameter_optimization (study pygad-adaptive-all-50d-shifted-rotated: one score for the functions, 250 trials, pygad 3.5.0; the
population, the elite, the mating pool, the parent selection, the crossover and its parameters, and the mutation probabilities were tuned),
for shifted and rotated functions with 50 variables and a budget of 800 evaluations per variable. Validated on fresh seeds with 20 runs per function
(the best of the top 3): the mean log10 gap fell from 2.55 (the common settings: population 64, the best 50 % kept and mating, roulette wheel selection, blending crossover (alpha 0.5), mutation probability (0.6, 0.1)) to 0.74
(10 of 10 functions better, 0 worse; Wilcoxon p = 0.0020, the smallest possible with 10 functions). Mean gap to the optimum, the common settings -> this configuration (1e-8 is the floor of the score):

    Sphere                       16.1 -> 7.77e-06  
    Rastrigin                     456 -> 352       
    Styblinski-Tang               582 -> 104       
    High-Cond. Elliptic      4.15e+08 -> 2.95e+07  
    Levy                         24.8 -> 0.509     
    Rosenbrock                     94 -> 1.77      
    Ackley                       3.45 -> 0.0175    
    Griewank                     1.41 -> 0.0115    
    Schwefel 1.2             7.27e+04 -> 2e+04     
    Exp. Schaffer F6             22.7 -> 22.4      

The mutation probability is much lower than the common one: replacing a gene by a random value in its whole range destroys an offspring, so
only a few genes may be replaced. The elite is larger (58 % against 50 %) and the mating pool larger (55 % against 50 %) than the common ones. The mutation operator itself (replacement
by a uniform random value) is the one of the experiments; only its probability was tuned.
Not selected by `auto` (rotated functions use the common settings unless this configuration is named: --pygad_adaptive_config rotated_functions).
Not validated for other numbers of variables, other budgets or other transforms. The population (98) differs from the common one
(--population_size, 64), so PyGAD does not share its population size with the other strategies.
"""

PYGAD_PARAMETERS = dict(
    population_size=98,
    keep_elitism_percentage=58.0,
    parents_percentage=54.99,
    parent_selection='roulette_wheel',
    crossover_type='blend',
    blend_alpha=0.4918,
    mutation_probability_low_quality=0.2396,
    mutation_probability_high_quality=0.002481,
)
