"""
The control of inactive_variables: the same parameters, but the variables to be mutated are selected at random instead of by their columnar
diversity. Comparing the two on use case 17 shows what the columnar diversity selection contributes.
"""
from research_experiments.settings.gadapt_configs.inactive_variables import GADAPT_PARAMETERS as _COLUMNAR, USE_CASES

GADAPT_PARAMETERS = {**_COLUMNAR, "candidate_solution_mutation_selection": "random"}
