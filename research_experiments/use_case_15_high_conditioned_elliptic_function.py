from research_experiments.functions.high_conditioned_elliptic import high_conditioned_elliptic_func
from research_experiments.runners.experiment import Experiment
from research_experiments.runners.experiment_runner import run_experiment
from research_experiments.utils.exp_logging import log_message_info

TITLE = "High Conditioned Elliptic Function"
ENABLED = True

def execute():
    log_message_info(TITLE)
    experiment = Experiment(high_conditioned_elliptic_func)
    experiment.fill_args_with_same_values(-100, 100, 0)
    experiment.execute_experiment()

def main():
    if not ENABLED:
        log_message_info(f"{TITLE} - Experiment disabled")
        return
    run_experiment(execute)

if __name__ == "__main__":
    main()
