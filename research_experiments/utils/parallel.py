"""
Parallel execution of the independent runs of a strategy (setting `workers`, command-line option --workers).

A strategy is run num_runs times and the runs do not depend on each other: run i seeds itself with seed + i (utils/budget.seed_run,
or its own generator), so it gives the same result whichever process executes it. The runners therefore describe one run as a
function run_one(i) that returns plain data, and run_in_parallel(run_one, n_runs, workers) yields the results of runs 0, 1, 2, ...
in this order, whether the runs were executed one after another (workers = 1, the default - exactly the previous behaviour) or by
a pool of worker processes. The caller processes the results in the parent process, so logging, the aggregation and the output
files are the same in both cases.

The workers are forked, so they inherit everything the run needs (the settings, the cost function, the optimizer objects, the
closures of experiment.py) without pickling; only the run index goes to a worker and only the returned data comes back. Where fork
is not available (Windows), the runs are executed one after another and a warning says so.

What changes with workers > 1:
- the wall-clock time of a run (RunRecord.time_seconds) is measured while the other workers use the machine, so it is longer than
  in a serial run, and it depends on the number of workers. The number is saved with every run (run_stats_*.csv, column workers).
  For a timing comparison use the same number of workers throughout, or workers = 1.
- an unseeded experiment (no --seed) is unseeded in every worker, which is reseeded from the operating system's entropy; with a
  seed the results do not depend on the number of workers.
- numpy's BLAS libraries use several threads by default, which oversubscribes the cores when many workers run; the entry point
  (research_experiment.py) therefore limits them to one thread per process when --workers is not 1 (utils/blas_threads.py).
"""
from __future__ import annotations

import multiprocessing
import os
import random
import signal
from typing import Callable, Iterator, TypeVar

import numpy as np

from research_experiments.utils.exp_logging import log_message_info

T = TypeVar("T")

# set in the parent process just before the pool is created, so that the forked workers inherit it
_TASK: Callable[[int], object] | None = None


def fork_available() -> bool:
    return "fork" in multiprocessing.get_all_start_methods()


def effective_workers(workers: int, n_runs: int) -> int:
    """
    The number of processes that execute `n_runs` runs for the setting `workers`: 1 is serial, 0 is one per CPU,
    and there is never more than one per run. 1 also where processes cannot be forked.
    """
    if workers == 0:
        workers = os.cpu_count() or 1
    workers = max(1, min(int(workers), int(n_runs)))
    return workers if workers == 1 or fork_available() else 1


def _initialize_worker(reseed: bool) -> None:
    # Ctrl-C is handled by the parent process, which terminates the pool
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if reseed:
        # forked workers start with the random state of the parent; unseeded runs must not be identical in every worker
        random.seed()
        np.random.seed()


def _run_task(index: int):
    return _TASK(index)


def run_in_parallel(run_one: Callable[[int], T], n_runs: int, workers: int = 1, label: str = "",
                    seeded: bool = True) -> Iterator[T]:
    """
    Yields run_one(0), run_one(1), ..., run_one(n_runs - 1), in this order. With more than one worker the runs are executed by a
    pool of forked processes (dynamic scheduling, one run at a time), and an exception raised by a run is raised here.

    `run_one` and everything it returns must not depend on being in the parent process; what it returns is pickled.
    `seeded` False reseeds the random state of every worker.
    Close the generator (contextlib.closing) when the results are not consumed to the end, so that the workers are stopped.
    """
    global _TASK
    n_workers = effective_workers(workers, n_runs)
    if n_workers == 1 and workers != 1 and n_runs > 1 and not fork_available():
        log_message_info(f"{label}: worker processes cannot be forked on this platform, the runs are executed one after another.")
    if n_workers == 1:
        for i in range(n_runs):
            yield run_one(i)
        return

    log_message_info(f"{label}: {n_runs} runs on {n_workers} worker processes.")
    context = multiprocessing.get_context("fork")
    _TASK = run_one
    pool = context.Pool(processes=n_workers, initializer=_initialize_worker, initargs=(not seeded,))
    try:
        yield from pool.imap(_run_task, range(n_runs), chunksize=1)
    finally:
        pool.terminate()
        pool.join()
        _TASK = None
