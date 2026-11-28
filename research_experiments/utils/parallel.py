"""
Parallel execution of the independent runs of a strategy (setting `workers`, command-line option --workers).

A strategy is run num_runs times and the runs do not depend on each other: run i seeds itself with seed + i (utils/budget.seed_run,
or its own generator), so it gives the same result whichever process executes it. The runners therefore describe one run as a
function run_one(i) that returns plain data, and run_in_parallel(run_one, n_runs, workers) yields the results of runs 0, 1, 2, ...
in this order, whether the runs were executed one after another (workers = 1, the default - exactly the previous behaviour) or by
a pool of worker processes. The caller processes the results in the parent process, so logging, the aggregation and the output
files are the same in both cases.

Where fork is available (macOS, Linux) the workers are forked, so they inherit everything the run needs (the settings, the cost
function, the optimizer objects, the closures of experiment.py) without pickling; only the run index goes to a worker and only the
returned data comes back.

Where it is not (Windows), the workers are started with "spawn": every worker is a new interpreter that knows nothing of the parent.
The run function is closure over local objects, which the standard pickle cannot serialize, so it is serialized with cloudpickle
(a dependency of PyGAD) and sent once to every worker, together with the state of the settings singleton, which the worker restores
before it loads the function. Functions and classes of this package are pickled by reference and imported in the worker, so what
they keep in module-level variables is what the import gives, not what the parent changed at run time; the run functions must not
rely on such state (they get everything through their closure and the settings). If cloudpickle is missing, or the run function
cannot be serialized, the runs are executed one after another and a warning says so.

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
from typing import Callable, Iterator, Optional, TypeVar

import numpy as np

from research_experiments.utils.exp_logging import log_message_info

T = TypeVar("T")

# set in the parent process just before the pool is created, so that the forked workers inherit it
_TASK: Callable[[int], object] | None = None


# Windows waits for the worker processes with WaitForMultipleObjects, which accepts at most 61 handles
_MAX_SPAWNED_WORKERS = 61


def fork_available() -> bool:
    return "fork" in multiprocessing.get_all_start_methods()


def _cloudpickle_available() -> bool:
    try:
        import cloudpickle  # noqa: F401
    except ImportError:
        return False
    return True


def _start_method() -> Optional[str]:
    """"fork" where it exists, otherwise "spawn" (needs cloudpickle); None where no worker process can be started."""
    if fork_available():
        return "fork"
    if "spawn" in multiprocessing.get_all_start_methods() and _cloudpickle_available():
        return "spawn"
    return None


def effective_workers(workers: int, n_runs: int) -> int:
    """
    The number of processes that execute `n_runs` runs for the setting `workers`: 1 is serial, 0 is one per CPU,
    and there is never more than one per run. 1 also where no worker process can be started.
    """
    if workers == 0:
        workers = os.cpu_count() or 1
    workers = max(1, min(int(workers), int(n_runs)))
    method = _start_method()
    if method is None:
        return 1
    if method == "spawn":
        workers = min(workers, _MAX_SPAWNED_WORKERS)
    return workers


def _initialize_worker(reseed: bool) -> None:
    # Ctrl-C is handled by the parent process, which terminates the pool
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if reseed:
        # forked workers start with the random state of the parent; unseeded runs must not be identical in every worker
        random.seed()
        np.random.seed()


def _initialize_spawned_worker(payload: bytes, reseed: bool) -> None:
    """
    Initializer of a spawned worker, a new interpreter: restores the settings singleton, then the run function (which holds a
    reference to the same singleton, so the order matters), and keeps it in _TASK like a forked worker.
    """
    global _TASK
    import cloudpickle
    from research_experiments.settings.experiment_ga_settings import ExperimentGASettings

    settings_state, run_one = cloudpickle.loads(payload)
    ExperimentGASettings().__dict__.update(settings_state)
    _TASK = run_one
    _initialize_worker(reseed)


def _spawn_payload(run_one: Callable[[int], object]) -> Optional[bytes]:
    """The run function and the settings as bytes for the spawned workers, None (with a warning) if they cannot be serialized."""
    import cloudpickle
    from research_experiments.settings.experiment_ga_settings import ExperimentGASettings

    try:
        return cloudpickle.dumps((dict(ExperimentGASettings().__dict__), run_one))
    except Exception as error:  # an object that cannot be serialized (open file, lock, ...), whatever it raises
        log_message_info(f"The run cannot be sent to worker processes ({type(error).__name__}: {error}).")
        return None


def _run_task(index: int):
    return _TASK(index)


def run_in_parallel(run_one: Callable[[int], T], n_runs: int, workers: int = 1, label: str = "",
                    seeded: bool = True) -> Iterator[T]:
    """
    Yields run_one(0), run_one(1), ..., run_one(n_runs - 1), in this order. With more than one worker the runs are executed by a
    pool of forked or spawned processes (dynamic scheduling, one run at a time), and an exception raised by a run is raised here.

    `run_one` and everything it returns must not depend on being in the parent process; what it returns is pickled. Where the
    workers are spawned, `run_one` is serialized with cloudpickle too, and it must not rely on module-level state changed at run time.
    `seeded` False reseeds the random state of every worker.
    Close the generator (contextlib.closing) when the results are not consumed to the end, so that the workers are stopped.
    """
    global _TASK
    n_workers = effective_workers(workers, n_runs)
    method = _start_method()
    payload = None
    if n_workers > 1 and method == "spawn":
        payload = _spawn_payload(run_one)
        if payload is None:
            n_workers = 1
    if n_workers == 1 and workers != 1 and n_runs > 1 and (method is None or (method == "spawn" and payload is None)):
        reason = ("worker processes cannot be started on this platform (no fork, and cloudpickle is not installed)"
                  if method is None else "the run cannot be serialized for the worker processes")
        log_message_info(f"{label}: {reason}, the runs are executed one after another.")
    if n_workers == 1:
        for i in range(n_runs):
            yield run_one(i)
        return

    log_message_info(f"{label}: {n_runs} runs on {n_workers} worker processes ({method}).")
    context = multiprocessing.get_context(method)
    if method == "fork":
        _TASK = run_one
        pool = context.Pool(processes=n_workers, initializer=_initialize_worker, initargs=(not seeded,))
    else:
        pool = context.Pool(processes=n_workers, initializer=_initialize_spawned_worker, initargs=(payload, not seeded))
    try:
        yield from pool.imap(_run_task, range(n_runs), chunksize=1)
    finally:
        pool.terminate()
        pool.join()
        _TASK = None
