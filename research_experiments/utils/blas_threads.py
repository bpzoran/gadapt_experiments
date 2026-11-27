"""
Limits the threads of numpy's BLAS libraries when the runs are executed by several worker processes (--workers, see
utils/parallel.py): every process then uses one BLAS thread, otherwise the processes oversubscribe the cores.

This module imports nothing but the standard library, so that the entry point can call it before numpy is imported (the
libraries read these environment variables when they are loaded).
"""
import os

# environment variables that limit the threads of the BLAS libraries numpy may be linked to
BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def limit_blas_threads_from_arguments(argv: list) -> None:
    """With --workers other than 1 on the command line, every process uses one BLAS thread (a value that is already set is kept)."""
    workers = None
    for position, argument in enumerate(argv):
        if argument == "--workers" and position + 1 < len(argv):
            workers = argv[position + 1]
        elif argument.startswith("--workers="):
            workers = argument.split("=", 1)[1]
    if workers is None or workers.strip() == "1":
        return
    for name in BLAS_THREAD_VARIABLES:
        os.environ.setdefault(name, "1")
