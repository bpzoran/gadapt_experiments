import re
from typing import Optional, List, Tuple, Callable

import numpy as np


def _bootstrap_ci(
    x: np.ndarray,
    fn: Callable[[np.ndarray], float] = np.mean,
    alpha: float = 0.05,
    n_boot: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    stat = fn(x)
    if x.size == 1:
        return (stat, stat, stat)
    n = x.size
    boots = np.empty(n_boot, dtype=float)
    idx = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        boots[i] = fn(x[idx[i]])
    lo = np.percentile(boots, 100 * (alpha / 2))
    hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return (stat, lo, hi)

# -------- Aggregate per generation across runs --------------------------------
def aggregate_convergence(
    runs: List[List[float]],
    stat: str = "mean",                # "mean" or "median"
    band: str = "ci",                  # "ci" for bootstrap CI, or "iqr" for 25-75%
    alpha: float = 0.05,               # for CI
    n_boot: int = 2000,
    rng: Optional[np.random.Generator] = None,
):
    """
    Aligns runs by generation index and computes central tendency + variability.

    Returns dict with:
      gen: np.ndarray[int]          -> generation indices [0..max_len-1]
      center: np.ndarray[float]     -> mean/median at each generation
      lower: np.ndarray[float]      -> lower band (CI or 25th)
      upper: np.ndarray[float]      -> upper band (CI or 75th)
      n_at_gen: np.ndarray[int]     -> number of runs contributing at each generation
    """
    if rng is None:
        rng = np.random.default_rng()
    # Filter out empty sublists (e.g. from failed runs)
    runs = [r for r in runs if r]
    if not runs:
        empty = np.array([], dtype=float)
        return {
            "gen": np.array([], dtype=int),
            "center": empty,
            "lower": empty,
            "upper": empty,
            "n_at_gen": np.array([], dtype=int),
        }
    max_len = max(len(r) for r in runs)
    gens = np.arange(max_len)
    center, lower, upper, n_at_gen = [], [], [], []

    fn = np.mean if stat == "mean" else np.median

    for g in gens:
        vals = np.array([r[g] for r in runs if len(r) > g], dtype=float)
        n_at_gen.append(vals.size)
        if vals.size == 0:
            center.append(np.nan); lower.append(np.nan); upper.append(np.nan)
            continue

        if band == "ci":
            c, lo, hi = _bootstrap_ci(vals, fn=fn, alpha=alpha, n_boot=n_boot, rng=rng)
        else:  # "iqr" (50% central band)
            c = fn(vals)
            lo, hi = np.percentile(vals, [25, 75])

        center.append(c); lower.append(lo); upper.append(hi)
    return {
        "gen": gens,
        "center": np.array(center),
        "lower": np.array(lower),
        "upper": np.array(upper),
        "n_at_gen": np.array(n_at_gen),
    }

# -------- Gap-to-optimum convergence with carried-forward runs ----------------
GAP_FLOOR = 1e-16

# two average minima that differ by no more than this, relative to the larger of them (absolute below 1), are the same value
# up to floating-point rounding: their AFI is 0, shown as "equal" in the plots
AFI_EQUAL_TOLERANCE = 1e-12


def minima_are_equal(f_base: float, f_div: float) -> bool:
    return abs(f_base - f_div) <= AFI_EQUAL_TOLERANCE * max(1.0, abs(f_base), abs(f_div))

# Known global minima (f*). Styblinski-Tang has its minimum subtracted (functions/styblinski_tang.py), so its f* is 0 too.
_ZERO_OPTIMUM_FUNCTIONS = ("ackley", "beale", "booth", "expanded_schaffer_f6", "griewank", "high_conditioned_elliptic",
                           "himmelblau", "levy", "rastrigin", "rosenbrock", "schwefel_1_2", "sphere", "styblinski")
# the minimum per variable of the usual Styblinski-Tang function, which results of earlier versions contain (see resolve_optimum)
_LEGACY_STYBLINSKI_TANG_PER_VARIABLE = -39.16616570377142


def known_optimum(experiment_name: str, n_vars: Optional[int] = None) -> Optional[float]:
    """
    Global minimum f* of a benchmark function identified by its experiment name
    (e.g. "Ackley Function (2 Variables, Saturation = 20)" or "ackley_func (2 variables, ...)").
    Returns None if the optimum is not known (e.g. the trigonometric use cases).
    """
    name = experiment_name.lower()
    # the titles in the CSV file names have spaces where the function names have underscores ("Schwefel 1 2 Function")
    if any(f in name.replace(" ", "_") for f in _ZERO_OPTIMUM_FUNCTIONS):
        return 0.0
    return None


def _legacy_styblinski_tang_optimum(experiment_name: str, n_vars: Optional[int] = None) -> Optional[float]:
    """The minimum of the usual Styblinski-Tang function, -39.17 times the number of variables (None if it is not known)."""
    name = experiment_name.lower()
    if n_vars is None:
        m = re.search(r"(\d+)\s+variables", name)
        n_vars = int(m.group(1)) if m else None
    return _LEGACY_STYBLINSKI_TANG_PER_VARIABLE * n_vars if n_vars else None


def _has_negative_value(runs_by_strategy: dict) -> bool:
    return any(len(r) and min(r) < 0 for runs in runs_by_strategy.values() for r in runs)


def _best_observed(runs_by_strategy: dict) -> float:
    return float(min(min(r) for runs in runs_by_strategy.values() for r in runs if len(r)))


def resolve_optimum(experiment_name: str, runs_by_strategy: dict, n_vars: Optional[int] = None) -> Tuple[float, bool]:
    """
    Returns (f*, is_known). For functions without a known optimum, f* falls back to the best
    value observed in any run of any strategy, so the gap is relative to the best found.
    Styblinski-Tang results with negative values come from earlier versions of the function (without its minimum subtracted) and
    get that function's minimum, so that old results can still be plotted.
    """
    f_star = known_optimum(experiment_name, n_vars)
    if f_star is not None and "styblinski" in experiment_name.lower() and _has_negative_value(runs_by_strategy):
        # results of an earlier version, with the usual Styblinski-Tang function (minimum -39.17 per variable); the current
        # one has its minimum subtracted and is never negative
        f_star = _legacy_styblinski_tang_optimum(experiment_name, n_vars)
        return (f_star, True) if f_star is not None else (_best_observed(runs_by_strategy), False)
    if f_star is not None:
        return f_star, True
    return _best_observed(runs_by_strategy), False


def aggregate_gap_convergence(
    runs: List[List[float]],
    length: int,
    optimum: float,
    floor: float = GAP_FLOOR,
    stat: str = "mean",                # "mean" or "median"
    band: str = "ci",                  # "ci" for bootstrap CI, or "iqr" for 25-75%
    alpha: float = 0.05,
    n_boot: int = 2000,
    rng: Optional[np.random.Generator] = None,
):
    """
    Best-so-far convergence over ALL runs: each run that stops early keeps its final value for
    every later generation, so each point averages the same set of runs (no survivorship bias
    from runs that stopped). Values are converted to a gap to the optimum, max(f - f*, floor),
    so they can be drawn on a log axis even when a run reaches the optimum exactly.

    `length` is the number of generations to cover (the end of the plotted range); it is raised to
    the longest run if that is longer.

    Returns the same dict as aggregate_convergence. `n_at_gen` still counts runs that are
    actually running (not carried forward) at each generation.
    """
    if rng is None:
        rng = np.random.default_rng()
    runs = [r for r in runs if len(r)]
    if not runs:
        empty = np.array([], dtype=float)
        return {"gen": np.array([], dtype=int), "center": empty, "lower": empty,
                "upper": empty, "n_at_gen": np.array([], dtype=int)}

    n = len(runs)
    length = max(int(length), max(len(r) for r in runs))
    gaps = np.empty((n, length), dtype=float)
    n_at_gen = np.zeros(length, dtype=int)
    for i, r in enumerate(runs):
        r = np.asarray(r, dtype=float)
        gaps[i, :len(r)] = r
        gaps[i, len(r):] = r[-1]          # carry the final value forward
        n_at_gen[:len(r)] += 1
    gaps = np.maximum(gaps - optimum, floor)

    if stat == "mean":
        center = gaps.mean(axis=0)
    else:
        center = np.median(gaps, axis=0)

    if band != "ci":
        lower, upper = np.percentile(gaps, [25, 75], axis=0)
    elif stat == "mean" and n > 1:
        # Bootstrap CI of the mean. All generations share the same set of runs, so one resample of
        # run indices serves every generation: boot means = (resample counts) @ gaps / n.
        idx = rng.integers(0, n, size=(n_boot, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)
        boots = counts @ gaps / n
        lower = np.percentile(boots, 100 * (alpha / 2), axis=0)
        upper = np.percentile(boots, 100 * (1 - alpha / 2), axis=0)
    else:
        lower, upper = np.empty(length), np.empty(length)
        for g in range(length):
            _, lower[g], upper[g] = _bootstrap_ci(gaps[:, g], fn=np.median if stat != "mean" else np.mean,
                                                  alpha=alpha, n_boot=n_boot, rng=rng)
    return {"gen": np.arange(length), "center": center, "lower": lower, "upper": upper,
            "n_at_gen": n_at_gen}
