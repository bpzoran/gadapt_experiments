# ---- MUST be first: pick a headless-safe backend BEFORE importing pyplot ----
import os

# Respect a user-specified backend if set; otherwise default to Agg (safe for RDP/headless).
if "MPLBACKEND" not in os.environ:
    # Setting via matplotlib.use() must happen before importing pyplot.
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend avoids Tk/Qt crashes on headless/RDP
else:
    import matplotlib  # still import to access get_backend later if needed

# -----------------------------------------------------------------------------

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from research_experiments.utils.data_aggregation import minima_are_equal
from research_experiments.utils.experiment_utils import transform_function_string

# Fixed figure geometry (inches) shared by every plot: the axes box has the same size in all
# images, regardless of tick labels, legends or annotations. Text that does not fit in the
# axes spills into the margins instead of resizing the plot.
FIG_W, FIG_H = 7.7, 6.25
AX_LEFT, AX_BOTTOM, AX_W, AX_H = 1.0, 1.25, 6.4, 4.4


STRATEGY_ORDER = ("differential evolution", "cma-es", "random mutation", "diversity mutation", "adaptive mutation")
# a strategy keeps its colour and name in all plots, whichever other strategies are in the plot
STRATEGY_COLORS = dict(zip(STRATEGY_ORDER, ("C0", "C1", "C2", "C3", "C4")))
STRATEGY_NAMES = dict(zip(STRATEGY_ORDER, ("Differential evolution", "CMA-ES", "Random mutation", "Diversity mutation",
                                           "Adaptive mutation")))
# in a budget plot, a strategy stopping later than this share of the budget gets no line of its own
STOP_LINE_MAX_SHARE = 0.95


def _fixed_figure_and_axes():
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([AX_LEFT / FIG_W, AX_BOTTOM / FIG_H, AX_W / FIG_W, AX_H / FIG_H])
    return fig, ax


def _format_evaluation_axis(ax) -> None:
    """Thousands separators and few ticks on an x-axis of evaluations (budgets run into the millions)."""
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", which="major", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def _add_afi_box(fig, ax, afi_text: str, series: list[dict]) -> float:
    """
    AFI box in the top right corner. When a curve or its band would run under the box, the y axis is extended upwards until
    it does not. Returns the lower edge of the box (axes fraction).
    """
    box = ax.text(0.99, 0.99, afi_text, transform=ax.transAxes, va="top", ha="right", multialignment="left", fontsize=9, zorder=6,
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8"))
    fig.canvas.draw()
    extent = box.get_bbox_patch().get_window_extent().transformed(ax.transAxes.inverted())
    x_lo, x_hi = ax.get_xlim()
    box_start = x_lo + (extent.x0 - 0.02) * (x_hi - x_lo)
    highest = -np.inf
    for s in series:
        gen = np.asarray(s["gen"], dtype=float)
        order = np.argsort(gen)
        for key in ("center", "upper"):
            values = np.asarray(s[key], dtype=float)[order]
            x = gen[order]
            valid = ~np.isnan(values)
            if not valid.any() or x[valid][-1] < box_start:
                continue
            under = values[valid & (x >= box_start)]
            under = np.append(under, np.interp(box_start, x[valid], values[valid]))
            highest = max(highest, float(under.max()))
    room = extent.y0 - 0.03
    y_lo, y_hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    scale = np.log10 if log else float
    if np.isfinite(highest) and (not log or highest > 0):
        needed = scale(y_lo) + (scale(highest) - scale(y_lo)) / room
        if needed > scale(y_hi):
            ax.set_ylim(y_lo, 10 ** needed if log else needed)
    return extent.y0


def compute_afi_percent(metrics_by_strategy, baseline, ref="diversity mutation", eps=1e-12):
    """
    AFI (%) = ((f_base_min - f_div_min) / (f_first - f_div_min)) * 100
    where:
      f_first    = metrics_by_strategy[ref]['avg_fitness_after_first']
      f_div_min  = metrics_by_strategy[ref]['avg_min_fitness']
      f_base_min = metrics_by_strategy[baseline]['avg_min_fitness']
    It is 0 when f_base_min and f_div_min are equal up to rounding (minima_are_equal).
    """
    # Check if metrics_by_strategy is None or empty
    if not metrics_by_strategy:
        return np.nan
    
    # Check if ref and baseline exist in metrics
    if ref not in metrics_by_strategy or baseline not in metrics_by_strategy:
        return np.nan

    ref_metrics = metrics_by_strategy[ref]
    base_metrics = metrics_by_strategy[baseline]

    # Check that all required keys exist
    if "avg_fitness_after_first" not in ref_metrics or "avg_min_fitness" not in ref_metrics or "avg_min_fitness" not in base_metrics:
        return np.nan

    f_first   = float(ref_metrics["avg_fitness_after_first"])
    f_div_min = float(ref_metrics["avg_min_fitness"])
    f_base_min= float(base_metrics["avg_min_fitness"])

    # Guard against NaN values
    if np.isnan(f_first) or np.isnan(f_div_min) or np.isnan(f_base_min):
        return np.nan

    if minima_are_equal(f_base_min, f_div_min):
        return 0.0

    denom = f_first - f_div_min
    if abs(denom) < eps:
        return np.nan  # undefined or negligible margin from first gen to div minimum

    return 100.0 * (f_base_min - f_div_min) / denom

def format_afi_percent(value: float) -> str:
    """
    AFI as printed in the plots: "equal" for 0, otherwise two decimals, or exponential notation below 0.01 in magnitude,
    which two decimals would show as 0.00.
    """
    if value == 0:
        return "equal"
    if abs(value) < 0.01:
        return f"{value:.2e}%"
    return f"{value:.2f}%"

def plot_convergence_curve(
    agg,
    x0,
    lowest: float | None = None,
    highest: float | None = None,
    max_len: float | None = None,
    #description: str = "GA Convergence (central tendency ± variability)",
    description: str = "GA Convergence (central tendency)",
    ylabel: str | None = None,
    xlabel: str = "Generation",
    vline_kw: dict | None = None,
    text_kw: dict | None = None,
    # --- NEW ---
    save: bool = False,
    outdir: str | None = None,
    basename: str = "convergence",
    formats: tuple[str, ...] = ("png",),
    metrics_by_strategy: dict | None = None,
    x_max: float | None = None,
    gap_floor: float | None = None,
    gap_label: str = "Gap to optimum f \u2212 f*",
    budget: int | None = None,
    panel_title: str | None = None,
):
    """
    agg:
      - single: {"gen","center","lower","upper"}
      - multi:  {label: {"gen","center","lower","upper","n_at_gen"(opt)}}
    x0:
      - single: float
      - multi:  {label: float}

    Y axis:
      - gap_floor=None: linear fitness axis spanning [lowest, highest].
      - gap_floor=<float>: `agg` holds the gap to the optimum (see aggregate_gap_convergence),
        drawn on a log axis whose lower limit is derived from the data (never below gap_floor).
        `gap_label` names the quantity on the axis.

    Evaluation budget (budget modes):
      With `budget` the x values of `agg` are numbers of cost-function evaluations (see aggregate_on_grid) and
      `x0` holds each strategy's average number of evaluations. The x-axis is "Function evaluations" from 0 to the
      budget and `panel_title` (function, number of variables and budget) is the title of the panel. The dashed line of a
      strategy that marks where it stops is drawn only if its average number of evaluations is clearly below the budget
      (STOP_LINE_MAX_SHARE). Without `budget` the plot is the generation plot, titled with `description`.

    Saving:
      If save=True, figures are saved to `outdir` using `basename` and `formats`
      (e.g., basename.png), with the curve of each strategy in basename_<strategy>.csv, and not shown. Returns the list
      of saved file paths. If save=False, figures are shown and [] is returned.
    """
    description = transform_function_string(description)
    log_gap = gap_floor is not None
    budget_mode = budget is not None
    if budget_mode:
        x_max = budget
        if xlabel == "Generation":
            xlabel = "Function evaluations"
    if max_len is None:
        series = [agg] if "gen" in agg else list(agg.values())
        max_len = max((len(s["gen"]) for s in series), default=0)
    if not log_gap and (lowest is None or highest is None):
        raise ValueError("lowest and highest are required for a linear y-axis (gap_floor=None).")
    # x-axis spans the generation cap shared by all experiments (x_max) when given, so plots are
    # comparable across functions; otherwise the longest curve of any series in this plot.
    max_len = max(max_len, x_max) if x_max is not None else max_len
    len_border = round(max_len)

    # Normalize to multi-series dict: label -> series_dict
    is_single = isinstance(agg, dict) and {"gen", "center", "lower", "upper"} <= set(agg.keys())
    if is_single:
        series_dict = {"Series": agg}
        x0_map = {"Series": float(x0)}
    else:
        if not isinstance(x0, dict):
            raise TypeError("When agg contains multiple series, x0 must be a dict keyed like agg.")
        # fixed strategy order so every strategy keeps the same colour in all plots
        order = {name: i for i, name in enumerate(STRATEGY_ORDER)}
        series_dict = dict(sorted(agg.items(), key=lambda kv: order.get(kv[0], len(order))))
        x0_map = {k: float(v) for k, v in x0.items()}

    # --- Figure with a caption row ---
    fig, ax = _fixed_figure_and_axes()
    ax.xaxis.labelpad = 6
    _style_axes(ax)

    # Global limits
    xpad_left = 0 if budget_mode else round(len_border / 20)
    if budget_mode:
        len_border = budget
        max_len = budget
        _format_evaluation_axis(ax)
    ax.set_xlim(0 - xpad_left, len_border)
    if log_gap:
        centers = np.concatenate([np.asarray(s["center"], dtype=float) for s in series_dict.values()])
        uppers = np.concatenate([np.asarray(s["upper"], dtype=float) for s in series_dict.values()])
        y_lo = max(np.nanmin(centers) / 3.0, gap_floor / 10.0)
        y_hi = max(np.nanmax(uppers), np.nanmax(centers)) * 3.0
        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ylabel = ylabel or f"{gap_label} (log scale)"
    else:
        ypad_bottom = (highest - lowest) / 20 if highest != lowest else 1.0
        ax.set_ylim(lowest - ypad_bottom, highest + ypad_bottom)
        ylabel = ylabel or "Fitness"
    ax.set_title(panel_title if budget_mode and panel_title else description, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Common styles
    vk = dict(linestyle='--', linewidth=1.5, color='0.35')
    if vline_kw: vk.update(vline_kw)
    tk = dict(ha='left', va='center')
    if text_kw: tk.update(text_kw)

    # Plot all series; store x0 for stacked annotations later
    vline_info: list[tuple[str, float, str]] = []  # (label, line x position, color)

    for label, s in series_dict.items():
        gen = np.asarray(s["gen"], dtype=float)
        center = np.asarray(s["center"], dtype=float)
        low = np.asarray(s["lower"], dtype=float)
        up = np.asarray(s["upper"], dtype=float)

        # sort by gen and trim NaNs
        order = np.argsort(gen)
        gen, center, low, up = gen[order], center[order], low[order], up[order]
        valid = ~np.isnan(center)
        if not valid.any():
            continue
        first = np.argmax(valid)
        last = len(valid) - np.argmax(valid[::-1]) - 1
        gen, center, low, up = gen[first:last+1], center[first:last+1], low[first:last+1], up[first:last+1]

        # line & band
        line, = ax.plot(gen, center, lw=2, label=STRATEGY_NAMES.get(label, label), color=STRATEGY_COLORS.get(label))
        line_color = line.get_color()
        ax.fill_between(gen, low, up, alpha=0.15, color=line_color, linewidth=0, label="_nolegend_")

        # vline in same color

        if label in x0_map:
            if budget_mode:
                # a strategy that used (nearly) the whole budget has no line of its own
                x0_val = x0_map[label]
                if x0_val < STOP_LINE_MAX_SHARE * budget:
                    ax.axvline(x0_val, **{**vk, "color": line_color})
                    vline_info.append((label, x0_val, line_color))
            else:
                x0_val = x0_map[label] - 1  # adjust to align with gen index (0-based)
                if gen.min() <= x0_val <= gen.max():
                    ax.axvline(x0_val, **{**vk, "color": line_color})
                    vline_info.append((label, x0_val, line_color))

    # legend in a row below the axes so it never covers curves or labels
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9, frameon=False,
              columnspacing=1.2, handlelength=1.6)

    afi_vs_adaptive = compute_afi_percent(metrics_by_strategy, baseline="adaptive mutation")
    afi_vs_random = compute_afi_percent(metrics_by_strategy, baseline="random mutation")
    afi_vs_differential = compute_afi_percent(metrics_by_strategy, baseline="differential evolution")
    afi_vs_cmaes = compute_afi_percent(metrics_by_strategy, baseline="cma-es")

    # Build AFI text with available comparisons
    afi_text_lines = [
        f"AFI vs {name}: {format_afi_percent(value)}"
        for name, value in (("adaptive mutation", afi_vs_adaptive), ("random mutation", afi_vs_random),
                            ("differential evolution", afi_vs_differential), ("CMA-ES", afi_vs_cmaes))
        if not np.isnan(value)
    ]
    top_anchor_frac = 0.95
    if afi_text_lines:
        top_anchor_frac = _add_afi_box(fig, ax, "\n".join(afi_text_lines), list(series_dict.values())) - 0.04

    # ---- Stack "Avg gen =" annotations so they don't overlap ----
    # Labels show the average generation count as reported in the results tables (x0); the dashed
    # line sits one generation earlier because generations are plotted 0-based.
    if vline_info:
        vline_info.sort(key=lambda t: t[1])  # left -> right
        stack_band_frac = 0.25
        n = len(vline_info)
        dy_frac = stack_band_frac / max(n, 1)
        x_min, x_max_ax = ax.get_xlim()

        for i, (label, x0_val, color) in enumerate(vline_info):
            y_frac = top_anchor_frac - i * dy_frac
            place_left = x0_val > (x_min + 0.85 * (x_max_ax - x_min))
            dx = -6 if place_left else 6
            # y in axes-fraction so the stacking also works on a log axis
            ax.annotate(f"Avg evals = {round(x0_map[label]):,}" if budget_mode else f"Avg gen = {round(x0_map[label]):g}",
                        xy=(x0_val, y_frac), xycoords=("data", "axes fraction"),
                        xytext=(dx, 0), textcoords='offset points',
                        color=color, ha='right' if place_left else 'left', va='center')
    saved_paths: list[str] = []

    # --- Save or Show ---
    if save:
        outdir_final = outdir or os.getcwd()
        os.makedirs(outdir_final, exist_ok=True)

        # sanitize basename lightly (no path separators)
        safe_base = basename.replace(os.sep, "_").replace("/", "_")

        for ext in formats:
            path = os.path.join(outdir_final, f"{safe_base}.{ext.lstrip('.')}")
            fig.savefig(path, dpi=300)
            saved_paths.append(path)

        # the plotted curves, one file per strategy
        for label, series in series_dict.items():
            data_path = os.path.join(outdir_final, f"{safe_base}_{label.replace(' ', '_')}.csv")
            with open(data_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["evaluations" if budget_mode else "gen", "center", "lower", "upper",
                            "n_at_gen" if "n_at_gen" in series else "n_at_gen (NA)"])
                ncol = series.get("n_at_gen", np.full_like(series["gen"], 0))
                for i in range(len(series["gen"])):
                    w.writerow([series["gen"][i], series["center"][i], series["lower"][i], series["upper"][i],
                                ncol[i] if i < len(ncol) else ""])
            saved_paths.append(data_path)

        plt.close(fig)
        return saved_paths

    # default behavior: show (no-op on Agg, but safe)
    plt.show()
    return []
