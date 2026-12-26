#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_ga_results_from_csv.py

Analysis of GA strategies (Diversity vs Adaptive / Random) using a CSV input:
- Adjusted Fitness Improvement (AFI) using avg_fitness_after_first
- Corrected REC improvement (lower is better for minimization)
- AUCC improvement (lower is better)
- Generations improvement (lower is better)
- Stability as absolute ΔSD (diversity_SD - baseline_SD)

Inputs:
    A CSV with columns:
        experiment, number_of_variables, saturation_generations, strategy,
        avg_min_fitness, avg_fitness_after_first, sd_min_fitness,
        avg_generations, relative_early_convergence, area_under_convergence_curve

Outputs (written to --outdir):
- rel_improvements_per_combination_AFI.csv
- rel_improvements_overall_AFI.csv
- rel_improvements_standard_by_dim_sat_AFI.csv
- rel_improvements_custom_by_sat_AFI.csv
- GA_strategy_comparison_report.docx (requires python-docx): AFI, AUCC and SD Δ% for separable, non-separable and all
  standard functions, per number of variables and in total

Usage:
    python analyze_ga_results_from_csv.py --input _final_results_merged.csv --outdir outputs
"""
import argparse, os, re, sys
import math

import numpy as np
import pandas as pd

from research_experiments.utils.data_aggregation import minima_are_equal
from research_experiments.utils.export_run_level_data import export_run_level_outputs
from research_experiments.utils.significance import (
    friedman_test_suite,
    load_run_level_minima,
    wilcoxon_signed_rank_per_function_dimension,
)

def adjusted_fitness_improvement(f_first, f_base, f_div):
    """AFI (%) = ((f_base - f_div) / (f_first - f_div)) * 100; 0 when f_base and f_div are equal up to rounding"""
    if minima_are_equal(f_base, f_div):
        return 0.0
    denom = f_first - f_div
    if denom == 0:
        return np.nan
    return ((f_base - f_div) / denom) * 100

def _sd_spc(base_sd, div_sd, eps=1e-12):
    den = base_sd + div_sd
    if np.isnan(base_sd) or np.isnan(div_sd) or den < eps:
        return np.nan
    return 200.0 * (base_sd - div_sd) / den
# -----------------------------
# Plotting Utilities (matplotlib only)
# -----------------------------
import matplotlib.pyplot as plt

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def runs_note(source: pd.DataFrame) -> str:
    """The number of runs behind a chart, from the num_runs column of the experiments it summarizes (one value, or the range)."""
    if source is None or "num_runs" not in source or source["num_runs"].dropna().empty:
        return "Runs: n/a"
    low, high = int(source["num_runs"].min()), int(source["num_runs"].max())
    return f"Runs per function and strategy: {low}" if low == high else f"Runs per function and strategy: {low}\u2013{high}"


def plot_lines(df, x_col, y_col, hue_col, title, xlabel, ylabel, outpath, runs=None):
    """Simple line chart with one figure, multiple lines by hue_col (e.g., compare_to). `runs` is added under the title."""
    plt.figure()
    for key in sorted(df[hue_col].dropna().unique()):
        sub = df[df[hue_col] == key].sort_values(x_col)
        plt.plot(sub[x_col].astype(int), sub[y_col], marker='o', label=str(key))
    plt.title(title + (f"\n{runs}" if runs else ""), fontsize=10)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def compute_pairwise(df):
    """Compute AFI, REC (corrected), AUCC, generations, ΔSD for Diversity vs baselines per (exp, dim, sat)."""
    rows = []
    group_cols = ["experiment","number_of_variables","saturation_generations"]
    required = {
        "strategy","avg_min_fitness","avg_fitness_after_first","sd_min_fitness",
        "avg_generations","relative_early_convergence","area_under_convergence_curve"
    }
    miss = required - set(df.columns)
    if miss:
        raise KeyError(f"Input file is missing required columns: {sorted(miss)}")

    for (exp, nvars, sat), sub in df.groupby(group_cols):
        means = sub.groupby("strategy").agg(
            fmin=("avg_min_fitness","mean"),
            ffirst=("avg_fitness_after_first","mean"),
            sd=("sd_min_fitness","mean"),
            gens=("avg_generations","mean"),
            rec=("relative_early_convergence","mean"),
            aucc=("area_under_convergence_curve","mean")
        )
        if "diversity mutation" not in means.index:
            continue  # need diversity to compare against
        div = means.loc["diversity mutation"]

        for baseline in ["adaptive mutation","random mutation","differential evolution","cma-es"]:
            if baseline not in means.index:
                continue
            base = means.loc[baseline]

            afi = adjusted_fitness_improvement(div.ffirst, base.fmin, div.fmin)
            aucc_imp = np.nan if (base.aucc==0 or np.isnan(base.aucc) or np.isnan(div.aucc)) else 100*(base.aucc - div.aucc)/abs(base.aucc)
            rec_imp  = np.nan if (base.rec==0  or np.isnan(base.rec)  or np.isnan(div.rec))  else 100*(base.rec - div.rec)/abs(base.rec)  # lower is better
            gens_imp = np.nan if (base.gens==0 or np.isnan(base.gens) or np.isnan(div.gens)) else 100*(base.gens - div.gens)/abs(base.gens)
            dsd = _sd_spc(base.sd, div.sd)
            if math.isnan(dsd):
                pass
            rows.append({
                "experiment": exp,
                "number_of_variables": nvars,
                "saturation": sat,
                "compare_to": baseline,
                "adjusted_fitness_improvement_%": afi,
                "aucc_improvement_%": aucc_imp,
                "rec_improvement_%": rec_imp,
                "generations_improvement_%": gens_imp,
                "stability_delta_SD": dsd
            })
    return pd.DataFrame(rows)

def save_standard_plots(std_agg, outdir, source=None):
    charts_dir = _ensure_dir(os.path.join(outdir, "charts_standard"))
    # Metrics to visualize
    metrics = [
        ("adjusted_fitness_improvement_%", "AFI (%)"),
        ("rec_improvement_%", "REC Δ% (higher = faster early convergence)"),
        ("aucc_improvement_%", "AUCC Δ%"),
        ("generations_improvement_%", "Generations Δ%"),
        ("stability_delta_SD", "ΔSD (abs; negative = Diversity more stable)")
    ]
    for nvars in sorted(std_agg["number_of_variables"].dropna().unique()):
        sub_dim = std_agg[std_agg["number_of_variables"] == nvars]
        for metric, label in metrics:
            title = f"Standard — {int(nvars)} vars: {label} vs Saturation"
            fname = f"standard_{int(nvars)}vars_{metric.replace('%','pct').replace(' ','_')}.png"
            outpath = os.path.join(charts_dir, fname)
            plot_lines(sub_dim, x_col="saturation", y_col=metric, hue_col="compare_to",
                       title=title, xlabel="Saturation (no-improvement generations)", ylabel=label, outpath=outpath,
                       runs=runs_note(None if source is None else source[source["number_of_variables"] == nvars]))

def save_custom_plots(cust_agg, outdir, source=None):
    charts_dir = _ensure_dir(os.path.join(outdir, "charts_custom"))
    metrics = [
        ("adjusted_fitness_improvement_%", "AFI (%)"),
        ("rec_improvement_%", "REC Δ% (higher = faster early convergence)"),
        ("aucc_improvement_%", "AUCC Δ%"),
        ("generations_improvement_%", "Generations Δ%"),
        ("stability_delta_SD", "ΔSD (abs; negative = Diversity more stable)")
    ]
    for metric, label in metrics:
        title = f"Custom (pooled): {label} vs Saturation"
        fname = f"custom_{metric.replace('%','pct').replace(' ', '_')}.png"
        outpath = os.path.join(charts_dir, fname)
        plot_lines(cust_agg, x_col="saturation", y_col=metric, hue_col="compare_to",
                   title=title, xlabel="Saturation (no-improvement generations)", ylabel=label, outpath=outpath,
                   runs=runs_note(source))

REPORT_FILENAME = "GA_strategy_comparison_report.docx"
REPORT_METRICS = ["adjusted_fitness_improvement_%", "aucc_improvement_%", "stability_delta_SD"]

# The standard benchmarks by separability, as they are defined (not transformed). A rotated function is not separable any more, and is
# not counted with the non-separable functions either (as in settings/config_selection.py): it appears only in the summary tables.
SEPARABLE_BENCHMARKS = frozenset({
    "Sphere Function", "Rastrigin Function", "Styblinski Tang Function", "High Conditioned Elliptic Function", "Levy Function",
})
NON_SEPARABLE_BENCHMARKS = frozenset({
    "Rosenbrock Function", "Ackley Function", "Griewank Function", "Schwefel 1 2 Function", "Expanded Schaffer F6 Function",
    "Beale Function", "Himmelblau Function", "Booth Function",
})
_TRANSFORM_PREFIX = r"^(?:(?:shifted|rotated)\s+)+"


def function_group(experiment: str) -> str | None:
    """"separable", "non-separable" or "rotated" for a standard benchmark (by its experiment name), None for any other function."""
    match = re.match(_TRANSFORM_PREFIX, experiment, flags=re.IGNORECASE)
    prefix = match.group(0) if match else ""
    base = experiment[len(prefix):]
    if base not in SEPARABLE_BENCHMARKS and base not in NON_SEPARABLE_BENCHMARKS:
        return None
    if "rotated" in prefix.lower():
        return "rotated"
    return "separable" if base in SEPARABLE_BENCHMARKS else "non-separable"


def _add_metric_table(doc, df, with_saturation):
    """One row per compared strategy (and saturation): AFI, AUCC Δ% and SD Δ%."""
    cols = ["Compared To"] + (["Saturation"] if with_saturation else []) + ["AFI (%)", "AUCC Δ%", "SD Δ%"]
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for cell, name in zip(t.rows[0].cells, cols):
        cell.text = name
    for _, r in df.iterrows():
        values = [str(r["compare_to"])] + ([str(int(r["saturation"]))] if with_saturation else []) + [
            f"{r['adjusted_fitness_improvement_%']:.2f}", f"{r['aucc_improvement_%']:.2f}", f"{r['stability_delta_SD']:.4f}"]
        for cell, value in zip(t.add_row().cells, values):
            cell.text = value


def _add_group_section(doc, title, intro, rel):
    """Tables of one group of functions: one per number of variables (by saturation) and one for all numbers of variables together."""
    doc.add_heading(title, level=2)
    if intro:
        doc.add_paragraph(intro)
    functions = sorted(rel["experiment"].unique())
    doc.add_paragraph(f"Functions ({len(functions)}): " + ", ".join(functions) + ".")
    for nvars in sorted(int(n) for n in rel["number_of_variables"].dropna().unique()):
        sub = (rel[rel["number_of_variables"] == nvars].groupby(["compare_to", "saturation"])[REPORT_METRICS]
               .mean().reset_index().sort_values(["compare_to", "saturation"]))
        doc.add_heading(f"{nvars} variables", level=3)
        _add_metric_table(doc, sub, with_saturation=True)
    total = rel.groupby("compare_to")[REPORT_METRICS].mean().reset_index().sort_values("compare_to")
    doc.add_heading("All numbers of variables", level=3)
    _add_metric_table(doc, total, with_saturation=False)


def write_word_report(overall_df, rel_std, cust_agg, outpath, wilcoxon_df=None, friedman_result=None):
    try:
        from docx import Document
    except ImportError:
        print("python-docx not installed. Skipping Word report.", file=sys.stderr)
        return

    doc = Document()
    doc.add_heading("GA Strategy Comparison: Diversity Mutation vs Baselines", level=1)
    doc.add_paragraph(
        "AFI (Adjusted Fitness Improvement) accounts for the improvement margin from first-generation average fitness down to the "
        "diversity minimum; positive AFI means Diversity mutation reaches a better minimum. AUCC Δ% compares the areas under the "
        "convergence curves (lower AUCC is better); positive AUCC Δ% means Diversity mutation converges faster. Stability is SD Δ%: "
        "positive SD Δ% indicates a lower standard deviation of the diversity mutation, which means higher fitness stability. "
        "Metrics are averaged over the functions (and saturation values) of each table."
    )

    # Overall
    doc.add_heading("Overall (all functions, all settings)", level=2)
    _add_metric_table(doc, overall_df, with_saturation=False)

    # Standard benchmarks: separable, non-separable and all together
    groups = rel_std["experiment"].map(function_group)
    separable = rel_std[groups == "separable"]
    non_separable = rel_std[groups == "non-separable"]
    if not separable.empty:
        _add_group_section(doc, "Separable Functions", None, separable)
    if not non_separable.empty:
        _add_group_section(doc, "Non-Separable Functions", None, non_separable)
    if not rel_std.empty:
        intro = "All standard benchmark functions together"
        if (groups == "rotated").any():
            intro += ("; rotated functions are not separable any more, so they are counted only here, "
                      "not with the separable or non-separable functions")
        _add_group_section(doc, "Summary: All Standard Benchmark Functions", intro + ".", rel_std)

    # Custom Trigonometric Functions (by saturation only, pooled)
    if not cust_agg.empty:
        doc.add_heading("Custom Trigonometric Functions (pooled by saturation)", level=2)
        _add_metric_table(doc, cust_agg, with_saturation=True)

    # Statistical Significance Testing
    doc.add_heading("Statistical Significance Testing", level=2)
    doc.add_paragraph(
        "Reported mean differences are checked against sampling noise using non-parametric tests, "
        "since per-run minimum fitness distributions are not assumed to be normal. "
        "For each benchmark function at each dimensionality (number of variables), a paired Wilcoxon "
        "signed-rank test compares the per-run minimum fitness of Diversity mutation against each "
        "baseline, matching runs by run index (N runs per configuration; where a function/dimensionality "
        "was run at several saturation values, those are pooled into that dimensionality's test). "
        "Reporting each dimensionality separately shows whether an advantage holds as the search space "
        "grows, rather than being averaged away across dimensionalities. "
        "Across the whole suite, a Friedman test (functions as blocks, "
        "strategies as treatments, one mean score per function) checks whether the compared strategies differ "
        "overall; when significant, a Holm-Bonferroni-corrected pairwise Wilcoxon signed-rank post-hoc "
        "(functions as matched pairs) identifies which baselines differ from Diversity mutation. "
        "All p-values below are Holm-Bonferroni adjusted for multiple comparisons; significance is assessed "
        "at alpha = 0.05. Effect size r is the matched-pairs rank-biserial correlation "
        "(positive => Diversity mutation has the lower/better minimum fitness)."
    )

    doc.add_heading("Wilcoxon Signed-Rank Test per Function and Dimensionality", level=3)
    if wilcoxon_df is None or wilcoxon_df.empty:
        doc.add_paragraph(
            "No per-run raw data (runs_*.csv) was found alongside the input CSV, so the per-function "
            "Wilcoxon signed-rank test could not be computed."
        )
    else:
        t = doc.add_table(rows=1, cols=8)
        hdr = t.rows[0].cells
        hdr[0].text = "Function"; hdr[1].text = "Variables"; hdr[2].text = "Compared To"; hdr[3].text = "N Pairs"
        hdr[4].text = "W Statistic"; hdr[5].text = "p (Holm)"; hdr[6].text = "Effect Size r"; hdr[7].text = "Significant"
        for _, r in wilcoxon_df.iterrows():
            rw = t.add_row().cells
            rw[0].text = str(r["function"])
            rw[1].text = str(int(r["number_of_variables"]))
            rw[2].text = str(r["compare_to"])
            rw[3].text = str(int(r["n_pairs"]))
            rw[4].text = f"{r['statistic']:.2f}" if not math.isnan(r["statistic"]) else "n/a"
            rw[5].text = f"{r['p_value_holm']:.3e}" if not math.isnan(r["p_value_holm"]) else "n/a"
            rw[6].text = f"{r['effect_size_r']:.3f}" if not math.isnan(r["effect_size_r"]) else "n/a"
            rw[7].text = "Yes" if bool(r["significant"]) else "No"

    doc.add_heading("Friedman Test Across the Suite (with Post-Hoc)", level=3)
    if friedman_result is None or math.isnan(friedman_result.get("p_value", float("nan"))):
        doc.add_paragraph("Not enough functions with complete strategy coverage to run the Friedman test.")
    else:
        doc.add_paragraph(
            f"Friedman chi-square = {friedman_result['statistic']:.3f}, df = {friedman_result['df']}, "
            f"N functions = {friedman_result['n_functions']}, k strategies = {friedman_result['k_strategies']}, "
            f"p = {friedman_result['p_value']:.3e} "
            f"({'significant' if friedman_result['significant'] else 'not significant'} at alpha = 0.05)."
        )
        post_hoc = friedman_result["post_hoc"]
        t = doc.add_table(rows=1, cols=6)
        hdr = t.rows[0].cells
        hdr[0].text = "Compared To"; hdr[1].text = "N Functions"; hdr[2].text = "W Statistic"
        hdr[3].text = "p (Holm)"; hdr[4].text = "Effect Size r"; hdr[5].text = "Significant"
        for _, r in post_hoc.iterrows():
            rw = t.add_row().cells
            rw[0].text = str(r["compare_to"])
            rw[1].text = str(int(r["n_functions"]))
            rw[2].text = f"{r['statistic']:.2f}" if not math.isnan(r["statistic"]) else "n/a"
            rw[3].text = f"{r['p_value_holm']:.3e}" if not math.isnan(r["p_value_holm"]) else "n/a"
            rw[4].text = f"{r['effect_size_r']:.3f}" if not math.isnan(r["effect_size_r"]) else "n/a"
            rw[5].text = "Yes" if bool(r["significant"]) else "No"

    doc.save(outpath)

def generate_results(input_path: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(input_path)

    # Pairwise comparisons
    rel_all = compute_pairwise(df)
    if rel_all.empty:
        return

    # Save per-combination
    per_combo_path = os.path.join(outdir, "rel_improvements_per_combination_AFI.csv")
    rel_all.to_csv(per_combo_path, index=False)

    # Overall averages
    overall = (rel_all.groupby("compare_to")[
                   ["adjusted_fitness_improvement_%", "aucc_improvement_%", "rec_improvement_%",
                    "generations_improvement_%", "stability_delta_SD"]
               ].mean().reset_index())
    overall_path = os.path.join(outdir, "rel_improvements_overall_AFI.csv")
    overall.to_csv(overall_path, index=False)

    # Standard vs Custom aggregations
    standard_funcs = [
        "Sphere Function", "Rosenbrock Function", "Ackley Function", "Rastrigin Function",
        "Griewank Function", "Beale Function", "Himmelblau Function", "Booth Function",
        "Styblinski Tang Function", "Schwefel 1 2 Function", "Expanded Schaffer F6 Function",
        "High Conditioned Elliptic Function", "Levy Function"
    ]
    custom_funcs = [
        "Highly Coupled Trigonometric Function",
        "Moderately Coupled Trigonometric Function",
        "Separated Trig Arithmetic Function"
    ]

    # function_transform prefixes the names ("Shifted Sphere Function", "Shifted Rotated Sphere Function"), so the
    # prefix is dropped before a function is classified as standard or custom
    base_names = rel_all["experiment"].str.replace(_TRANSFORM_PREFIX, "", case=False, regex=True)

    rel_std = rel_all[base_names.isin(standard_funcs)]
    std_agg = (rel_std.groupby(["number_of_variables", "saturation", "compare_to"])[
                   ["adjusted_fitness_improvement_%", "aucc_improvement_%", "rec_improvement_%",
                    "generations_improvement_%", "stability_delta_SD"]
               ].mean().reset_index().sort_values(["number_of_variables", "compare_to", "saturation"]))
    std_agg_path = os.path.join(outdir, "rel_improvements_standard_by_dim_sat_AFI.csv")
    std_agg.to_csv(std_agg_path, index=False)

    rel_cust = rel_all[base_names.isin(custom_funcs)]
    cust_agg = (rel_cust.groupby(["saturation", "compare_to"])[
                    ["adjusted_fitness_improvement_%", "aucc_improvement_%", "rec_improvement_%",
                     "generations_improvement_%", "stability_delta_SD"]
                ].mean().reset_index().sort_values(["compare_to", "saturation"]))
    cust_agg_path = os.path.join(outdir, "rel_improvements_custom_by_sat_AFI.csv")
    cust_agg.to_csv(cust_agg_path, index=False)

    # Statistical significance testing
    raw_dir = os.path.dirname(os.path.abspath(input_path))
    run_df = None
    wilcoxon_df = None
    wilcoxon_path = None
    try:
        run_df = load_run_level_minima(raw_dir)
        if not run_df.empty:
            wilcoxon_df = wilcoxon_signed_rank_per_function_dimension(run_df)
            wilcoxon_path = os.path.join(outdir, "significance_wilcoxon_per_function_dim.csv")
            wilcoxon_df.to_csv(wilcoxon_path, index=False)
        else:
            print(f"No runs_*.csv raw data found in {raw_dir}; skipping per-function Wilcoxon test.", file=sys.stderr)
    except Exception as e:
        print("Warning: could not compute per-function Wilcoxon test:", e, file=sys.stderr)

    friedman_result = None
    friedman_posthoc_path = None
    friedman_omnibus_path = None
    try:
        friedman_result = friedman_test_suite(df)
        # Omnibus statistics, machine-readable alongside the post-hoc table.
        friedman_omnibus_path = os.path.join(outdir, "significance_friedman_omnibus.csv")
        pd.DataFrame([{
            "chi_square": friedman_result["statistic"],
            "df": friedman_result.get("df"),
            "n_functions": friedman_result["n_functions"],
            "k_strategies": friedman_result["k_strategies"],
            "p_value": friedman_result["p_value"],
            "significant": friedman_result["significant"],
        }]).to_csv(friedman_omnibus_path, index=False)
        if friedman_result["post_hoc"] is not None and not friedman_result["post_hoc"].empty:
            friedman_posthoc_path = os.path.join(outdir, "significance_friedman_posthoc.csv")
            friedman_result["post_hoc"].to_csv(friedman_posthoc_path, index=False)
    except Exception as e:
        print("Warning: could not compute Friedman test:", e, file=sys.stderr)

    # Reviewer-facing per-run exports (tidy per-run minima, win rates, renamed
    # significance tables). Reuses the frames computed above rather than re-reading
    # the runs_*.csv files, which dominate a session's size.
    exported = {}
    try:
        exported = export_run_level_outputs(
            csv_dir=raw_dir,
            out_dir=outdir,
            run_df=run_df,
            wilcoxon_df=wilcoxon_df,
            friedman_result=friedman_result,
        )
        if not exported:
            print(f"No runs_*.csv raw data found in {raw_dir}; skipping per-run exports.", file=sys.stderr)
    except Exception as e:
        print("Warning: could not write per-run exports:", e, file=sys.stderr)

    # Word report
    # Charts (no seaborn; one chart per figure)
    try:
        base_df = df["experiment"].str.replace(_TRANSFORM_PREFIX, "", case=False, regex=True)
        save_standard_plots(std_agg, outdir, source=df[base_df.isin(standard_funcs)])
        save_custom_plots(cust_agg, outdir, source=df[base_df.isin(custom_funcs)])
    except Exception as e:
        print("Warning: could not generate plots:", e, file=sys.stderr)

    word_path = os.path.join(outdir, REPORT_FILENAME)
    try:
        write_word_report(overall, rel_std, cust_agg, word_path, wilcoxon_df=wilcoxon_df, friedman_result=friedman_result)
    except Exception as e:
        print("Warning: could not write Word report:", e, file=sys.stderr)

    print("Saved:")
    print(" -", per_combo_path)
    print(" -", overall_path)
    print(" -", std_agg_path)
    print(" -", cust_agg_path)
    if wilcoxon_path:
        print(" -", wilcoxon_path)
    if friedman_omnibus_path:
        print(" -", friedman_omnibus_path)
    if friedman_posthoc_path:
        print(" -", friedman_posthoc_path)
    for path in exported.values():
        print(" -", path)
    print(" -", word_path)


def main():
    parser = argparse.ArgumentParser(description="Analyze GA results from CSV with AFI/REC/AUCC.")
    parser.add_argument("--input", default="_final_results_merged.csv", help="Path to GA results CSV.")
    parser.add_argument("--outdir", default=".", help="Output directory for CSVs and DOCX.")
    args = parser.parse_args()

    # Resolve relative paths against the experiments/ directory
    experiments_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(experiments_dir, args.input)
    outdir = args.outdir if os.path.isabs(args.outdir) else os.path.join(experiments_dir, args.outdir)

    generate_results(input_path, outdir)

if __name__ == "__main__":
    main()






