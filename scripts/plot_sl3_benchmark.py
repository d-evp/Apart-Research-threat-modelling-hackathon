"""Render the full SL3 benchmark or a paired sample comparison as a PDF."""

import argparse
import json
import os
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


INK = "#142B37"
MUTED = "#47616E"
PAPER = "#F8FAFA"
LINE = "#D4DFE2"
TEAL = "#078177"
BLUE = "#285D91"
ORANGE = "#BD562E"
METRICS = (("precision", "Precision", TEAL), ("recall", "Recall", ORANGE), ("micro_f1", "Micro-F1", BLUE))


def label(fig, x, y, text, *, size=10, color=INK, weight="normal", align="left"):
    fig.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=align, va="center")


def band(fig, x, y, width, height, color):
    fig.add_artist(Rectangle((x, y), width, height, transform=fig.transFigure, facecolor=color, edgecolor="none"))


def page(section, title, subtitle, run_id):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor=PAPER)
    label(fig, .07, .935, section, size=10, color=TEAL, weight="bold")
    label(fig, .07, .88, title, size=26, weight="bold")
    label(fig, .07, .827, subtitle, size=11, color=MUTED)
    band(fig, .07, .067, .86, .0013, LINE)
    label(fig, .07, .044, f"SL3 control mapping benchmark  •  {run_id}", size=8, color=MUTED)
    return fig


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def decimal(value):
    return "—" if value is None else f"{value:.3f}"


def workload_values(row):
    prefix = "expected_" if "expected_fn" in row else ""
    eliminated = row[prefix + "fn"] + row[prefix + "tn"]
    total = eliminated + row[prefix + "tp"] + row[prefix + "fp"]
    reduction = f"{eliminated / total:.2%}" if total else "—"
    return reduction, f"{eliminated:,.1f}".removesuffix(".0")


def metric_values(row):
    reduction, eliminated = workload_values(row)
    return percent(row["precision"]), percent(row["recall"]), decimal(row["micro_f1"]), f"{reduction} ({eliminated})"


def overview(run_id, model, summary):
    targeted = summary["target_controls"]
    complete = summary["valid_assessments"]
    filtering = summary["filter_agreement"]
    fig = page(
        "FULL DATASET", "Precision, recall and micro-F1",
        f"{model}  •  {targeted} base controls  •  {filtering['taxonomy_labels']} candidate vectors per control", run_id,
    )
    label(fig, .07, .778, f"After the first LLM call   •   {filtering['valid_filters']} of {targeted} controls", size=14, weight="bold")
    headings = [(name, color) for _, name, color in METRICS] + [("Workload reduction", MUTED)]
    reduction, eliminated = workload_values(filtering)
    values = (*metric_values(filtering)[:3], reduction)
    for i, ((name, color), value) in enumerate(zip(headings, values)):
        x = .07 + .22 * i
        band(fig, x, .665, .202, .087, "#EAF1F1")
        label(fig, x + .017, .730, name, color=color, weight="bold")
        label(fig, x + .017, .690, value, size=22, weight="bold")
    label(fig, .915, .690, f"{eliminated} pairs", size=8.5, color=MUTED, align="right")

    label(fig, .07, .632, "After the second LLM call, by score cutoff", size=14, weight="bold")
    label(fig, .07, .605, f"{complete} of {targeted} controls completed both calls  •  {summary['pairs_scored']:,} scored pairs",
          size=9, color=MUTED)
    columns = ((.09, "Minimum score", "left"), (.44, "Precision", "center"),
               (.575, "Recall", "center"), (.71, "Micro-F1", "center"), (.845, "Workload reduction", "center"))
    for x, name, align in columns:
        label(fig, x, .573, name, size=9, color=MUTED, weight="bold", align=align)
    band(fig, .07, .556, .86, .0011, LINE)
    entries = [(str(row["threshold"]), row) for row in summary["threshold_agreement"]]
    entries.append(("Fair-coin guessing (50% per pair)", summary["coin_flip_baseline"]))
    for i, (name, row) in enumerate(entries):
        y = .536 - .034 * i
        if i % 2 == 0:
            band(fig, .07, y - .016, .86, .032, "#EEF3F4")
        for (x, _, align), value in zip(columns, (name, *metric_values(row))):
            label(fig, x, y, value, size=9.5, align=align)

    label(fig, .07, .117, "Workload reduction is eliminated pairs divided by evaluated pairs. Counts are cumulative. Fair-coin values are expected.",
          size=8.8, color=MUTED)
    label(fig, .07, .091, "Cutoff 0 predicts every pair. Cutoff 1 reproduces filtering on complete controls. A dash marks undefined precision.",
          size=8.8, color=MUTED)
    return fig


def axes(fig, rect, title, xlabel, ylabel, *, fixed_y=True):
    ax = fig.add_axes(rect, facecolor="white")
    ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=12, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(labelsize=9, colors=MUTED, length=0, pad=4)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color(LINE)
    ax.grid(axis="y", color=LINE, linewidth=.7)
    ax.set_axisbelow(True)
    if fixed_y:
        ax.set_ylim(0, 1.045)
        ax.set_yticks((0, .25, .5, .75, 1), labels=("0", "0.25", "0.50", "0.75", "1"))
    return ax


def threshold_charts(run_id, summary):
    fig = page(
        "SCORE BEHAVIOR", "What changes as the score cutoff rises",
        "Each point uses one cutoff from 0 to 10. Scores at or above that cutoff count as positive.", run_id,
    )
    x_left, x_right, width, height = .107, .575, .34, .29
    top = .467
    ax = axes(fig, (x_left, top, width, height), "Precision, recall and micro-F1", "Minimum score", "Agreement")
    rows = summary["threshold_agreement"]
    for key, metric, color in METRICS:
        ax.plot([row["threshold"] for row in rows], [row[key] for row in rows], ".-",
                color=color, linewidth=1.8, markersize=6, label=metric)
    ax.set_xticks(range(11))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="center", bbox_to_anchor=(x_left + width / 2, .391), frameon=False, fontsize=8.5)

    ax = axes(fig, (x_right, top, width, height), "Score distribution", "Assigned score", "Share within class", fixed_y=False)
    counts = summary["score_counts"]
    for key, name, offset, color in (
        ("reference_positive", "RAND positive", -.18, TEAL), ("reference_negative", "RAND negative", .18, BLUE),
    ):
        total = sum(counts[key].values())
        heights = [counts[key].get(str(i), 0) / total if total else 0 for i in range(11)]
        ax.bar([i + offset for i in range(11)], heights, width=.35, color=color, label=name)
    ax.set_xticks(range(11))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="center", bbox_to_anchor=(x_right + width / 2, .391), frameon=False, fontsize=8.5)

    label(fig, .07, .327, "Confusion counts against the RAND reference", size=13, weight="bold")
    columns = ((.09, "Predictions", "left"), (.46, "True positive", "center"), (.595, "False positive", "center"),
               (.73, "False negative", "center"), (.86, "True negative", "center"))
    for x, name, align in columns:
        label(fig, x, .281, name, size=9, color=MUTED, weight="bold", align=align)
    counts = summary["filter_agreement"]
    band(fig, .07, .213, .86, .044, "#EEF3F4")
    cells = ("After filtering", *(f"{counts[key]:,}" for key in ("tp", "fp", "fn", "tn")))
    for (x, _, align), value in zip(columns, cells):
        label(fig, x, .235, value, align=align)
    label(fig, .07, .184, f"The first call retained {percent(counts['retention_fraction'])} of all candidate pairs.", size=9, color=MUTED)
    label(fig, .07, .122, "Score zero represents a filtered-out candidate on a complete control.", size=9, color=MUTED)
    label(fig, .07, .097, "Fair-coin metrics use expected confusion counts on the same pairs as the cutoff table.", size=9, color=MUTED)
    return fig


def diagnostics(run_id, summary):
    fig = page(
        "DIAGNOSTICS", "Ranking quality, coverage and cost",
        "Ranking curves use complete controls. API counts and cost cover every attempted control.", run_id,
    )
    counts = summary["threshold_agreement"][0]
    positives = counts["tp"] + counts["fn"]
    negatives = counts["fp"] + counts["tn"]
    descending = list(reversed(summary["threshold_agreement"]))
    roc = axes(fig, (.107, .498, .34, .254), f"ROC  •  AUROC {decimal(summary['discrimination']['auroc'])}", "False-positive rate", "True-positive rate")
    if positives and negatives:
        roc.plot([0, *[row["fp"] / negatives for row in descending]],
                 [0, *[row["tp"] / positives for row in descending]], color=TEAL, linewidth=2.1)
    roc.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1)
    pr = axes(fig, (.575, .498, .34, .254), f"Precision–recall  •  AP {decimal(summary['discrimination']['average_precision'])}", "Recall", "Precision")
    if positives:
        defined = [row for row in descending if row["tp"] + row["fp"]]
        pr.step([0, *[row["tp"] / positives for row in defined]],
                [1, *[row["tp"] / (row["tp"] + row["fp"]) for row in defined]], where="pre", color=TEAL, linewidth=2.1)
        pr.axhline(summary["coin_flip_baseline"]["precision"], linestyle="--", color=MUTED, linewidth=1)
    for ax in (roc, pr):
        ax.set_xlim(0, 1.02)
        ax.set_xticks((0, .25, .5, .75, 1))
    label(fig, .07, .431, "Dashed lines mark the ranking and precision baselines for random guessing.", size=9, color=MUTED)

    x_positions = (.08, .26, .38, .49, .61, .72, .85)
    headings = ("Stage", "Logical calls", "Attempts", "Input tokens", "Output tokens", "API time", "Est. cost")
    for i, (x, text) in enumerate(zip(x_positions, headings)):
        label(fig, x, .364, text, size=9, color=MUTED, weight="bold", align="left" if i == 0 else "center")
    band(fig, .07, .343, .86, .0011, LINE)
    attempts_total = logical_total = 0
    for i, (key, name) in enumerate((("filter", "Filter"), ("score", "Score"))):
        operations = summary["operations"][key]
        logical = operations["logical_calls_started"]
        attempts = operations["provider_attempts_started"]
        attempts_total += attempts
        logical_total += logical
        cost = Decimal(operations["estimated_cost_usd"] or "0")
        duration = operations["attempt_latency_ms_sum"] / 1000
        cells = (name, str(logical), str(attempts), f"{operations['input_tokens']:,}",
                 f"{operations['output_tokens']:,}", f"{duration / 60:.1f} min", f"{cost:.5f} USD")
        for j, (x, cell) in enumerate(zip(x_positions, cells)):
            label(fig, x, .313 - .05 * i, cell, align="left" if j == 0 else "center")
    completed = summary["valid_assessments"]
    targeted = summary["target_controls"]
    estimated_cost = Decimal(summary["estimated_cost_usd"] or "0")
    label(fig, .07, .204, f"{completed} of {targeted} controls completed both stages  •  {attempts_total - logical_total} retries"
          f"  •  {estimated_cost:.5f} USD estimated total", size=11, weight="bold")
    label(fig, .07, .152, "Completeness requires valid output from both stages. API time sums attempt latency across the run.", size=9, color=MUTED)
    label(fig, .07, .124, "Costs use provider-reported tokens and the rate in the frozen run configuration.", size=9, color=MUTED)
    return fig


def comparison_scope(report):
    scope = "FULL DATASET COMPARISON" if report["controls"] == report.get("benchmark_controls") else "PAIRED PILOT"
    return f"{scope}  •  MOCK" if report.get("mode") == "mock" else scope


def comparison_name(model):
    return f"{model['model']} ({model['reasoning_effort'] or 'unspecified'})"


def comparison_table(report, models=None):
    modern = models is not None
    if not modern:
        models = [report["models"][role] for role in ("candidate", "baseline")]
    names = [f"{model['label']}  •  {comparison_name(model)}" if modern else comparison_name(model) for model in models]
    title = "SL3 mapping on paired controls" if modern else "Terra and Luna on the same controls"
    subtitle = (f"{report['controls']} shared target controls  •  Frozen RAND reference annotations" if modern else
                f"{report['controls']} base controls  •  Both models use the same two-call prompts and RAND reference")
    fig = page(comparison_scope(report), title, subtitle, report["run_id"])
    filter_rows = []
    if modern:
        for model in models:
            code = model["label"]
            filter_rows.append((f"{code}  ·  Initial filtering", model["paired_filter_agreement"]))
            if "paired_filter_on_recovery_controls" in model:
                filter_rows.append((f"{code}  ·  Initial (recovery cohort)", model["paired_filter_on_recovery_controls"]))
            if analysis := model.get("paired_recovery_analysis"):
                filter_rows.append((f"{code}  ·  After recovery", analysis["after_recovery"]))
        first = f"Initial filtering: {report['paired_filter_controls']} controls / {report['paired_filter_pairs']:,} pairs"
        if any("paired_recovery_analysis" in model for model in report["models"]):
            first += (f"   •   Recovery cohort: {report['paired_recovery_controls']} controls / "
                      f"{report['paired_recovery_pairs']:,} pairs")
    else:
        first = f"After the first LLM call   •   {report['paired_filter_controls']} paired controls"
        filter_rows = [(name, model["paired_filter_agreement"]) for name, model in zip(names, models, strict=True)]
    label(fig, .07, .783, first, size=12 if modern else 13, weight="bold")
    columns = (.09, .44, .575, .71, .845)
    for i, (x, name) in enumerate(zip(columns, ("Run / stage" if modern else "Model", "Precision", "Recall", "Micro-F1", "Workload reduction"))):
        label(fig, x, .751, name, size=9, color=MUTED, weight="bold", align="left" if i == 0 else "center")
    step = .024 if len(filter_rows) > 2 else .032
    for i, (name, row) in enumerate(filter_rows):
        y = .725 - step * i
        band(fig, .07, y - step * .47, .86, step * .94, "#EEF3F4")
        for j, (x, value) in enumerate(zip(columns, (name, *metric_values(row)))):
            label(fig, x, y, value, size=9.5, align="left" if j == 0 else "center")

    shift = max(0, len(filter_rows) - 2) * .019
    label(fig, .07, .643 - shift, "Final mapping, by score cutoff" if modern else "After the second LLM call, by score cutoff",
          size=13, weight="bold")
    count = report["paired_score_controls"]
    cohort = (f"Paired complete controls ({count})" if modern else
              f"{count} controls completed both stages with both models")
    label(fig, .07, .613 - shift, f"{cohort}  •  {report['paired_score_pairs']:,} pairs", size=9, color=MUTED)
    columns = (.09, .24, .325, .41, .495, .605, .69, .775, .86) if len(models) == 2 else (.09, .44, .575, .71, .845)
    for x, name in zip((.3675, .7325) if len(models) == 2 else (.645,), names):
        label(fig, x, .573 - shift, name, size=9, color=INK, weight="bold", align="center")
    metrics = ("Precision", "Recall", "Micro-F1", "Reduction")
    headers = ("Cutoff", *(metrics * len(models)))
    for i, (x, name) in enumerate(zip(columns, headers)):
        label(fig, x, .547 - shift, name, size=8.7, color=MUTED, weight="bold", align="left" if i == 0 else "center")
    band(fig, .07, .532 - shift, .86, .0011, LINE)
    paired = zip(*(model["paired_cutoff_agreement"] for model in models), strict=True)
    entries = [(str(rows[0]["threshold"]), rows) for rows in paired]
    chance = report["coin_flip_baseline"]
    entries.append(("Fair coin (50%)", (chance,) * len(models)))
    row_step = .032 - shift / len(entries)
    for i, (name, rows) in enumerate(entries):
        y = .514 - shift - row_step * i
        if i % 2 == 0:
            band(fig, .07, y - row_step * .47, .86, row_step * .94, "#EEF3F4")
        values = (name, *(value for row in rows for value in metric_values(row)))
        for j, (x, value) in enumerate(zip(columns, values)):
            label(fig, x, y, value, size=9.5, align="left" if j == 0 else "center")
    label(fig, .07, .111, "Workload reduction is eliminated pairs divided by evaluated pairs. Counts are cumulative. Fair-coin values are expected.",
          size=8.8, color=MUTED)
    label(fig, .07, .087, "Cutoff 0 predicts every pair. Cutoff 1 reproduces filtering on complete controls. A dash marks undefined precision.",
          size=8.8, color=MUTED)
    return fig


def comparison_positive_counts(report, models=None):
    modern = models is not None
    if not modern:
        models = [report["models"][role] for role in ("candidate", "baseline")]
    recovery = modern and any("paired_recovery_analysis" in model for model in report["models"])
    scope = (f"{report['paired_filter_controls']} controls / {report['paired_filter_pairs']:,} pairs for initial filtering  •  "
             f"{report['paired_score_controls']} / {report['paired_score_pairs']:,} at cutoffs" if modern else
             f"{report['paired_filter_controls']} paired controls after filtering  •  "
             f"{report['paired_score_controls']} paired complete controls at each cutoff")
    fig = page(comparison_scope(report), "True positives and false positives",
               scope, report["run_id"])
    columns = (.088, .255, .323, .429, .502) if modern else (.088, .23, .32, .412, .502)
    centers = ((columns[1] + columns[2]) / 2, (columns[3] + columns[4]) / 2)
    for x, model in zip(centers, models):
        label(fig, x, .755, model["label"] if modern else model["model"], size=9.5, weight="bold", align="center")
    for i, (x, name) in enumerate(zip(columns, ("Stage / cutoff", *(("TP", "FP") * len(models))))):
        label(fig, x, .723, name, size=9, color=MUTED, weight="bold", align="left" if i == 0 else "center")
    band(fig, .07, .706, .474, .0011, LINE)
    entries = [("Initial filtering" if modern else "First pass", [model["paired_filter_agreement"] for model in models])]
    if recovery:
        entries.extend((
            ("Initial (matched)", [model["paired_filter_on_recovery_controls"] for model in models]),
            ("After recovery", [model.get("paired_recovery_analysis", {}).get("after_recovery") for model in models]),
        ))
    cutoff_rows = zip(*(model["paired_cutoff_agreement"] for model in models), strict=True)
    entries.extend((str(rows[0]["threshold"]), rows) for rows in cutoff_rows)
    step = .031 if recovery else .0365
    for i, (name, rows) in enumerate(entries):
        y = .687 - step * i
        intermediate = i < (3 if recovery else 1)
        if intermediate or i % 2 == 1:
            band(fig, .07, y - step * .45, .474, step * .9, "#E4F1ED" if intermediate else "#EEF3F4")
        values = (name, *(f"{row[key]:,}" if row is not None else "—" for row in rows for key in ("tp", "fp")))
        for j, (x, value) in enumerate(zip(columns, values)):
            label(fig, x, y, value, size=9.5, align="left" if j == 0 else "center")

    compared = report["models"] if modern else models
    count_rows = [row for model in compared for row in model["paired_cutoff_agreement"]]
    if recovery:
        count_rows.extend(model["paired_filter_agreement"] for model in compared)
        count_rows.extend(model["paired_recovery_analysis"]["after_recovery"] for model in compared
                          if "paired_recovery_analysis" in model)
    largest_count = max(max(row["tp"], row["fp"]) for row in count_rows)
    for i, model in enumerate(models):
        y, height = ((.365, .338) if len(models) == 1 else ((.537, .276)[i], .181))
        title = f"{model['label']}  •  {comparison_name(model)}" if modern else comparison_name(model)
        xlabel = "Stage / minimum score" if recovery else "Minimum score"
        ax = axes(fig, (.611, y, .304, height), title, xlabel if i == len(models) - 1 else "", "Pairs", fixed_y=False)
        labels = [str(row["threshold"]) for row in model["paired_cutoff_agreement"]]
        rows = list(model["paired_cutoff_agreement"])
        if recovery:
            labels[:0] = ["I", "I*", "R"]
            rows[:0] = [model["paired_filter_agreement"], model["paired_filter_on_recovery_controls"],
                        model.get("paired_recovery_analysis", {}).get("after_recovery")]
        for field, offset, color, name in (("tp", -.19, TEAL, "True positives"),
                                            ("fp", .19, ORANGE, "False positives")):
            ax.bar([index + offset for index, row in enumerate(rows) if row is not None],
                   [row[field] for row in rows if row is not None],
                   width=.36, color=color, label=name)
        ax.set_ylim(0, max(1, largest_count * 1.08))
        ax.set_xlim(-.5, len(rows) - .5)
        ax.set_xticks(range(len(rows)), labels=labels)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="center", bbox_to_anchor=(.763, .188), frameon=False, fontsize=8.5)
    label(fig, .07, .197, "True positives (TP) match a mapping listed by RAND.", size=9, color=MUTED)
    label(fig, .07, .170, "False positives (FP) are predictions absent from the RAND reference.", size=9, color=MUTED)
    label(fig, .07, .143, "Counts are control–vector pairs.", size=9, color=MUTED)
    if recovery:
        label(fig, .07, .115, "I = initial filtering   •   I* = initial, matched   •   R = after recovery", size=8.5, color=MUTED)
        label(fig, .07, .09, f"Matched recovery cohort: {report['paired_recovery_controls']} controls / "
              f"{report['paired_recovery_pairs']:,} pairs", size=8.5, color=MUTED)
    return fig


def comparison_curves(report, selected=None):
    modern = selected is not None
    title = "Performance across score cutoffs" if modern else "How the two models compare across cutoffs"
    fig = page(comparison_scope(report), title,
               "The comparison uses identical controls and RAND labels at each cutoff.", report["run_id"])
    models = ([(model, color) for model, color in zip(selected, (TEAL, BLUE, ORANGE, MUTED))] if modern else
              [(report["models"][role], color) for role, color in (("candidate", TEAL), ("baseline", BLUE))])
    y = .448
    for x, (key, title, _) in zip((.104, .404, .704), METRICS):
        ax = axes(fig, (x, y, .228, .301), title, "Minimum score", "")
        for index, (model, color) in enumerate(models):
            rows = model["paired_cutoff_agreement"]
            name = f"{model['label']}  •  {comparison_name(model)}, {model['architecture']}" if modern else comparison_name(model)
            style = (".-", "o--", "s:", "^-.")[index] if modern and len(report["models"]) > 2 else ".-"
            ax.plot([row["threshold"] for row in rows], [row[key] for row in rows], style, color=color, linewidth=1.8,
                    markerfacecolor="none" if style != ".-" else color, markersize=5 if style == ".-" else 4, label=name)
        chance = report["coin_flip_baseline"][key]
        if chance is not None:
            ax.axhline(chance, linestyle="--", linewidth=1, color=MUTED, label="Fair coin")
        ax.set_xticks(range(11))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2 if modern else 3, loc="center", bbox_to_anchor=(.51, .372), frameon=False, fontsize=8.5 if modern else 9)

    label(fig, .07, .306, "Ranking quality, completion and API usage", size=13, weight="bold")
    columns = (.09, .43, .55, .67, .79, .9)
    headers = ("Model", "AUROC", "Avg. precision", "Complete", "Attempts", "Est. cost")
    for i, (x, name) in enumerate(zip(columns, headers)):
        label(fig, x, .265, name, size=8.7, color=MUTED, weight="bold", align="left" if i == 0 else "center")
    for i, (model, _) in enumerate(models):
        step = .031 if modern else .044
        y = .229 - step * i
        band(fig, .07, y - step * .45, .86, step * .9, "#EEF3F4")
        summary = model["summary"] if modern else model
        name = f"{model['label']}  •  {comparison_name(model)}" if modern else model["model"]
        cell_values = (name, decimal(model["paired_discrimination"]["auroc"]),
                       decimal(model["paired_discrimination"]["average_precision"]),
                       f"{summary['valid_assessments']} / {report['controls']}",
                       str(sum(stage["provider_attempts_started"] for stage in summary["operations"].values())),
                       f"{Decimal(summary['estimated_cost_usd'] or '0'):.5f} USD")
        for j, (x, value) in enumerate(zip(columns, cell_values)):
            label(fig, x, y, value, size=9.5, align="left" if j == 0 else "center")
    label(fig, .07, .096 if modern else .119,
          "Ranking metrics use paired complete controls. Completion and API usage cover the shared target controls." if modern else
          "Ranking metrics use paired complete controls. Completion and API usage cover the full sample.",
          size=8.8, color=MUTED)
    return fig


def recovery_page(report, models):
    controls = report["paired_recovery_controls"]
    pairs = report["paired_recovery_pairs"]
    fig = page("RECOVERY ANALYSIS", "What the recovery stage reinstated",
               f"{controls} matched controls  •  {pairs:,} control–vector pairs against the RAND reference", report["run_id"])
    columns = (.09, .31, .445, .577, .72, .815, .91)
    headings = ("Run", "Reinstated", "RAND positive", "RAND negative", "Initial FNs\nrecovered", "Δ precision", "Δ recall")
    for index, (x, title) in enumerate(zip(columns, headings)):
        label(fig, x, .744, title, size=8.7, color=MUTED, weight="bold", align="center" if index else "left")
    band(fig, .07, .724, .86, .0011, LINE)
    for index, model in enumerate(models):
        analysis = model["paired_recovery_analysis"]
        y = .693 - .047 * index
        band(fig, .07, y - .018, .86, .038, "#EEF3F4")
        changes = ["—" if analysis[key] is None else f"{100 * analysis[key]:+.1f} pp"
                   for key in ("change_in_precision", "change_in_recall")]
        cells = (model["label"], f"{analysis['reinstated']:,}", f"{analysis['reinstated_reference_positive']:,}",
                 f"{analysis['reinstated_reference_negative']:,}", percent(analysis["fraction_initial_false_negatives_recovered"]), *changes)
        for column, (x, value) in enumerate(zip(columns, cells)):
            label(fig, x, y, value, size=9.5, align="center" if column else "left")

    label(fig, .07, .475, "Additional API usage for recovery", size=13, weight="bold")
    label(fig, .07, .444, f"Usage covers all {report['controls']} shared target controls, including retries and failed calls with usage.",
          size=9, color=MUTED)
    columns = (.09, .31, .445, .577, .73, .9)
    headings = ("Run", "API attempts", "Input tokens", "Output tokens", "Summed API time", "Est. cost")
    for index, (x, title) in enumerate(zip(columns, headings)):
        label(fig, x, .396, title, size=8.7, color=MUTED, weight="bold", align="center" if index else "left")
    band(fig, .07, .377, .86, .0011, LINE)
    for index, model in enumerate(models):
        usage = model["summary"]["operations"]["recover"]
        y = .348 - .047 * index
        band(fig, .07, y - .018, .86, .038, "#EEF3F4")
        cells = (model["label"], f"{usage['provider_attempts_started']:,}", f"{usage['input_tokens']:,}",
                 f"{usage['output_tokens']:,}", f"{usage['attempt_latency_ms_sum'] / 1000:,.2f} s",
                 f"{Decimal(usage['estimated_cost_usd'] or '0'):.5f} USD")
        for column, (x, value) in enumerate(zip(columns, cells)):
            label(fig, x, y, value, size=9.5, align="center" if column else "left")
    label(fig, .07, .111, "RAND annotations are the reference for agreement. Changes in precision and recall are in percentage points.",
          size=8.8, color=MUTED)
    return fig


def run_id_page(report, entries):
    fig = page("RUN IDENTIFIERS", "Saved runs in this comparison",
               f"{report['mode'].title()} runs  •  Multiple IDs under one condition identify disjoint cohorts", report["run_id"])
    columns = (.09, .19, .37, .49, .62)
    for x, title in zip(columns, ("Condition", "Model", "Reasoning", "Architecture", "Source run ID")):
        label(fig, x, .758, title, size=8.7, color=MUTED, weight="bold")
    band(fig, .07, .737, .86, .0011, LINE)
    for index, (model, run_id) in enumerate(entries):
        y = .715 - .033 * index
        if index % 2 == 0:
            band(fig, .07, y - .015, .86, .03, "#EEF3F4")
        values = (model["label"], model["model"], model["reasoning_effort"] or "unspecified", model["architecture"], run_id)
        for x, value in zip(columns, values):
            label(fig, x, y, value, size=8.8)
    return fig


def comparison_pages(report):
    models = [{**model, "label": f"Run {index}"} for index, model in enumerate(report["models"], start=1)]
    for index in range(0, len(models), 2):
        selected = models[index:index + 2]
        yield comparison_table(report, selected)
        yield comparison_positive_counts(report, selected)
        if index == 0:
            # Keep the overview, counts and curves as the first three pages.
            yield comparison_curves(report, models[:4])
    for index in range(4, len(models), 4):
        yield comparison_curves(report, models[index:index + 4])
    recovery = [model for model in models if "paired_recovery_analysis" in model]
    for index in range(0, len(recovery), 4):
        yield recovery_page(report, recovery[index:index + 4])
    entries = [(model, run_id) for model in models for run_id in model["source_run_ids"]]
    for index in range(0, len(entries), 18):
        yield run_id_page(report, entries[index:index + 18])


def render_pdf(report, output):
    if output.exists():
        raise FileExistsError(f"choose a new PDF path because {output} already exists")
    run_id = report["run_id"]
    if report["phase"] == "full":
        summary = report["summary"]
        model = report["model_requested"] if report["mode"] == "live" else f"{report['model_requested']} (mock)"
        figures = (overview(run_id, model, summary), threshold_charts(run_id, summary), diagnostics(run_id, summary))
    elif report["phase"] == "sample-comparison":
        figures = (comparison_table(report), comparison_positive_counts(report), comparison_curves(report))
    elif report["phase"] == "run-comparison":
        figures = comparison_pages(report)
    else:
        raise ValueError("run full-dataset or comparison evaluation before rendering the PDF")
    with NamedTemporaryFile(dir=output.parent, suffix=".pdf") as temporary:
        with PdfPages(temporary, metadata={"Title": "SL3 control mapping benchmark", "Subject": f"Run {run_id}"}) as pdf:
            for fig in figures:
                pdf.savefig(fig)
                plt.close(fig)
        temporary.flush()
        os.link(temporary.name, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="full-dataset or comparison evaluation JSON")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        render_pdf(json.loads(args.report.read_bytes()), args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
