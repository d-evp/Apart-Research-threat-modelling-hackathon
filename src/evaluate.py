import json
import random
from collections import Counter
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from fractions import Fraction
from pathlib import Path
from statistics import quantiles

from pydantic import ValidationError

from .baseline import assessment_events, check_logged_inputs, load_public_inputs
from .pipeline import (
    EXPERIMENT, SPLITS, THRESHOLD_RULE, StageRun, calibration_fingerprint, experiment_inputs, outcome_fingerprint,
    read_threshold, recovery_handoff, restore_stages, retained_ids, score_rows, stage_statuses, three_stage_statuses,
)
from .run_log import read_events, run_path
from .schemas import Assessment, PublicBenchmark, check_assessment, json_hash, write_json


def ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score(pairs: list[tuple[set[str], set[str]]], universe: set[str]) -> dict:
    """Score valid (reference, prediction) sets against one fixed label universe."""
    tp = fp = fn = tn = 0
    jaccards = []
    for truth, predicted in pairs:
        union = truth | predicted
        if union - universe:
            raise ValueError("unknown label in scored pairs")
        both = len(truth & predicted)
        tp += both
        fp += len(predicted - truth)
        fn += len(truth - predicted)
        tn += len(universe - union)
        jaccards.append(both / len(union) if union else 1.0)

    label_f1 = []
    for label in sorted(universe):
        label_tp = sum(label in truth and label in predicted for truth, predicted in pairs)
        support = sum((label in truth) + (label in predicted) for truth, predicted in pairs)
        if support:
            label_f1.append(2 * label_tp / support)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "micro_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "macro_f1": sum(label_f1) / len(label_f1) if label_f1 else None,
        "macro_labels_defined": len(label_f1), "taxonomy_labels": len(universe),
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else None,
    }


def filtering_agreement(pairs: list[tuple[set[str], set[str]]], universe: set[str]) -> dict:
    metrics = score(pairs, universe)
    total = len(pairs) * len(universe)
    eliminated = metrics["fn"] + metrics["tn"]
    return {**metrics, "controls": len(pairs), "pairs": total, "workload_reduction_count": eliminated,
            "workload_reduction": ratio(eliminated, total)}


def recovery_analysis(initial: list[tuple[set[str], set[str]]], final: list[tuple[set[str], set[str]]],
                      universe: set[str]) -> dict:
    before, after = (filtering_agreement(rows, universe) for rows in (initial, final))
    recovered = after["tp"] - before["tp"]
    reference_negative = after["fp"] - before["fp"]
    return {
        "initial": before, "after_recovery": after,
        "reinstated": recovered + reference_negative,
        "reinstated_reference_positive": recovered, "reinstated_reference_negative": reference_negative,
        "fraction_initial_false_negatives_recovered": ratio(recovered, before["fn"]),
        **{f"change_in_{key}": after[key] - before[key] if before[key] is not None and after[key] is not None else None
           for key in ("precision", "recall")},
    }


def aggregate(
    targets: list[str], started: set[str], finished: dict[str, dict], references: dict[str, list[str]],
    benchmark: PublicBenchmark,
) -> dict:
    controls = {control.example_id: control for control in benchmark.controls}
    universe = {candidate.id for candidate in benchmark.context.candidates}
    statuses: Counter = Counter()
    pairs = []
    responses = []
    for example_id in targets:
        reference = references.get(example_id)
        if reference is None or (set(reference) - universe) or len(set(reference)) != len(reference):
            raise ValueError(f"missing or invalid development reference for {example_id}")
        row = finished.get(example_id)
        if row is None:
            statuses["interrupted" if example_id in started else "missing"] += 1
            continue
        responses.append(row)
        if row["status"] != "ok":
            statuses[row["status"]] += 1
            continue
        try:
            assessment = Assessment.model_validate(row["assessment"])
        except ValidationError:
            statuses["invalid_assessment_record"] += 1
            continue
        if check_assessment(assessment, controls[example_id], universe):
            statuses["invalid_assessment_record"] += 1
            continue
        statuses["ok"] += 1
        pairs.append((set(reference), {item.label_id for item in assessment.relationships}))

    usage = [row["usage"] for row in responses if row.get("usage") is not None]
    costs = [Decimal(row["estimated_cost_usd"]) for row in responses if row.get("estimated_cost_usd") is not None]
    return {
        "target_controls": len(targets), "started_controls": len(set(targets) & started),
        "valid_assessments": len(pairs), "coverage": ratio(len(pairs), len(targets)),
        "statuses": dict(statuses), "provider_attempts": sum(row["attempt_count"] for row in responses),
        "models_returned": sorted({row["returned_model"] for row in responses if row.get("returned_model")}),
        "inference_latency_ms_sum": round(sum(row["latency_ms"] for row in responses), 3),
        "responses_with_usage": len(usage), "input_tokens": sum(row["prompt_tokens"] for row in usage),
        "output_tokens": sum(row["completion_tokens"] for row in usage),
        "estimated_cost_usd": str(sum(costs)) if costs else None,
        "agreement": score(pairs, universe),
    }


def evaluate(root: Path, data_dir: Path, run_id: str, limit: int) -> dict:
    path = run_path(root, run_id)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    provenance = meta.get("provenance") or {}
    if provenance.get("experiment") == EXPERIMENT:
        result = evaluate_two_call(path, data_dir, meta, limit)
        return save_report(root, path, limit, result)
    if provenance.get("experiment") != "sl3-direct-smoke":
        raise ValueError("evaluation requires an SL3 smoke run")

    benchmark, split = load_public_inputs(data_dir)
    context = benchmark.context.model_dump(mode="json")
    context_sha = json_hash(context)
    split_sha = json_hash(split)
    smoke = split["smoke"]
    if (provenance["smoke_example_ids"] != smoke or provenance["split_sha256"] != split_sha
        or provenance["public_benchmark_sha256"] != json_hash(benchmark.model_dump(mode="json"))
        or provenance["context_sha256"] != context_sha):
        raise ValueError("run provenance does not match the frozen benchmark and split")
    events = read_events(path)
    started, finished = assessment_events(events, smoke)
    controls = {control.example_id: control for control in benchmark.controls}
    check_logged_inputs(events, controls, context, context_sha)

    reference = load_development_references(data_dir, split)
    result = {
        "run_id": run_id, "mode": meta["mode"], "model_requested": meta["model"],
        "config_sha256": meta["config_sha256"], "prompt_version": meta["prompt_version"],
        "context_sha256": context_sha, "appendix_sha256": provenance["appendix_sha256"],
        "mapping_sha256": reference["mapping_sha256"], "development_reference_sha256": json_hash(reference),
        **aggregate(smoke[:limit], started, finished, reference["labels"], benchmark),
    }
    return save_report(root, path, limit, result)


def load_development_references(data_dir: Path, split: dict) -> dict:
    return load_references(data_dir, split, "development")


def load_references(data_dir: Path, split: dict, part: str) -> dict:
    source_manifest = json.loads((data_dir / "manifests" / "sources.json").read_text(encoding="utf-8"))
    label_manifest = json.loads((data_dir / "labels" / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((data_dir / "labels" / f"{part}.json").read_text(encoding="utf-8"))
    if (reference["split_sha256"] != json_hash(split)
        or reference["mapping_sha256"] != source_manifest["sources"]["SL3_mappings.xlsx"]["sha256"]
        or json_hash(reference) != label_manifest[part]
        or set(reference["labels"]) != set(split[part])):
        raise ValueError(f"reference provenance does not match the frozen {part} split and workbook")
    return reference


def save_report(root: Path, path: Path, limit: int | str, result: dict) -> dict:
    report_path = path / f"metrics-{limit}-{json_hash(result)[:12]}.json"
    write_json(report_path, result)
    return {**result, "report": str(report_path.relative_to(root))}


def threshold_agreement(
    complete: list[tuple[set[str], dict[str, int]]], universe: set[str], *, include_zero: bool = False,
) -> list[dict]:
    thresholds = []
    for threshold in range(0 if include_zero else 1, 11):
        pairs = [(truth, {label for label, value in scores.items() if value >= threshold}) for truth, scores in complete]
        control_f1 = [ratio(2 * len(truth & predicted), len(truth) + len(predicted)) for truth, predicted in pairs]
        defined_f1 = [value for value in control_f1 if value is not None]
        exact = sum(truth == predicted for truth, predicted in pairs)
        thresholds.append({
            "threshold": threshold, **score(pairs, universe),
            "macro_control_f1": ratio(sum(defined_f1), len(defined_f1)),
            "macro_controls_defined": len(defined_f1),
            "exact_sets": exact, "exact_set_agreement": ratio(exact, len(pairs)),
        })
    return thresholds


def discrimination(thresholds: list[dict]) -> dict:
    counts = thresholds[0]
    positives = counts["tp"] + counts["fn"]
    negatives = counts["tn"] + counts["fp"]
    if not positives:
        return {"auroc": None, "average_precision": None}
    previous_tpr = previous_fpr = auroc = average_precision = 0.0
    # Descend through the distinct scores, with threshold zero including all candidates.
    curve = list(reversed(thresholds))
    if thresholds[0]["threshold"] != 0:
        curve.append({"tp": positives, "fp": negatives})
    for counts in curve:
        tp, fp = counts["tp"], counts["fp"]
        tpr = tp / positives
        average_precision += (tpr - previous_tpr) * (ratio(tp, tp + fp) or 0.0)
        if negatives:
            fpr = fp / negatives
            auroc += (fpr - previous_fpr) * (tpr + previous_tpr) / 2
            previous_fpr = fpr
        previous_tpr = tpr
    return {"auroc": auroc if negatives else None, "average_precision": average_precision}


def evaluate_two_call(path: Path, data_dir: Path, meta: dict, limit: int) -> dict:
    benchmark, split, inputs, provenance = experiment_inputs(data_dir)
    if meta["provenance"] != provenance:
        raise ValueError("run provenance does not match the frozen prompts, benchmark and split")
    stages = restore_stages(read_events(path), inputs)
    reference = load_development_references(data_dir, split)
    return {
        **evaluation_provenance(meta, provenance),
        "mapping_sha256": reference["mapping_sha256"], "development_reference_sha256": json_hash(reference),
        **aggregate_two_call(meta["run_id"], benchmark, split["smoke"][:limit], inputs, stages, reference["labels"]),
    }


def evaluation_provenance(meta: dict, provenance: dict) -> dict:
    return {
        "run_id": meta["run_id"], "mode": meta["mode"], "model_requested": meta["model"],
        "config_sha256": meta["config_sha256"], "prompt_version": meta["prompt_version"],
        "context_sha256": provenance["context_sha256"], "appendix_sha256": provenance["appendix_sha256"],
    }


def aggregate_two_call(
    run_id: str, benchmark: PublicBenchmark, targets: list[str], inputs: dict[str, dict],
    stages: dict[tuple[str, str], StageRun], references: dict[str, list[str]], *, interval_at: int | None = None,
    include_zero: bool = False, three_stage: bool = False,
) -> dict:
    universe = {candidate.id for candidate in benchmark.context.candidates}
    filter_pairs = []
    recovery_initial, recovery_final = [], []
    complete = []
    statuses = {"filter": Counter(), "score": Counter()}
    if three_stage:
        statuses = {"filter": Counter(), "recover": Counter(), "score": Counter()}
    score_counts = {"reference_positive": Counter(), "reference_negative": Counter()}
    for example_id in targets:
        labels = references[example_id]
        truth = set(labels)
        if truth - universe or len(truth) != len(labels):
            raise ValueError(f"invalid reference for {example_id}")
        filter_run, score_run = stages.get((example_id, "filter")), stages.get((example_id, "score"))
        recovery_run = stages.get((example_id, "recover"))
        if three_stage:
            current_statuses = three_stage_statuses(filter_run, recovery_run, score_run)
            final = recovery_handoff(inputs[example_id], filter_run, recovery_run)["final_retained_ids"]
            if final is not None:
                recovery_initial.append((truth, set(map(str, retained_ids(filter_run)))))
                recovery_final.append((truth, set(map(str, final))))
        else:
            filter_status, score_status = stage_statuses(filter_run, score_run)
            current_statuses = {"filter": filter_status, "score": score_status}
        for stage, status in current_statuses.items():
            statuses[stage][status] += 1
        if current_statuses["filter"] == "ok":
            filter_pairs.append((truth, set(map(str, retained_ids(filter_run)))))
        if current_statuses["score"] in ("ok", "skipped"):
            rows = score_rows(run_id, inputs[example_id], filter_run, score_run,
                              three_stage=three_stage, recovery_run=recovery_run)
            scores = {str(row["vector_id"]): row["score"] for row in rows}
            complete.append((truth, scores))
            for label, value in scores.items():
                score_counts["reference_positive" if label in truth else "reference_negative"][str(value)] += 1

    operations = {}
    for stage in statuses:
        selected = [stages[(key, stage)] for key in targets
                    if (key, stage) in stages and stages[(key, stage)].status != "skipped"]
        attempts = [attempt for state in selected for attempt in state.attempts]
        usage = [attempt["usage"] for attempt in attempts if attempt["usage"] is not None]
        costs = [Decimal(attempt["estimated_cost_usd"]) for attempt in attempts if attempt["estimated_cost_usd"] is not None]
        operations[stage] = {
            "statuses": dict(statuses[stage]), "logical_calls_started": len(selected),
            "provider_attempts_started": sum(state.attempt_count for state in selected),
            "attempt_statuses": dict(Counter(attempt["status"] for attempt in attempts)),
            "attempt_latency_ms_sum": round(sum(attempt["latency_ms"] or 0 for attempt in attempts), 3),
            "attempts_with_usage": len(usage), "input_tokens": sum(item["prompt_tokens"] for item in usage),
            "output_tokens": sum(item["completion_tokens"] for item in usage),
            "models_returned": sorted({attempt["returned_model"] for attempt in attempts if attempt["returned_model"]}),
            "estimated_cost_usd": str(sum(costs)) if costs else None,
        }
        if three_stage:
            operations[stage]["generation_latency_ms_sum"] = round(
                sum(state.result.latency_ms for state in selected if state.result is not None), 3,
            )

    filter_metrics = score(filter_pairs, universe)
    thresholds = threshold_agreement(complete, universe, include_zero=include_zero)
    counts = thresholds[0]
    pairs_scored = len(complete) * len(universe)
    costs = [Decimal(stage["estimated_cost_usd"]) for stage in operations.values()
             if stage["estimated_cost_usd"] is not None]
    summary = {
        "target_controls": len(targets), "valid_assessments": len(complete),
        "coverage": ratio(len(complete), len(targets)), "operations": operations,
        "estimated_cost_usd": str(sum(costs)) if costs else None,
        "filter_agreement": {**filter_metrics, "valid_filters": len(filter_pairs), "retention_fraction": ratio(
            filter_metrics["tp"] + filter_metrics["fp"], len(filter_pairs) * len(universe),
        )},
        "pairs_scored": pairs_scored, "reference_prevalence": ratio(counts["tp"] + counts["fn"], pairs_scored),
        "threshold_agreement": thresholds, "discrimination": discrimination(thresholds), "score_counts": score_counts,
        "completion_and_exact_set_rate": {
            str(item["threshold"]): ratio(item["exact_sets"], len(targets)) for item in thresholds
        },
    }
    if interval_at is not None:
        summary["bootstrap_95_percent"] = bootstrap_comparison(complete, interval_at)
    if three_stage:
        summary["recovery_analysis"] = recovery_analysis(recovery_initial, recovery_final, universe)
    return summary


def coin_flip_baseline(positives: int, negatives: int) -> dict:
    """Pooled metrics from expected confusion counts with independent fair-coin predictions."""
    tp = fn = positives / 2
    fp = tn = negatives / 2
    return {
        "positive_guess_probability": 0.5, "expected_tp": tp, "expected_fp": fp, "expected_fn": fn, "expected_tn": tn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "micro_f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def choose_threshold(thresholds: list[dict]) -> int:
    defined = [row for row in thresholds if row["micro_f1"] is not None]
    if not defined:
        raise ValueError("validation micro-F1 is undefined at every cutoff")
    best = max(defined, key=lambda row: (Fraction(2 * row["tp"], 2 * row["tp"] + row["fp"] + row["fn"]),
                                         -row["threshold"]))
    return best["threshold"]


def bootstrap_comparison(complete: list[tuple[set[str], dict[str, int]]], threshold: int) -> dict:
    seed, draws = 2026, 2000
    rng = random.Random(seed)
    per_control = []
    for truth, scores in complete:
        predicted = {label for label, value in scores.items() if value >= threshold}
        per_control.append((len(truth & predicted), len(predicted - truth), len(truth - predicted), len(scores) - len(truth)))
    observed: dict[str, list[float]] = {
        name: [] for name in ("precision", "recall", "micro_f1", "micro_f1_difference_vs_coin_flip")
    }
    for _ in range(draws if per_control else 0):
        tp, fp, fn, negatives = map(sum, zip(*rng.choices(per_control, k=len(per_control))))
        f1 = ratio(2 * tp, 2 * tp + fp + fn)
        chance_f1 = coin_flip_baseline(tp + fn, negatives)["micro_f1"]
        values = (ratio(tp, tp + fp), ratio(tp, tp + fn), f1,
                  f1 - chance_f1 if f1 is not None and chance_f1 is not None else None)
        for field, value in zip(observed, values):
            if value is not None:
                observed[field].append(value)
    intervals = {}
    for field, values in observed.items():
        cuts = quantiles(values, n=40, method="inclusive") if len(values) > 1 else None
        intervals[field] = {"bounds": [cuts[0], cuts[-1]] if cuts else None, "defined_draws": len(values)}
    return {"seed": seed, "resamples": draws if per_control else 0, "resampling_unit": "control", **intervals}


def attach_comparison(summary: dict, threshold: int) -> dict:
    selected = next(row for row in summary["threshold_agreement"] if row["threshold"] == threshold)
    chance = coin_flip_baseline(selected["tp"] + selected["fn"], selected["fp"] + selected["tn"])
    return {**summary, "at_frozen_threshold": selected, "coin_flip_baseline": chance}


def evaluate_benchmark(root: Path, data_dir: Path, run_id: str, phase: str) -> dict:
    path = run_path(root, run_id)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    benchmark, split, inputs, provenance = experiment_inputs(data_dir, full=True)
    if meta.get("provenance") != provenance:
        raise ValueError("run provenance does not match the full benchmark, prompts and split")

    with (path / ".writer.lock").open("a", encoding="utf-8") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("inference is still writing this run") from None
        stages = restore_stages(read_events(path), inputs)
        if phase == "calibration":
            fingerprint = calibration_fingerprint(split, stages)
            parts = {}
            for part in ("development", "validation"):
                reference = load_references(data_dir, split, part)
                parts[part] = {
                    "reference_sha256": json_hash(reference),
                    **aggregate_two_call(run_id, benchmark, split[part], inputs, stages, reference["labels"]),
                }
            threshold = choose_threshold(parts["validation"]["threshold_agreement"])
            frozen = {
                "run_id": run_id, "config_sha256": meta["config_sha256"], "split_sha256": provenance["split_sha256"],
                "context_sha256": provenance["context_sha256"], "threshold_rule": THRESHOLD_RULE,
                "calibration_sha256": fingerprint, "validation_reference_sha256": parts["validation"]["reference_sha256"],
                "threshold": threshold,
            }
            write_json(path / "threshold.json", frozen)
        elif phase == "test":
            frozen = read_threshold(path, run_id, meta["config_sha256"], provenance, split, stages)
            outcome_fingerprint(split["test"], stages)
            reference = load_references(data_dir, split, "test")
            threshold = frozen["threshold"]
            parts = {"test": {
                "reference_sha256": json_hash(reference),
                **aggregate_two_call(run_id, benchmark, split["test"], inputs, stages, reference["labels"], interval_at=threshold),
            }}
        elif phase == "full":
            targets = list(inputs)
            outcome_fingerprint(targets, stages)
            sources = {part: load_references(data_dir, split, part) for part in SPLITS}
            references = {key: labels for source in sources.values() for key, labels in source["labels"].items()}
            summary = aggregate_two_call(run_id, benchmark, targets, inputs, stages, references, include_zero=True)
            counts = summary["threshold_agreement"][0]
            summary["coin_flip_baseline"] = coin_flip_baseline(counts["tp"] + counts["fn"], counts["fp"] + counts["tn"])
            result = {
                **evaluation_provenance(meta, provenance), "phase": phase,
                "reference_sha256": {part: json_hash(source) for part, source in sources.items()},
                "summary": summary,
            }
            return save_report(root, path, phase, result)
        else:
            raise ValueError("choose calibration, test, or full for benchmark evaluation")
        result = {
            **evaluation_provenance(meta, provenance), "phase": phase, "threshold": frozen,
            "splits": {part: attach_comparison(summary, threshold) for part, summary in parts.items()},
        }
        return save_report(root, path, phase, result)
