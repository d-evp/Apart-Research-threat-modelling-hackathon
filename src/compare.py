import json
import random
from datetime import UTC, datetime
from fcntl import LOCK_NB, LOCK_SH, flock
from itertools import combinations
from pathlib import Path
from statistics import quantiles
from uuid import uuid4

from .evaluate import (
    aggregate_two_call, coin_flip_baseline, discrimination, filtering_agreement, load_references, ratio,
    recovery_analysis, save_report, score, threshold_agreement,
)
from .pipeline import (
    BENCHMARK_EXPERIMENT, EXPERIMENT, PROMPT_VERSION, SAMPLE_EXPERIMENT, SPLITS, THREE_STAGE_EXPERIMENT,
    THREE_STAGE_PROMPT_VERSION, StageRun, experiment_inputs, outcome_fingerprint, recovery_handoff, restore_stages,
    retained_ids, sample_provenance, score_rows, three_stage_provenance,
)
from .run_log import read_events, run_path
from .schemas import json_hash


def snapshot(path: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((path / "metadata.json").read_bytes())
    lock_path = path / ".writer.lock"
    if not lock_path.exists():
        events = read_events(path)
        if not lock_path.exists():
            return meta, events
    with lock_path.open("r", encoding="utf-8") as lock:
        try:
            flock(lock, LOCK_SH | LOCK_NB)
        except BlockingIOError:
            raise ValueError("inference is still writing this run") from None
        return meta, read_events(path)


def load_sample_runs(
    root: Path, run_ids: list[str], provenance: dict, inputs: dict, references: dict,
    compare_meta: dict,
) -> tuple[dict, list[str], dict[tuple[str, str], StageRun]]:
    provider = None
    targets = []
    stages = {}
    reference_sha256 = json_hash(references)
    flexible_fields = {"model", "reasoning_effort", "input_usd_per_million", "output_usd_per_million"}
    comparable_options = {k: v for k, v in compare_meta["config"]["provider"].items() if k not in flexible_fields}
    for run_id in run_ids:
        meta, events = snapshot(run_path(root, run_id))
        selection = (meta.get("provenance") or {}).get("selection")
        if (not selection or meta["provenance"] != sample_provenance(provenance, selection, inputs)
            or selection.get("reference_labels_sha256", reference_sha256) != reference_sha256
            or meta["mode"] != compare_meta["mode"] or meta["prompt_version"] != compare_meta["prompt_version"]):
            raise ValueError("sample controls, references, prompts or execution mode differ from the benchmark")
        batch_provider = meta["config"]["provider"]
        if {k: v for k, v in batch_provider.items() if k not in flexible_fields} != comparable_options:
            raise ValueError("sample request settings differ from the comparison benchmark")
        if provider is not None and provider != batch_provider:
            raise ValueError("aggregate cohorts must use identical provider settings")
        provider = batch_provider
        cohort = selection["example_ids"]
        if set(targets) & set(cohort):
            raise ValueError("aggregate cohorts must contain disjoint controls")
        batch = restore_stages(events, {key: inputs[key] for key in cohort})
        outcome_fingerprint(cohort, batch)
        stages.update(batch)
        targets.extend(cohort)
    return provider, targets, stages


def score_pairs(run_id: str, targets: list[str], inputs: dict, stages: dict, references: dict,
                *, three_stage: bool = False) -> list[tuple]:
    pairs = []
    for key in targets:
        rows = score_rows(run_id, inputs[key], stages[(key, "filter")], stages[(key, "score")],
                          three_stage=three_stage, recovery_run=stages.get((key, "recover")))
        pairs.append((set(references[key]), {str(row["vector_id"]): row["score"] for row in rows}))
    return pairs


def paired_f1_interval(candidate: list[tuple], baseline: list[tuple], threshold: int) -> dict:
    seed, draws = 2026, 2000
    rng = random.Random(seed)
    counts = []
    for (truth, left), (_, right) in zip(candidate, baseline, strict=True):
        comparisons = []
        for scores in (left, right):
            predicted = {label for label, value in scores.items() if value >= threshold}
            comparisons.extend((2 * len(truth & predicted), len(truth) + len(predicted)))
        counts.append(tuple(comparisons))
    deltas = []
    for _ in range(draws if counts else 0):
        left_num, left_den, right_num, right_den = map(sum, zip(*rng.choices(counts, k=len(counts))))
        left, right = ratio(left_num, left_den), ratio(right_num, right_den)
        if left is not None and right is not None:
            deltas.append(left - right)
    cuts = quantiles(deltas, n=40, method="inclusive") if len(deltas) > 1 else None
    return {"bounds": [cuts[0], cuts[-1]] if cuts else None, "resamples": draws if counts else 0,
            "defined_draws": len(deltas), "seed": seed, "resampling_unit": "control"}


def evaluate_samples(root: Path, data_dir: Path, run_ids: list[str], compare_run_id: str) -> dict:
    baseline_path = run_path(root, compare_run_id)
    baseline_meta, baseline_events = snapshot(baseline_path)
    benchmark, split, inputs, provenance = experiment_inputs(data_dir, full=True)
    if baseline_meta.get("provenance") != provenance:
        raise ValueError("comparison requires the corresponding full benchmark run")
    baseline_stages = restore_stages(baseline_events, inputs)
    outcome_fingerprint(list(inputs), baseline_stages)
    references = {key: labels for part in SPLITS for key, labels in load_references(data_dir, split, part)["labels"].items()}
    provider, targets, candidate_stages = load_sample_runs(root, run_ids, provenance, inputs, references, baseline_meta)

    universe = {item.id for item in benchmark.context.candidates}
    filter_targets = [key for key in targets if all(
        retained_ids(stages.get((key, "filter"))) is not None for stages in (candidate_stages, baseline_stages)
    )]
    paired_targets = [key for key in targets if all(
        (state := stages.get((key, "score"))) is not None and state.status == "ok"
        for stages in (candidate_stages, baseline_stages)
    )]
    summaries = {}
    model_pairs = {}
    for role, ids, model_options, stages in (
        ("candidate", run_ids, provider, candidate_stages),
        ("baseline", [compare_run_id], baseline_meta["config"]["provider"], baseline_stages),
    ):
        full = aggregate_two_call(ids[0], benchmark, targets, inputs, stages, references)
        filter_pairs = [(set(references[key]), {str(i) for i in retained_ids(stages[(key, "filter")])}) for key in filter_targets]
        paired = score_pairs(ids[0], paired_targets, inputs, stages, references)
        model_pairs[role] = paired
        cutoffs = threshold_agreement(paired, universe, include_zero=True)
        summaries[role] = {
            "source_run_ids": ids, "model": model_options["model"], "reasoning_effort": model_options["reasoning_effort"],
            "provider_config_sha256": json_hash(model_options), "valid_assessments": full["valid_assessments"],
            "valid_filters": full["filter_agreement"]["valid_filters"], "estimated_cost_usd": full["estimated_cost_usd"],
            "operations": full["operations"], "paired_filter_agreement": score(filter_pairs, universe),
            "paired_cutoff_agreement": cutoffs, "paired_discrimination": discrimination(cutoffs),
        }
    counts = summaries["candidate"]["paired_cutoff_agreement"][0]
    result = {
        "phase": "sample-comparison", "run_id": run_ids[0],
        "mode": baseline_meta["mode"], "controls": len(targets), "benchmark_controls": len(inputs), "example_ids": targets,
        "public_benchmark_sha256": provenance["public_benchmark_sha256"], "context_sha256": provenance["context_sha256"],
        "stage_prompt_sha256": provenance["stage_prompt_sha256"], "reference_labels_sha256": json_hash(references),
        "paired_filter_controls": len(filter_targets), "paired_score_controls": len(paired_targets),
        "paired_score_pairs": len(paired_targets) * len(universe), "models": summaries,
        "coin_flip_baseline": coin_flip_baseline(counts["tp"] + counts["fn"], counts["fp"] + counts["tn"]),
        "candidate_minus_baseline_micro_f1_bootstrap_95_percent_by_cutoff": {
            str(cutoff): paired_f1_interval(model_pairs["candidate"], model_pairs["baseline"], cutoff)
            for cutoff in range(11)
        },
    }
    return save_report(root, run_path(root, run_ids[0]), "sample-comparison", result)


def load_comparison_condition(root: Path, run_ids: list[str], inputs: dict, provenance: dict,
                              reference_sha256: str) -> tuple[dict, dict, list[str], bool]:
    condition = None
    targets, stages = [], {}
    for run_id in run_ids:
        old_path, new_path = run_path(root, run_id), run_path(root, run_id, three_stage=True)
        three_stage = new_path.is_dir()
        if three_stage and old_path.is_dir():
            raise ValueError(f"ambiguous run ID {run_id}")
        meta, events = snapshot(new_path if three_stage else old_path)
        source = meta.get("provenance") or {}
        experiment = source.get("experiment")
        expected_prompt = THREE_STAGE_PROMPT_VERSION if three_stage else PROMPT_VERSION
        if three_stage and experiment == THREE_STAGE_EXPERIMENT:
            cohort = source["target_example_ids"]
            expected = three_stage_provenance(provenance, cohort)
        elif not three_stage and experiment == SAMPLE_EXPERIMENT:
            selection = source["selection"]
            if selection.get("reference_labels_sha256", reference_sha256) != reference_sha256:
                raise ValueError(f"reference labels differ for run {run_id}")
            cohort = selection["example_ids"]
            expected = sample_provenance(provenance, selection, inputs)
        elif not three_stage and experiment == BENCHMARK_EXPERIMENT:
            cohort, expected = list(inputs), provenance
        elif not three_stage and experiment == EXPERIMENT:
            smoke = provenance["smoke_example_ids"]
            attempted = {event["example_id"] for event in events if event["event"] == "stage_started"}
            cohort = [key for key in smoke if key in attempted] or smoke[:1]
            expected = {key: value for key, value in provenance.items() if key != "threshold_rule"}
            expected["experiment"] = EXPERIMENT
        else:
            raise ValueError(f"run {run_id} is not an SL3 two-stage or three-stage condition")
        if (meta["run_id"] != run_id or source != expected or meta["prompt_version"] != expected_prompt
            or not cohort or len(cohort) != len(set(cohort)) or set(cohort) - inputs.keys()):
            raise ValueError(f"run {run_id} differs from the frozen inputs, split or prompts")
        provider = meta["config"]["provider"]
        identity = {
            "model": provider["model"], "reasoning_effort": provider.get("reasoning_effort"),
            "architecture": "three-stage" if three_stage else "two-stage", "mode": meta["mode"],
            "prompt_version": meta["prompt_version"], "stage_prompt_sha256": source["stage_prompt_sha256"],
            "provider_config_sha256": json_hash(provider),
        }
        if condition is not None and condition != identity:
            raise ValueError("cohorts within a condition must have identical architecture, prompts and provider settings")
        if set(targets).intersection(cohort):
            raise ValueError("cohorts within a condition must contain disjoint controls")
        condition = identity
        stages.update(restore_stages(events, {key: inputs[key] for key in cohort}, three_stage=three_stage))
        targets.extend(cohort)
    return {**condition, "source_run_ids": run_ids}, stages, targets, three_stage


def compare_runs(root: Path, data_dir: Path, conditions: list[list[str]]) -> dict:
    if not conditions or any(not condition for condition in conditions):
        raise ValueError("select at least one run per condition")
    run_ids = [run_id for condition in conditions for run_id in condition]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("select each saved run only once")
    benchmark, split, inputs, provenance = experiment_inputs(data_dir, full=True)
    references = {key: labels for part in SPLITS for key, labels in load_references(data_dir, split, part)["labels"].items()}
    reference_sha256 = json_hash(references)
    batches = [load_comparison_condition(root, ids, inputs, provenance, reference_sha256) for ids in conditions]
    modes = {model["mode"] for model, _, _, _ in batches}
    if len(modes) != 1:
        raise ValueError("compare saved runs with the same execution mode")
    common = set.intersection(*(set(targets) for _, _, targets, _ in batches))
    if not common:
        raise ValueError("selected runs have no common target controls")
    targets = [key for key in batches[0][2] if key in common]
    universe = {item.id for item in benchmark.context.candidates}
    initial = [{key: retained_ids(stages.get((key, "filter"))) for key in targets} for _, stages, _, _ in batches]
    final = [
        {key: recovery_handoff(inputs[key], stages.get((key, "filter")), stages.get((key, "recover")))["final_retained_ids"]
         for key in targets} if three_stage else first
        for (_, stages, _, three_stage), first in zip(batches, initial, strict=True)
    ]
    filter_targets = [key for key in targets if all(stage[key] is not None for stage in initial)]
    has_recovery = any(three_stage for _, _, _, three_stage in batches)
    recovery_targets = [key for key in filter_targets if all(stage[key] is not None for stage in final)] if has_recovery else []
    score_targets = [key for key in targets if all(
        (state := stages.get((key, "score"))) is not None and state.status in ("ok", "skipped")
        for _, stages, _, _ in batches
    )]

    def filter_pairs(keys: list[str], decisions: dict) -> list[tuple[set[str], set[str]]]:
        return [(set(references[key]), set(map(str, decisions[key]))) for key in keys]

    models, pair_sets = [], []
    for (identity, stages, _, three_stage), first, last in zip(batches, initial, final, strict=True):
        run_id = identity["source_run_ids"][0]
        summary = aggregate_two_call(run_id, benchmark, targets, inputs, stages, references,
                                     include_zero=True, three_stage=three_stage)
        paired = score_pairs(run_id, score_targets, inputs, stages, references, three_stage=three_stage)
        cutoffs = threshold_agreement(paired, universe, include_zero=True)
        model = {
            **identity, "summary": summary,
            "paired_filter_agreement": filtering_agreement(filter_pairs(filter_targets, first), universe),
            "paired_cutoff_agreement": cutoffs, "paired_discrimination": discrimination(cutoffs),
        }
        if has_recovery:
            model["paired_filter_on_recovery_controls"] = filtering_agreement(filter_pairs(recovery_targets, first), universe)
        if three_stage:
            model["paired_recovery_analysis"] = recovery_analysis(
                filter_pairs(recovery_targets, first), filter_pairs(recovery_targets, last), universe,
            )
        models.append(model)
        pair_sets.append(paired)
    counts = models[0]["paired_cutoff_agreement"][0]
    comparison_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    result = {
        "phase": "run-comparison", "run_id": comparison_id, "mode": modes.pop(),
        "controls": len(targets), "benchmark_controls": len(inputs), "example_ids": targets,
        "public_benchmark_sha256": provenance["public_benchmark_sha256"],
        "context_sha256": provenance["context_sha256"], "reference_labels_sha256": reference_sha256,
        "paired_filter_controls": len(filter_targets), "paired_filter_pairs": len(filter_targets) * len(universe),
        "paired_recovery_controls": len(recovery_targets), "paired_recovery_pairs": len(recovery_targets) * len(universe),
        "paired_score_controls": len(score_targets), "paired_score_pairs": len(score_targets) * len(universe),
        "paired_filter_example_ids": filter_targets, "paired_recovery_example_ids": recovery_targets,
        "paired_score_example_ids": score_targets, "models": models,
        "coin_flip_baseline": coin_flip_baseline(counts["tp"] + counts["fn"], counts["fp"] + counts["tn"]),
        "paired_micro_f1_bootstrap_95_percent_by_cutoff": [
            {"left_run_id": models[left]["source_run_ids"][0], "right_run_id": models[right]["source_run_ids"][0],
             "left_minus_right": {str(cutoff): paired_f1_interval(pair_sets[left], pair_sets[right], cutoff)
                                  for cutoff in range(11)}}
            for left, right in combinations(range(len(models)), 2)
        ],
    }
    return save_report(root, root / "runs" / "comparisons" / comparison_id, "run-comparison", result)
