import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx

from .baseline import load_public_inputs
from .config import RunConfig
from .prompts import FILTER_PROMPT, RECOVERY_PROMPT, SCORE_PROMPT, THREE_STAGE_SCORE_PROMPT
from .provider import Message, OpenAICompatibleProvider, Response, build_payload
from .run_log import THREE_STAGE_COST_CAP_USD, RunLog, read_events, run_path
from .schemas import Control, FilterResult, PublicBenchmark, RecoveryResult, ScoreResult, canonical_json, json_hash, write_json
from .sl5 import load_sl5_inputs


EXPERIMENT = "sl3-two-call-smoke"
BENCHMARK_EXPERIMENT = "sl3-two-call-benchmark"
SAMPLE_EXPERIMENT = "sl3-two-call-sample"
PROMPT_VERSION = "sl3-two-call-v1"
THREE_STAGE_EXPERIMENT = "sl3-three-stage"
THREE_STAGE_PROMPT_VERSION = "sl3-three-stage-v1"
SL5_PROMPT_VERSION = "sl5-three-stage-v1"
THREE_STAGE_PROMPT_VERSIONS = {"filter": PROMPT_VERSION, "recover": THREE_STAGE_PROMPT_VERSION,
                               "score": THREE_STAGE_PROMPT_VERSION}
SPLITS = ("development", "validation", "test")
THRESHOLD_RULE = "maximize validation micro-F1, choosing the lowest cutoff on ties"
STAGES = {
    "filter": (FILTER_PROMPT, FilterResult),
    "score": (SCORE_PROMPT, ScoreResult),
}
THREE_STAGES = {
    "filter": STAGES["filter"],
    "recover": (RECOVERY_PROMPT, RecoveryResult),
    "score": (THREE_STAGE_SCORE_PROMPT, ScoreResult),
}
SecurityLevel = Literal["sl3", "sl5"]


def common_input(control: Control, benchmark: PublicBenchmark, *, level: SecurityLevel = "sl3") -> dict:
    return {
        "example_id": control.example_id,
        "control": {
            "control_id": control.control_id, "family": control.family, "name": control.title,
            "nist_description": control.passages.get("nist_description"),
            "nist_discussion": control.passages.get("nist_discussion"),
            f"{level}_enhanced_text": control.passages.get(f"{level}_text"),
        },
        "attack_vectors": [
            {"id": int(item.id), "name": item.name, "category": item.category, "description": item.definition}
            for item in benchmark.context.candidates
        ],
        "context_version": json_hash(benchmark.context.model_dump(mode="json")),
    }


def level_prompt(instructions: str, level: SecurityLevel) -> str:
    return instructions.replace("supplied SL3 control", "supplied SL5 control") if level == "sl5" else instructions


def stage_prompt_versions(level: SecurityLevel) -> dict[str, str]:
    return dict.fromkeys(THREE_STAGES, SL5_PROMPT_VERSION) if level == "sl5" else THREE_STAGE_PROMPT_VERSIONS


def messages_for(stage: str, common: dict, subset: list[int] | None = None, *,
                 three_stage: bool = False, level: SecurityLevel = "sl3") -> list[Message]:
    instructions, _ = (THREE_STAGES if three_stage else STAGES)[stage]
    if stage != "filter":
        if subset is None:
            raise ValueError(f"{stage} requires a validated filter handoff")
        field = "discarded_ids" if stage == "recover" else "retained_ids"
        common = {**common, field: subset}
    return [{"role": "system", "content": level_prompt(instructions, level)},
            {"role": "user", "content": canonical_json(common)}]


def output_error(stage: str, output: dict, common: dict, subset: list[int] | None) -> str | None:
    if stage != "recover" and output["example_id"] != common["example_id"]:
        return "example_id_mismatch"
    if stage in ("filter", "recover"):
        ids = output["retained_ids" if stage == "filter" else "reinstated_attack_vector_ids"]
        expected = {item["id"] for item in common["attack_vectors"]}
        if set(ids) - expected:
            return "unknown_candidate_id"
        if stage == "recover" and set(ids) - set(subset):
            return "candidate_not_initially_discarded"
    else:
        ids = [item["id"] for item in output["assessments"]]
        if set(ids) != set(subset):
            return "retained_set_mismatch"
        if any(not item["justification"].strip() for item in output["assessments"]):
            return "empty_justification"
    if len(ids) != len(set(ids)):
        return "duplicate_candidate_id"
    return None


def experiment_inputs(data_dir: Path, *, full: bool = False) -> tuple[PublicBenchmark, dict, dict[str, dict], dict]:
    benchmark, split = load_public_inputs(data_dir)
    controls = {control.example_id: control for control in benchmark.controls}
    smoke = split["smoke"]
    if len(controls) != len(benchmark.controls) or not set(smoke) <= controls.keys():
        raise ValueError("duplicate or missing benchmark control IDs")
    ids = [candidate.id for candidate in benchmark.context.candidates]
    if len(ids) != 31 or set(ids) != {str(i) for i in range(1, 32)}:
        raise ValueError("expected the 31 fixed RAND candidate IDs")
    targets = smoke
    if full:
        targets = [example_id for part in SPLITS for example_id in split[part]]
        if any(not split[part] for part in SPLITS) or len(targets) != len(controls) or set(targets) != controls.keys():
            raise ValueError("the frozen splits must cover all base controls exactly once")
    inputs = {example_id: common_input(controls[example_id], benchmark) for example_id in targets}
    provenance = {
        "experiment": EXPERIMENT,
        "controls_sha256": benchmark.controls_sha256, "taxonomy_sha256": benchmark.taxonomy_sha256,
        "appendix_sha256": benchmark.context.appendix_sha256,
        "context_sha256": json_hash(benchmark.context.model_dump(mode="json")),
        "context_version": benchmark.context.version,
        "public_benchmark_sha256": json_hash(benchmark.model_dump(mode="json")),
        "split_sha256": json_hash(split), "smoke_example_ids": smoke,
        "stage_prompt_sha256": {
            stage: json_hash({"instructions": instructions, "schema": schema.model_json_schema()})
            for stage, (instructions, schema) in STAGES.items()
        },
    }
    if full:
        provenance.update(experiment=BENCHMARK_EXPERIMENT, threshold_rule=THRESHOLD_RULE)
    return benchmark, split, inputs, provenance


def three_stage_provenance(provenance: dict, targets: list[str], *, level: SecurityLevel = "sl3") -> dict:
    return {
        **{key: value for key, value in provenance.items() if key != "threshold_rule"},
        "experiment": "sl5-three-stage" if level == "sl5" else THREE_STAGE_EXPERIMENT, "architecture": "three-stage",
        "target_example_ids": targets, "stage_prompt_versions": stage_prompt_versions(level),
        "stage_prompt_sha256": {
            stage: json_hash({"instructions": level_prompt(instructions, level), "schema": schema.model_json_schema()})
            for stage, (instructions, schema) in THREE_STAGES.items()
        },
    }


@dataclass
class StageRun:
    generation_id: str | None
    attempt_count: int = 0
    attempts: list[dict] = field(default_factory=list)
    result: Response | None = None
    skip_reason: str | None = None

    @property
    def status(self) -> str:
        if self.skip_reason is not None:
            return "skipped"
        return self.result.status if self.result is not None else "interrupted"


def retained_ids(filter_run: StageRun | None) -> list[int] | None:
    if filter_run is not None and filter_run.status == "ok":
        return filter_run.result.parsed_output["retained_ids"]
    return None


def recovery_handoff(common: dict, filter_run: StageRun | None, recovery_run: StageRun | None) -> dict:
    universe = [item["id"] for item in common["attack_vectors"]]
    initial = retained_ids(filter_run)
    initial_set = set(initial or ())
    discarded = [item for item in universe if item not in initial_set] if initial is not None else None
    reinstated = final = final_discarded = None
    if initial is not None and recovery_run is not None:
        if recovery_run.status == "skipped":
            reinstated = []
        elif recovery_run.status == "ok":
            reinstated = recovery_run.result.parsed_output["reinstated_attack_vector_ids"]
        if reinstated is not None:
            merged = initial_set | set(reinstated)
            final = [item for item in universe if item in merged]
            final_discarded = [item for item in universe if item not in merged]
    return {
        "initial_retained_ids": initial, "initial_discarded_ids": discarded,
        "reinstated_attack_vector_ids": reinstated,
        "final_retained_ids": final, "final_discarded_ids": final_discarded,
    }


SKIP_REASONS = {"recover": "no_initially_discarded_ids", "score": "no_final_retained_ids"}


def stage_subset(stage: str, common: dict, stages: dict[tuple[str, str], StageRun],
                 *, three_stage: bool) -> list[int] | None:
    if stage == "filter":
        return None
    example_id = common["example_id"]
    initial = stages.get((example_id, "filter"))
    if not three_stage:
        return retained_ids(initial)
    handoff = recovery_handoff(common, initial, stages.get((example_id, "recover")))
    return handoff["initial_discarded_ids" if stage == "recover" else "final_retained_ids"]


def restore_stages(events: list[dict], inputs: dict[str, dict], *, three_stage: bool = False,
                   level: SecurityLevel = "sl3") -> dict[tuple[str, str], StageRun]:
    specs = THREE_STAGES if three_stage else STAGES
    versions = stage_prompt_versions(level)
    stages: dict[tuple[str, str], StageRun] = {}
    by_generation: dict[str, tuple[str, str]] = {}
    for event in events:
        kind = event["event"]
        if kind in ("stage_started", "stage_skipped"):
            example_id, stage = key = (event["example_id"], event["stage"])
            if key in stages or example_id not in inputs or stage not in specs:
                raise ValueError("unexpected or repeated stage start")
            if three_stage and event.get("prompt_version") != versions[stage]:
                raise ValueError("logged stage prompt version differs from the frozen stage")
            common = inputs[example_id]
            subset = stage_subset(stage, common, stages, three_stage=three_stage)
            if kind == "stage_skipped":
                if not three_stage or stage not in SKIP_REASONS or subset != [] or event["reason"] != SKIP_REASONS[stage]:
                    raise ValueError("invalid stage skip in the run log")
                stages[key] = StageRun(None, skip_reason=event["reason"])
                continue
            generation_id = event["generation_id"]
            if generation_id in by_generation or (three_stage and stage != "filter" and not subset):
                raise ValueError("unexpected or repeated stage start")
            messages = messages_for(stage, common, subset, three_stage=three_stage, level=level)
            if json_hash(messages) != event["message_sha256"]:
                raise ValueError("logged stage input differs from the frozen input and handoff")
            stages[key] = StageRun(generation_id)
            by_generation[generation_id] = key
        elif kind in ("attempt_started", "attempt_finished", "generation_finished"):
            example_id, stage = key = by_generation[event["generation_id"]]
            state = stages[key]
            if state.result is not None:
                raise ValueError("unexpected event after generation finished")
            if kind == "attempt_started" and state.attempt_count == len(state.attempts):
                state.attempt_count += 1
            elif kind == "attempt_finished" and event["attempt"] == state.attempt_count == len(state.attempts) + 1:
                if three_stage and event["status"] == "ok":
                    parsed = specs[stage][1].model_validate(event["parsed_output"]).model_dump(mode="json")
                    common = inputs[example_id]
                    subset = stage_subset(stage, common, stages, three_stage=True)
                    if output_error(stage, parsed, common, subset):
                        raise ValueError("invalid successful attempt in the run log")
                state.attempts.append(event)
            elif kind == "generation_finished" and event["attempt_count"] == state.attempt_count == len(state.attempts):
                result = Response.model_validate(event)
                if result.status == "ok":
                    parsed = specs[stage][1].model_validate(result.parsed_output).model_dump(mode="json")
                    common = inputs[example_id]
                    subset = stage_subset(stage, common, stages, three_stage=three_stage)
                    if output_error(stage, parsed, common, subset):
                        raise ValueError("invalid successful stage result in the run log")
                state.result = result
            else:
                raise ValueError("invalid attempt sequence in the stage log")
    return stages


def mock_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    supplied = json.loads(payload["messages"][-1]["content"])
    output = {"example_id": supplied["example_id"]}
    if "retained_ids" in supplied:
        output["assessments"] = [
            {"id": candidate_id, "score": 1, "justification": "Synthetic response for the stage handoff test."}
            for candidate_id in supplied["retained_ids"]
        ]
    elif "discarded_ids" in supplied:
        output = {"reinstated_attack_vector_ids": supplied["discarded_ids"][:1]}
    else:
        output["retained_ids"] = [supplied["attack_vectors"][0]["id"]]
    return httpx.Response(200, json={
        "model": "sl5-three-stage-mock" if supplied["example_id"].startswith("SL5-") else "sl3-two-call-mock",
        "choices": [{"message": {"content": json.dumps(output)}, "finish_reason": "stop"}],
    })


def run_stage(run: RunLog, provider: OpenAICompatibleProvider, stage: str, common: dict,
              current: StageRun | None, subset: list[int] | None = None, *, three_stage: bool = False,
              level: SecurityLevel = "sl3") -> StageRun:
    if current is not None and (current.result is not None or current.skip_reason or (current.attempt_count and not three_stage)):
        return current
    messages = messages_for(stage, common, subset, three_stage=three_stage, level=level)
    if current is None:
        current = StageRun(uuid4().hex)
        details = {"prompt_version": stage_prompt_versions(level)[stage]} if three_stage else {}
        run.record("stage_started", stage=stage, example_id=common["example_id"],
                   generation_id=current.generation_id, message_sha256=json_hash(messages), **details)
    _, schema = (THREE_STAGES if three_stage else STAGES)[stage]
    previous_attempt = None
    if current.attempt_count:
        if current.attempt_count > len(current.attempts):
            # A reservation without a response has unknown usage. It consumes one attempt.
            event = {
                "generation_id": current.generation_id, "attempt": current.attempt_count,
                "status": "interrupted", "error_code": "response_missing_after_interruption",
                "http_status": None, "request_id": None, "latency_ms": None, "returned_model": None,
                "usage": None, "estimated_cost_usd": None, "raw_output": None, "parsed_output": None,
            }
            run.record("attempt_finished", **event)
            current.attempts.append(event)
        previous_attempt = Response.model_validate({
            **current.attempts[-1], "requested_model": run.config.provider.model,
            "attempt_count": current.attempt_count,
            "latency_ms": sum(event["latency_ms"] or 0 for event in current.attempts),
        })
    current.result = provider.generate(
        messages, schema, run.config, generation_id=current.generation_id,
        validate_output=lambda output: output_error(stage, output, common, subset), previous_attempt=previous_attempt,
    )
    return current


def stage_statuses(filter_run: StageRun | None, score_run: StageRun | None) -> tuple[str, str]:
    filter_status = filter_run.status if filter_run is not None else "missing"
    if score_run is not None:
        return filter_status, score_run.status
    return filter_status, "dependency_failed" if filter_run and filter_run.result and filter_status != "ok" else "missing"


def three_stage_statuses(filter_run: StageRun | None, recovery_run: StageRun | None,
                         score_run: StageRun | None) -> dict[str, str]:
    filter_status, recovery_status = stage_statuses(filter_run, recovery_run)
    _, score_status = stage_statuses(recovery_run, score_run)
    if recovery_status == "dependency_failed":
        score_status = "dependency_failed"
    return {"filter": filter_status, "recover": recovery_status, "score": score_status}


def score_rows(run_id: str, common: dict, filter_run: StageRun | None, score_run: StageRun | None,
               *, three_stage: bool = False, recovery_run: StageRun | None = None) -> list[dict]:
    if three_stage:
        retained = recovery_handoff(common, filter_run, recovery_run)["final_retained_ids"]
        statuses = three_stage_statuses(filter_run, recovery_run, score_run)
    else:
        retained = retained_ids(filter_run)
        filter_status, score_status = stage_statuses(filter_run, score_run)
        statuses = {"filter": filter_status, "score": score_status}
    assessed = {}
    if statuses["score"] == "ok":
        assessed = {item["id"]: item for item in score_run.result.parsed_output["assessments"]}
    complete = statuses["score"] in ("ok", "skipped")
    rows = []
    for item in common["attack_vectors"]:
        vector_id = item["id"]
        relevance = assessed.get(vector_id, {})
        rows.append({
            "run_id": run_id, "control_id": common["control"]["control_id"], "vector_id": vector_id,
            "example_id": common["example_id"], "retained": None if retained is None else vector_id in retained,
            **{f"{stage}_status": status for stage, status in statuses.items()},
            "score": relevance.get("score", 0) if complete else None,
            "justification": relevance.get("justification"),
        })
    return rows


def calibration_fingerprint(split: dict, stages: dict[tuple[str, str], StageRun]) -> str:
    return outcome_fingerprint(split["development"] + split["validation"], stages)


def outcome_fingerprint(targets: list[str], stages: dict[tuple[str, str], StageRun]) -> str:
    outcomes = []
    for example_id in targets:
        filter_run, score_run = stages.get((example_id, "filter")), stages.get((example_id, "score"))
        required = (filter_run, score_run) if retained_ids(filter_run) is not None else (filter_run,)
        if any(state is None or (state.result is None and not state.attempt_count) for state in required):
            raise ValueError("finish the requested inference phase before evaluating it")
        outcomes.append([
            example_id,
            *[(state.generation_id, state.attempt_count,
               state.result.model_dump(mode="json") if state.result else None) if state else None
              for state in (filter_run, score_run)],
        ])
    return json_hash(outcomes)


def read_threshold(path: Path, run_id: str, config_sha256: str, provenance: dict,
                   split: dict, stages: dict[tuple[str, str], StageRun]) -> dict:
    frozen = json.loads((path / "threshold.json").read_text(encoding="utf-8"))
    if (
        frozen["run_id"] != run_id or frozen["config_sha256"] != config_sha256
        or frozen["split_sha256"] != provenance["split_sha256"]
        or frozen["context_sha256"] != provenance["context_sha256"]
        or frozen["threshold_rule"] != THRESHOLD_RULE
        or frozen["calibration_sha256"] != calibration_fingerprint(split, stages)
        or type(frozen["threshold"]) is not int or not 1 <= frozen["threshold"] <= 10
    ):
        raise ValueError("the frozen validation threshold does not match this run")
    return frozen


def check_benchmark_budget(config: RunConfig, inputs: dict[str, dict], *, three_stage: bool = False,
                           level: SecurityLevel = "sl3") -> None:
    specs = THREE_STAGES if three_stage else STAGES
    maximum_attempts = len(inputs) * len(specs) * (config.provider.max_retries + 1)
    if config.max_requests < maximum_attempts or (
        not three_stage and config.max_reserved_cost_usd < maximum_attempts * config.provider.reservation_usd
    ):
        raise ValueError("the benchmark budget must cover all controls and configured retries")
    for common in inputs.values():
        all_ids = [item["id"] for item in common["attack_vectors"]]
        for stage, (_, schema) in specs.items():
            messages = messages_for(stage, common, all_ids, three_stage=three_stage, level=level)
            payload = build_payload(messages, schema, config)
            if config.provider.max_request_bytes is not None and len(json.dumps(payload)) > config.provider.max_request_bytes:
                raise ValueError(f"{common['example_id']} exceeds the request size limit at stage {stage}")


def sample_provenance(provenance: dict, selection: dict, inputs: dict[str, dict]) -> dict:
    targets = selection["example_ids"]
    if (selection["public_benchmark_sha256"] != provenance["public_benchmark_sha256"]
        or not isinstance(targets, list) or not targets or len(targets) != len(set(targets))
        or set(targets) - inputs.keys()):
        raise ValueError("sample selection must contain unique IDs from the frozen benchmark")
    return {**provenance, "experiment": SAMPLE_EXPERIMENT, "selection": selection}


def run_smoke(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, limit: Literal[1, 5], resume_id: str | None = None,
) -> dict:
    if limit not in (1, 5) or (limit == 5 and resume_id is None):
        raise ValueError("start with --limit 1, then continue the validated run with --resume and --limit 5")
    return run_experiment(root, data_dir, config, mode=mode, api_key=api_key, resume_id=resume_id, limit=limit)


def run_benchmark(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, phase: Literal["calibration", "test", "sample"], resume_id: str | None = None,
    selection: Path | None = None,
) -> dict:
    if phase == "test" and resume_id is None:
        raise ValueError("start the calibration phase and freeze the validation cutoff before the test phase")
    if (selection is not None) != (phase == "sample"):
        raise ValueError("provide --selection for the sample phase")
    return run_experiment(root, data_dir, config, mode=mode, api_key=api_key, resume_id=resume_id,
                          phase=phase, selection=selection)


def run_experiment(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, resume_id: str | None, limit: int = 1,
    phase: Literal["calibration", "test", "sample"] | None = None, selection: Path | None = None,
) -> dict:
    _, split, inputs, provenance = experiment_inputs(data_dir, full=phase is not None)
    if phase == "sample":
        sample = json.loads(selection.read_bytes())
        provenance = sample_provenance(provenance, sample, inputs)
        targets = sample["example_ids"]
        inputs = {key: inputs[key] for key in targets}
    elif phase == "calibration":
        targets = split["development"] + split["validation"]
    elif phase == "test":
        targets = split["test"]
    else:
        targets = split["smoke"][:limit]
    if phase is not None:
        check_benchmark_budget(config, inputs)
    options = {"mode": mode, "prompt_version": PROMPT_VERSION, "secret": api_key, "provenance": provenance}
    run = RunLog(root, config, **options) if resume_id is None else None
    path = run.path if run is not None else run_path(root, resume_id)
    with (path / ".writer.lock").open("a", encoding="utf-8") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("this run already has an active writer") from None
        stages = {}
        if run is None:
            run = RunLog(root, config, **options, resume_id=resume_id)
            stages = restore_stages(read_events(path), inputs)
            initial_score = stages.get((targets[0], "score"))
            if phase is None and limit == 5 and (initial_score is None or initial_score.status != "ok"):
                raise ValueError("the initial control must complete both stages before expansion")
            if phase == "test" or (phase == "calibration" and (path / "threshold.json").exists()):
                read_threshold(path, run.run_id, run.config_hash, provenance, split, stages)
        transport = httpx.HTTPTransport(retries=0, trust_env=False) if mode == "live" else httpx.MockTransport(mock_reply)
        with httpx.Client(transport=transport, trust_env=False) as client:
            provider = OpenAICompatibleProvider(run, client, api_key=api_key)
            for example_id in targets:
                filter_key, score_key = (example_id, "filter"), (example_id, "score")
                common = inputs[example_id]
                stages[filter_key] = run_stage(run, provider, "filter", common, stages.get(filter_key))
                retained = retained_ids(stages[filter_key])
                if retained is not None:
                    stages[score_key] = run_stage(run, provider, "score", common, stages.get(score_key), retained)

        statuses = {}
        rows = []
        for example_id in targets:
            filter_run, score_run = stages.get((example_id, "filter")), stages.get((example_id, "score"))
            filter_status, score_status = stage_statuses(filter_run, score_run)
            statuses[example_id] = {"filter": filter_status, "score": score_status}
            rows.extend(score_rows(run.run_id, inputs[example_id], filter_run, score_run))
        matrix = path / f"scores-{phase or limit}-{json_hash(rows)[:12]}.json"
        write_json(matrix, rows)
    return {
        "run_id": run.run_id, "mode": mode, "target_controls": len(targets),
        "valid_assessments": sum(status["score"] == "ok" for status in statuses.values()),
        "statuses": statuses, "context_sha256": provenance["context_sha256"],
        "matrix": str(matrix.relative_to(root)),
    }


def run_three_stage(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, limit: int | None, resume_id: str | None = None, level: SecurityLevel = "sl3",
) -> dict:
    if config.repeats != 1:
        raise ValueError("the three-stage experiment requires repeats: 1")
    if config.max_reserved_cost_usd > THREE_STAGE_COST_CAP_USD:
        raise ValueError("the three-stage experiment has a shared $5.00 cost cap")
    settings = config.provider
    if mode == "live" and (
        str(settings.endpoint) != "https://api.openai.com/v1/chat/completions"
        or settings.model != "gpt-6.1-terra" or settings.service_tier != "default"
        or (level == "sl5" and settings.reasoning_effort != "low")
        or settings.input_usd_per_million < 1 or settings.output_usd_per_million < 5
        or settings.max_request_bytes is None or settings.max_request_bytes > 18000
    ):
        raise ValueError("the live budget requires standard OpenAI Terra pricing and the benchmark request limit")
    if level == "sl5":
        benchmark, manifest = load_sl5_inputs(data_dir)
        inputs = {control.example_id: common_input(control, benchmark, level=level) for control in benchmark.controls}
        smoke = manifest["smoke_example_ids"]
        provenance = {
            "security_level": "SL5", "controls_sha256": benchmark.controls_sha256,
            "taxonomy_sha256": benchmark.taxonomy_sha256, "appendix_sha256": benchmark.context.appendix_sha256,
            "context_sha256": json_hash(benchmark.context.model_dump(mode="json")),
            "public_benchmark_sha256": manifest["public_benchmark_sha256"], "smoke_example_ids": smoke,
        }
    else:
        _, split, inputs, provenance = experiment_inputs(data_dir, full=True)
        smoke = split["smoke"]
    targets = list(inputs) if limit is None else smoke[:limit]
    if limit is not None and (limit < 1 or len(targets) != limit):
        raise ValueError("the smoke limit must select at least one control from the frozen smoke split")
    inputs = {key: inputs[key] for key in targets}
    provenance = three_stage_provenance(provenance, targets, level=level)
    check_benchmark_budget(config, inputs, three_stage=True, level=level)
    options = {"mode": mode, "prompt_version": SL5_PROMPT_VERSION if level == "sl5" else THREE_STAGE_PROMPT_VERSION,
               "secret": api_key, "provenance": provenance, "three_stage": True, "level": level}
    with ExitStack() as locks:
        if mode == "live":
            run_dir = root / "runs" / "three-stage"
            run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            budget_lock = locks.enter_context((run_dir / ".live-budget.lock").open("a", encoding="utf-8"))
            try:
                flock(budget_lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                raise ValueError("another three-stage run is using the shared $5.00 budget") from None
        run = RunLog(root, config, **options) if resume_id is None else None
        path = run.path if run is not None else run_path(root, resume_id, three_stage=True, level=level)
        lock = locks.enter_context((path / ".writer.lock").open("a", encoding="utf-8"))
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("this run already has an active writer") from None
        stages = {}
        if run is None:
            run = RunLog(root, config, **options, resume_id=resume_id)
            stages = restore_stages(read_events(path), inputs, three_stage=True, level=level)

        transport = httpx.HTTPTransport(retries=0, trust_env=False) if mode == "live" else httpx.MockTransport(mock_reply)
        budget_exhausted = False
        with httpx.Client(transport=transport, trust_env=False) as client:
            provider = OpenAICompatibleProvider(run, client, api_key=api_key)
            for example_id, common in inputs.items():
                for stage in THREE_STAGES:
                    key = (example_id, stage)
                    subset = stage_subset(stage, common, stages, three_stage=True)
                    if stage != "filter" and subset is None:
                        break
                    if subset == []:
                        if key not in stages:
                            reason = SKIP_REASONS[stage]
                            run.record("stage_skipped", stage=stage, example_id=example_id, reason=reason,
                                       prompt_version=stage_prompt_versions(level)[stage])
                            stages[key] = StageRun(None, skip_reason=reason)
                    else:
                        stages[key] = run_stage(run, provider, stage, common, stages.get(key), subset,
                                                three_stage=True, level=level)
                        result = stages[key].result
                        if result is not None and result.budget_block == "cost_limit":
                            budget_exhausted = True
                            break
                if budget_exhausted:
                    break

        statuses, rows, handoffs = {}, [], {}
        for example_id, common in inputs.items():
            initial, recovery, scoring = (stages.get((example_id, stage)) for stage in THREE_STAGES)
            statuses[example_id] = three_stage_statuses(initial, recovery, scoring)
            handoffs[example_id] = recovery_handoff(common, initial, recovery)
            rows.extend(score_rows(run.run_id, common, initial, scoring, three_stage=True, recovery_run=recovery))
        matrix = path / f"scores-{json_hash(rows)[:12]}.json"
        handoff_path = path / f"handoffs-{json_hash(handoffs)[:12]}.json"
        write_json(matrix, rows)
        write_json(handoff_path, handoffs)
    return {
        "run_id": run.run_id, "mode": mode, "architecture": "three-stage", "target_controls": len(targets),
        "valid_assessments": sum(status["score"] in ("ok", "skipped") for status in statuses.values()),
        "statuses": statuses, "context_sha256": provenance["context_sha256"],
        "matrix": str(matrix.relative_to(root)), "handoffs": str(handoff_path.relative_to(root)),
        **({"live_budget": {"cap_usd": str(config.max_reserved_cost_usd),
                            "committed_usd": str(run.committed_cost_usd), "exhausted": budget_exhausted}}
           if mode == "live" else {}),
    }
