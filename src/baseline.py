import json
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from typing import Literal

import httpx

from .config import RunConfig
from .provider import Message, OpenAICompatibleProvider
from .run_log import RunLog, read_events, run_path
from .schemas import Assessment, Control, PublicBenchmark, canonical_json, check_assessment, json_hash


PROMPT_VERSION = "sl3-direct-v1"
INSTRUCTIONS = """Assess documented defensive relevance for the one published SL3 base control supplied as data.
Use the fixed RAND Appendix A definitions to distinguish candidates. Select an ID only when the supplied
control text independently supports a clear defensive relationship to that candidate. Consider prevention,
detection, containment or impact reduction when the control wording establishes the connection.
Preserve uncertainty by omitting candidates when the connection is ambiguous, merely speculative, or
requires separately listed control enhancements. A supported relationship does not establish full mitigation.
For each selected candidate return its exact ID once, the IDs of supporting control passages, and one concise
sentence explaining the defensive connection. Cite only nonempty control passages. Return an empty list if
none is clearly supported. Copy the example ID exactly. Stay at the level of documented defensive relevance.
Exclude operational details, attack instructions and assessments of real deployments."""


def build_messages(control: Control, context_snapshot: dict) -> list[Message]:
    public_input = {
        "example_id": control.example_id,
        "control": {"family": control.family, "title": control.title, "passages": control.passages},
        "rand_appendix_a": context_snapshot,
    }
    return [{"role": "user", "content": f"{INSTRUCTIONS}\n\n{canonical_json(public_input)}"}]


def load_public_inputs(data_dir: Path) -> tuple[PublicBenchmark, dict]:
    benchmark = PublicBenchmark.model_validate_json((data_dir / "processed" / "sl3.json").read_bytes())
    split = json.loads((data_dir / "splits" / "sl3.json").read_text(encoding="utf-8"))
    smoke = split["smoke"]
    if len(smoke) != 5 or len(set(smoke)) != 5 or not set(smoke) <= set(split["development"]):
        raise ValueError("the frozen smoke split must contain five distinct development IDs")
    return benchmark, split


def mock_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    _, public_input = payload["messages"][-1]["content"].split("\n\n", 1)
    example_id = json.loads(public_input)["example_id"]
    output = {"example_id": example_id, "relationships": []}
    return httpx.Response(200, json={
        "model": "sl3-mock", "choices": [{"message": {"content": json.dumps(output)}, "finish_reason": "stop"}],
    })


def assessment_events(events: list[dict], smoke: list[str]) -> tuple[set[str], dict[str, dict]]:
    started = set()
    finished = {}
    for row in events:
        if row["event"] == "example_started":
            example_id = row["example_id"]
            if example_id not in smoke or example_id in started:
                raise ValueError("unexpected or repeated example start")
            started.add(example_id)
        if row["event"] == "assessment_finished":
            example_id = row["example_id"]
            if example_id not in started or example_id in finished:
                raise ValueError("unexpected or repeated assessment result")
            finished[example_id] = row
    return started, finished


def check_logged_inputs(events: list[dict], controls: dict[str, Control], context: dict, context_hash: str) -> None:
    for row in events:
        if row["event"] == "example_started":
            message_hash = json_hash(build_messages(controls[row["example_id"]], context))
            if row["context_sha256"] != context_hash or row["message_sha256"] != message_hash:
                raise ValueError("a logged model input does not match the frozen context and prompt")


def run_smoke(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, limit: Literal[1, 5], resume_id: str | None = None,
) -> dict:
    if (limit, resume_id is not None) not in ((1, False), (5, True)):
        raise ValueError("start with --limit 1, then continue the validated run with --resume and --limit 5")
    if config.provider.max_retries:
        raise ValueError("this baseline uses one attempt per control; set max_retries to zero")
    benchmark, split = load_public_inputs(data_dir)
    smoke = split["smoke"]
    controls = {control.example_id: control for control in benchmark.controls}
    if len(controls) != len(benchmark.controls) or not set(smoke) <= controls.keys():
        raise ValueError("unexpected duplicate or missing public control ID")
    candidates = {candidate.id for candidate in benchmark.context.candidates}
    if not candidates or len(candidates) != len(benchmark.context.candidates):
        raise ValueError("missing or duplicate public taxonomy ID")
    context = benchmark.context.model_dump(mode="json")
    provenance = {
        "experiment": "sl3-direct-smoke",
        "controls_sha256": benchmark.controls_sha256, "taxonomy_sha256": benchmark.taxonomy_sha256,
        "appendix_sha256": benchmark.context.appendix_sha256, "context_sha256": json_hash(context),
        "context_version": benchmark.context.version, "context_candidate_count": len(candidates),
        "public_benchmark_sha256": json_hash(benchmark.model_dump(mode="json")),
        "split_sha256": json_hash(split), "smoke_example_ids": smoke,
        "prompt_sha256": json_hash({"instructions": INSTRUCTIONS, "schema": Assessment.model_json_schema()}),
    }
    run_options = {
        "mode": mode, "prompt_version": PROMPT_VERSION, "secret": api_key, "provenance": provenance,
    }
    run = RunLog(root, config, **run_options) if resume_id is None else None
    path = run.path if run is not None else run_path(root, resume_id)
    targets = smoke[:limit]
    context_hash = provenance["context_sha256"]
    with (path / ".writer.lock").open("a", encoding="utf-8") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("this run already has an active writer") from None
        if run is None:
            run = RunLog(root, config, **run_options, resume_id=resume_id)
            events = read_events(run.path)
            started, cached = assessment_events(events, smoke)
            check_logged_inputs(events, controls, context, context_hash)
            if cached.get(smoke[0], {}).get("status") != "ok":
                raise ValueError("the initial control must have a valid assessment before expansion")
        else:
            started, cached = set(), {}

        transport = (
            httpx.HTTPTransport(retries=0, trust_env=False) if mode == "live" else httpx.MockTransport(mock_reply)
        )
        with httpx.Client(transport=transport, trust_env=False) as client:
            provider = OpenAICompatibleProvider(run, client, api_key=api_key)
            for example_id in targets:
                if example_id in started:
                    continue
                control = controls[example_id]
                messages = build_messages(control, context)
                run.record("example_started", example_id=example_id, context_sha256=context_hash,
                           message_sha256=json_hash(messages))
                response = provider.generate(messages, Assessment, config)
                assessment = None
                status, error = response.status, response.error_code
                if status == "ok":
                    parsed = Assessment.model_validate(response.parsed_output)
                    error = check_assessment(parsed, control, candidates)
                    if error:
                        status = "invalid_assessment"
                    else:
                        assessment = parsed.model_dump(mode="json")
                row = {
                    "example_id": example_id, "status": status, "error_code": error,
                    "assessment": assessment, "request_id": response.request_id,
                    "returned_model": response.returned_model, "latency_ms": response.latency_ms,
                    "attempt_count": response.attempt_count,
                    "usage": response.usage.model_dump(mode="json") if response.usage else None,
                    "estimated_cost_usd": response.estimated_cost_usd,
                }
                run.record("assessment_finished", **row)
                cached[example_id] = row

    statuses = [cached.get(example_id, {}).get("status", "interrupted") for example_id in targets]
    return {
        "run_id": run.run_id, "mode": mode, "target_controls": len(targets),
        "valid_assessments": statuses.count("ok"), "statuses": statuses, "context_sha256": context_hash,
    }
