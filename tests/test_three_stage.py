import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pypdf import PdfReader

from src import pipeline
from src.compare import compare_runs
from src.config import load_config
from src.prompts import FILTER_PROMPT, RECOVERY_PROMPT, THREE_STAGE_SCORE_PROMPT
from src.run_log import RunLog, read_events, run_path
from src.schemas import json_hash, write_json


@pytest.fixture
def frozen(tmp_path):
    data = tmp_path / "data"
    keys = [f"control-{suffix}" for suffix in "abcdefg"]
    split = {"smoke": keys[:5], "development": keys[:5], "validation": keys[5:6], "test": keys[6:]}
    write_json(data / "splits" / "sl3.json", split)
    write_json(data / "processed" / "sl3.json", {
        "controls_sha256": "controls", "taxonomy_sha256": "taxonomy",
        "controls": [{
            "example_id": key, "control_id": f"AC-{index}", "source_row": index + 1,
            "family": "Access Control", "title": f"Fixture control {index}",
            "passages": {"nist_description": "Review access.", "nist_discussion": "Record the review.",
                         "sl3_text": "Review at a fixed interval."},
        } for index, key in enumerate(keys, start=1)],
        "context": {
            "version": "fixture-v1", "appendix_sha256": "appendix", "categories": [],
            "candidates": [{"id": str(index), "category": "Fixture", "name": f"Vector {index}",
                            "definition": f"Fixture description {index}", "source_id": "A-1"} for index in range(1, 32)],
        },
    })
    write_json(data / "manifests" / "sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "mapping"}}})
    reference_hashes = {}
    for part in pipeline.SPLITS:
        reference = {"split_sha256": json_hash(split), "mapping_sha256": "mapping",
                     "labels": {key: ["1", "2"] for key in split[part]}}
        write_json(data / "labels" / f"{part}.json", reference)
        reference_hashes[part] = json_hash(reference)
    write_json(data / "labels" / "manifest.json", reference_hashes)
    return data, keys[:3]


def run(tmp_path, frozen, *, limit=1, resume=None):
    config = load_config(Path("configs/sl3-three-stage-terra.yaml"))
    return pipeline.run_three_stage(tmp_path, frozen[0], config, mode="mock", api_key=None, limit=limit, resume_id=resume)


def reply(output):
    return httpx.Response(200, json={
        "model": "fixture-terra", "usage": {"prompt_tokens": 11, "completion_tokens": 4},
        "choices": [{"message": {"content": output if isinstance(output, str) else json.dumps(output)},
                     "finish_reason": "stop"}],
    })


def request_input(request):
    return json.loads(json.loads(request.content)["messages"][-1]["content"])


def assessments(supplied):
    return {"example_id": supplied["example_id"], "assessments": [
        {"id": item, "score": 7, "justification": "Fixture defensive contribution."} for item in supplied["retained_ids"]
    ]}


def test_three_independent_requests_and_complete_mapping(tmp_path, frozen, monkeypatch):
    requests = []

    def send(request):
        payload = json.loads(request.content)
        requests.append(payload)
        supplied = request_input(request)
        if "discarded_ids" in supplied:
            return reply({"reinstated_attack_vector_ids": [3, 2]})
        if "retained_ids" in supplied:
            return reply(assessments(supplied))
        return reply({"example_id": supplied["example_id"], "retained_ids": [5, 1]})

    monkeypatch.setattr(pipeline, "mock_reply", send)
    result = run(tmp_path, frozen)
    initial, recovery, scoring = requests
    assert [p["messages"][0]["content"] for p in requests] == [FILTER_PROMPT, RECOVERY_PROMPT, THREE_STAGE_SCORE_PROMPT]
    assert all([m["role"] for m in p["messages"]] == ["system", "user"] for p in requests)
    assert all(p["model"] == "gpt-6.1-terra" and p["reasoning_effort"] == "low" for p in requests)
    assert all(p["max_completion_tokens"] == 3000 and "temperature" not in p for p in requests)
    assert all(p["response_format"]["json_schema"]["strict"] for p in requests)
    common = json.loads(initial["messages"][1]["content"])
    assert set(common) == {"example_id", "control", "attack_vectors", "context_version"}
    assert set(common["control"]) == {"control_id", "family", "name", "nist_description", "nist_discussion", "sl3_enhanced_text"}
    assert [item["id"] for item in common["attack_vectors"]] == list(range(1, 32))
    dropped = [item for item in range(1, 32) if item not in (1, 5)]
    assert json.loads(recovery["messages"][1]["content"]) == {**common, "discarded_ids": dropped}
    assert json.loads(scoring["messages"][1]["content"]) == {**common, "retained_ids": [1, 2, 3, 5]}
    rows = json.loads((tmp_path / result["matrix"]).read_bytes())
    handoff = json.loads((tmp_path / result["handoffs"]).read_bytes())["control-a"]
    assert handoff == {
        "initial_retained_ids": [5, 1], "initial_discarded_ids": dropped, "reinstated_attack_vector_ids": [3, 2],
        "final_retained_ids": [1, 2, 3, 5], "final_discarded_ids": [item for item in dropped if item not in (2, 3)],
    }
    assert [row["vector_id"] for row in rows] == list(range(1, 32))
    assert all(row["score"] == (7 if row["vector_id"] in (1, 2, 3, 5) else 0) for row in rows)
    assert all(bool(row["justification"]) == (row["score"] > 0) for row in rows)
    assert result["valid_assessments"] == 1
    path = run_path(tmp_path, result["run_id"], three_stage=True)
    meta = json.loads((path / "metadata.json").read_bytes())
    assert meta["config"]["repeats"] == 1
    assert meta["provenance"]["stage_prompt_sha256"]["filter"] == pipeline.experiment_inputs(frozen[0])[3]["stage_prompt_sha256"]["filter"]
    events = read_events(path)
    assert all(event["prompt_version"] == meta["provenance"]["stage_prompt_versions"][event["stage"]]
               for event in events if event["event"] == "stage_started")
    attempts = [event for event in events if event["event"] == "attempt_finished"]
    assert len(attempts) == 3
    assert all(event["usage"]["prompt_tokens"] == 11 and json.loads(event["raw_output"]) == event["parsed_output"]
               for event in attempts)


@pytest.mark.parametrize(("initial", "reinstated", "skipped", "final"), [
    ([], [3], [], [3]),
    ([1], [], [], [1]),
    ([], [], ["score"], []),
    (list(range(1, 32)), [], ["recover"], list(range(1, 32))),
])
def test_empty_sets_and_skips(tmp_path, frozen, monkeypatch, initial, reinstated, skipped, final):
    def send(request):
        supplied = request_input(request)
        if "discarded_ids" in supplied:
            assert "recover" not in skipped
            return reply({"reinstated_attack_vector_ids": reinstated})
        if "retained_ids" in supplied:
            assert "score" not in skipped
            return reply(assessments(supplied))
        return reply({"example_id": supplied["example_id"], "retained_ids": initial})

    monkeypatch.setattr(pipeline, "mock_reply", send)
    result = run(tmp_path, frozen)
    assert result["valid_assessments"] == 1
    rows = json.loads((tmp_path / result["matrix"]).read_bytes())
    assert {row["vector_id"] for row in rows if row["score"] > 0} == set(final)
    path = run_path(tmp_path, result["run_id"], three_stage=True)
    before = (path / "events.jsonl").read_bytes()
    assert [e["stage"] for e in read_events(path) if e["event"] == "stage_skipped"] == skipped
    assert run(tmp_path, frozen, resume=result["run_id"]) == result
    assert (path / "events.jsonl").read_bytes() == before
    report = compare_runs(tmp_path, frozen[0], [[result["run_id"]]])
    assert report["paired_recovery_controls"] == report["paired_score_controls"] == 1
    cutoff_one = report["models"][0]["paired_cutoff_agreement"][1]
    assert cutoff_one["tp"] + cutoff_one["fp"] == len(final)


@pytest.mark.parametrize(("output", "error"), [
    (None, "upstream_error"),
    ("{", "malformed_json"),
    ({}, "schema_mismatch"),
    ({"reinstated_attack_vector_ids": [True]}, "schema_mismatch"),
    ({"reinstated_attack_vector_ids": [32]}, "unknown_candidate_id"),
    ({"reinstated_attack_vector_ids": [1]}, "candidate_not_initially_discarded"),
    ({"reinstated_attack_vector_ids": [2, 2]}, "duplicate_candidate_id"),
])
def test_invalid_recovery_is_incomplete(tmp_path, frozen, monkeypatch, output, error):
    def send(request):
        supplied = request_input(request)
        assert "retained_ids" not in supplied
        if "discarded_ids" in supplied:
            return httpx.Response(503) if output is None else reply(output)
        return reply({"example_id": supplied["example_id"], "retained_ids": [1]})

    monkeypatch.setattr(pipeline, "mock_reply", send)
    monkeypatch.setattr("src.provider.sleep", lambda _: None)
    result = run(tmp_path, frozen)
    assert result["valid_assessments"] == 0
    assert result["statuses"]["control-a"]["score"] == "dependency_failed"
    rows = json.loads((tmp_path / result["matrix"]).read_bytes())
    assert all(row["score"] is None for row in rows)
    handoff = json.loads((tmp_path / result["handoffs"]).read_bytes())["control-a"]
    assert handoff["initial_retained_ids"] == [1]
    assert handoff["reinstated_attack_vector_ids"] is handoff["final_retained_ids"] is None
    events = read_events(run_path(tmp_path, result["run_id"], three_stage=True))
    assert [event["error_code"] for event in events if event["event"] == "attempt_finished"] == [None, error, error]


@pytest.mark.parametrize("timing", ["before", "during", "after"])
def test_resume_at_recovery_checkpoints(tmp_path, frozen, monkeypatch, timing):
    original_reply = pipeline.mock_reply
    record = RunLog.record
    send_stage = pipeline.run_stage

    def record_event(log, kind, **fields):
        if timing == "after" and kind == "generation_finished" and "reinstated_attack_vector_ids" in (fields.get("parsed_output") or {}):
            raise KeyboardInterrupt
        return record(log, kind, **fields)

    def run_stage(log, provider, stage, *args, **kwargs):
        if timing == "before" and stage == "recover":
            raise KeyboardInterrupt
        return send_stage(log, provider, stage, *args, **kwargs)

    def send(request):
        if timing == "during" and "discarded_ids" in request_input(request):
            raise KeyboardInterrupt
        return original_reply(request)

    with monkeypatch.context() as interrupt:
        interrupt.setattr(RunLog, "record", record_event)
        interrupt.setattr(pipeline, "run_stage", run_stage)
        interrupt.setattr(pipeline, "mock_reply", send)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, frozen)
    path, = (tmp_path / "runs" / "three-stage").iterdir()
    calls = []

    def resumed(request):
        calls.append(request_input(request))
        return original_reply(request)

    monkeypatch.setattr(pipeline, "mock_reply", resumed)
    monkeypatch.setattr("src.provider.sleep", lambda _: None)
    result = run(tmp_path, frozen, resume=path.name)
    assert result["valid_assessments"] == 1
    assert calls[-1]["retained_ids"] == [1, 2]
    assert len(calls) == (1 if timing == "after" else 2)
    events = read_events(path)
    assert [e["stage"] for e in events if e["event"] == "stage_started"] == ["filter", "recover", "score"]
    assert sum(e["event"] == "attempt_started" for e in events) == (4 if timing == "during" else 3)
    assert sum(e["event"] == "attempt_finished" and e["status"] == "interrupted" for e in events) == (timing == "during")


@pytest.mark.parametrize("reported_usage", [True, False])
def test_live_budget_is_shared_across_run_ids(tmp_path, frozen, monkeypatch, reported_usage):
    config = load_config(Path("configs/sl3-three-stage-terra.yaml")).model_copy(
        update={"max_reserved_cost_usd": Decimal("0.135")},
    )
    requests = []

    def send(request):
        requests.append(request)
        if not reported_usage:
            return httpx.Response(503)
        payload = pipeline.mock_reply(request).json()
        payload["usage"] = {"prompt_tokens": 2000, "completion_tokens": 500}
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(pipeline.httpx, "HTTPTransport", lambda **_: httpx.MockTransport(send))
    monkeypatch.setattr("src.provider.sleep", lambda _: None)
    options = {"mode": "live", "api_key": "fixture-key", "limit": 1}
    first = pipeline.run_three_stage(tmp_path, frozen[0], config, **options)
    assert first["valid_assessments"] == int(reported_usage)
    assert len(requests) == (3 if reported_usage else 1)
    second = pipeline.run_three_stage(tmp_path, frozen[0], config, **options)
    assert second["run_id"] != first["run_id"]
    assert second["statuses"]["control-a"]["filter"] == "budget_blocked"
    assert len(requests) == (3 if reported_usage else 1)
    assert second["live_budget"]["committed_usd"] == first["live_budget"]["committed_usd"]
    assert second["live_budget"]["exhausted"]


def legacy_sample(root, data, keys, name, config):
    _, _, _, provenance = pipeline.experiment_inputs(data, full=True)
    selection = root / f"{name}.json"
    write_json(selection, {"public_benchmark_sha256": provenance["public_benchmark_sha256"], "example_ids": keys})
    return pipeline.run_benchmark(root, data, config, mode="mock", api_key=None, phase="sample", selection=selection)["run_id"]


@pytest.fixture
def comparison(tmp_path, frozen, monkeypatch):
    data, keys = frozen
    terra = load_config(Path("configs/sl3-two-call-terra-pilot.yaml"))
    luna = load_config(Path("configs/sl3-two-call-benchmark.yaml"))
    cohorts = [legacy_sample(tmp_path, data, keys[:2], "terra-first", terra),
               legacy_sample(tmp_path, data, keys[2:], "terra-second", terra)]
    prior = legacy_sample(tmp_path, data, keys, "luna", luna)
    protected = [path for directory in (tmp_path / "runs", data) for path in directory.rglob("*") if path.is_file()]
    saved = {path: path.read_bytes() for path in protected}

    def send(request):
        supplied = request_input(request)
        example_id = supplied["example_id"]
        if "discarded_ids" in supplied:
            if example_id == "control-b":
                return httpx.Response(503)
            return reply({"reinstated_attack_vector_ids": [2, 3] if example_id == "control-a" else []})
        if "retained_ids" in supplied:
            result = assessments(supplied)
            if example_id == "control-c":
                result["assessments"][0]["score"] = 0
            return reply(result)
        return reply({"example_id": example_id, "retained_ids": [1]})

    monkeypatch.setattr(pipeline, "mock_reply", send)
    monkeypatch.setattr("src.provider.sleep", lambda _: None)
    new = run(tmp_path, frozen, limit=3)
    report = compare_runs(tmp_path, data, [[new["run_id"]], cohorts, [prior]])
    return report, saved, new


def test_paired_comparisons_and_historical_artifacts(tmp_path, comparison):
    report, protected, new = comparison
    assert new["valid_assessments"] == 1
    rows = json.loads((tmp_path / new["matrix"]).read_bytes())
    assert all(row["score"] is None for row in rows if row["example_id"] == "control-c")
    assert all(path.read_bytes() == value for path, value in protected.items())
    assert (tmp_path / report["report"]).parent.parent == tmp_path / "runs" / "comparisons"
    assert report["paired_filter_example_ids"] == ["control-a", "control-b", "control-c"]
    assert report["paired_recovery_example_ids"] == ["control-a", "control-c"]
    assert report["paired_score_example_ids"] == ["control-a"]
    assert (report["paired_filter_pairs"], report["paired_recovery_pairs"], report["paired_score_pairs"]) == (93, 62, 31)
    recovered, terra, luna = report["models"]
    assert [(m["model"], m["reasoning_effort"], m["architecture"]) for m in (recovered, terra, luna)] == [
        ("gpt-6.1-terra", "low", "three-stage"), ("gpt-6.1-terra", "low", "two-stage"), ("gpt-6-luna", "none", "two-stage"),
    ]
    impact = recovered["paired_recovery_analysis"]
    assert impact["initial"]["controls"] == impact["after_recovery"]["controls"] == 2
    assert impact["initial"]["workload_reduction_count"] == 60
    assert impact["after_recovery"]["workload_reduction_count"] == 58
    assert impact["after_recovery"]["workload_reduction"] == 58 / 62
    assert impact["change_in_recall"] == .25 and impact["change_in_precision"] == -.25
    assert impact["reinstated"] == 2
    assert impact["reinstated_reference_positive"] == impact["reinstated_reference_negative"] == 1
    assert impact["fraction_initial_false_negatives_recovered"] == .5
    assert terra["paired_filter_on_recovery_controls"]["controls"] == 2
    cutoffs = recovered["paired_cutoff_agreement"]
    assert [row["threshold"] for row in cutoffs] == list(range(11))
    assert (cutoffs[0]["tp"], cutoffs[0]["fp"]) == (2, 29)
    assert (cutoffs[1]["tp"], cutoffs[1]["fp"]) == (2, 1)
    assert len(report["paired_micro_f1_bootstrap_95_percent_by_cutoff"]) == 3
    recovery_usage = recovered["summary"]["operations"]["recover"]
    assert recovery_usage["provider_attempts_started"] == 4
    assert (recovery_usage["input_tokens"], recovery_usage["output_tokens"]) == (22, 8)
    assert recovery_usage["attempt_latency_ms_sum"] > 0


def test_pdf_comparison_and_legacy_format(tmp_path, comparison):
    renderer = Path("scripts/plot_sl3_benchmark.py").resolve()
    python = os.environ.get("SL3_PDF_PYTHON", sys.executable)
    if subprocess.run([python, "-c", "import matplotlib"], capture_output=True).returncode:
        pytest.skip("comparison PDF rendering requires Matplotlib")
    report, _, _ = comparison
    output = tmp_path / "comparison.pdf"
    command = [python, str(renderer), str(tmp_path / report["report"]), str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    before = output.read_bytes()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert output.read_bytes() == before
    pages = [page.extract_text() for page in PdfReader(output).pages]
    assert len(pages) == 7
    assert "After recovery" in pages[0] and "Fair coin" in pages[0]
    assert "After recovery" in pages[1] and "True positives and false positives" in pages[1]
    assert all(text in pages[2] for text in ("gpt-6-luna", "AUROC", "Avg. precision", "three-stage"))
    assert "What the recovery stage reinstated" in pages[5]
    assert all(run_id in pages[6] for model in report["models"] for run_id in model["source_run_ids"])

    legacy_models = report["models"][1:]
    legacy = {**report, "phase": "sample-comparison", "models": {
        role: {**model, **model["summary"]} for role, model in zip(("candidate", "baseline"), legacy_models, strict=True)
    }}
    legacy_json, legacy_pdf = tmp_path / "legacy.json", tmp_path / "legacy.pdf"
    write_json(legacy_json, legacy)
    subprocess.run([python, str(renderer), str(legacy_json), str(legacy_pdf)], check=True, capture_output=True, text=True)
    assert len(PdfReader(legacy_pdf).pages) == 3
