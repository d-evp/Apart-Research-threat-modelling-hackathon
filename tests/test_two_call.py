import json
from pathlib import Path

import httpx
import pytest

from src import pipeline
from src.config import load_config
from src.evaluate import choose_threshold, coin_flip_baseline, discrimination, evaluate, evaluate_benchmark, threshold_agreement
from src.run_log import read_events
from src.schemas import json_hash, write_json


@pytest.fixture
def smoke(tmp_path):
    data = tmp_path / "data"
    ids = [f"example-{i}" for i in range(1, 6)]
    write_json(data / "processed" / "sl3.json", {
        "controls_sha256": "controls", "taxonomy_sha256": "taxonomy",
        "controls": [{
            "example_id": example_id, "control_id": f"AC-{i}", "source_row": i + 1,
            "family": "Purchasing", "title": "Office purchases",
            "passages": {"nist_description": "Get approval.", "nist_discussion": None, "sl3_text": "Keep a log."},
        } for i, example_id in enumerate(ids, 1)],
        "context": {
            "version": "fixture-v1", "appendix_sha256": "appendix", "categories": [],
            "candidates": [{
                "id": str(i), "category": "Office policy", "name": f"Policy {i}",
                "definition": f"Synthetic definition {i}.", "source_id": "P-1",
            } for i in range(1, 32)],
        },
    })
    split = {"smoke": ids, "development": ids}
    write_json(data / "splits" / "sl3.json", split)
    config = load_config(Path("configs/sl3-two-call-smoke.yaml"))
    return data, split, config


def run(tmp_path, smoke, *, limit=1, resume=None):
    data, _, config = smoke
    return pipeline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=limit, resume_id=resume)


def response(output, *, finish_reason="stop"):
    raw = output if isinstance(output, str) else json.dumps(output)
    return httpx.Response(200, json={
        "model": "fixture-model", "choices": [{"message": {"content": raw}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4},
    })


def request_input(request):
    payload = json.loads(request.content)
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert "tools" not in payload
    return json.loads(payload["messages"][-1]["content"])


@pytest.mark.parametrize("retained", [[3, 1], []])
def test_two_calls_share_input_and_resume_without_replays(tmp_path, smoke, monkeypatch, retained):
    requests = []

    def reply(request):
        data = request_input(request)
        requests.append(data)
        if "retained_ids" not in data:
            return response({"example_id": data["example_id"], "retained_ids": retained})
        assert data == {**requests[-2], "retained_ids": retained}
        return response({"example_id": data["example_id"], "assessments": [
            {"id": candidate, "score": 7, "justification": "Fixture justification."} for candidate in reversed(retained)
        ]})

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    first = run(tmp_path, smoke)
    assert first["valid_assessments"] == 1 and len(requests) == 2
    assert [item["id"] for item in requests[0]["attack_vectors"]] == list(range(1, 32))
    assert set(requests[0]) == {"attack_vectors", "control", "context_version", "example_id"}
    assert requests[0]["control"]["nist_discussion"] is None
    continued = run(tmp_path, smoke, limit=5, resume=first["run_id"])
    assert continued["valid_assessments"] == 5 and len(requests) == 10
    assert run(tmp_path, smoke, limit=5, resume=first["run_id"]) == continued
    assert len(requests) == 10
    rows = json.loads((tmp_path / first["matrix"]).read_bytes())
    assert len(rows) == 31
    assert {row["vector_id"] for row in rows if row["retained"]} == set(retained)
    assert all(row["score"] == (7 if row["retained"] else 0) for row in rows)
    assert all(row["run_id"] == first["run_id"] and row["control_id"] == "AC-1" for row in rows)


@pytest.mark.parametrize(("output", "error"), [
    ("{", "malformed_json"),
    ({"example_id": "example-1", "retained_ids": [32]}, "unknown_candidate_id"),
    ({"example_id": "example-1", "retained_ids": [1, 1]}, "duplicate_candidate_id"),
    ({"example_id": "example-1", "retained_ids": [True]}, "schema_mismatch"),
    ({"example_id": "wrong", "retained_ids": []}, "example_id_mismatch"),
])
def test_invalid_filter_retries_then_blocks_scoring(tmp_path, smoke, monkeypatch, output, error):
    def reply(request):
        assert "retained_ids" not in request_input(request)
        return response(output)

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    result = run(tmp_path, smoke)
    assert result["statuses"]["example-1"]["score"] == "dependency_failed"
    events = read_events(tmp_path / "runs" / result["run_id"])
    assert [item["error_code"] for item in events if item["event"] == "attempt_finished"] == [error, error]
    assert all(row["retained"] is row["score"] is None for row in json.loads((tmp_path / result["matrix"]).read_bytes()))
    with pytest.raises(ValueError, match="must complete both stages"):
        run(tmp_path, smoke, limit=5, resume=result["run_id"])


@pytest.mark.parametrize("items", [
    [], [{"id": 2, "score": 1, "justification": "Fixture."}],
    [{"id": 1, "score": 0, "justification": "Fixture."}],
    [{"id": 1, "score": 1.5, "justification": "Fixture."}],
    [{"id": 1, "score": 1, "justification": "  "}],
    [{"id": 1, "score": 1, "justification": "Fixture."}] * 2,
])
def test_invalid_scores_leave_null_scores_and_keep_retention(tmp_path, smoke, monkeypatch, items):
    def reply(request):
        data = request_input(request)
        if "retained_ids" in data:
            return response({"example_id": data["example_id"], "assessments": items})
        return response({"example_id": data["example_id"], "retained_ids": [1]})

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    result = run(tmp_path, smoke)
    assert result["valid_assessments"] == 0
    rows = json.loads((tmp_path / result["matrix"]).read_bytes())
    assert rows[0]["retained"] is True and rows[1]["retained"] is False
    assert all(row["score"] is None for row in rows)


def test_timeout_retries_and_refusal_stops(tmp_path, smoke, monkeypatch):
    calls = []

    def reply(request):
        data = request_input(request)
        calls.append(data)
        if len(calls) == 1:
            raise httpx.ReadTimeout("test timeout", request=request)
        return response("", finish_reason="content_filter")

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    result = run(tmp_path, smoke)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert result["statuses"]["example-1"] == {"filter": "refused", "score": "dependency_failed"}


@pytest.mark.parametrize("after_attempt", [False, True])
def test_resume_recovers_clean_handoff_without_repeating_ambiguous_request(tmp_path, smoke, monkeypatch, after_attempt):
    original_stage = pipeline.run_stage
    original_mock = pipeline.mock_reply

    def break_between_stages(log, provider, stage, *args, **kwargs):
        if stage == "score" and not after_attempt:
            raise KeyboardInterrupt
        return original_stage(log, provider, stage, *args, **kwargs)

    def break_during_request(request):
        if "retained_ids" in request_input(request) and after_attempt:
            raise KeyboardInterrupt
        return original_mock(request)

    monkeypatch.setattr(pipeline, "run_stage", break_between_stages)
    monkeypatch.setattr(pipeline, "mock_reply", break_during_request)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, smoke)
    path, = (tmp_path / "runs").iterdir()
    monkeypatch.setattr(pipeline, "run_stage", original_stage)
    calls = []

    def reply(request):
        calls.append(request_input(request))
        return original_mock(request)

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    continued = run(tmp_path, smoke, resume=path.name)
    assert continued["statuses"]["example-1"]["score"] == ("interrupted" if after_attempt else "ok")
    assert [data["retained_ids"] for data in calls] == ([] if after_attempt else [[1]])


def test_threshold_evaluation_and_operation_totals(tmp_path, smoke, monkeypatch):
    data, split, _ = smoke
    reference = {"mapping_sha256": "mapping", "split_sha256": json_hash(split),
                 "labels": {key: ["1"] for key in split["development"]}}
    write_json(data / "manifests" / "sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "mapping"}}})
    write_json(data / "labels" / "development.json", reference)
    write_json(data / "labels" / "manifest.json", {"development": json_hash(reference)})
    original = pipeline.mock_reply
    calls = 0

    def reply(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return response("{")
        return original(request)

    monkeypatch.setattr(pipeline, "mock_reply", reply)
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    first = run(tmp_path, smoke)
    report = evaluate(tmp_path, data, first["run_id"], 5)
    assert report["coverage"] == .2
    assert report["threshold_agreement"][0]["micro_f1"] == 1
    assert report["threshold_agreement"][1]["micro_f1"] == 0
    assert report["completion_and_exact_set_rate"]["1"] == .2
    assert report["discrimination"] == {"auroc": 1, "average_precision": 1}
    assert report["operations"]["filter"]["provider_attempts_started"] == 2
    assert report["operations"]["filter"]["input_tokens"] == 11


def test_discrimination_includes_zero_scores_and_ties():
    pairs = [({"a", "b"}, {"a": 3, "b": 0, "c": 3, "d": 0})]
    thresholds = threshold_agreement(pairs, set("abcd"), include_zero=True)
    assert [row["threshold"] for row in thresholds] == list(range(11))
    assert (thresholds[0]["tp"], thresholds[0]["fp"], thresholds[0]["fn"], thresholds[0]["tn"]) == (2, 2, 0, 0)
    assert thresholds[1]["recall"] == .5
    assert discrimination(thresholds) == discrimination(thresholds[1:]) == {"auroc": .5, "average_precision": .5}


def test_validation_threshold_uses_lowest_tie_and_coin_flip_uses_prevalence():
    thresholds = threshold_agreement([({"a"}, {"a": 4, "b": 1, "c": 0, "d": 0})], set("abcd"))
    assert choose_threshold(thresholds) == 2
    assert coin_flip_baseline(1, 3) == {
        "positive_guess_probability": .5, "expected_tp": .5, "expected_fp": 1.5, "expected_fn": .5,
        "expected_tn": 1.5, "precision": .25, "recall": .5, "micro_f1": 1 / 3,
    }


def test_full_run_freezes_validation_cutoff_before_accessing_test_labels(tmp_path, smoke):
    data, split, _ = smoke
    config = load_config(Path("configs/sl3-two-call-benchmark.yaml"))
    split.update(validation=["example-6"], test=["example-7"])
    split_path = data / "splits" / "sl3.json"
    split_path.write_text(json.dumps(split))
    benchmark_path = data / "processed" / "sl3.json"
    benchmark = json.loads(benchmark_path.read_bytes())
    for i in (6, 7):
        benchmark["controls"].append({**benchmark["controls"][0], "example_id": f"example-{i}", "control_id": f"AC-{i}"})
    benchmark_path.write_text(json.dumps(benchmark))
    references = {part: {
        "split_sha256": json_hash(split), "mapping_sha256": "mapping",
        "labels": {key: ["1" if part == "validation" else "2"] for key in split[part]},
    } for part in pipeline.SPLITS}
    write_json(data / "manifests" / "sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "mapping"}}})
    write_json(data / "labels" / "manifest.json", {key: json_hash(value) for key, value in references.items()})
    for part in ("development", "validation"):
        write_json(data / "labels" / f"{part}.json", references[part])

    cal = pipeline.run_benchmark(tmp_path, data, config, mode="mock", api_key=None, phase="calibration")
    run_id = cal["run_id"]
    with pytest.raises(FileNotFoundError, match="threshold.json"):
        pipeline.run_benchmark(tmp_path, data, config, mode="mock", api_key=None, phase="test", resume_id=run_id)
    frozen = evaluate_benchmark(tmp_path, data, run_id, "calibration")
    assert set(frozen["splits"]) == {"development", "validation"}
    assert frozen["threshold"]["threshold"] == 1
    test = pipeline.run_benchmark(tmp_path, data, config, mode="mock", api_key=None, phase="test", resume_id=run_id)
    assert test["valid_assessments"] == 1

    write_json(data / "labels" / "test.json", references["test"])
    report = evaluate_benchmark(tmp_path, data, run_id, "test")
    assert report["threshold"] == frozen["threshold"]
    assert report["splits"]["test"]["at_frozen_threshold"]["micro_f1"] == 0
    assert report["splits"]["test"]["coin_flip_baseline"]["recall"] == .5
    full_report = evaluate_benchmark(tmp_path, data, run_id, "full")
    assert "threshold" not in full_report
    full = full_report["summary"]
    assert full["target_controls"] == full["valid_assessments"] == full["filter_agreement"]["valid_filters"] == 7
    assert full["threshold_agreement"][0]["recall"] == 1
    assert len(full["threshold_agreement"]) == 11
