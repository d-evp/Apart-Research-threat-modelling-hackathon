import io
import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from src import baseline
from src.config import load_config
from src.evaluate import aggregate, score
from src.ingest import COLUMNS, read_controls, read_references
from src.run_log import read_events
from src.schemas import AppendixContext, Assessment, Candidate, Category, Control, PublicBenchmark, write_json


def workbook(sheet: str, headers: tuple, rows: list[tuple]) -> bytes:
    book = Workbook()
    page = book.active
    page.title = sheet
    page.append(headers)
    for row in rows:
        page.append(row)
    output = io.BytesIO()
    book.save(output)
    return output.getvalue()


@pytest.fixture
def public() -> PublicBenchmark:
    return PublicBenchmark(
        controls_sha256="fixture-controls", taxonomy_sha256="fixture-taxonomy",
        controls=[Control(
            example_id=f"SL3-{i:04d}", control_id=f"AC-{i}", source_row=i + 1,
            family="Purchasing", title="Office purchases",
            passages={"nist_description": None, "nist_discussion": None, "sl3_text": "Get approval."},
        ) for i in range(1, 6)],
        context=AppendixContext(
            version="fixture-context", appendix_sha256="fixture-appendix",
            categories=[Category(name="Administration", source_id="F-1", definition="Office policy.")],
            candidates=[Candidate(id="1", category="Administration", name="Approvals",
                                  definition="Obtain approval for office purchases.", source_id="F-1")],
        ),
    )


def test_base_filter_and_reference_normalization():
    controls, excluded = read_controls(workbook("Sheet1", COLUMNS, [
        (1, "AC-1", "Administration", "Approval", "Get permission.\nKeep a record.", None, "Get approval."),
        (2, "AC-1 (1)", "Administration", "Supplement", "Use a reviewed form.", None, "Use a form."),
    ]))
    assert [control.control_id for control in controls] == ["AC-1"]
    assert controls[0].passages["nist_description"] == "Get permission.\nKeep a record."
    assert controls[0].passages["nist_discussion"] is None
    assert excluded == [{"source_row": 3, "control_id": "AC-1 (1)"}]

    headers = ("Attack Category", "Model Weights Attack Vector (MWAV)", "Mitigating SL3 Base Controls\nAccess")
    def references(cell: str) -> bytes:
        return workbook("SL3 Threat Model", headers, [
            ("Administration", "Office  approvals", cell),
            ("Foundational", "Security enabling", "AC-1"),
            ("* = includes applicable supplements", None, None),
        ])

    taxonomy = [{"id": "1", "attack_category": "Administration", "attack_vector": "Office approvals"}]
    labels, audit, counts = read_references(references("AC-1*, AC-1,"), taxonomy, controls)
    assert labels == {controls[0].example_id: ["1"]}
    assert counts["starred_tokens"] == counts["duplicate_pairs"] == counts["empty_tokens"] == counts["normalized_names"] == 1
    assert counts["foundational_tokens"] == 1
    assert audit["entries"][0]["raw_token"] == "AC-1*"
    with pytest.raises(ValueError, match="unresolved reference annotations"):
        read_references(references("AC-1 (1)"), taxonomy, controls)


def test_evaluator_matches_plan_toy_case():
    truth, prediction, labels = set("1347"), set("1237"), set("12345678")
    scored = score([(truth, prediction)], labels)
    assert (scored["tp"], scored["fp"], scored["fn"], scored["tn"]) == (3, 1, 1, 3)
    assert scored["precision"] == scored["recall"] == scored["micro_f1"] == .75
    assert scored["macro_f1"] == .6
    assert scored["macro_labels_defined"] == 5
    assert scored["mean_jaccard"] == .6


def test_evaluator_empty_sets_and_unknown_label():
    scored = score([(set(), set())], {"1", "2"})
    assert scored["tn"] == 2
    assert scored["precision"] is scored["recall"] is scored["micro_f1"] is scored["macro_f1"] is None
    assert scored["mean_jaccard"] == 1.0
    assert score([], {"1"})["mean_jaccard"] is None
    with pytest.raises(ValueError, match="unknown label"):
        score([({"2"}, set())], {"1"})


@pytest.mark.parametrize(("identity", "labels", "evidence", "error"), [
    ("wrong", ["1"], ["sl3_text"], "example_id_mismatch"),
    ("SL3-0001", ["1", "1"], ["sl3_text"], "duplicate_label_id"),
    ("SL3-0001", ["unknown"], ["sl3_text"], "unknown_label_id"),
    ("SL3-0001", ["1"], ["nist_discussion"], "invalid_evidence_ids"),
])
def test_invalid_assessment_is_rejected(public, identity, labels, evidence, error):
    data = {"example_id": identity, "relationships": [
        {"label_id": label, "evidence_ids": evidence, "explanation": "Approval is required."} for label in labels
    ]}
    result = Assessment.model_validate(data)
    assert baseline.check_assessment(result, public.controls[0], {"1"}) == error


def test_missing_and_failed_results_are_not_empty_predictions(public):
    ids = [control.example_id for control in public.controls]
    finished = {
        ids[0]: {"status": "ok", "assessment": {"example_id": ids[0], "relationships": []},
                 "attempt_count": 1, "latency_ms": 1},
        ids[1]: {"status": "parse_error", "attempt_count": 1, "latency_ms": 1},
    }
    result = aggregate(ids, set(ids[:3]), finished, {key: ["1"] for key in ids}, public)
    assert result["statuses"] == {"ok": 1, "parse_error": 1, "interrupted": 1, "missing": 2}
    assert result["coverage"] == .2
    assert result["agreement"]["fn"] == 1


def test_public_only_inference_reuses_context_and_does_not_repeat_initial_request(tmp_path, public, monkeypatch):
    # There is no raw workbook or reference directory in the inference fixture.
    data = tmp_path / "data"
    ids = [control.example_id for control in public.controls]
    write_json(data / "processed" / "sl3.json", public.model_dump(mode="json"))
    write_json(data / "splits" / "sl3.json", {"smoke": ids, "development": ids})
    config = load_config(Path("configs/sl3-smoke.yaml"))
    original_mock = baseline.mock_reply
    requests = []

    def mock(request):
        payload = json.loads(request.content)
        public_payload = json.loads(payload["messages"][-1]["content"].split("\n\n", 1)[1])
        assert set(public_payload) == {"example_id", "control", "rand_appendix_a"}
        assert public_payload["rand_appendix_a"] == public.context.model_dump(mode="json")
        assert payload["response_format"]["json_schema"]["strict"] is True
        assert "tools" not in payload
        requests.append(public_payload["example_id"])
        return original_mock(request)

    monkeypatch.setattr(baseline, "mock_reply", mock)
    first = baseline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=1)
    assert requests == ids[:1]
    resumed = baseline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=5, resume_id=first["run_id"])
    assert resumed["valid_assessments"] == 5
    assert requests == ids
    replayed = baseline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=5, resume_id=first["run_id"])
    assert replayed == resumed and requests == ids
    events = read_events(tmp_path / "runs" / first["run_id"])
    assert [row["request_number"] for row in events if row["event"] == "attempt_started"] == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="run config"):
        baseline.run_smoke(tmp_path, data, config.model_copy(update={"max_requests": 6}),
                           mode="mock", api_key=None, limit=5, resume_id=first["run_id"])


def test_repeated_records_are_rejected(public):
    example_id = public.controls[0].example_id
    event = {"event": "example_started", "example_id": example_id}
    with pytest.raises(ValueError, match="repeated example start"):
        baseline.assessment_events([event, event], [example_id])
