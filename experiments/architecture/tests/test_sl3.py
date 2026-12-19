import io
import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from openpyxl import Workbook
from pydantic import ValidationError

from src import architecture, baseline, phase4
from src.architecture_eval import score_run, score_thresholds
from src.pairwise_protocol import freeze_pairwise_protocol, run_pairwise_test
from src.compare_enhancements import comparison_scores, reference_provenance
from src.config import load_config
from src.control_inputs import ENHANCEMENTS_FILE, prepare_control_inputs
from src.evaluate import aggregate, evaluate, score
from src.ingest import COLUMNS, build_enhancement_bundles, read_controls, read_references
from src.run_log import read_events
from src.schemas import (AppendixContext, Assessment, Candidate, Category, Control, EvidenceAssessment, PublicBenchmark,
                         ScoreProjection, json_hash, write_json)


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


def test_enhancement_bundles_keep_base_ids_and_use_public_input_only(tmp_path, public, monkeypatch):
    data = tmp_path / "data"
    controls_path = tmp_path / "SL3_controls.xlsx"
    rows = [(i, f"AC-{i}", "Administration", "Office approval", "Get approval.", None, "Keep a record.")
            for i in (1, 2, 3, 4, 10)]
    rows.extend([
        (6, "AC-1 (3) ", "Administration", "Exception approval", "Review exceptions.", "Keep the rationale.", "Record exceptions."),
        (7, "AC-10 (1)", "Administration", "Quarterly review", "Review files quarterly.", None, None),
    ])
    controls_path.write_bytes(workbook("Sheet1", COLUMNS, rows))
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def check_public(path):
        assert "labels" not in path.parts and path.name != "SL3_mappings.xlsx"

    def public_bytes(path):
        check_public(path)
        return read_bytes(path)

    def public_text(path, *args, **kwargs):
        check_public(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", public_bytes)
    monkeypatch.setattr(Path, "read_text", public_text)
    built = build_enhancement_bundles(controls_path, data)
    assert (built["base_controls"], built["enhancement_rows"]) == (5, 2)
    artifact = json.loads((data / "processed" / ENHANCEMENTS_FILE).read_text())
    assert artifact["by_base_id"]["AC-1"][0]["control_id"] == "AC-1 (3) "
    controls, _ = read_controls(controls_path.read_bytes())
    public.controls = controls
    public.controls_sha256 = built["controls_sha256"]
    ids = [control.example_id for control in controls]
    write_json(data / "processed" / "sl3.json", public.model_dump(mode="json"))
    write_json(data / "splits" / "sl3.json", {"smoke": ids, "development": ids})

    base, _ = prepare_control_inputs(public, data, "base_only")
    augmented, _ = prepare_control_inputs(public, data, "base_with_enhancements")
    assert set(base) == set(augmented) == set(ids)
    by_control_id = {control.control_id: control for control in augmented.values()}
    assert by_control_id["AC-2"] == base[by_control_id["AC-2"].example_id]
    assert by_control_id["AC-1"].passages["enhancement.AC-1 (3).sl3_text"] == "Record exceptions."
    assert by_control_id["AC-10"].passages["enhancement.AC-10 (1).nist_description"] == "Review files quarterly."

    original_mock = baseline.mock_reply

    def mock(request):
        message = json.loads(request.content)["messages"][0]["content"]
        payload = json.loads(message.rsplit("\n\n", 1)[1])
        assert set(payload) == {"example_id", "control", "rand_appendix_a"}
        assert payload["example_id"] == by_control_id["AC-1"].example_id
        assert payload["control"]["passages"] == by_control_id["AC-1"].passages
        assert payload["rand_appendix_a"] == public.context.model_dump(mode="json")
        assert "Review files quarterly." not in message
        return original_mock(request)

    monkeypatch.setattr(baseline, "mock_reply", mock)
    config = load_config(Path("configs/sl3-development-terra-medium-enhancements.yaml"))
    result = baseline.run_baseline(tmp_path, data, config, mode="mock", api_key=None, limit=1)
    assert result["valid_assessments"] == 1 and result["control_input_mode"] == "base_with_enhancements"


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


def test_starred_only_provenance_and_masking_are_pair_specific():
    reference = {"mapping_sha256": "fixture", "labels": {"a": ["1", "2"], "b": ["1"]}}
    entries = [
        {"example_id": "a", "label_id": "1", "raw_token": "AC-1*", "starred": True},
        {"example_id": "a", "label_id": "2", "raw_token": "AC-1*", "starred": True},
        {"example_id": "a", "label_id": "2", "raw_token": "AC-1", "starred": False},
        {"example_id": "b", "label_id": "1", "raw_token": "AC-2", "starred": False},
        {"example_id": "held-out", "label_id": "1", "raw_token": "AC-3*", "starred": True},
    ]
    provenance = reference_provenance(entries, reference)
    assert provenance["annotations"] == entries[:-1]
    assert provenance["starred_only"] == {"a": ["1"], "b": []}
    results = comparison_scores(
        ["a", "b"], {"a": {"1", "3"}, "b": {"1"}},
        {key: set(values) for key, values in reference["labels"].items()},
        {key: set(values) for key, values in provenance["starred_only"].items()},
        {"1", "2", "3"},
    )
    assert results["starred_only"] == {"matched": 1, "reference_pairs": 1, "recall": 1.0}
    assert results["other_mappings"] == {"matched": 1, "reference_pairs": 2, "recall": .5}
    masked = results["masked_starred_only"]
    assert (masked["tp"], masked["fp"], masked["fn"], masked["tn"]) == (1, 1, 1, 2)
    assert masked["macro_f1"] == 1 / 3 and masked["mean_jaccard"] == .5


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


def test_evidence_only_assessment_and_legacy_explanation(public):
    control = public.controls[0]
    relationship = {"label_id": "1", "evidence_ids": ["sl3_text"]}
    payload = {"example_id": control.example_id, "relationships": [relationship]}
    result = EvidenceAssessment.model_validate(payload)
    assert result.model_dump() == payload
    assert baseline.check_assessment(result, control, {"1"}) is None

    relationship["explanation"] = ""
    with pytest.raises(ValidationError):
        EvidenceAssessment.model_validate(payload)
    legacy = Assessment.model_validate(payload)
    assert baseline.check_assessment(legacy, control, {"1"}) == "empty_explanation"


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


def test_development_scoring_counts_failed_controls_and_keeps_coverage_separate(public):
    first, second = [control.example_id for control in public.controls[:2]]
    finished = {
        first: {"status": "ok", "assessment": {"example_id": first, "relationships": []},
                "attempt_count": 1, "latency_ms": 1},
        second: {"status": "parse_error", "attempt_count": 1, "latency_ms": 1},
    }
    result = aggregate([first, second], {first, second}, finished, {first: [], second: ["1"]}, public, development=True)
    assert result["coverage"] == result["failure_rate"] == .5
    assert result["exact_set_agreement_valid"] == 1.0
    assert result["agreement"]["mean_jaccard"] == 1.0
    inclusive = result["failure_inclusive"]
    assert inclusive["exact_set_agreement"] == inclusive["mean_jaccard"] == .5
    assert inclusive["missed_reference_positives_from_failures"] == 1
    assert inclusive["recall"] == inclusive["micro_f1"] == 0.0


def test_development_frequency_comparator_excludes_the_scored_control(public):
    targets = [control.example_id for control in public.controls[:2]]
    finished = {key: {"status": "ok", "assessment": {"example_id": key, "relationships": []},
                      "attempt_count": 1, "latency_ms": 1} for key in targets}
    result = aggregate(targets, set(targets), finished, {targets[0]: [], targets[1]: ["1"]}, public, development=True)
    frequency = result["comparators"]["leave_one_out_frequency"]
    assert (frequency["tp"], frequency["fp"], frequency["fn"]) == (0, 1, 1)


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
        public_payload = json.loads(payload["messages"][-1]["content"].rsplit("\n\n", 1)[1])
        assert set(public_payload) == {"example_id", "control", "rand_appendix_a"}
        assert public_payload["rand_appendix_a"] == public.context.model_dump(mode="json")
        assert payload["response_format"]["json_schema"]["strict"] is True
        assert payload["response_format"]["json_schema"]["name"] == "EvidenceAssessment"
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


def test_development_reuses_verified_smoke_and_runs_only_uncached_controls(tmp_path, public, monkeypatch):
    data = tmp_path / "data"
    smoke = [control.example_id for control in public.controls]
    extra = public.controls[0].model_copy(update={"example_id": "SL3-0006", "control_id": "AC-6", "source_row": 7})
    public.controls.append(extra)
    write_json(data / "processed" / "sl3.json", public.model_dump(mode="json"))
    write_json(data / "splits" / "sl3.json", {"smoke": smoke, "development": [*smoke, extra.example_id]})
    requests = []
    original_mock = baseline.mock_reply

    def mock(request):
        payload = json.loads(request.content)
        content = json.loads(payload["messages"][0]["content"].rsplit("\n\n", 1)[1])
        assert set(content) == {"example_id", "control", "rand_appendix_a"}
        requests.append(content["example_id"])
        return original_mock(request)

    monkeypatch.setattr(baseline, "mock_reply", mock)
    config = load_config(Path("configs/sl3-smoke.yaml"))
    first = baseline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=1)
    smoke_id = first["run_id"]
    baseline.run_smoke(tmp_path, data, config, mode="mock", api_key=None, limit=5, resume_id=smoke_id)

    development_config = config.model_copy(update={
        "max_requests": 1, "provider": config.provider.model_copy(update={"concurrency": 2}),
    })
    kwargs = dict(mode="mock", api_key=None, split_name="development", reuse_smoke_id=smoke_id)
    development = baseline.run_baseline(tmp_path, data, development_config, **kwargs)
    assert (development["valid_assessments"], development["reused_assessments"]) == (6, 5)
    replayed = baseline.run_baseline(tmp_path, data, development_config, **kwargs, resume_id=development["run_id"])
    assert replayed == development and requests == [*smoke, extra.example_id]
    events = read_events(tmp_path / "runs" / development["run_id"])
    assert sum(row["event"] == "attempt_started" for row in events) == 1
    assert {row["source_run_id"] for row in events if row["event"] == "assessment_reused"} == {smoke_id}


def test_validation_runs_only_validation_controls_and_fits_frequency_on_development(tmp_path, public, monkeypatch):
    data = tmp_path / "data"
    development = [control.example_id for control in public.controls]
    validation, test = "SL3-0006", "SL3-0007"
    public.controls.extend(public.controls[0].model_copy(update={"example_id": key}) for key in (validation, test))
    write_json(data / "processed" / "sl3.json", public.model_dump(mode="json"))
    split_path = data / "splits" / "sl3.json"
    split = {"smoke": development, "development": development, "validation": [development[0]], "test": [test]}
    write_json(split_path, split)
    config = load_config(Path("configs/sl3-validation-terra-medium.yaml"))
    kwargs = dict(mode="mock", api_key=None, split_name="validation")
    with pytest.raises(ValueError, match="overlap"):
        baseline.run_baseline(tmp_path, data, config, **kwargs)

    split["validation"] = [validation]
    split_path.write_text(json.dumps(split), encoding="utf-8")
    original_mock = baseline.mock_reply

    def mock(request):
        message = json.loads(request.content)["messages"][0]["content"]
        assert json.loads(message.rsplit("\n\n", 1)[1])["example_id"] == validation
        return original_mock(request)

    monkeypatch.setattr(baseline, "mock_reply", mock)
    run = baseline.run_baseline(tmp_path, data, config, **kwargs)
    assert run["split"] == "validation" and run["valid_assessments"] == 1

    common = {"mapping_sha256": "mapping-fixture", "split_sha256": json_hash(split)}
    dev_reference = {**common, "labels": {key: [] for key in development}}
    val_reference = {**common, "labels": {validation: ["1"]}}
    write_json(data / "labels" / "development.json", dev_reference)
    write_json(data / "labels" / "validation.json", val_reference)
    write_json(data / "labels" / "manifest.json", {
        "development": json_hash(dev_reference), "validation": json_hash(val_reference),
    })
    write_json(data / "manifests" / "sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "mapping-fixture"}}})
    scorecard = evaluate(tmp_path, data, run["run_id"])
    assert scorecard["validation_reference_sha256"] == json_hash(val_reference)
    assert scorecard["frequency_training_reference_sha256"] == json_hash(dev_reference)
    assert scorecard["comparators"]["development_frequency"]["fn"] == 1


def test_held_out_freeze_public_inference_and_completion_gate(tmp_path, public, monkeypatch):
    development = [control.example_id for control in public.controls]
    validation, held_out = ["SL3-0006"], ["SL3-0007", "SL3-0008"]
    public.controls.extend(public.controls[0].model_copy(update={"example_id": key}) for key in validation + held_out)
    split = {"smoke": development, "development": development, "validation": validation, "test": held_out}
    monkeypatch.setattr(phase4, "SPLIT_COUNTS", {"development": 5, "validation": 1, "test": 2})
    data, staging = tmp_path / "data", tmp_path / "public"
    for directory in (data, staging):
        write_json(directory / "processed" / "sl3.json", public.model_dump(mode="json"))
        write_json(directory / "splits" / "sl3.json", split)
    references = {name: {"mapping_sha256": "fixture", "split_sha256": json_hash(split),
                         "labels": {key: ["1"] for key in split[name]}} for name in phase4.SPLIT_COUNTS}
    for name in ("development", "validation"):
        write_json(data / "labels" / f"{name}.json", references[name])
    write_json(data / "labels" / "manifest.json", {name: json_hash(ref) for name, ref in references.items()})
    write_json(data / "manifests" / "sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "fixture"}}})
    seen = []

    def transport(request):
        message = json.loads(request.content)["messages"][0]["content"]
        key = json.loads(message.rsplit("\n\n", 1)[1])["example_id"]
        seen.append(key)
        if key == held_out[1]:
            return httpx.Response(503)
        return baseline.mock_reply(request)

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(transport))
    validation_config = load_config(Path("configs/sl3-validation-terra-medium.yaml"))
    test_config = load_config(Path("configs/sl3-test-terra-medium.yaml")).model_copy(update={"max_requests": 2})
    runtime = dict(mode="live", api_key="fixture-key")
    validation_run = baseline.run_baseline(tmp_path, staging, validation_config, split_name="validation", **runtime)
    frozen = phase4.freeze_protocol(tmp_path, data, test_config, validation_run["run_id"])
    assert phase4.freeze_protocol(tmp_path, data, test_config, validation_run["run_id"]) == frozen
    assert not (data / "labels" / "test.json").exists()
    with pytest.raises(ValueError, match="changed after the protocol freeze"):
        phase4.run_held_out(tmp_path, staging, test_config.model_copy(update={"max_reserved_cost_usd": Decimal("16")}),
                            **runtime)
    run = phase4.run_held_out(tmp_path, staging, test_config, **runtime)
    assert phase4.run_held_out(tmp_path, staging, test_config, **runtime) == run
    assert sorted(seen) == sorted(validation + held_out)
    assert not (staging / "labels").exists()

    events_path = tmp_path / "runs" / run["run_id"] / "events.jsonl"
    complete = events_path.read_text()
    events_path.write_text("\n".join(line for line in complete.splitlines()
                                     if json.loads(line)["event"] != "assessment_finished") + "\n")
    with pytest.raises(ValueError, match="before opening test references"):
        evaluate(tmp_path, data, run["run_id"])
    events_path.write_text(complete)
    write_json(data / "labels" / "test.json", references["test"])
    metrics = evaluate(tmp_path, data, run["run_id"])
    assert metrics["valid_assessments"] == 1 and metrics["provider_attempts"] == 2
    assert metrics["failure_inclusive"]["missed_reference_positives_from_failures"] == 1
    assert metrics["comparators"]["scored_controls"] == 2
    assert metrics["comparators"]["development_frequency"]["micro_f1"] == 1


def test_explicit_decisions_require_expected_id_once_and_strict_boolean(public):
    control = public.controls[0]
    make = architecture.CandidateDecision
    good = [make(label_id=str(i), relevant=False, evidence_ids=[], justification="Fixture.") for i in range(1, 32)]
    candidates = [decision.label_id for decision in good]
    validate = lambda items: architecture.decisions_error(control.example_id, items, control, candidates)
    assert validate(good) is None
    assert validate(good[:-1]) == "missing_label_id"
    assert validate(good + [good[0]]) == "duplicate_label_id"
    assert validate(good + [good[0].model_copy(update={"label_id": "32"})]) == "unexpected_label_id"
    assert architecture.decisions_error(control.example_id, [good[1]], control, ["1"]) == "unexpected_label_id"
    assert architecture.decisions_error("other", good, control, candidates) == "example_id_mismatch"
    with pytest.raises(ValidationError):
        make(label_id="1", relevant="false", evidence_ids=[], justification="Fixture.")


@pytest.mark.parametrize("score", [-1, 11, 7.0, "7", True])
def test_pairwise_score_requires_an_integer_in_range(score):
    with pytest.raises(ValidationError):
        architecture.NumericDecision(label_id="1", score=score, justification="Fixture.")


@pytest.mark.parametrize("candidate_count", [2, 31])
def test_architectures_use_same_control_project_same_predictions_and_resume(tmp_path, public, monkeypatch, candidate_count):
    public.context.candidates.extend(public.context.candidates[0].model_copy(update={"id": str(i)})
                                     for i in range(2, candidate_count + 1))
    data = tmp_path / "public"
    targets = [control.example_id for control in public.controls]
    split = {"smoke": targets, "development": targets}
    write_json(data / "processed/sl3.json", public.model_dump(mode="json"))
    write_json(data / "splits/sl3.json", split)
    b_config = load_config(Path("configs/sl3-exhaustive-terra-medium.yaml"))
    c_config = load_config(Path("configs/sl3-pairwise-terra-medium.yaml")).model_copy(
        update={"max_requests": 5 * candidate_count},
    )
    write_json(tmp_path / architecture.INPUTS_PATH, {
        **architecture.public_fingerprints(data, public, split), "control_input_mode": "base_only",
        "provider_signature": architecture.provider_signature(b_config),
        "relevance_rubric_sha256": json_hash(architecture.RUBRIC),
    })
    context = public.context.model_dump(mode="json")
    expected = json.loads(baseline.build_messages(public.controls[0], context)[0]["content"].rsplit("\n\n", 1)[1])
    sent = []
    mock = architecture.mock_decision_reply

    def reply(request):
        payload = json.loads(request.content)
        text = payload["messages"][0]["content"]
        prompt, source = text.rsplit("\n\n", 1)
        request_input = json.loads(source)
        if payload["response_format"]["json_schema"]["name"] == "NumericPairAssessment":
            attack_vector = request_input["attack_vector"]
            selected = next(candidate for candidate in context["candidates"] if candidate["id"] == attack_vector["id"])
            assert prompt == architecture.PAIRWISE_INSTRUCTIONS
            assert "evidence_ids" not in json.dumps(payload["response_format"])
            assert request_input == {
                "example_id": expected["example_id"], "control": expected["control"],
                "attack_vector": {key: selected[key] for key in ("id", "name", "definition")},
            }
        else:
            assert request_input == expected
        response = mock(request).json()
        output = json.loads(response["choices"][0]["message"]["content"])
        decisions = output.get("assessments") or [output["decision"]]
        for decision in decisions:
            if decision["label_id"] == "1":
                if "score" in decision:
                    decision["score"] = 7
                else:
                    decision.update(relevant=True, evidence_ids=["sl3_text"])
        sent.append([decision["label_id"] for decision in decisions])
        response["choices"][0]["message"]["content"] = json.dumps(output)
        return httpx.Response(200, json=response)

    monkeypatch.setattr(architecture, "mock_decision_reply", reply)
    options = dict(mode="mock", api_key=None)
    b_run = architecture.run_decisions(tmp_path, data, b_config, through="one", **options)
    options["architecture"] = "pairwise"
    c_run = architecture.run_decisions(tmp_path, data, c_config, through="pair", **options)
    c_id = c_run["run_id"]
    assert c_run["valid_requests"] == 1
    c_run = architecture.run_decisions(tmp_path, data, c_config, through="one", resume_id=c_id, **options)
    assert c_run["valid_requests"] == candidate_count
    assert architecture.run_decisions(tmp_path, data, c_config, through="one", resume_id=c_id, **options) == c_run
    assert len(sent) == candidate_count + 1
    assert {item[0] for item in sent[1:]} == {str(i) for i in range(1, candidate_count + 1)}
    assert not (data / "labels").exists()

    outcomes = []
    key = targets[0]
    candidates = [candidate.id for candidate in public.context.candidates]
    for pairwise, run in ((False, b_run), (True, c_run)):
        path = tmp_path / "runs" / run["run_id"]
        meta = architecture.read_json(path / "metadata.json")
        events = read_events(path)
        jobs = architecture.work_items([key], candidates, pairwise)
        messages = {job: architecture.decision_messages(public.controls[0], public.context.model_dump(mode="json"), job[1])
                    for job in jobs}
        started, finished = architecture.decision_events(events, meta, messages)
        with pytest.raises(ValueError, match="duplicate decision result"):
            architecture.decision_events(events + [events[-1]], meta, messages)
        controls = {key: public.controls[0]}
        threshold = 7 if pairwise else None
        if pairwise:
            interrupted = {job: row for job, row in finished.items() if job != jobs[-1]}
            _, records = architecture.assessment_records(controls, candidates, started, interrupted, pairwise,
                                                         threshold=threshold)
            assert records[key]["status"] == "incomplete_decisions" and records[key]["assessment"] is None
            interrupted[jobs[-1]] = {**finished[jobs[-1]], "status": "timeout", "decisions": None}
            _, records = architecture.assessment_records(controls, candidates, started, interrupted, pairwise,
                                                         threshold=threshold)
            assert records[key]["assessment"] is None
            assert len({architecture.request_key(meta, job) for job in jobs}) == len(jobs)
            original = architecture.request_key(meta, jobs[0])
            for field in ("config_sha256", "prompt_version"):
                assert architecture.request_key({**meta, field: "changed"}, jobs[0]) != original
            changed = deepcopy(meta)
            changed["provenance"]["inputs_sha256"] = "changed input scope or context"
            assert architecture.request_key(changed, jobs[0]) != original
        started_controls, records = architecture.assessment_records(controls, candidates, started, finished, pairwise,
                                                                    threshold=threshold)
        evidence = [] if pairwise else ["sl3_text"]
        assert records[key]["assessment"]["relationships"] == [{"label_id": "1", "evidence_ids": evidence}]
        schema = ScoreProjection if pairwise else EvidenceAssessment
        outcomes.append(aggregate([key], started_controls, records, {key: ["1"]}, public,
                                  assessment_schema=schema)["agreement"])
    assert outcomes[0] == outcomes[1] and outcomes[0]["micro_f1"] == 1.0

    eval_data = tmp_path / "evaluation"
    write_json(eval_data / "processed/sl3.json", public.model_dump(mode="json"))
    write_json(eval_data / "splits/sl3.json", split)
    reference = {"mapping_sha256": "fixture", "split_sha256": json_hash(split),
                 "labels": {key: ["1"] for key in targets}}
    write_json(eval_data / "labels/development.json", reference)
    write_json(eval_data / "labels/manifest.json", {"development": json_hash(reference)})
    write_json(eval_data / "manifests/sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "fixture"}}})
    thresholds = score_thresholds(tmp_path, eval_data, c_id, [7, 8], limit=1)
    at_seven, at_eight = thresholds["thresholds"]
    assert at_seven["agreement"]["micro_f1"] == 1.0
    assert at_eight["agreement"]["micro_f1"] == 0.0
    assert thresholds["valid_assessments"] == 1
    assert thresholds["provider_attempts"] == candidate_count and len(sent) == candidate_count + 1


def test_luna_pairwise_development_run_scores_the_full_saved_cohort(tmp_path, public):
    public.controls.extend(public.controls[0].model_copy(update={"example_id": f"SL3-{i:04d}"})
                           for i in range(6, 21))
    public.context.candidates.append(public.context.candidates[0].model_copy(update={"id": "2"}))
    targets = [control.example_id for control in public.controls]
    split = {"smoke": targets[5:10], "development": targets}
    stage = tmp_path / "public"
    data = tmp_path / "evaluation"
    for directory in (stage, data):
        write_json(directory / "processed/sl3.json", public.model_dump(mode="json"))
        write_json(directory / "splits/sl3.json", split)
    smoke_config = load_config(Path("configs/sl3-pairwise-terra-medium.yaml"))
    config = load_config(Path("configs/sl3-pairwise-development-luna.yaml")).model_copy(update={"max_requests": 40})
    write_json(tmp_path / architecture.INPUTS_PATH, {
        **architecture.public_fingerprints(stage, public, split), "control_input_mode": "base_only",
        "provider_signature": architecture.provider_signature(smoke_config),
        "relevance_rubric_sha256": json_hash(architecture.RUBRIC),
    })
    kwargs = dict(mode="mock", api_key=None, architecture="pairwise")
    with pytest.raises(ValueError, match="frozen smoke comparison"):
        architecture.run_decisions(tmp_path, stage, config, through="pair", **kwargs)
    kwargs["split_name"] = "development"
    pilot = architecture.run_decisions(tmp_path, stage, config, through="pair", **kwargs)
    run_id = pilot["run_id"]
    architecture.run_decisions(tmp_path, stage, config, through="one", resume_id=run_id, **kwargs)
    final = architecture.run_decisions(tmp_path, stage, config, through="all", resume_id=run_id, **kwargs)
    assert final["valid_requests"] == 40 and not (stage / "labels").exists()

    reference = {"mapping_sha256": "fixture", "split_sha256": json_hash(split),
                 "labels": {key: ["1"] for key in targets}}
    write_json(data / "labels/development.json", reference)
    write_json(data / "labels/manifest.json", {"development": json_hash(reference)})
    write_json(data / "manifests/sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "fixture"}}})
    report = score_thresholds(tmp_path, data, run_id, [3, 7])
    assert report["model_requested"] == "gpt-6-luna" and report["split"] == "development"
    assert report["valid_assessments"] == 20 and report["provider_attempts"] == 40
    assert report["thresholds"][0]["agreement"]["fn"] == 20


def test_pairwise_cutoff_freezes_on_validation_before_test_labels_open(tmp_path, public, monkeypatch):
    development = [row.example_id for row in public.controls]
    validation = ["SL3-0006", "SL3-0007"]
    test = ["SL3-0008", "SL3-0009"]
    public.controls.extend(public.controls[0].model_copy(update={"example_id": key}) for key in validation + test)
    public.context.candidates.append(public.context.candidates[0].model_copy(update={"id": "2"}))
    split = {"smoke": development, "development": development, "validation": validation, "test": test}
    stage, data = tmp_path / "public", tmp_path / "evaluation"
    for directory in (stage, data):
        write_json(directory / "processed/sl3.json", public.model_dump(mode="json"))
        write_json(directory / "splits/sl3.json", split)

    config = load_config(Path("configs/sl3-pairwise-development-luna.yaml")).model_copy(update={"max_requests": 4})
    write_json(tmp_path / architecture.INPUTS_PATH, {
        **architecture.public_fingerprints(stage, public, split), "control_input_mode": "base_only",
        "provider_signature": architecture.provider_signature(config),
        "relevance_rubric_sha256": json_hash(architecture.RUBRIC),
    })
    refs = {name: {"mapping_sha256": "fixture", "split_sha256": json_hash(split),
                   "labels": {key: ["1"] for key in split[name]}} for name in ("development", "validation", "test")}
    for name in ("development", "validation"):
        write_json(data / f"labels/{name}.json", refs[name])
    write_json(data / "labels/manifest.json", {name: json_hash(ref) for name, ref in refs.items()})
    write_json(data / "manifests/sources.json", {"sources": {"SL3_mappings.xlsx": {"sha256": "fixture"}}})
    sent = []

    def reply(request):
        response = architecture.mock_decision_reply(request).json()
        output = json.loads(response["choices"][0]["message"]["content"])
        decision = output["decision"]
        decision["score"] = 5 if decision["label_id"] == "1" else 3
        sent.append((output["example_id"], decision["label_id"]))
        response["choices"][0]["message"]["content"] = json.dumps(output)
        return httpx.Response(200, json=response)

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(reply))
    options = dict(mode="live", api_key="fixture-key")
    with pytest.raises(FileNotFoundError):
        run_pairwise_test(tmp_path, stage, config, **options)
    val_run = architecture.run_decisions(tmp_path, stage, config, through="all", architecture="pairwise",
                                         split_name="validation", **options)
    protocol = freeze_pairwise_protocol(tmp_path, data, config, val_run["run_id"])
    assert protocol["minimum_mapping_score"] == 5
    assert not (data / "labels/test.json").exists()
    test_run = run_pairwise_test(tmp_path, stage, config, **options)
    assert run_pairwise_test(tmp_path, stage, config, **options) == test_run
    run_id = test_run["run_id"]
    assert {key for key, _ in sent[:4]} == set(validation)
    assert {key for key, _ in sent[4:]} == set(test) and len(sent) == 8
    with pytest.raises(ValueError, match="frozen threshold"):
        score_run(tmp_path, data, run_id, "pairwise", threshold=3)

    events = tmp_path / "runs" / run_id / "events.jsonl"
    complete = events.read_text()
    events.write_text("\n".join(line for line in complete.splitlines()
                                if json.loads(line)["event"] != "decision_finished") + "\n")
    with pytest.raises(ValueError, match="before opening test references"):
        score_run(tmp_path, data, run_id, "pairwise")
    events.write_text(complete)
    write_json(data / "labels/test.json", refs["test"])
    report, _ = score_run(tmp_path, data, run_id, "pairwise")
    assert report["target_controls"] == 2 and report["provider_attempts"] == 4
    assert report["minimum_mapping_score"] == 5 and report["agreement"]["micro_f1"] == 1.0
