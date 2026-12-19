import io
import json
from decimal import Decimal
from pathlib import Path

import pytest
from openpyxl import Workbook

from src import pipeline
from src.config import load_config
from src.run_log import RunLog, run_path
from src.schemas import json_hash, write_json
from src.sl5 import read_sl5_controls


def test_sl5_controls_keep_base_and_enhancement_rows():
    workbook = Workbook()
    workbook.active.title = "Sheet1"
    workbook.active.append(("Number", "Control ID", "Family", "Control Name", "NIST 800-53 Control Description",
                            "NIST 800-53 Discussion", "SL5 Enhanced Control Text"))
    workbook.active.append((1, "AC-4", "Access Control", "Control", "Document safeguards.", None, "Review them."))
    workbook.active.append((2, "AC-4(9)", "Access Control", "Enhancement", "Document checks.", "Record results.", "Repeat."))
    stream = io.BytesIO()
    workbook.save(stream)
    controls = read_sl5_controls(stream.getvalue())
    assert [control.control_id for control in controls] == ["AC-4", "AC-4(9)"]
    assert controls[0].passages["nist_discussion"] is None
    assert controls[1].passages == {"nist_description": "Document checks.", "nist_discussion": "Record results.",
                                    "sl5_text": "Repeat."}


def test_sl5_runner_uses_all_vectors_and_resumes(tmp_path, monkeypatch):
    data = tmp_path / "data" / "sl5"
    identifier = "SL5-0001"
    public = {
        "controls_sha256": "controls", "taxonomy_sha256": "taxonomy",
        "controls": [{"example_id": identifier, "control_id": "AC-4(9)", "source_row": 2,
                      "family": "Access Control", "title": "Fixture", "passages": {
                          "nist_description": "Review safeguards.", "nist_discussion": "Record reviews.",
                          "sl5_text": "Review each quarter.",
                      }}],
        "context": {
            "version": "fixture-v1", "appendix_sha256": "appendix", "categories": [],
            "candidates": [{"id": str(item), "category": "Fixture", "name": f"Vector {item}",
                            "definition": f"Fixture definition {item}", "source_id": "A-1"} for item in range(1, 39)],
        },
    }
    write_json(data / "processed" / "sl5.json", public)
    write_json(data / "manifests" / "sources.json", {"public_benchmark_sha256": json_hash(public),
                                                      "smoke_example_ids": [identifier]})
    requests = []
    send = pipeline.mock_reply

    def capture(request):
        requests.append(json.loads(request.content))
        return send(request)

    monkeypatch.setattr(pipeline, "mock_reply", capture)
    config = load_config(Path("configs/sl5-three-stage-terra.yaml"))
    options = {"mode": "mock", "api_key": None, "limit": None, "level": "sl5"}
    result = pipeline.run_three_stage(tmp_path, data, config, **options)
    assert pipeline.run_three_stage(tmp_path, data, config, resume_id=result["run_id"], **options) == result
    assert len(requests) == 3
    for request in requests:
        assert request["model"] == "gpt-6.1-terra" and request["reasoning_effort"] == "low"
        assert "SL5 control" in request["messages"][0]["content"]
        fields = json.loads(request["messages"][1]["content"])
        assert [candidate["id"] for candidate in fields["attack_vectors"]] == list(range(1, 39))
        assert fields["control"]["sl5_enhanced_text"] == "Review each quarter."
    assert result["valid_assessments"] == 1
    path = run_path(tmp_path, result["run_id"], three_stage=True, level="sl5")
    assert path.parent == tmp_path / "runs" / "three-stage" / "sl5"
    rows = json.loads((tmp_path / result["matrix"]).read_bytes())
    assert [row["vector_id"] for row in rows] == list(range(1, 39))
    assert {row["vector_id"] for row in rows if row["score"]} == {1, 2}


@pytest.mark.parametrize(("first", "second"), [("sl3", "sl5"), ("sl5", "sl3")])
def test_sl3_and_sl5_share_the_live_cap(tmp_path, first, second):
    config = load_config(Path("configs/sl5-three-stage-terra.yaml")).model_copy(
        update={"max_reserved_cost_usd": Decimal("0.20")},
    )
    options = {"mode": "live", "prompt_version": "test", "three_stage": True}
    run = RunLog(tmp_path, config, level=first, **options)
    assert run.reserve("interrupted") is None
    next_run = RunLog(tmp_path, config, level=second, **options)
    assert next_run.committed_cost_usd == run.committed_cost_usd
    assert next_run.reserve("would exceed cap") == "cost_limit"
