import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Barrier

import httpx
import pytest
from pydantic import ValidationError

from src.config import RunConfig, load_config
from src.prompts import CHECK_MESSAGES, CHECK_PROMPT_VERSION, WeekdayCheck
from src.provider import OpenAICompatibleProvider
from src.run_log import RunLog


@pytest.fixture
def config() -> RunConfig:
    return load_config(Path("configs/smoke.yaml"))


def reply(raw: str = '{"weekday":"Tuesday"}', *, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(200, json={
        "model": "returned-model-version",
        "choices": [{"message": {"content": raw}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    })


def generate(
    run: RunLog, handler: Callable[[httpx.Request], httpx.Response], *, key: str | None = None
):
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(run, client, api_key=key)
        return provider.generate(CHECK_MESSAGES, WeekdayCheck, run.config)


def read_events(run: RunLog) -> list[dict]:
    return [json.loads(line) for line in run.events.read_text().splitlines()]


def test_strict_schema_and_request_metadata(tmp_path, config):
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)

    def handler(request):
        payload = json.loads(request.content)
        assert str(request.url) == str(config.provider.endpoint)
        assert payload["model"] == config.provider.model
        assert payload["messages"] == list(CHECK_MESSAGES)
        assert payload["max_completion_tokens"] == 96
        assert payload["reasoning_effort"] == "none"
        assert payload["service_tier"] == "default"
        assert "temperature" not in payload
        assert "authorization" not in request.headers
        output_schema = payload["response_format"]
        assert output_schema["type"] == "json_schema"
        assert output_schema["json_schema"]["strict"] is True
        assert output_schema["json_schema"]["schema"]["additionalProperties"] is False
        assert output_schema["json_schema"]["schema"]["required"] == ["weekday"]
        assert request.extensions["timeout"]["read"] == 30
        assert [event["event"] for event in read_events(run)] == ["attempt_started"]
        return reply()

    result = generate(run, handler)
    assert result.status == "ok"
    assert result.raw_output == '{"weekday":"Tuesday"}'
    assert result.parsed_output == {"weekday": "Tuesday"}
    assert result.returned_model == "returned-model-version"
    assert result.usage.total_tokens == 15
    assert result.estimated_cost_usd == "0"
    assert result.latency_ms >= 0
    assert (result.attempt_count, result.retry_count) == (1, 0)
    assert [event["event"] for event in read_events(run)] == [
        "attempt_started", "attempt_finished", "generation_finished",
    ]


@pytest.mark.parametrize(("raw", "code"), [
    ("{", "malformed_json"),
    ('{"weekday":"unknown"}', "schema_mismatch"),
    ("{}", "schema_mismatch"),
    ('{"weekday":"Tuesday","extra":true}', "schema_mismatch"),
])
def test_parse_failure_retains_raw_without_prediction(tmp_path, config, raw, code):
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: reply(raw))
    assert (result.status, result.error_code) == ("parse_error", code)
    assert result.raw_output == raw
    assert result.parsed_output is None
    assert (result.attempt_count, result.retry_count) == (1, 0)


@pytest.mark.parametrize(("finish_reason", "status"), [("length", "truncated"), ("content_filter", "refused")])
def test_unfinished_completion_is_not_scored(tmp_path, config, finish_reason, status):
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: reply(finish_reason=finish_reason))
    assert result.status == status
    assert result.parsed_output is None


@pytest.mark.parametrize(("http_status", "error", "status", "code"), [
    (400, {"param": "response_format.json_schema"}, "option_rejected", "response_format"),
    (400, {"param": "temperature"}, "option_rejected", "temperature"),
    (401, {}, "access_blocked", "unauthorized"),
    (429, {"code": "insufficient_quota"}, "access_blocked", "insufficient_quota"),
    (302, {}, "http_error", "request_rejected"),
])
def test_api_rejections_are_logged_without_retry(tmp_path, config, http_status, error, status, code):
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: httpx.Response(
        http_status, headers={"Location": "https://example.invalid"}, json={"error": error},
    ))
    assert (result.status, result.error_code) == (status, code)
    assert result.http_status == http_status
    assert (result.attempt_count, result.retry_count) == (1, 0)


def test_no_credentials_never_contacts_transport(tmp_path, config):
    run = RunLog(tmp_path, config, mode="live", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: pytest.fail("transport contacted without credentials"))
    assert result.status == "credentials_missing"
    assert result.attempt_count == 0
    assert [event["event"] for event in read_events(run)] == ["generation_finished"]


def test_timeouts_and_retries_count_against_run_limit(tmp_path, config, monkeypatch):
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    config = config.model_copy(update={
        "provider": config.provider.model_copy(update={"max_retries": 1}),
        "max_requests": 2, "max_reserved_cost_usd": Decimal("1"),
    })
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)

    def time_out(request):
        raise httpx.ReadTimeout("simulated", request=request)

    result = generate(run, time_out)
    assert result.status == "timeout"
    assert (result.attempt_count, result.retry_count) == (2, 1)
    before = run.events.read_text()
    blocked = generate(run, lambda request: pytest.fail("request limit overrun"))
    assert (blocked.status, blocked.budget_block) == ("budget_blocked", "request_limit")
    assert blocked.attempt_count == 0
    assert run.events.read_text().startswith(before)


def test_retains_initial_failure_when_cost_limit_blocks_retry(tmp_path, config, monkeypatch):
    monkeypatch.setattr("src.provider.sleep", lambda seconds: None)
    config = config.model_copy(update={
        "provider": config.provider.model_copy(update={"max_retries": 1}), "max_requests": 2,
    })
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: httpx.Response(503))
    assert result.status == "transient_http_error"
    assert result.budget_block == "cost_limit"
    assert (result.attempt_count, result.retry_count) == (1, 0)


def test_concurrent_generations_share_one_request_limit(tmp_path, config):
    config = config.model_copy(update={"provider": config.provider.model_copy(update={"concurrency": 2})})
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    start = Barrier(2, timeout=5)

    def worker():
        start.wait()
        return generate(run, lambda request: reply())

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker) for _ in range(2)]
    results = [future.result() for future in futures]
    assert {result.status for result in results} == {"ok", "budget_blocked"}
    assert sum(event["event"] == "attempt_started" for event in read_events(run)) == 1


def test_request_size_cap_blocks_transport_before_reserving(tmp_path, config):
    config = config.model_copy(update={"provider": config.provider.model_copy(update={"max_request_bytes": 1})})
    run = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    result = generate(run, lambda request: pytest.fail("oversized payload contacted transport"))
    assert (result.status, result.budget_block, result.attempt_count) == ("budget_blocked", "request_size_limit", 0)
    assert [event["event"] for event in read_events(run)] == ["generation_finished"]


def test_credentials_are_redacted_from_logs_and_results(tmp_path, config):
    key = "synthetic-key-that-must-not-appear"
    run = RunLog(tmp_path, config, mode="live", prompt_version=CHECK_PROMPT_VERSION, secret=key)

    def handler(request):
        assert request.headers["Authorization"] == f"Bearer {key}"
        return reply(json.dumps({"weekday": "Tuesday", "extra": key}))

    result = generate(run, handler, key=key)
    assert result.status == "parse_error"
    assert "[REDACTED]" in result.raw_output
    assert result.estimated_cost_usd == "0.0000031"
    for path in run.path.iterdir():
        assert key not in path.read_text()


def test_run_metadata_tracks_configuration_and_prompt(tmp_path, config):
    first = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    second = RunLog(tmp_path, config, mode="mock", prompt_version=CHECK_PROMPT_VERSION)
    metadata = json.loads((first.path / "metadata.json").read_text())
    canonical = json.dumps(metadata["config"], sort_keys=True, separators=(",", ":")).encode()
    assert first.run_id != second.run_id
    assert metadata["config_sha256"] == first.config_hash == second.config_hash == hashlib.sha256(canonical).hexdigest()
    assert metadata["model"] == config.provider.model
    assert metadata["mode"] == "mock"
    assert metadata["prompt_version"] == CHECK_PROMPT_VERSION
    assert {"git_commit", "git_dirty", "timestamp_utc"} <= metadata.keys()


@pytest.mark.parametrize("endpoint", ["http://example.org/chat", "https://user:secret@example.org/chat"])
def test_configuration_rejects_insecure_or_credentialed_endpoint(config, endpoint):
    values = config.model_dump(mode="json")
    values["provider"]["endpoint"] = endpoint
    with pytest.raises(ValidationError):
        RunConfig.model_validate(values)
