import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any, Literal
from uuid import uuid4

from .config import RunConfig


def run_path(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{32}", run_id):
        raise ValueError("invalid run ID")
    return root / "runs" / run_id


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def git_provenance(root: Path) -> tuple[str | None, bool | None]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "--verify", "HEAD")
    status = git("status", "--porcelain")
    return commit, None if status is None else bool(status)


def redact(value: Any, secret: str | None) -> Any:
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, dict):
        return {redact(k, secret): redact(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    return value


class RunLog:
    def __init__(
        self,
        root: Path,
        config: RunConfig,
        *,
        mode: Literal["mock", "live"],
        prompt_version: str,
        secret: str | None = None,
        provenance: dict[str, Any] | None = None,
        resume_id: str | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self.slots = BoundedSemaphore(config.provider.concurrency)
        self._lock = Lock()
        self._secret = secret
        self._request_count = 0
        self._reserved_usd = Decimal("0")

        now = datetime.now(UTC)
        self.run_id = resume_id or f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
        self.path = run_path(root, self.run_id)
        self.events = self.path / "events.jsonl"
        effective_config = redact(config.model_dump(mode="json"), secret)
        canonical = json.dumps(effective_config, sort_keys=True, separators=(",", ":"))
        self.config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        snapshot = {
            "run_id": self.run_id,
            "mode": mode,
            "model": effective_config["provider"]["model"],
            "prompt_version": prompt_version,
            "config_sha256": self.config_hash,
            "config": effective_config,
            "provenance": redact(provenance, secret),
        }
        if resume_id is not None:
            # The caller holds the run's writer lock during restoration and use.
            recorded = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
            if any(recorded.get(key) != value for key, value in snapshot.items()):
                raise ValueError("run config, mode, prompt or benchmark provenance changed")
            events = read_events(self.path) if self.events.exists() else []
            attempts = [row for row in events if row["event"] == "attempt_started"]
            for number, row in enumerate(attempts, start=1):
                if row["request_number"] != number:
                    raise ValueError("invalid request sequence in the existing run")
                self._reserved_usd += Decimal(row["reservation_usd"])
            self._request_count = len(attempts)
            return

        self.path.mkdir(parents=True, mode=0o700)
        commit, dirty = git_provenance(root)
        with (self.path / "metadata.json").open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    **snapshot,
                    "timestamp_utc": now.isoformat(),
                    "git_commit": commit,
                    "git_dirty": dirty,
                },
                handle,
                indent=2,
            )
            handle.write("\n")

    def reserve(self, generation_id: str) -> str | None:
        """Record an attempt before transport, or return the reason it was blocked."""
        with self._lock:
            if self._request_count >= self.config.max_requests:
                return "request_limit"
            amount = self.config.provider.reservation_usd
            if self._reserved_usd + amount > self.config.max_reserved_cost_usd:
                return "cost_limit"
            request_number = self._request_count + 1
            cumulative = self._reserved_usd + amount
            self._append(
                "attempt_started",
                generation_id=generation_id,
                request_number=request_number,
                reservation_usd=str(amount),
                cumulative_reserved_usd=str(cumulative),
            )
            self._request_count = request_number
            self._reserved_usd = cumulative
            return None

    def record(self, event: str, **fields: Any) -> None:
        with self._lock:
            self._append(event, **fields)

    def _append(self, event: str, **fields: Any) -> None:
        record = redact(fields, self._secret)
        with self.events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "event": event,
                "run_id": self.run_id,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                **record,
            }) + "\n")
