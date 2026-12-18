"""Append-only, SHA-256 hash-chained JSONL audit trail (SAFETY.md section 4).

Every event is written to ``traces/<run_id>.jsonl`` in append mode and
``flush()`` + ``os.fsync()`` immediately. Records are never rewritten or
truncated. Tampering (field edit, reorder, drop, prev_hash break) is detected
by :func:`verify_chain`.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from src.models import AuditEvent, RiskTier

GENESIS_HASH = "0" * 64


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    return str(obj)


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, UTF-8 safe."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def compute_event_hash(event_without_hash: dict[str, Any]) -> str:
    """SHA-256 over canonical JSON of the event excluding ``event_hash``."""
    payload = {k: v for k, v in event_without_hash.items() if k != "event_hash"}
    return sha256_hex(canonical_json(payload))


def _utcnow_iso() -> datetime:
    return datetime.now(timezone.utc)


class AuditLogger:
    """Append-only JSONL audit logger with a persistent SHA-256 chain."""

    def __init__(
        self,
        traces_dir: str | os.PathLike[str],
        run_id: str | None = None,
        *,
        filename: str | None = None,
    ) -> None:
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid4().hex
        self.path = self.traces_dir / (filename or f"{self.run_id}.jsonl")
        # Resume an existing chain rather than breaking it (append-only).
        self._prev_hash, self._step = self._recover_state()

    # -- internal ---------------------------------------------------------
    def _recover_state(self) -> tuple[str, int]:
        prev_hash = GENESIS_HASH
        last_step = -1
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        prev_hash = str(record.get("event_hash", prev_hash))
                        try:
                            last_step = max(last_step, int(record.get("step_id", last_step)))
                        except (TypeError, ValueError):
                            pass
        return prev_hash, last_step

    # -- public -----------------------------------------------------------
    @property
    def prev_hash(self) -> str:
        return self._prev_hash

    def log(
        self,
        event_type: str,
        *,
        step_id: int | None = None,
        tool_name: str | None = None,
        risk_tier: RiskTier | str | None = None,
        decision: str | None = None,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
        timestamp_utc: datetime | None = None,
    ) -> AuditEvent:
        """Append one event; flush + fsync immediately; return the event."""
        if step_id is None:
            step_id = self._step + 1
        self._step = max(self._step, step_id)

        if risk_tier is not None and not isinstance(risk_tier, RiskTier):
            risk_tier = RiskTier(str(risk_tier))

        event = AuditEvent(
            timestamp_utc=timestamp_utc or _utcnow_iso(),
            run_id=self.run_id,
            step_id=step_id,
            event_type=event_type,
            tool_name=tool_name,
            risk_tier=risk_tier,
            decision=decision,
            reason=reason,
            prev_hash=self._prev_hash,
            event_hash=GENESIS_HASH,  # placeholder; replaced below
            data=data or {},
        )
        payload = event.model_dump(mode="json")
        payload.pop("event_hash", None)
        event_hash = compute_event_hash(payload)
        event.event_hash = event_hash

        line = canonical_json(event.model_dump(mode="json"))
        # Append-only: never open with "w"/truncate. flush + fsync immediately.
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        self._prev_hash = event_hash
        return event

    def read_events(self) -> list[dict[str, Any]]:
        return read_events(self.path)


def read_events(source: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read all JSONL events from a file (skips blank lines)."""
    events: list[dict[str, Any]] = []
    path = Path(source)
    if not path.exists():
        return events
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def verify_chain(source: str | os.PathLike[str] | Iterable[dict[str, Any]]) -> bool:
    """Verify prev_hash linkage AND recompute every event_hash.

    Accepts a JSONL file path or an iterable of event dicts. Returns ``False``
    on any tamper: edited field, broken prev_hash, reorder, drop, or hash
    mismatch. An empty/absent chain is vacuously valid (``True``).
    """
    if isinstance(source, (str, os.PathLike)):
        try:
            events = read_events(source)
        except (OSError, json.JSONDecodeError):
            return False
    else:
        events = list(source)

    prev_hash = GENESIS_HASH
    for event in events:
        if not isinstance(event, dict):
            return False
        if event.get("prev_hash") != prev_hash:
            return False
        stored_hash = event.get("event_hash")
        if not isinstance(stored_hash, str) or not stored_hash:
            return False
        recomputed = compute_event_hash(event)
        if recomputed != stored_hash:
            return False
        prev_hash = stored_hash
    return True
