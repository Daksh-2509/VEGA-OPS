"""Phase-2B tests: multi-trigger kill switch, <250ms hard abort, commit guard.

Run with: ``python -m pytest -q``

Proves that:

- ``KILL.flag`` aborts an in-flight async task inside the 250ms SLA and writes
  one final ``KILL_SWITCH_TRIGGERED`` receipt with a valid SHA-256 audit chain;
- a slow (3-second) write to both ``Storage.add_bill`` and ``save_local_draft``
  commits 0 DB rows and leaves 0 outbox/temp files when killed mid-flight;
- hotkey, SIGINT, and circuit-breaker triggers all use the same abort path;
- repeat triggers write exactly one receipt.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

import src.tools as tools_mod
from src.audit import AuditLogger, verify_chain
from src.kill_switch import (
    TRIGGER_CIRCUIT_BREAKER,
    TRIGGER_HOTKEY,
    TRIGGER_MANUAL,
    TRIGGER_SENTINEL,
    TRIGGER_SIGNAL,
    KillSwitch,
)
from src.storage import KillCheckTriggered, Storage
from src.tools import save_local_draft

SLA_MS = 250.0


def _logger(tmp_path: Path, run_id: str) -> AuditLogger:
    return AuditLogger(tmp_path / "traces", run_id=run_id)


def _kill_events(log: AuditLogger) -> list[dict[str, Any]]:
    return [e for e in log.read_events() if e["event_type"] == "KILL_SWITCH_TRIGGERED"]


async def _inflight_task(ks: KillSwitch, started: asyncio.Event) -> asyncio.Task[Any]:
    async def worker() -> str:
        ks.register_current_task()
        started.set()
        await ks.event.wait()
        return "should-not-finish"

    task = asyncio.create_task(worker())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    return task


async def _expect_cancelled(task: asyncio.Task[Any]) -> float:
    """Await an aborted task; return wall-clock ms spent waiting for it."""
    t0 = time.perf_counter()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=SLA_MS / 1000.0)
    return (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 1. Sentinel + SLA + audit chain
# ---------------------------------------------------------------------------


async def test_kill_flag_aborts_inflight_task_within_sla_and_logs_valid_chain(tmp_path: Path):
    log = _logger(tmp_path, "kill-sentinel")
    ks = KillSwitch(project_root=tmp_path, audit_logger=log)

    async with ks:
        started = asyncio.Event()
        task = await _inflight_task(ks, started)
        assert not ks.is_triggered()
        assert not ks.event.is_set()

        t0 = time.perf_counter()
        (tmp_path / "KILL.flag").write_text("", encoding="utf-8")
        abort_ms = await _expect_cancelled(task)
        total_ms = (time.perf_counter() - t0) * 1000.0

        assert abort_ms < SLA_MS
        assert total_ms < SLA_MS
        assert ks.is_triggered() and ks.event.is_set()
        assert ks.trigger_source == TRIGGER_SENTINEL
        assert ks.latency_ms is not None and 0.0 <= ks.latency_ms < SLA_MS
        assert ks.audit_error is None

        events = log.read_events()
        kills = _kill_events(log)
        assert len(kills) == 1
        receipt = kills[0]
        assert receipt["event_hash"] == events[-1]["event_hash"]  # final event
        assert receipt["decision"] == "KILL_TRIGGERED"
        assert "KILL.flag" in receipt["reason"]
        data = receipt["data"]
        assert data["trigger_source"] == TRIGGER_SENTINEL
        assert data["reason"] == receipt["reason"]
        assert data["writes_after_kill"] == 0
        assert 0.0 <= data["latency_ms"] < SLA_MS
        for field in (
            "timestamp_utc",
            "run_id",
            "step_id",
            "event_type",
            "prev_hash",
            "event_hash",
        ):
            assert field in receipt
        assert verify_chain(log.path) is True


# ---------------------------------------------------------------------------
# 2. Commit-time guard: slow DB + slow file write, killed mid-flight
# ---------------------------------------------------------------------------


def test_slow_writes_commit_nothing_after_kill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log = _logger(tmp_path, "kill-commit-guard")
    ks = KillSwitch(project_root=tmp_path, audit_logger=log)

    db_path = tmp_path / "data" / "guard.db"
    outbox = tmp_path / "outbox" / "drafts"
    db_started = threading.Event()
    db_release = threading.Event()
    file_started = threading.Event()
    file_release = threading.Event()
    STALL_S = 3.0  # simulated slow write; released early once the kill fires

    original_transaction = Storage.transaction

    @contextmanager
    def slow_transaction(self: Storage, kill_check: Any = None) -> Any:
        with original_transaction(self, kill_check=kill_check) as conn:
            db_started.set()
            db_release.wait(STALL_S)
            yield conn

    original_atomic = tools_mod._atomic_write_text

    def slow_atomic(path: Path, text: str, *, kill_check: Any = None) -> Path:
        file_started.set()
        file_release.wait(STALL_S)
        return original_atomic(path, text, kill_check=kill_check)

    monkeypatch.setattr(Storage, "transaction", slow_transaction)
    monkeypatch.setattr(tools_mod, "_atomic_write_text", slow_atomic)

    def do_db_write() -> str | None:
        storage = Storage(db_path, kill_check=ks.is_triggered)
        try:
            storage.add_bill({"vendor": "Slow Co", "amount": Decimal("12.34")})
            return None
        except BaseException as exc:
            return type(exc).__name__
        finally:
            storage.close()

    def do_file_write() -> str | None:
        try:
            asyncio.run(
                save_local_draft(outbox, "slow-draft", "body", kill_check=ks.is_triggered)
            )
            return None
        except BaseException as exc:
            return type(exc).__name__

    async def scenario() -> tuple[str | None, str | None]:
        db_task = asyncio.create_task(asyncio.to_thread(do_db_write))
        file_task = asyncio.create_task(asyncio.to_thread(do_file_write))
        try:
            assert await asyncio.wait_for(asyncio.to_thread(db_started.wait, STALL_S), 5.0)
            assert await asyncio.wait_for(asyncio.to_thread(file_started.wait, STALL_S), 5.0)
            assert not ks.is_triggered()  # both writes are stalled mid-flight

            fired = ks.trigger(TRIGGER_MANUAL, "mid-flight commit guard test")
            assert fired is True
            assert ks.is_triggered()

            # Let both stalled writes reach their commit-time guard.
            db_release.set()
            file_release.set()
            return (
                await asyncio.wait_for(db_task, timeout=5.0),
                await asyncio.wait_for(file_task, timeout=5.0),
            )
        finally:
            db_release.set()
            file_release.set()

    db_outcome, file_outcome = asyncio.run(scenario())

    assert db_outcome == KillCheckTriggered.__name__
    assert file_outcome == KillCheckTriggered.__name__

    # 0 DB rows written, 0 outbox / temp files left behind.
    reader = Storage(db_path)
    try:
        assert reader.count_bills() == 0
        assert reader.list_bills() == []
    finally:
        reader.close()
    assert outbox.exists()
    assert list(outbox.iterdir()) == []
    assert list(outbox.glob("*.tmp")) == []
    assert list(outbox.glob(".*.tmp")) == []

    kills = _kill_events(log)
    assert len(kills) == 1
    assert kills[0]["data"]["writes_after_kill"] == 0
    assert verify_chain(log.path) is True


# ---------------------------------------------------------------------------
# 3. Other triggers + idempotence
# ---------------------------------------------------------------------------


async def test_hotkey_probe_trips_kill_switch(tmp_path: Path):
    log = _logger(tmp_path, "kill-hotkey")
    ks = KillSwitch(project_root=tmp_path, audit_logger=log, hotkey_probe=lambda: "k")

    async with ks:
        assert ks.is_triggered()
        assert ks.trigger_source == TRIGGER_HOTKEY
        assert ks.event.is_set()
        assert _kill_events(log)[0]["data"]["trigger_source"] == TRIGGER_HOTKEY


def test_default_hotkey_probe_is_noop_off_windows_and_without_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ks = KillSwitch(project_root=tmp_path, audit_logger=_logger(tmp_path, "kill-noop"))
    monkeypatch.setattr(os, "name", "posix")
    assert ks._default_hotkey_probe() is None

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert ks._default_hotkey_probe() is None
    assert not ks.is_triggered()


async def test_sigint_handler_cancels_tasks_and_restores_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[int, Any] = {}
    original_signal = signal.signal

    def fake_signal(signum: int, handler: Any) -> Any:
        captured[signum] = handler
        return signal.getsignal(signum)

    monkeypatch.setattr(signal, "signal", fake_signal)
    before = signal.getsignal(signal.SIGINT)
    log = _logger(tmp_path, "kill-signal")
    ks = KillSwitch(project_root=tmp_path, audit_logger=log)

    async with ks:
        handler = captured.get(signal.SIGINT)
        assert handler is not None
        started = asyncio.Event()
        task = await _inflight_task(ks, started)
        handler(signal.SIGINT, None)
        await _expect_cancelled(task)
        assert ks.trigger_source == TRIGGER_SIGNAL
        assert "SIGINT" in ks.reason

    assert signal.getsignal(signal.SIGINT) is before
    assert original_signal is not fake_signal
    assert verify_chain(log.path) is True


async def test_circuit_breaker_trips_on_all_three_limits(tmp_path: Path):
    # Step limit (with an in-flight task to prove cancellation).
    log = _logger(tmp_path, "kill-circuit")
    ks = KillSwitch(
        project_root=tmp_path,
        audit_logger=log,
        max_steps=2,
        token_budget=100_000,
    )
    async with ks:
        started = asyncio.Event()
        task = await _inflight_task(ks, started)
        assert ks.check_budget(step_count=3, tokens_used=1, consecutive_errors=0) is True
        await _expect_cancelled(task)
        assert ks.trigger_source == TRIGGER_CIRCUIT_BREAKER
        assert "MAX_STEPS" in ks.reason

    assert _kill_events(log)[0]["data"]["trigger_source"] == TRIGGER_CIRCUIT_BREAKER

    # Token limit.
    ks_tokens = KillSwitch(
        project_root=tmp_path,
        audit_logger=_logger(tmp_path, "kill-tokens"),
        max_steps=1_000,
        token_budget=10,
    )
    assert ks_tokens.check_budget(step_count=1, tokens_used=11, consecutive_errors=0) is True
    assert "TOKEN_BUDGET" in ks_tokens.reason

    # Consecutive-error limit (inclusive >= 3).
    ks_errors = KillSwitch(
        project_root=tmp_path,
        audit_logger=_logger(tmp_path, "kill-errors"),
        max_steps=1_000,
        token_budget=1_000,
    )
    assert ks_errors.check_budget(step_count=1, tokens_used=1, consecutive_errors=2) is False
    assert ks_errors.check_budget(step_count=1, tokens_used=1, consecutive_errors=3) is True
    assert "consecutive_errors" in ks_errors.reason

    # Internal counters used by the agent loop.
    ks_record = KillSwitch(
        project_root=tmp_path,
        audit_logger=_logger(tmp_path, "kill-record"),
        max_steps=1_000,
        token_budget=1_000,
    )
    assert ks_record.record_step(tokens=1, success=False) is False
    assert ks_record.record_step(tokens=1, success=False) is False
    assert ks_record.record_step(tokens=1, success=False) is True
    assert ks_record.trigger_source == TRIGGER_CIRCUIT_BREAKER


def test_repeated_triggers_write_exactly_one_receipt(tmp_path: Path):
    log = _logger(tmp_path, "kill-idempotent")
    ks = KillSwitch(project_root=tmp_path, audit_logger=log)

    assert ks.trigger(TRIGGER_MANUAL, "first") is True
    assert ks.trigger(TRIGGER_SIGNAL, "second") is False
    assert ks.trigger(TRIGGER_CIRCUIT_BREAKER, "third") is False

    assert ks.trigger_source == TRIGGER_MANUAL
    assert ks.reason == "first"
    kills = _kill_events(log)
    assert len(kills) == 1
    assert kills[0]["data"]["trigger_source"] == TRIGGER_MANUAL
    assert verify_chain(log.path) is True
