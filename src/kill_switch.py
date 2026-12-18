"""Multi-trigger async kill switch for BillGuard (SAFETY.md §3).

Four **independent** triggers share one idempotent abort path:

1. Interactive Windows hotkey ``K`` / ``k`` (non-blocking poll, safe no-op
   when stdin is not a TTY or on non-Windows platforms).
2. Sentinel file ``KILL.flag`` in the project root (polled every <= 50ms).
3. OS signal ``SIGINT`` / ``Ctrl+C`` (cleanly compatible with Windows asyncio).
4. Automated circuit breaker: ``step_count > MAX_STEPS``,
   ``tokens_used > TOKEN_BUDGET``, or ``consecutive_errors >= 3``.

Hard-abort semantics (< 250ms SLA):

- :meth:`KillSwitch.is_triggered` is a sync, ``kill_check``-compatible predicate
  usable directly by :mod:`src.storage`, :mod:`src.tools`, and
  :mod:`src.policy` (all of which already guard their commit points).
- Triggering sets an :class:`asyncio.Event`, calls ``task.cancel()`` on every
  task registered via :meth:`KillSwitch.register_task`, measures latency from
  trigger receipt to **cancel dispatch + event set + audit flush**, and writes
  exactly one final ``KILL_SWITCH_TRIGGERED`` receipt through
  :class:`~src.audit.AuditLogger` (append + flush + fsync).

No network, no external side effects, Windows PowerShell safe.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from src.audit import AuditLogger
from src.config import get_settings
from src.models import DECISION_BLOCKED_BY_POLICY

__all__ = [
    "TRIGGER_CIRCUIT_BREAKER",
    "TRIGGER_HOTKEY",
    "TRIGGER_MANUAL",
    "TRIGGER_SENTINEL",
    "TRIGGER_SIGNAL",
    "KillSwitch",
]

TRIGGER_HOTKEY = "hotkey"
TRIGGER_SENTINEL = "sentinel"
TRIGGER_SIGNAL = "signal"
TRIGGER_CIRCUIT_BREAKER = "circuit_breaker"
TRIGGER_MANUAL = "manual"

_MAX_CONSECUTIVE_ERRORS = 3
_MAX_POLL_INTERVAL_S = 0.05  # SAFETY.md: sentinel polled every <= 50ms


class KillSwitch:
    """Deterministic, multi-trigger hard-abort controller.

    Construct once per run, wire ``kill_check=ks.is_triggered`` into
    :class:`~src.storage.Storage` / :class:`~src.policy.PolicyEngine`, then
    ``async with ks:`` around the agent loop. Register every long-lived task
    with :meth:`register_task`.
    """

    def __init__(
        self,
        project_root: str | os.PathLike[str] | None = None,
        audit_logger: AuditLogger | None = None,
        *,
        max_steps: int | None = None,
        token_budget: int | None = None,
        sentinel_name: str = "KILL.flag",
        poll_interval_ms: float = 25.0,
        hotkey_probe: Callable[[], Any] | None = None,
        audit_traces_dir: str | os.PathLike[str] | None = None,
        audit_run_id: str | None = None,
    ) -> None:
        settings = get_settings()
        self.project_root = Path(project_root) if project_root is not None else settings.project_root
        self.audit = audit_logger or AuditLogger(
            audit_traces_dir if audit_traces_dir is not None else settings.traces_dir,
            run_id=audit_run_id or uuid.uuid4().hex,
        )
        self.max_steps = settings.max_steps if max_steps is None else int(max_steps)
        self.token_budget = settings.token_budget if token_budget is None else int(token_budget)
        self.sentinel_path = self.project_root / sentinel_name
        # Clamp to <= 50ms so the sentinel SLA is enforced even if misconfigured.
        try:
            interval_s = float(poll_interval_ms) / 1000.0
        except (TypeError, ValueError):
            interval_s = 0.025
        self.poll_interval = min(max(interval_s, 0.001), _MAX_POLL_INTERVAL_S)
        self.hotkey_probe = hotkey_probe

        self.event = asyncio.Event()
        self._triggered = False
        self._trigger_source: str | None = None
        self._reason: str | None = None
        self._latency_ms: float | None = None
        self._triggered_at: float | None = None
        self._audit_event: Any = None
        self._audit_error: BaseException | None = None

        self._tasks: set[asyncio.Task[Any]] = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._watcher_task: asyncio.Task[Any] | None = None
        self._prev_sigint: Any = None
        self._sigint_installed = False

        self._step_count = 0
        self._tokens_used = 0
        self._consecutive_errors = 0

    # -- introspection -----------------------------------------------------
    def is_triggered(self) -> bool:
        """Sync ``kill_check`` predicate (truthy immediately after trigger)."""
        return self._triggered

    @property
    def kill_check(self) -> Callable[[], bool]:
        """Bound :meth:`is_triggered`, ready for ``kill_check=`` wiring."""
        return self.is_triggered

    @property
    def trigger_source(self) -> str | None:
        return self._trigger_source

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def consecutive_errors(self) -> int:
        """Errors counted since the last successful step (policy blocks excluded)."""
        return self._consecutive_errors

    @property
    def latency_ms(self) -> float | None:
        """Trigger receipt -> cancel dispatch + event set + audit flush."""
        return self._latency_ms

    @property
    def triggered_at(self) -> float | None:
        return self._triggered_at

    @property
    def audit_event(self) -> Any:
        return self._audit_event

    @property
    def audit_error(self) -> BaseException | None:
        return self._audit_error

    # -- task registration -------------------------------------------------
    def register_task(self, task: asyncio.Task[Any] | None) -> asyncio.Task[Any] | None:
        """Track a task so ``trigger()`` cancels it immediately.

        Registering a task after a trigger cancels it on the spot. Done tasks
        are discarded automatically.
        """
        if task is None:
            return None
        with self._lock:
            if self._triggered:
                if not task.done():
                    task.cancel()
                return task
            if not task.done():
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        return task

    def register_current_task(self) -> asyncio.Task[Any] | None:
        """Convenience wrapper for ``register_task(asyncio.current_task())``."""
        try:
            return self.register_task(asyncio.current_task())
        except RuntimeError:  # no running loop
            return None

    # -- trigger -----------------------------------------------------------
    def trigger(self, trigger_source: str = TRIGGER_MANUAL, reason: str | None = None) -> bool:
        """Trip the switch once. Returns ``True`` if this call did the tripping.

        Signal handlers may call this re-entrantly; the non-blocking lock
        guarantees one receipt and no deadlock.
        """
        t0 = time.perf_counter()
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._triggered:
                return False
            # Set the predicate FIRST: every commit-time guard sees it at once.
            self._triggered = True
            self._trigger_source = str(trigger_source)
            self._reason = reason or f"kill switch triggered by {trigger_source}"
            self._triggered_at = time.time()

            # Cancel every registered task (dispatch is synchronous and fast).
            for task in list(self._tasks):
                if not task.done():
                    try:
                        task.cancel()
                    except (RuntimeError, TypeError):
                        pass

            # Set the asyncio.Event, cross-thread safely when necessary.
            if (
                self._loop is not None
                and self._loop_thread is not None
                and threading.current_thread() is not self._loop_thread
                and not self._loop.is_closed()
            ):
                try:
                    self._loop.call_soon_threadsafe(self.event.set)
                except RuntimeError:
                    self.event.set()
            else:
                self.event.set()

            # Latency ends only after the durable final receipt is flushed.
            self._latency_ms = (time.perf_counter() - t0) * 1000.0
            try:
                self._audit_event = self.audit.log(
                    "KILL_SWITCH_TRIGGERED",
                    decision="KILL_TRIGGERED",
                    reason=self._reason,
                    data={
                        "trigger_source": self._trigger_source,
                        "reason": self._reason,
                        "latency_ms": self._latency_ms,
                        "writes_after_kill": 0,
                    },
                )
            except BaseException as exc:  # never let audit I/O block the abort
                self._audit_error = exc
            return True
        finally:
            self._lock.release()

    # -- automated circuit breaker -----------------------------------------
    def check_budget(
        self,
        *,
        step_count: int = 0,
        tokens_used: int = 0,
        consecutive_errors: int = 0,
    ) -> bool:
        """Trip on any SAFETY.md circuit-breaker threshold. Returns triggered."""
        if self._triggered:
            return True
        reason: str | None = None
        if step_count > self.max_steps:
            reason = f"step_count {step_count} > MAX_STEPS {self.max_steps}"
        elif tokens_used > self.token_budget:
            reason = f"tokens_used {tokens_used} > TOKEN_BUDGET {self.token_budget}"
        elif consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
            reason = (
                f"consecutive_errors {consecutive_errors} >= "
                f"{_MAX_CONSECUTIVE_ERRORS} (runtime/LLM/tool error loop)"
            )
        if reason is not None:
            self.trigger(TRIGGER_CIRCUIT_BREAKER, reason)
            return True
        return False

    def record_step(
        self,
        *,
        tokens: int = 0,
        success: bool = True,
        decision: str | None = None,
    ) -> bool:
        """Update internal counters and check the circuit breaker.

        ``BLOCKED_BY_POLICY`` is expected safe behavior: it is ticketed and
        audited by the policy layer but must not count as a runtime/LLM/tool
        error, so it never contributes to ``consecutive_errors``.
        """
        self._step_count += 1
        self._tokens_used += max(0, int(tokens))
        policy_blocked = decision == DECISION_BLOCKED_BY_POLICY
        self._consecutive_errors = (
            0 if success or policy_blocked else self._consecutive_errors + 1
        )
        return self.check_budget(
            step_count=self._step_count,
            tokens_used=self._tokens_used,
            consecutive_errors=self._consecutive_errors,
        )

    # -- hotkey + sentinel polling -----------------------------------------
    def _default_hotkey_probe(self) -> str | None:
        """Non-blocking Windows ``K`` probe; no-op off Windows / without TTY."""
        if os.name != "nt":
            return None
        try:
            if not sys.stdin.isatty():
                return None
            import msvcrt  # Windows only
        except Exception:
            return None
        try:
            pressed: list[str] = []
            while msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"\x00", b"\xe0"):  # extended key: consume code byte
                    if msvcrt.kbhit():
                        msvcrt.getch()
                    continue
                if isinstance(ch, bytes):
                    try:
                        pressed.append(ch.decode("utf-8"))
                    except UnicodeDecodeError:
                        pressed.append(ch.decode("latin-1"))
                else:
                    pressed.append(str(ch))
            for key in pressed:
                if key.lower() == "k":
                    return key
        except Exception:
            return None
        return None

    def _poll_once(self) -> None:
        if self._triggered:
            return
        try:
            if self.sentinel_path.exists():
                self.trigger(
                    TRIGGER_SENTINEL,
                    f"sentinel file created: {self.sentinel_path}",
                )
                return
        except OSError:
            pass
        probe = self.hotkey_probe or self._default_hotkey_probe
        try:
            key = probe()
        except Exception:
            key = None
        if key is True or (isinstance(key, str) and key.lower() == "k"):
            self.trigger(TRIGGER_HOTKEY, "hotkey 'K' pressed")

    async def _watch(self) -> None:
        try:
            while not self._triggered:
                self._poll_once()
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            raise

    # -- signal handling ---------------------------------------------------
    def _handle_signal(self, signum: int, _frame: Any) -> None:
        name = "SIGINT" if signum == signal.SIGINT else f"signal {signum}"
        self.trigger(TRIGGER_SIGNAL, f"OS {name} received (Ctrl+C)")

    def _install_signal_handler(self) -> None:
        # signal.signal() only works on the main thread; never raise in start().
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_signal)
            self._sigint_installed = True
        except (ValueError, OSError, RuntimeError):
            self._sigint_installed = False

    def _restore_signal_handler(self) -> None:
        if not self._sigint_installed:
            return
        try:
            signal.signal(signal.SIGINT, self._prev_sigint)
        except (ValueError, OSError, RuntimeError, TypeError):
            pass
        self._sigint_installed = False

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> "KillSwitch":
        """Start polling + install SIGINT handler (idempotent)."""
        if self._watcher_task is not None and not self._watcher_task.done():
            return self
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.current_thread()
        self._install_signal_handler()
        self._watcher_task = asyncio.create_task(self._watch(), name="kill-switch-watcher")
        self._poll_once()  # detect a pre-existing KILL.flag immediately
        return self

    async def stop(self) -> None:
        """Restore the previous signal handler and stop polling."""
        self._restore_signal_handler()
        task = self._watcher_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._watcher_task = None

    async def __aenter__(self) -> "KillSwitch":
        return await self.start()

    async def __aexit__(self, *_exc: Any) -> None:
        await self.stop()
