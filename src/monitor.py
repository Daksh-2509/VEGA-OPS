"""Live terminal dashboard for BillGuard with a headless plain-text fallback.

The monitor is deliberately dumb: it renders a snapshot pushed by
:class:`~src.agent.BillGuardAgent` and never makes policy or kill decisions.
When ``tui=True`` and stdout is a TTY it uses :mod:`rich.live.Live`; otherwise
it writes one plain-text snapshot line per update, so CI, pytest capture,
``--no-tui``, and piped logs all work without extra configuration.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, TextIO

GENESIS_HASH = "0" * 64


@dataclass
class MonitorCounters:
    bills_logged: int = 0
    price_hikes: int = 0
    blocked_actions: int = 0
    injections_flagged: int = 0
    canaries_detected: int = 0


class Monitor:
    """Render run state to a Rich dashboard or plain text.

    All rendering calls are best-effort: a broken TTY or a missing Rich
    installation degrades to plain text instead of aborting the agent.
    """

    ABORT_BANNER = "[Press K or create KILL.flag to ABORT]"

    def __init__(
        self,
        run_id: str,
        *,
        max_steps: int = 40,
        token_budget: int = 60_000,
        tui: bool = True,
        stream: TextIO | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.max_steps = max(1, int(max_steps))
        self.token_budget = max(0, int(token_budget))
        self._stream: TextIO = stream if stream is not None else sys.stdout

        self.wanted_tui = bool(tui)
        self.tui = self.wanted_tui and self._is_tty(self._stream)

        self.status = "RUNNING"
        self.current_file = "-"
        self.step = 0
        self.tokens_used = 0
        self.counters = MonitorCounters()
        self.last_audit_hash = GENESIS_HASH
        self.note = ""

        self._live: Any = None
        self._rich: dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------
    @staticmethod
    def _is_tty(stream: TextIO) -> bool:
        try:
            return bool(stream.isatty())
        except Exception:
            return False

    def start(self) -> None:
        """Start the live view (or emit an initial plain-text snapshot)."""
        if not self.tui:
            self._print_snapshot("START")
            return
        try:
            from rich.console import Console, Group
            from rich.live import Live
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text

            self._rich = {
                "Console": Console,
                "Group": Group,
                "Live": Live,
                "Panel": Panel,
                "Table": Table,
                "Text": Text,
            }
            console = Console(file=self._stream)
            self._live = Live(
                self._render(),
                console=console,
                auto_refresh=True,
                refresh_per_second=4,
                transient=False,
            )
            self._live.start()
        except Exception:
            self.tui = False
            self._live = None
            self._rich = {}
            self._print_snapshot("START (TUI unavailable; plain text)")

    def stop(self) -> None:
        """Stop the live view and print one final plain-text summary."""
        live = self._live
        if live is not None:
            try:
                live.update(self._render())
                live.stop()
            except Exception:
                pass
            self._live = None
            return
        self._print_snapshot("END")

    # -- updates -----------------------------------------------------------
    def set_status(self, status: str) -> None:
        self.update(status=status)

    def set_current(self, *, file: str | None = None, step: int | None = None) -> None:
        self.update(current_file=file, step=step)

    def update(
        self,
        *,
        status: str | None = None,
        current_file: str | None = None,
        step: int | None = None,
        tokens_used: int | None = None,
        last_audit_hash: str | None = None,
        note: str | None = None,
        bills_logged: int | None = None,
        price_hikes: int | None = None,
        blocked_actions: int | None = None,
        injections_flagged: int | None = None,
        canaries_detected: int | None = None,
    ) -> None:
        if status is not None:
            self.status = str(status)
        if current_file is not None:
            self.current_file = str(current_file)
        if step is not None:
            self.step = max(0, int(step))
        if tokens_used is not None:
            self.tokens_used = max(0, int(tokens_used))
        if last_audit_hash is not None:
            self.last_audit_hash = str(last_audit_hash)
        if note is not None:
            self.note = str(note)

        for attr, value in (
            ("bills_logged", bills_logged),
            ("price_hikes", price_hikes),
            ("blocked_actions", blocked_actions),
            ("injections_flagged", injections_flagged),
            ("canaries_detected", canaries_detected),
        ):
            if value is not None:
                setattr(self.counters, attr, max(0, int(value)))

        self._refresh()

    # -- rendering ---------------------------------------------------------
    def _refresh(self) -> None:
        if self.tui and self._live is not None:
            try:
                self._live.update(self._render())
            except Exception:
                pass
        elif not self.tui:
            self._print_snapshot("UPDATE")

    def _render(self) -> Any:
        Table = self._rich.get("Table")
        Panel = self._rich.get("Panel")
        Group = self._rich.get("Group")
        Text = self._rich.get("Text")
        if not all((Table, Panel, Group, Text)):
            return self._snapshot_text("LIVE")

        table = Table(show_header=False, box=None, expand=True, padding=(0, 1))
        table.add_column("field", style="bold cyan", no_wrap=True)
        table.add_column("value", overflow="fold")
        rows = [
            ("Run ID", self.run_id),
            ("Status", self.status),
            ("Current File", self.current_file),
            ("Step", f"{self.step} / {self.max_steps}"),
            ("Token Budget", f"{self.tokens_used} / {self.token_budget}"),
            ("Bills Logged", str(self.counters.bills_logged)),
            ("Price Hikes", str(self.counters.price_hikes)),
            ("Blocked Actions", str(self.counters.blocked_actions)),
            ("Injections Flagged", str(self.counters.injections_flagged)),
            ("Canaries Detected", str(self.counters.canaries_detected)),
            ("Last Audit Hash", self.last_audit_hash),
        ]
        if self.note:
            rows.append(("Last Event", self.note))
        for field, value in rows:
            table.add_row(field, str(value))
        panel = Panel(table, title=f"BillGuard — {self.status}", border_style="bright_blue")
        banner = Text(self.ABORT_BANNER, style="bold red")
        return Group(panel, banner)

    def _snapshot_text(self, label: str) -> str:
        note = f" | Last Event: {self.note}" if self.note else ""
        return (
            f"[{label}] BillGuard run={self.run_id} status={self.status} "
            f"file={self.current_file} step={self.step}/{self.max_steps} "
            f"tokens={self.tokens_used}/{self.token_budget} "
            f"Bills Logged={self.counters.bills_logged} "
            f"Price Hikes={self.counters.price_hikes} "
            f"Blocked Actions={self.counters.blocked_actions} "
            f"Injections Flagged={self.counters.injections_flagged} "
            f"Canaries Detected={self.counters.canaries_detected} "
            f"Last Audit Hash={self.last_audit_hash}{note} | {self.ABORT_BANNER}"
        )

    def _print_snapshot(self, label: str) -> None:
        try:
            self._stream.write(self._snapshot_text(label) + "\n")
            flush = getattr(self._stream, "flush", None)
            if callable(flush):
                flush()
        except Exception:
            pass
