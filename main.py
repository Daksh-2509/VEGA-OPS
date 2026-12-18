"""VEGA-OPS CLI entry point.

Run with, for example::

    python main.py --inbox data/inbox
    python main.py --no-tui --provider gemini --max-steps 20
    python main.py --verify-trace traces/<run_id>.jsonl
    python main.py --approvals
    python main.py --aperture data/demo_inbox
    python main.py --burst --inbox data/demo_inbox
    python main.py --dispute "Northfield Fibre" 60.00 78.00 USD

The final summary is deterministic and safe to parse from CI logs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence, TextIO
from uuid import uuid4

from src.agent import BillGuardAgent as VegaOpsAgent, RunResult

# Backward-compatible alias for existing imports of the legacy class name.
BillGuardAgent = VegaOpsAgent
from src.audit import GENESIS_HASH, AuditLogger, compute_event_hash
from src.config import Settings, VALID_LLM_PROVIDERS, load_settings
from src.kill_switch import KillSwitch
from src.llm_client import LLMClient
from src.monitor import Monitor
from src.policy import PolicyEngine
from src.protocols import ApertureProtocol, CadenceAborted, CadenceProtocol, DisputeDossierGenerator
from src.storage import Storage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vega-ops",
        description="VEGA-OPS deterministic financial guardrail and Day-2 operations CLI.",
    )
    parser.add_argument(
        "--inbox",
        default="data/inbox",
        help="Inbox directory (default: data/inbox).",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Disable the Rich dashboard and use plain-text logging.",
    )
    parser.add_argument(
        "--provider",
        choices=list(VALID_LLM_PROVIDERS),
        default=None,
        help="Override LLM_PROVIDER for this run.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override MAX_STEPS for this run.",
    )
    parser.add_argument(
        "--verify-trace",
        metavar="PATH",
        default=None,
        help="Verify a JSONL audit trace's SHA-256 chain and exit (0 valid, 1 tampered).",
    )
    parser.add_argument(
        "--approvals",
        action="store_true",
        help="List pending approval tickets from outbox/pending_approvals and exit.",
    )
    parser.add_argument(
        "--aperture",
        metavar="DIR",
        default=None,
        help="Opt-in: ingest supported bill formats from DIR and exit.",
    )
    parser.add_argument(
        "--burst",
        action="store_true",
        help="Opt-in: run bounded Cadence concurrent fast-path mode over --inbox and exit.",
    )
    parser.add_argument(
        "--dispute",
        nargs=4,
        metavar=("VENDOR", "OLD_AMT", "NEW_AMT", "CURRENCY"),
        default=None,
        help="Opt-in: generate a sealed dispute dossier bound to the latest trace and exit.",
    )
    return parser


def _resolve_path(raw: str, settings: Settings) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else settings.project_root / path


def _resolve_inbox(raw: str, settings: Settings) -> Path:
    return _resolve_path(raw, settings)


# -- audit trace verification -----------------------------------------------
def _verify_trace_detail(path: Path) -> tuple[bool, str, str | None]:
    """Re-walk the SHA-256 chain, reporting the first broken line/entry."""
    if not path.is_file():
        return False, f"trace not found: {path}", None

    prev_hash = GENESIS_HASH
    entry_index = 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                entry_index += 1
                where = f"entry {entry_index} (line {line_no})"
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    return False, f"invalid JSON at {where}: {exc}", where
                if not isinstance(event, dict):
                    return False, f"not a JSON object at {where}", where
                if event.get("prev_hash") != prev_hash:
                    return False, f"prev_hash mismatch at {where}", where
                stored_hash = event.get("event_hash")
                if not isinstance(stored_hash, str) or not stored_hash:
                    return False, f"missing event_hash at {where}", where
                if compute_event_hash(event) != stored_hash:
                    return False, f"event_hash mismatch at {where}", where
                prev_hash = stored_hash
    except OSError as exc:
        return False, f"could not read trace {path}: {exc}", None
    return True, f"{entry_index} entries verified", None


def _rich_console(stream: TextIO | None = None) -> Any:
    try:
        from rich.console import Console
    except Exception:
        return None
    console = Console(file=stream or sys.stdout, color_system=None, force_terminal=False)
    try:
        console.width = max(int(console.width), 120)
    except Exception:
        pass
    return console


def verify_trace_command(path: Path, stream: TextIO | None = None) -> int:
    valid, detail, break_info = _verify_trace_detail(path)
    console = _rich_console(stream)
    if console is None:
        print(f"TRACE {'VALID' if valid else 'TAMPERED'}: {path} — {detail}")
        if break_info:
            print(f"Break at {break_info}")
        return 0 if valid else 1

    try:
        from rich.panel import Panel
        from rich.text import Text
    except Exception:
        print(f"TRACE {'VALID' if valid else 'TAMPERED'}: {path} — {detail}")
        if break_info:
            print(f"Break at {break_info}")
        return 0 if valid else 1

    text = Text()
    text.append("VALID" if valid else "TAMPERED", style="bold green" if valid else "bold red")
    text.append(f"\nTrace: {path}\n{detail}")
    if break_info:
        text.append(f"\nBreak: {break_info}")
    console.print(
        Panel(
            text,
            title="VEGA-OPS Audit Trace",
            border_style="green" if valid else "red",
        )
    )
    return 0 if valid else 1


# -- pending approvals ------------------------------------------------------
def _load_approval_tickets(directory: Path) -> list[tuple[str, dict[str, Any]]]:
    if not directory.is_dir():
        return []
    tickets: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            tickets.append((path.name, payload))
    return tickets


def approvals_command(directory: Path, stream: TextIO | None = None) -> int:
    tickets = _load_approval_tickets(directory)
    console = _rich_console(stream)
    if console is None:
        if not tickets:
            print(f"No pending approval tickets in {directory}")
            return 0
        for filename, ticket in tickets:
            print(
                f"{ticket.get('ticket_id') or filename} | "
                f"{ticket.get('tool_name') or '-'} | {ticket.get('reason') or '-'} | "
                f"{ticket.get('created_at_utc') or '-'} | {filename}"
            )
        return 0

    if not tickets:
        from rich.text import Text

        console.print(Text(f"No pending approval tickets in {directory}", style="yellow"))
        return 0

    try:
        from rich.table import Table
    except Exception:
        for filename, ticket in tickets:
            print(f"{ticket.get('ticket_id') or filename} | {ticket.get('tool_name') or '-'} | {filename}")
        return 0

    table = Table(title="Pending Approvals", show_lines=True, expand=True)
    table.add_column("Ticket ID", style="bold cyan", overflow="fold")
    table.add_column("Tool Name", overflow="fold")
    table.add_column("Reason", overflow="fold")
    table.add_column("Timestamp", overflow="fold")
    table.add_column("File", overflow="fold")
    for filename, ticket in tickets:
        table.add_row(
            str(ticket.get("ticket_id") or filename),
            str(ticket.get("tool_name") or "-"),
            str(ticket.get("reason") or "-")[:300],
            str(ticket.get("created_at_utc") or "-"),
            filename,
        )
    console.print(table)
    return 0


# -- opt-in v2 protocol hooks -----------------------------------------------
def _load_recurring_baseline(path: Path) -> dict[tuple[str, str], str]:
    """Load the optional recurring baseline used only by --burst."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}

    pairs = payload.get("pairs")
    if not isinstance(pairs, list):
        return {}

    known: dict[tuple[str, str], str] = {}
    for row in pairs:
        if not isinstance(row, dict):
            continue
        vendor = row.get("vendor")
        amount = row.get("amount")
        if vendor is None or amount is None:
            continue
        currency = str(row.get("currency") or "USD").strip().upper() or "USD"
        known[(str(vendor), currency)] = str(amount)
    return known


def aperture_command(directory: Path) -> int:
    """Ingest a directory with Aperture without touching the live agent."""
    report = ApertureProtocol().ingest_directory(directory)
    if not directory.is_dir():
        print(f"Aperture error: directory not found: {directory}")
        return 1

    print(f"Accepted: {len(report.accepted)}")
    print(f"Dropped: {len(report.dropped)}")
    flags = dict(sorted(report.flags.items()))
    print(f"Deobfuscation flags: {flags or 'none'}")
    print(f"Unique SHA-256 hashes: {len({doc.sha256 for doc in report.accepted})}")
    return 0


def burst_command(directory: Path, settings: Settings) -> int:
    """Run the bounded Cadence fast-path/fallback pool in an isolated trace."""
    report = ApertureProtocol().ingest_directory(directory)
    if not directory.is_dir():
        print(f"Cadence error: directory not found: {directory}")
        return 1

    items = [doc.to_cadence_item() for doc in report.accepted]
    protocol = CadenceProtocol(
        workers=4,
        llm_client=LLMClient.from_settings(settings),
        kill_check=lambda: (settings.project_root / "KILL.flag").exists(),
        trace_path=settings.traces_dir / f"burst-{uuid4().hex}.jsonl",
        known_recurring=_load_recurring_baseline(settings.data_dir / "recurring_baseline.json"),
    )

    try:
        result = asyncio.run(protocol.process(items))
    except CadenceAborted:
        print("Cadence aborted by kill switch.")
        return 130
    except Exception as exc:
        print(f"Cadence failed: {type(exc).__name__}: {exc}")
        return 1

    routes = Counter(result.route for result in result.results)
    print(f"Cadence complete: fast={routes.get('FAST_PATH', 0)} "
          f"llm={routes.get('LLM_FALLBACK', 0)} "
          f"review={routes.get('LLM_REQUIRED', 0)}")
    print(f"Trace: {result.trace_path}")
    print(f"Trace entries: {len(result.hashes)}")
    return 0


def dispute_command(argv: Sequence[str], settings: Settings) -> int:
    """Generate a sealed dispute dossier without modifying any trace."""
    vendor, old_amount, new_amount, currency = argv
    generator = DisputeDossierGenerator(
        settings.traces_dir,
        settings.project_root / "outbox",
    )
    try:
        output = generator.generate(vendor, old_amount, new_amount, currency)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Dispute dossier failed: {type(exc).__name__}: {exc}")
        return 1
    print(f"Dispute dossier: {output}")
    return 0


async def _run(args: argparse.Namespace, settings: Settings, max_steps: int) -> RunResult:
    audit = AuditLogger(settings.traces_dir)
    ks = KillSwitch(
        project_root=settings.project_root,
        audit_logger=audit,
        max_steps=max_steps,
        token_budget=settings.token_budget,
    )
    storage = Storage(settings.db_path, kill_check=ks.is_triggered)
    outbox = settings.project_root / "outbox"

    policy = PolicyEngine(
        audit_logger=audit,
        approvals_dir=outbox / "pending_approvals",
        max_auto_amount=settings.max_auto_amount,
        kill_check=ks.is_triggered,
        resources={"storage": storage},
    )
    llm = LLMClient.from_settings(settings, audit_logger=audit)
    monitor = Monitor(
        audit.run_id,
        max_steps=max_steps,
        token_budget=settings.token_budget,
        tui=not args.no_tui,
    )
    agent = VegaOpsAgent(
        llm_client=llm,
        policy=policy,
        kill_switch=ks,
        storage=storage,
        audit=audit,
        monitor=monitor,
        inbox_dir=_resolve_inbox(args.inbox, settings),
        outbox_dir=outbox,
        max_steps=max_steps,
        token_budget=settings.token_budget,
    )

    await ks.start()
    monitor.start()
    try:
        return await agent.run()
    finally:
        monitor.stop()
        await ks.stop()
        storage.close()


def print_summary(result: RunResult) -> None:
    print("=== VEGA-OPS Run Summary ===")
    print(f"Status: {result.status}")
    print(f"Trace: {result.trace_path}")
    print(f"SHA-256 chain verified: {result.chain_verified}")
    for label, value in result.counts.items():
        print(f"{label}: {value}")
    print(f"Killed: {result.killed}")
    print(f"Kill source: {result.trigger_source or '-'}")
    if result.reason:
        print(f"Kill reason: {result.reason}")
    if result.error:
        print(f"Error: {result.error}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(load_dotenv_file=True)
    if args.verify_trace is not None:
        return verify_trace_command(_resolve_path(args.verify_trace, settings))
    if args.approvals:
        return approvals_command(settings.project_root / "outbox" / "pending_approvals")
    if args.aperture is not None:
        return aperture_command(_resolve_path(args.aperture, settings))
    if args.burst:
        return burst_command(_resolve_path(args.inbox, settings), settings)
    if args.dispute is not None:
        return dispute_command(args.dispute, settings)
    if args.provider is not None:
        settings = replace(settings, llm_provider=args.provider)
    max_steps = args.max_steps if args.max_steps is not None else settings.max_steps
    if max_steps < 1:
        max_steps = 1

    try:
        result = asyncio.run(_run(args, settings, max_steps))
    except KeyboardInterrupt:
        print("VEGA-OPS aborted by Ctrl+C.")
        return 130
    except Exception as exc:  # still print a useful final line; never traceback to UI
        print(f"VEGA-OPS failed: {type(exc).__name__}: {exc}")
        return 1

    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
