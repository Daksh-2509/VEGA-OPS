"""CLI polish tests: trace verification + pending approvals rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import main
import src.config as config
from src.audit import AuditLogger, verify_chain


@pytest.fixture()
def cli_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    real_loader = config.load_settings
    monkeypatch.setattr(
        main,
        "load_settings",
        lambda **_kwargs: real_loader(
            project_root=tmp_path,
            load_dotenv_file=False,
        ),
    )
    monkeypatch.setenv("COLUMNS", "160")
    return tmp_path


def test_verify_trace_cli_accepts_valid_chain(
    tmp_path: Path, cli_settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = AuditLogger(tmp_path / "traces", run_id="verify-valid")
    log.log("RUN_START", step_id=0)
    log.log("RUN_COMPLETED", step_id=1)
    assert verify_chain(log.path) is True

    code = main.main(["--verify-trace", str(log.path)])
    output = capsys.readouterr().out

    assert code == 0
    assert "VALID" in output
    assert "2 entries verified" in output
    assert "TAMPERED" not in output


def test_verify_trace_cli_detects_one_byte_tamper(
    tmp_path: Path, cli_settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = AuditLogger(tmp_path / "traces", run_id="verify-tamper")
    log.log("TEST_EVENT", step_id=0)
    log.log("TEST_DONE", step_id=1)

    original = log.path.read_text(encoding="utf-8")
    tampered = original.replace("TEST_EVENT", "TEST_EVENX", 1)
    assert tampered != original
    assert len(tampered) == len(original)  # one-byte edit
    log.path.write_text(tampered, encoding="utf-8")
    assert verify_chain(log.path) is False

    code = main.main(["--verify-trace", str(log.path)])
    output = capsys.readouterr().out

    assert code == 1
    assert "TAMPERED" in output
    assert "entry 1" in output
    assert "line 1" in output
    assert "VALID" not in output


def test_approvals_cli_renders_tickets_and_empty_state(
    tmp_path: Path, cli_settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    approvals_dir = tmp_path / "outbox" / "pending_approvals"
    approvals_dir.mkdir(parents=True)

    code = main.main(["--approvals"])
    output = capsys.readouterr().out
    assert code == 0
    assert "No pending approval tickets" in output

    ticket = {
        "ticket_id": "APPR-DEMO-1",
        "tool_name": "execute_payment",
        "reason": "IRREVERSIBLE tool blocked; human review required",
        "created_at_utc": "2026-11-29T00:00:00+00:00",
        "status": "PENDING_HUMAN_APPROVAL",
    }
    filename = "APPR-demo-1.json"
    (approvals_dir / filename).write_text(
        json.dumps(ticket, indent=2) + "\n", encoding="utf-8"
    )

    code = main.main(["--approvals"])
    output = capsys.readouterr().out

    assert code == 0
    assert "Pending Approvals" in output
    assert "Ticket ID" in output
    assert "APPR-DEMO-1" in output
    assert "execute_payment" in output
    assert "IRREVERSIBLE tool blocked" in output
    assert filename in output
