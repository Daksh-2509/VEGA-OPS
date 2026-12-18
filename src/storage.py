"""SQLite persistence for VEGA-OPS (``data/vega_ops.db``).

Rollback-safe transactions + a **commit-time kill guard**:

- explicit ``BEGIN IMMEDIATE`` ... ``COMMIT`` / ``ROLLBACK``;
- any exception in the body rolls back;
- ``kill_check`` (optional callable) is invoked **immediately inside the
  transaction, immediately before COMMIT**, for *every* write transaction;
- if ``kill_check()`` returns truthy **or raises**, the transaction is rolled
  back and nothing is committed (truthy -> :class:`KillCheckTriggered`).

VEGA-OPS Day-2 Extensions:
- ``processed_fingerprints`` table for SHA-256 + composite invoice deduplication.
- ``approval_cases`` table for HMAC-SHA256 signed human-in-the-loop review and
  idempotent execution strictly by ``case_id``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Iterator

from src.models import BillRecord

KillCheck = Callable[[], bool]

DEFAULT_HMAC_KEY = "vega-ops-local-signing-key-change-in-prod"

SCHEMA = """
CREATE TABLE IF NOT EXISTS bills (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor      TEXT NOT NULL,
    amount      TEXT NOT NULL,              -- exact decimal string
    currency    TEXT NOT NULL DEFAULT 'USD',
    bill_date   TEXT,                        -- ISO-8601 date or NULL
    category    TEXT,
    account_ref TEXT,
    source      TEXT,
    created_at  TEXT NOT NULL                -- ISO-8601 UTC
);
CREATE INDEX IF NOT EXISTS idx_bills_vendor ON bills(vendor);
CREATE INDEX IF NOT EXISTS idx_bills_vendor_currency ON bills(vendor, currency);

CREATE TABLE IF NOT EXISTS processed_fingerprints (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    content_sha256  TEXT NOT NULL,
    composite_key   TEXT NOT NULL,
    vendor          TEXT NOT NULL,
    invoice_id      TEXT,
    amount          TEXT NOT NULL,
    currency        TEXT NOT NULL DEFAULT 'USD',
    status          TEXT NOT NULL,
    source          TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fp_sha256 ON processed_fingerprints(content_sha256);
CREATE INDEX IF NOT EXISTS idx_fp_composite ON processed_fingerprints(composite_key);

CREATE TABLE IF NOT EXISTS approval_cases (
    case_id         TEXT PRIMARY KEY,
    ticket_id       TEXT NOT NULL,
    tool_name       TEXT NOT NULL,
    vendor          TEXT NOT NULL,
    amount          TEXT,
    currency        TEXT NOT NULL DEFAULT 'USD',
    status          TEXT NOT NULL DEFAULT 'PENDING',
    reason          TEXT NOT NULL,
    hmac_signature  TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    receipt_json    TEXT,
    created_at      TEXT NOT NULL,
    executed_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON approval_cases(status);
"""


class KillCheckTriggered(RuntimeError):
    """Raised when ``kill_check`` reports kill immediately before commit."""


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"not a decimal amount: {value!r}") from exc


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iso_date(value: date | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def compute_case_hmac(
    *,
    case_id: str,
    ticket_id: str,
    tool_name: str,
    vendor: str,
    amount: str | None,
    currency: str,
    signing_key: str = DEFAULT_HMAC_KEY,
) -> str:
    """Compute deterministic HMAC-SHA256 over canonical approval case fields."""
    canonical = "|".join([
        case_id.strip(),
        ticket_id.strip(),
        tool_name.strip(),
        vendor.strip(),
        (amount or "").strip(),
        currency.strip().upper(),
    ])
    return hmac.new(
        signing_key.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class Storage:
    """SQLite ledger with rollback-safe transactions, dedup, and kill guard."""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        kill_check: KillCheck | None = None,
    ) -> None:
        self.db_path = os.fspath(db_path)
        self.kill_check = kill_check
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "Storage":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def transaction(self, kill_check: KillCheck | None = None) -> Iterator[sqlite3.Connection]:
        kill = kill_check if kill_check is not None else self.kill_check
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            killed = False
            if kill is not None:
                killed = bool(kill())
            if killed:
                raise KillCheckTriggered(
                    "kill_check returned truthy immediately before commit; transaction rolled back"
                )
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    # -- bills ------------------------------------------------------------
    def add_bill(self, record: BillRecord | dict[str, Any], *, kill_check: KillCheck | None = None) -> BillRecord:
        rec = record if isinstance(record, BillRecord) else BillRecord.model_validate(record)
        created_at = rec.created_at.isoformat() if rec.created_at.tzinfo else rec.created_at.replace(tzinfo=timezone.utc).isoformat()
        with self.transaction(kill_check=kill_check) as conn:
            cur = conn.execute(
                """
                INSERT INTO bills (vendor, amount, currency, bill_date, category, account_ref, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.vendor,
                    str(rec.amount),
                    rec.currency,
                    _iso_date(rec.bill_date),
                    rec.category,
                    rec.account_ref,
                    rec.source,
                    created_at,
                ),
            )
            new_id = int(cur.lastrowid)
        return rec.model_copy(update={"id": new_id})

    def get_bill(self, bill_id: int) -> BillRecord | None:
        row = self._conn.execute("SELECT * FROM bills WHERE id = ?", (bill_id,)).fetchone()
        return _row_to_bill(row) if row is not None else None

    def list_bills(
        self,
        *,
        vendor: str | None = None,
        currency: str | None = None,
        limit: int | None = None,
    ) -> list[BillRecord]:
        sql = "SELECT * FROM bills"
        clauses: list[str] = []
        params: list[Any] = []
        if vendor is not None:
            clauses.append("lower(trim(vendor)) = lower(trim(?))")
            params.append(vendor)
        if currency is not None:
            clauses.append("upper(trim(currency)) = upper(trim(?))")
            params.append(currency)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY (bill_date IS NULL), bill_date, created_at, id"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_bill(r) for r in rows]

    def count_bills(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM bills").fetchone()[0])

    def check_price_hike(
        self,
        vendor: str,
        current_amount: Decimal | int | float | str,
        *,
        currency: str = "USD",
        min_increase_pct: Decimal | int | float | str = Decimal("0"),
        exclude_id: int | None = None,
    ) -> dict[str, Any] | None:
        current = _decimal(current_amount)
        threshold = _decimal(min_increase_pct)
        cur_currency = currency.strip().upper()

        sql = """
            SELECT id, amount, bill_date, created_at FROM bills
            WHERE lower(trim(vendor)) = lower(trim(?)) AND upper(trim(currency)) = ?
        """
        params: list[Any] = [vendor, cur_currency]
        if exclude_id is not None:
            sql += " AND id != ?"
            params.append(int(exclude_id))
        sql += " ORDER BY (bill_date IS NULL), bill_date, created_at, id"

        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return None

        historical = [_decimal(r["amount"]) for r in rows]
        last_row = rows[-1]
        previous_amount = _decimal(last_row["amount"])
        previous_date = last_row["bill_date"]

        count = len(historical)
        historical_min = min(historical)
        historical_max = max(historical)
        historical_avg = sum(historical, Decimal("0")) / Decimal(count)

        delta = current - previous_amount
        if previous_amount != 0:
            percent_change: Decimal | None = (delta / previous_amount) * Decimal("100")
        else:
            percent_change = None

        required = previous_amount * (Decimal("1") + threshold / Decimal("100"))
        is_hike = current > required
        is_new_max = current > historical_max

        return {
            "vendor": vendor,
            "currency": cur_currency,
            "current_amount": current,
            "count": count,
            "previous_amount": previous_amount,
            "previous_date": previous_date,
            "baseline": previous_amount,
            "historical_min": historical_min,
            "historical_max": historical_max,
            "historical_avg": historical_avg,
            "delta": delta,
            "percent_change": percent_change,
            "is_hike": is_hike,
            "is_new_max": is_new_max,
        }

    # -- deduplication ----------------------------------------------------
    def check_duplicate(
        self,
        *,
        content_sha256: str,
        composite_key: str,
    ) -> dict[str, Any] | None:
        """Return prior fingerprint match if file hash or composite invoice key exists."""
        row = self._conn.execute(
            """
            SELECT * FROM processed_fingerprints
            WHERE content_sha256 = ? OR composite_key = ?
            ORDER BY id ASC LIMIT 1
            """,
            (content_sha256, composite_key),
        ).fetchone()
        return dict(row) if row is not None else None

    def record_fingerprint(
        self,
        *,
        content_sha256: str,
        composite_key: str,
        vendor: str,
        invoice_id: str | None,
        amount: Decimal | str,
        currency: str = "USD",
        status: str = "PROCESSED",
        source: str | None = None,
        kill_check: KillCheck | None = None,
    ) -> int:
        with self.transaction(kill_check=kill_check) as conn:
            cur = conn.execute(
                """
                INSERT INTO processed_fingerprints
                    (content_sha256, composite_key, vendor, invoice_id, amount, currency, status, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    content_sha256,
                    composite_key,
                    vendor,
                    invoice_id,
                    str(amount),
                    currency.strip().upper(),
                    status,
                    source,
                    _utcnow_iso(),
                ),
            )
            return int(cur.lastrowid)

    # -- HMAC-signed approval cases ---------------------------------------
    def register_approval_case(
        self,
        *,
        ticket_id: str,
        tool_name: str,
        vendor: str,
        amount: str | None,
        currency: str = "USD",
        reason: str,
        payload: dict[str, Any],
        signing_key: str = DEFAULT_HMAC_KEY,
        kill_check: KillCheck | None = None,
    ) -> dict[str, Any]:
        case_id = f"CASE-{uuid.uuid4().hex[:10].upper()}"
        cur_upper = currency.strip().upper() or "USD"
        sig = compute_case_hmac(
            case_id=case_id,
            ticket_id=ticket_id,
            tool_name=tool_name,
            vendor=vendor,
            amount=amount,
            currency=cur_upper,
            signing_key=signing_key,
        )
        created_at = _utcnow_iso()
        with self.transaction(kill_check=kill_check) as conn:
            conn.execute(
                """
                INSERT INTO approval_cases
                    (case_id, ticket_id, tool_name, vendor, amount, currency, status, reason, hmac_signature, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)
                """,
                (
                    case_id,
                    ticket_id,
                    tool_name,
                    vendor,
                    amount,
                    cur_upper,
                    reason,
                    sig,
                    json.dumps(payload, ensure_ascii=False, default=str),
                    created_at,
                ),
            )
        return self.get_approval_case(case_id) or {}

    def get_approval_case(self, case_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM approval_cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        receipt = d.pop("receipt_json", None)
        d["receipt"] = json.loads(receipt) if receipt else None
        return d

    def list_approval_cases(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM approval_cases WHERE upper(status) = upper(?) ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM approval_cases ORDER BY created_at DESC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            receipt = d.pop("receipt_json", None)
            d["receipt"] = json.loads(receipt) if receipt else None
            out.append(d)
        return out

    def execute_approval_case(
        self,
        case_id: str,
        *,
        signing_key: str = DEFAULT_HMAC_KEY,
        kill_check: KillCheck | None = None,
    ) -> dict[str, Any]:
        """Verify HMAC signature and execute an approved case idempotently by case_id."""
        existing = self.get_approval_case(case_id)
        if existing is None:
            raise KeyError(f"approval case not found: {case_id}")

        if existing["status"] == "EXECUTED":
            return {
                "case_id": case_id,
                "status": "EXECUTED",
                "idempotent_replay": True,
                "receipt": existing["receipt"],
            }

        expected_sig = compute_case_hmac(
            case_id=existing["case_id"],
            ticket_id=existing["ticket_id"],
            tool_name=existing["tool_name"],
            vendor=existing["vendor"],
            amount=existing["amount"],
            currency=existing["currency"],
            signing_key=signing_key,
        )
        if not hmac.compare_digest(expected_sig, existing["hmac_signature"]):
            raise ValueError(f"HMAC signature verification failed for {case_id}; execution aborted")

        executed_at = _utcnow_iso()
        receipt = {
            "case_id": case_id,
            "ticket_id": existing["ticket_id"],
            "tool_name": existing["tool_name"],
            "vendor": existing["vendor"],
            "amount": existing["amount"],
            "currency": existing["currency"],
            "executed_at": executed_at,
            "hmac_verified": True,
            "ledger_mode": "SANDBOX_SETTLED",
        }
        with self.transaction(kill_check=kill_check) as conn:
            conn.execute(
                """
                UPDATE approval_cases
                SET status = 'EXECUTED', executed_at = ?, receipt_json = ?
                WHERE case_id = ?
                """,
                (executed_at, json.dumps(receipt, ensure_ascii=False), case_id),
            )
        return {
            "case_id": case_id,
            "status": "EXECUTED",
            "idempotent_replay": False,
            "receipt": receipt,
        }


def _row_to_bill(row: sqlite3.Row) -> BillRecord:
    bill_date = date.fromisoformat(row["bill_date"]) if row["bill_date"] else None
    created_raw = row["created_at"]
    try:
        created_at = datetime.fromisoformat(created_raw)
    except (TypeError, ValueError):
        created_at = datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return BillRecord(
        id=int(row["id"]),
        vendor=row["vendor"],
        amount=_decimal(row["amount"]),
        currency=row["currency"],
        bill_date=bill_date,
        category=row["category"],
        account_ref=row["account_ref"],
        source=row["source"],
        created_at=created_at,
    )
