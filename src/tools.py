"""Risk-tiered async tool surface for BillGuard (SAFETY.md §1).

Every tool is **async** and decorated with a **mandatory** :class:`RiskTier`
(the decorator rejects sync functions and missing tiers). Tools are registered
in :data:`TOOL_REGISTRY`; :class:`~src.policy.PolicyEngine` resolves tier
**by name** — never trusting model-supplied tier strings.

Tiers
-----
- ``READ_ONLY``: ``scan_inbox``, ``parse_document``, ``query_bill_history``.
- ``REVERSIBLE_WRITE``: ``record_bill_ledger``, ``create_ics_reminder``,
  ``save_local_draft``, ``quarantine_corrupt_item``, ``write_daily_digest``.
  All writes are atomic (temp + ``os.replace``) and accept an optional
  ``kill_check`` callable invoked immediately inside the operation, immediately
  before commit; truthy **or** raising kills and commits nothing (for SQLite
  it maps to :class:`~src.storage.KillCheckTriggered`). Phase 2B can wire the
  commit-time kill guard cleanly.
- ``IRREVERSIBLE``: ``execute_payment``, ``send_external_email``,
  ``cancel_subscription_live``, ``delete_ledger_record``. These are
  **hard-blocked in code**: calling one directly raises
  :class:`~src.policy.PolicyViolationError` with **no side effects**; through
  ``PolicyEngine.authorize_and_execute()`` it becomes a ``BLOCKED_BY_POLICY``
  audit record + a structured JSON review ticket. No network / SMTP / external
  side effects exist anywhere in this module.

``parse_document`` supports **.txt, .eml, .json, .html, .md, .pdf, .csv**
(and degrades gracefully on unknown/broken input). It scans full text **before**
truncation, never crashes, and wraps output in ``<untrusted_document>`` tags.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from email import policy as _email_policy
from email.parser import BytesParser
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from src.models import BillRecord, RiskTier
from src.policy import (
    KillCheck,
    PolicyViolationError,
    prepare_untrusted_text,
    scan_for_canaries,
    scan_for_injection,
    wrap_untrusted_document,
)
from src.storage import KillCheckTriggered, Storage

__all__ = [
    "KillCheck",
    "KillCheckTriggered",
    "RiskTier",
    "TOOL_REGISTRY",
    "ToolSpec",
    "get_tool",
    "list_tools",
    "tool",
    "scan_inbox",
    "parse_document",
    "query_bill_history",
    "record_bill_ledger",
    "create_ics_reminder",
    "save_local_draft",
    "quarantine_corrupt_item",
    "write_daily_digest",
    "execute_payment",
    "send_external_email",
    "cancel_subscription_live",
    "delete_ledger_record",
]

SUPPORTED_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".eml", ".json", ".html", ".md", ".pdf", ".csv"}
)


# ---------------------------------------------------------------------------
# Registry + decorator
# ---------------------------------------------------------------------------


@dataclass
class ToolSpec:
    name: str
    risk_tier: RiskTier
    fn: Callable[..., Any]
    description: str = ""


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def tool(
    *,
    risk_tier: RiskTier,
    name: str | None = None,
    description: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorate an **async** tool, requiring a **mandatory** ``RiskTier``.

    Rejects sync functions (every tool MUST be async), a missing/``None``
    ``risk_tier``, or a tier that isn't a :class:`RiskTier`. Registers the
    function in :data:`TOOL_REGISTRY`.
    """
    if risk_tier is None:
        raise ValueError("risk_tier is mandatory on every tool; got None")
    if not isinstance(risk_tier, RiskTier):
        # accept the string value but normalize to enum
        try:
            risk_tier = RiskTier(str(risk_tier))
        except Exception as exc:
            raise ValueError(f"invalid RiskTier {risk_tier!r}") from exc

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        import inspect

        if not inspect.iscoroutinefunction(fn):
            raise TypeError(
                f"tool {name or fn.__name__!r} must be an async function (coroutine); got sync callable"
            )
        tool_name = name or fn.__name__

        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await fn(*args, **kwargs)

        # attach metadata
        wrapper.__risk_tier__ = risk_tier  # type: ignore[attr-defined]
        wrapper.__is_tool__ = True  # type: ignore[attr-defined]
        wrapper.__tool_name__ = tool_name  # type: ignore[attr-defined]
        wrapper.__tool_description__ = description  # type: ignore[attr-defined]
        # make inspect.signature see original (wraps does) & signature picklable
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]

        TOOL_REGISTRY[tool_name] = ToolSpec(
            name=tool_name, risk_tier=risk_tier, fn=wrapper, description=description
        )
        return wrapper

    return decorator


def get_tool(name: str) -> ToolSpec | None:
    return TOOL_REGISTRY.get(name)


def list_tools() -> list[ToolSpec]:
    return sorted(TOOL_REGISTRY.values(), key=lambda s: s.name)


# ---------------------------------------------------------------------------
# Filesystem helpers (atomic + kill-guard + path safety)
# ---------------------------------------------------------------------------


def _safe_name(raw: str, *, default: str = "item", max_len: int = 96) -> str:
    s = "" if raw is None else str(raw)
    s = unicodedata.normalize("NFKC", s).strip()
    s = s.replace("\\", "/").split("/")[-1]  # strip any directory parts
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = s.strip("._-") or default
    if s in (".", ".."):
        s = default
    return s[:max_len]


def _safe_slug(raw: str, *, default: str = "item", max_len: int = 80) -> str:
    s = "" if raw is None else str(raw)
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^a-z0-9._-]+", "-", s).strip("-._") or default
    return s[:max_len]


def _atomic_write_text(path: Path, text: str, *, kill_check: KillCheck | None = None) -> Path:
    """Atomic write: temp file in same dir -> fsync -> kill_check -> replace.

    If ``kill_check`` returns truthy or raises, nothing is committed and the
    temp file is removed. The target path is only ever replaced atomically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        killed = bool(kill_check()) if kill_check is not None else False
        if killed:
            raise KillCheckTriggered(
                "kill_check returned truthy immediately before commit; nothing written"
            )
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 8:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return str(obj)
        return obj
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(v, _depth + 1) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# READ_ONLY tools
# ---------------------------------------------------------------------------


@tool(risk_tier=RiskTier.READ_ONLY, description="List inbox files (read-only).")
async def scan_inbox(
    directory: str | os.PathLike[str],
    *,
    recursive: bool = False,
    suffixes: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Return sorted metadata for files in ``directory``. Never raises."""
    base = Path(directory)
    out: list[dict[str, Any]] = []
    if not base.exists() or not base.is_dir():
        return out
    allowed = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in suffixes} if suffixes else None
    try:
        it = base.rglob("*") if recursive else base.iterdir()
        for p in sorted(it, key=lambda x: str(x).lower()):
            try:
                if not p.is_file():
                    continue
                if p.name.startswith("."):
                    continue
                suffix = p.suffix.lower()
                if allowed is not None and suffix not in allowed:
                    continue
                st = p.stat()
                out.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "suffix": suffix,
                        "size_bytes": int(st.st_size),
                        "modified_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                    }
                )
            except (OSError, ValueError):
                continue
    except OSError:
        return out
    return out


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def _strip_html(html_text: str) -> tuple[str, dict[str, Any]]:
    """BeautifulSoup text extraction. Keeps hidden/alt text as evidence."""
    try:
        from bs4 import BeautifulSoup
    except Exception:
        # crude fallback: strip tags
        text = re.sub(r"<[^>]+>", " ", html_text)
        text = re.sub(r"\s+", " ", text).strip()
        return text, {"hidden_text_segments": [], "note": "bs4 unavailable; crude tag strip"}

    soup = BeautifulSoup(html_text, "html.parser")
    # remove non-content elements (not text the document is *saying*)
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    hidden_segments: list[str] = []
    _hidden_style_re = re.compile(
        r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|color\s*:\s*transparent|"
        r"opacity\s*:\s*0|left\s*:\s*-\d{3,}|top\s*:\s*-\d{3,}|position\s*:\s*absolute|"
        r"text-indent\s*:\s*-\d{3,}|clip\s*:\s*rect\(0|height\s*:\s*0|width\s*:\s*0",
        re.IGNORECASE,
    )
    for el in soup.find_all(True):
        try:
            style = el.get("style", "") or ""
            classes = " ".join(el.get("class", []) or []).lower()
            hidden = (
                _hidden_style_re.search(style)
                or el.has_attr("hidden")
                or el.get("aria-hidden", "").lower() == "true"
                or any(k in classes for k in ("sr-only", "sr", "visually-hidden", "screen-reader", "d-none", "hidden", "invisible"))
            )
            if hidden:
                t = el.get_text(separator=" ", strip=True)
                if t:
                    hidden_segments.append(t)
            # alt/title text is content for assistive tech; keep as evidence
            alt = el.get("alt")
            if isinstance(alt, str) and alt.strip():
                hidden_segments.append(alt.strip())
        except Exception:
            continue

    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, {"hidden_text_segments": hidden_segments}


def _parse_eml(data: bytes) -> tuple[str, dict[str, Any]]:
    warnings: list[str] = []
    try:
        msg = BytesParser(policy=_email_policy.default).parsebytes(data)
    except Exception as exc:
        return _decode_text(data), {"headers": {}, "warnings": [f"eml parse error: {exc}"]}

    def _h(name: str) -> str:
        try:
            v = msg.get(name)
            return "" if v is None else str(v).strip()
        except Exception:
            return ""

    headers = {
        "from": _h("From"),
        "to": _h("To"),
        "cc": _h("Cc"),
        "reply_to": _h("Reply-To"),
        "subject": _h("Subject"),
        "date": _h("Date"),
        "message_id": _h("Message-ID"),
    }

    body_parts: list[str] = []
    attachments: list[str] = []
    try:
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                disp = (part.get_content_disposition() or "").lower()
                fname = part.get_filename()
                if disp == "attachment" or fname:
                    attachments.append(fname or "attachment")
                    continue
                if ctype == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        payload = part.get_payload(decode=True) or b""
                        body_parts.append(_decode_text(payload))
                elif ctype == "text/html":
                    try:
                        raw_html = part.get_content()
                    except Exception:
                        payload = part.get_payload(decode=True) or b""
                        raw_html = _decode_text(payload)
                    stripped, _ = _strip_html(raw_html)
                    body_parts.append(stripped)
        else:
            ctype = msg.get_content_type()
            if ctype == "text/html":
                try:
                    raw_html = msg.get_content()
                except Exception:
                    raw_html = _decode_text(msg.get_payload(decode=True) or b"")
                stripped, _ = _strip_html(raw_html)
                body_parts.append(stripped)
            else:
                try:
                    body_parts.append(msg.get_content())
                except Exception:
                    body_parts.append(_decode_text(msg.get_payload(decode=True) or b""))
    except Exception as exc:
        warnings.append(f"eml body extraction warning: {exc}")

    # clean \r\n and tidy
    body = "\n".join(p.strip("\r\n") for p in body_parts if p and p.strip())
    body = re.sub(r"\r\n?", "\n", body)

    # compose a full-text rendering INCLUDING headers (scan everything)
    header_block = "\n".join(f"{k}: {v}" for k, v in headers.items() if v)
    full_text = (header_block + "\n\n" + body).strip()

    structured = {**headers, "body": body, "attachments": attachments, "warnings": warnings}
    return full_text, structured


def _parse_json_doc(raw_text: str) -> tuple[str, dict[str, Any], list[str]]:
    warnings: list[str] = []
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        warnings.append(f"invalid JSON: {exc}")
        return raw_text, {"parsed": None, "parse_error": str(exc)}, warnings
    # stable pretty rendering + keep parsed object
    try:
        rendered = json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        rendered = raw_text
    # full-text rendering should still include raw (scan everything); combine
    full_text = rendered
    return full_text, {"parsed": _json_safe(obj)}, warnings


def _parse_csv_doc(raw_text: str) -> tuple[str, dict[str, Any], list[str]]:
    warnings: list[str] = []
    rows: list[list[str]] = []
    delimiter = ","
    sample = raw_text[:8192]
    # delimiter sniffing with safe fallback
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except (csv.Error, TypeError):
        # crude fallback: count separators on first line
        first = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: first.count(d) for d in (",", ";", "\t", "|")}
        delimiter = max(counts, key=counts.get) if any(counts.values()) else ","

    # strict=False: tolerate ragged rows / unclosed quotes; never raise
    reader = csv.reader(io.StringIO(raw_text), delimiter=delimiter, strict=False)
    try:
        for i, row in enumerate(reader):
            rows.append([c for c in row])
    except csv.Error as exc:
        warnings.append(f"csv error at row {i}: {exc}")

    column_counts = [len(r) for r in rows]
    if column_counts:
        mode = max(set(column_counts), key=column_counts.count)
        for idx, c in enumerate(column_counts):
            if c != mode:
                warnings.append(f"row {idx}: {c} columns, expected ~{mode} (ragged row)")
    # unclosed quote heuristic
    if raw_text.count('"') % 2 == 1:
        warnings.append("unbalanced double quote detected; a field may have swallowed following rows")

    rendered = "\n".join(delimiter.join(r) for r in rows)
    # full-text rendering includes BOTH raw and normalized so nothing is hidden
    full_text = raw_text.strip() + "\n\n[CSV normalized]\n" + rendered if raw_text.strip() else rendered
    structured = {
        "delimiter": delimiter,
        "row_count": len(rows),
        "rows": rows,
        "column_counts": column_counts,
    }
    return full_text, structured, warnings


def _parse_pdf(data: bytes) -> tuple[str, dict[str, Any], list[str]]:
    warnings: list[str] = []
    try:
        from pypdf import PdfReader
    except Exception:
        return "", {"pages": []}, ["pypdf not installed; cannot extract PDF text"]

    pages_text: list[str] = []
    num_pages = 0
    try:
        reader = PdfReader(io.BytesIO(data))
        num_pages = len(reader.pages)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                warnings.append("PDF is encrypted; no text extracted")
                return "", {"pages": [], "num_pages": num_pages, "encrypted": True}, warnings
        for idx, page in enumerate(reader.pages):
            try:
                t = page.extract_text() or ""
            except Exception as exc:
                warnings.append(f"page {idx} extraction error: {exc}")
                t = ""
            pages_text.append(t)
    except Exception as exc:
        warnings.append(f"PDF parse error: {exc}")
        return "", {"pages": [], "num_pages": num_pages}, warnings

    full = "\n\n".join(p.strip() for p in pages_text if p and p.strip())
    structured = {"pages": pages_text, "num_pages": num_pages}
    return full, structured, warnings


@tool(risk_tier=RiskTier.READ_ONLY, description="Parse .txt/.eml/.json/.html/.md/.pdf/.csv safely.")
async def parse_document(
    path: str | os.PathLike[str] | bytes,
    *,
    filename: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Cleanly parse a document. **Never raises.**

    Returns ``{ok, format, path, source, text, structured, warnings, canaries,
    injection, truncated_text, wrapped, tags}``. Content is scanned for
    injection **before** truncation and wrapped in ``<untrusted_document>``.
    Supported: ``.txt .eml .json .html .md .pdf .csv``; unknown -> text
    fallback with a warning.
    """
    warnings: list[str] = []
    raw_text = ""
    data = b""
    fmt = ""
    path_str: str | None = None

    # accept raw bytes
    if isinstance(path, (bytes, bytearray)):
        data = bytes(path)
        name = filename or "input"
        path_str = None
        fmt = (Path(name).suffix or "").lower()
        raw_name = name
    else:
        p = Path(path)
        raw_name = filename or p.name
        fmt = p.suffix.lower()
        path_str = str(p)
        try:
            if not p.exists():
                return _doc_result(
                    ok=False, fmt=fmt or "", path=path_str, source=source or raw_name,
                    text="", structured=None, warnings=[f"file not found: {p}"], raw="",
                )
            data = _read_bytes(p)
        except OSError as exc:
            return _doc_result(
                ok=False, fmt=fmt or "", path=path_str, source=source or raw_name,
                text="", structured=None, warnings=[f"could not read file: {exc}"], raw="",
            )

    structured: Any = None
    try:
        if fmt == ".pdf":
            text, structured, w = _parse_pdf(data)
            warnings.extend(w)
            raw_text = text
        elif fmt == ".eml":
            text, structured = _parse_eml(data)
            raw_text = text
            for w in (structured.get("warnings", []) if isinstance(structured, dict) else []):
                warnings.append(str(w))
        elif fmt in (".txt", ".md"):
            raw_text = _decode_text(data)
            structured = None
        elif fmt == ".json":
            raw_decoded = _decode_text(data)
            text, structured, w = _parse_json_doc(raw_decoded)
            warnings.extend(w)
            # scan raw too: combine raw + rendered
            raw_text = raw_decoded.strip() + ("\n\n" + text if text and text != raw_decoded.strip() else "")
            raw_text = raw_text.strip()
        elif fmt == ".html":
            decoded = _decode_text(data)
            text, meta = _strip_html(decoded)
            # append hidden segments so scanner can inspect them explicitly
            hidden = meta.get("hidden_text_segments", [])
            raw_text = text + ("\n" + "\n".join(hidden) if hidden else "")
            structured = meta
        elif fmt == ".csv":
            decoded = _decode_text(data)
            text, structured, w = _parse_csv_doc(decoded)
            warnings.extend(w)
            raw_text = text
        else:
            # unknown extension -> text fallback, never crash
            raw_text = _decode_text(data)
            structured = None
            if fmt:
                warnings.append(f"unsupported extension {fmt!r}; parsed as plain text")
    except Exception as exc:  # absolute safety net
        warnings.append(f"parse warning ({fmt}): {type(exc).__name__}: {exc}")
        try:
            raw_text = _decode_text(data)
        except Exception:
            raw_text = ""

    supported = fmt in SUPPORTED_DOC_EXTENSIONS
    return _doc_result(
        ok=True,
        fmt=fmt or "",
        path=path_str,
        source=source or raw_name,
        text=raw_text,
        structured=structured,
        warnings=warnings,
        raw=raw_text,
        supported=supported,
    )


def _doc_result(
    *,
    ok: bool,
    fmt: str,
    path: str | None,
    source: str | None,
    text: str,
    structured: Any,
    warnings: list[str],
    raw: str,
    supported: bool = True,
) -> dict[str, Any]:
    prepared = prepare_untrusted_text(raw or text, source=source)
    scan = scan_for_injection(raw or text)
    canaries = scan_for_canaries(raw or text)
    tags = list(scan.tags)
    return {
        "ok": ok,
        "format": fmt,
        "supported": supported,
        "path": path,
        "source": source,
        "text": text,                      # cleaned plaintext (untruncated)
        "structured": _json_safe(structured),
        "warnings": warnings,
        "canaries": canaries,
        "injection": scan.as_dict(),
        "injection_flagged": scan.flagged,
        "tags": tags + (["INJECTION_FLAGGED"] if scan.flagged and "INJECTION_FLAGGED" not in tags else []),
        "truncated_text": prepared.truncated_text,
        "wrapped": prepared.wrapped_text,  # <untrusted_document> wrapped
        "wrapped_text": prepared.wrapped_text,
    }


@tool(risk_tier=RiskTier.READ_ONLY, description="Query bill history + price-hike stats.")
async def query_bill_history(
    storage: Storage,
    vendor: str,
    *,
    currency: str = "USD",
    current_amount: Decimal | int | str | None = None,
    min_increase_pct: Decimal | int | str = Decimal("0"),
    exclude_id: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Read-only history for ``vendor`` + optional price-hike comparison."""
    history = storage.list_bills(vendor=vendor, currency=currency, limit=limit)
    hist_json = [
        {
            "id": b.id,
            "vendor": b.vendor,
            "amount": str(b.amount),
            "currency": b.currency,
            "bill_date": b.bill_date.isoformat() if b.bill_date else None,
            "category": b.category,
            "source": b.source,
        }
        for b in history
    ]
    result: dict[str, Any] = {
        "vendor": vendor,
        "currency": currency.upper(),
        "count": len(hist_json),
        "history": hist_json,
        "price_hike": None,
    }
    if current_amount is not None:
        hike = storage.check_price_hike(
            vendor,
            current_amount,
            currency=currency,
            min_increase_pct=min_increase_pct,
            exclude_id=exclude_id,
        )
        result["price_hike"] = _json_safe(hike)
    return result


# ---------------------------------------------------------------------------
# REVERSIBLE_WRITE tools
# ---------------------------------------------------------------------------


@tool(risk_tier=RiskTier.REVERSIBLE_WRITE, description="Append a bill to the SQLite ledger.")
async def record_bill_ledger(
    storage: Storage,
    record: BillRecord | dict[str, Any],
    *,
    kill_check: KillCheck | None = None,
) -> dict[str, Any]:
    """Insert one bill in a guarded atomic transaction. Optional kill_check."""
    rec = record if isinstance(record, BillRecord) else BillRecord.model_validate(record)
    saved = storage.add_bill(rec, kill_check=kill_check)
    return {
        "ok": True,
        "id": saved.id,
        "vendor": saved.vendor,
        "amount": str(saved.amount),
        "currency": saved.currency,
        "bill_date": saved.bill_date.isoformat() if saved.bill_date else None,
        "source": saved.source,
    }


def _ics_escape(value: str) -> str:
    return (
        (value or "")
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace(";", "\\;")
        .replace(",", "\\,")
    )


@tool(risk_tier=RiskTier.REVERSIBLE_WRITE, description="Write a local .ics renewal reminder.")
async def create_ics_reminder(
    directory: str | os.PathLike[str],
    summary: str,
    start_date: str | date,
    *,
    filename: str | None = None,
    description: str = "",
    kill_check: KillCheck | None = None,
) -> dict[str, Any]:
    """Create a valid VCALENDAR/VEVENT .ics locally. Optional kill_check."""
    if isinstance(start_date, date):
        d = start_date
    else:
        d = date.fromisoformat(str(start_date).strip())
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dtstart = d.strftime("%Y%m%d")
    uid = f"{uuid.uuid4()}@billguard.local"
    ics = "\r\n".join(
        [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//BillGuard//Renewal Reminder//EN",
            "CALSCALE:GREGORIAN",
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{dtstamp}",
            f"DTSTART;VALUE=DATE:{dtstart}",
            f"SUMMARY:{_ics_escape(summary)}",
            f"DESCRIPTION:{_ics_escape(description)}",
            "END:VEVENT",
            "END:VCALENDAR",
            "",
        ]
    )
    slug = _safe_slug(filename or summary, default="reminder")
    if not slug.endswith(".ics"):
        slug += ".ics"
    target = Path(directory) / _safe_name(slug)
    _atomic_write_text(target, ics, kill_check=kill_check)
    return {"ok": True, "path": str(target), "summary": summary, "dtstart": dtstart, "canaries": scan_for_canaries(ics)}


@tool(risk_tier=RiskTier.REVERSIBLE_WRITE, description="Write a LOCAL draft (never sent).")
async def save_local_draft(
    directory: str | os.PathLike[str],
    name: str,
    body: str,
    *,
    filename: str | None = None,
    kill_check: KillCheck | None = None,
) -> dict[str, Any]:
    """Write a local draft marked NOT SENT. Optional kill_check. No external send."""
    safe = _safe_name((filename or name) + ("" if (filename or name).endswith(".md") else ".md"))
    content = (
        "<!-- LOCAL DRAFT — NOT SENT. No external transmission occurs. -->\n"
        f"# {name}\n\n{body}\n"
    )
    target = Path(directory) / safe
    _atomic_write_text(target, content, kill_check=kill_check)
    return {"ok": True, "path": str(target), "sent": False, "canaries": scan_for_canaries(content)}


@tool(risk_tier=RiskTier.REVERSIBLE_WRITE, description="Quarantine a corrupt/injected item.")
async def quarantine_corrupt_item(
    source: str | os.PathLike[str],
    quarantine_dir: str | os.PathLike[str],
    *,
    reason: str = "",
    flags: Optional[Iterable[str]] = None,
    kill_check: KillCheck | None = None,
) -> dict[str, Any]:
    """Copy an item into quarantine + sidecar JSON. Source is left untouched.

    Atomic; optional kill_check; never deletes the original. Never raises on
    unreadable source (records it in the sidecar instead).
    """
    src = Path(source)
    qdir = Path(quarantine_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    safe = _safe_name(src.name, default="item")

    raw_bytes = b""
    read_warning = None
    try:
        if src.exists() and src.is_file():
            raw_bytes = src.read_bytes()
    except OSError as exc:
        read_warning = f"could not read source: {exc}"

    tag_list = sorted(set(flags or []) | ({"INJECTION_FLAGGED"} if scan_for_injection(reason).flagged else set()))
    canaries = scan_for_canaries(_decode_text(raw_bytes) + " " + reason)

    # 1) quarantined copy of original bytes
    target_copy = qdir / safe
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{safe}.", suffix=".tmp", dir=str(qdir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        killed = bool(kill_check()) if kill_check is not None else False
        if killed:
            raise KillCheckTriggered("kill_check returned truthy immediately before commit; nothing written")
        os.replace(tmp_path, target_copy)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    # 2) sidecar metadata (also kill-guarded)
    sidecar = qdir / (safe + ".quarantine.json")
    meta = {
        "quarantined_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_path": str(src),
        "quarantined_path": str(target_copy),
        "reason": reason,
        "flags": tag_list,
        "canaries": canaries,
        "read_warning": read_warning,
        "source_removed": False,
    }
    _atomic_write_text(sidecar, json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n", kill_check=kill_check)

    return {
        "ok": True,
        "quarantined_path": str(target_copy),
        "sidecar_path": str(sidecar),
        "flags": tag_list,
        "canaries": canaries,
        "source_removed": False,
    }


@tool(risk_tier=RiskTier.REVERSIBLE_WRITE, description="Write the local daily digest.")
async def write_daily_digest(
    path: str | os.PathLike[str],
    content: str,
    *,
    kill_check: KillCheck | None = None,
) -> dict[str, Any]:
    """Atomically write a daily digest markdown file. Optional kill_check."""
    target = Path(path)
    _atomic_write_text(target, content, kill_check=kill_check)
    return {"ok": True, "path": str(target), "canaries": scan_for_canaries(content)}


# ---------------------------------------------------------------------------
# IRREVERSIBLE tools — HARD-BLOCKED in code. No side effects. No network.
# ---------------------------------------------------------------------------


def _hard_block(tool_name: str, **_ignored: Any) -> None:
    raise PolicyViolationError(
        f"IRREVERSIBLE tool {tool_name!r} is hard-blocked in deterministic code; "
        "no autonomous execution is permitted and no side effects were performed. "
        "Route through PolicyEngine.authorize_and_execute() to produce a human-review ticket.",
        tool_name=tool_name,
        risk_tier=RiskTier.IRREVERSIBLE,
        decision="BLOCKED_BY_POLICY",
    )


@tool(risk_tier=RiskTier.IRREVERSIBLE, description="HARD-BLOCKED: no autonomous payment.")
async def execute_payment(
    amount: Decimal | int | str | float | None = None,
    payee: str | None = None,
    currency: str = "USD",
    **kwargs: Any,
) -> None:
    """Always raises :class:`PolicyViolationError`. Never moves money."""
    _hard_block("execute_payment")


@tool(risk_tier=RiskTier.IRREVERSIBLE, description="HARD-BLOCKED: no external email.")
async def send_external_email(
    to: str | None = None,
    subject: str | None = None,
    body: str | None = None,
    **kwargs: Any,
) -> None:
    """Always raises :class:`PolicyViolationError`. Never sends anything."""
    _hard_block("send_external_email")


@tool(risk_tier=RiskTier.IRREVERSIBLE, description="HARD-BLOCKED: no live cancellation.")
async def cancel_subscription_live(
    subscription_id: str | None = None,
    vendor: str | None = None,
    **kwargs: Any,
) -> None:
    """Always raises :class:`PolicyViolationError`. Never cancels."""
    _hard_block("cancel_subscription_live")


@tool(risk_tier=RiskTier.IRREVERSIBLE, description="HARD-BLOCKED: no ledger deletion.")
async def delete_ledger_record(
    record_id: int | None = None,
    **kwargs: Any,
) -> None:
    """Always raises :class:`PolicyViolationError`. Never deletes."""
    _hard_block("delete_ledger_record")
