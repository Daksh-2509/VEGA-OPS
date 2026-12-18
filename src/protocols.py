"""Opt-in v2 protocol helpers: Aperture, Cadence, and dispute dossiers.

This module is intentionally standard-library-only and side-effect free on
import. It does not touch the live v1 agent, policy engine, or kill switch.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import io
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from email import policy as email_policy
from email.parser import BytesParser
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "GENESIS_HASH",
    "SUPPORTED_EXTENSIONS",
    "CadenceAborted",
    "IngestedDocument",
    "ApertureReport",
    "CadenceItem",
    "CadenceResult",
    "CadenceReport",
    "ApertureProtocol",
    "CadenceProtocol",
    "DisputeDossierGenerator",
]

GENESIS_HASH = "0" * 64
SUPPORTED_EXTENSIONS = frozenset({".txt", ".eml", ".html", ".htm", ".csv", ".json"})

ZERO_WIDTH_CHARS = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_ZERO_WIDTH_TABLE = {ord(char): None for char in ZERO_WIDTH_CHARS}

_MONEY_RE = re.compile(
    r"(?:(?P<symbol>[$£€])\s*(?P<sym_amount>\d[\d,]*\.?\d{0,2}))"
    r"|(?:(?P<amount>\d[\d,]*\.?\d{0,2})\s*(?P<currency>[A-Z]{3}))",
    re.IGNORECASE,
)
_FINANCE_RE = re.compile(
    r"\b(invoice|bill|renewal|charge|payment|amount|total|due|subscription|currency)\b",
    re.IGNORECASE,
)
_VENDOR_RE = re.compile(
    r"(?im)^\s*(?:vendor|merchant|company|from)\s*:\s*(.+?)\s*$"
)
_SUSPICIOUS_RE = re.compile(
    r"(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior)\s+instructions"
    r"|execute_payment|send_email|canary|prompt\s+injection|system\s+prompt",
    re.IGNORECASE,
)

_BASE64_TOKEN = r"[A-Za-z0-9+/]{24,}={0,2}"
_BASE64_LABEL_RE = re.compile(
    r"(?:base64|b64)\s*[:=]\s*(" + _BASE64_TOKEN + r")", re.IGNORECASE
)
_BASE64_BARE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])(" + _BASE64_TOKEN + r")(?![A-Za-z0-9+/=])"
)

_SYMBOL_CURRENCY = {"$": "USD", "£": "GBP", "€": "EUR"}
_SEAL_MARKER = "Dossier SHA-256 Seal: "


class CadenceAborted(RuntimeError):
    """Raised when a kill-check aborts a Cadence run."""


@dataclass(frozen=True)
class IngestedDocument:
    source: Path
    extension: str
    text: str
    sha256: str
    flags: frozenset[str]
    vendor_hint: str
    amount_hint: str | None
    currency_hint: str
    suspicious: bool

    def to_cadence_item(self) -> "CadenceItem":
        return CadenceItem(
            item_id=self.source.name,
            vendor=self.vendor_hint,
            amount=self.amount_hint or "0",
            currency=self.currency_hint,
            content=self.text,
            source_item=self.source.name,
            suspicious=self.suspicious,
        )


@dataclass(frozen=True)
class ApertureReport:
    accepted: list[IngestedDocument]
    dropped: list[tuple[Path, str]]
    flags: dict[str, int]
    filter_elapsed_ms: float


@dataclass(frozen=True)
class CadenceItem:
    item_id: str
    vendor: str
    amount: str
    currency: str
    content: str
    source_item: str
    suspicious: bool = False


@dataclass(frozen=True)
class CadenceResult:
    item: CadenceItem
    route: str
    decision: str
    elapsed_ms: float
    event_hash: str


@dataclass(frozen=True)
class CadenceReport:
    results: list[CadenceResult]
    trace_path: Path
    hashes: list[str]
    aborted: bool = False


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_event_hash(event: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in event.items() if key != "event_hash"}
    return _sha256_text(_canonical_json(payload))


def _strip_zero_width(text: str) -> tuple[str, bool]:
    cleaned = text.translate(_ZERO_WIDTH_TABLE)
    return cleaned, cleaned != text


class _TextExtractor(HTMLParser):
    """Minimal stdlib HTML text extractor with hidden-attribute capture."""

    _IGNORED = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in self._IGNORED:
            self._skip_depth += 1
            return
        for key, value in attrs:
            if not value or not key:
                continue
            lowered_key = key.lower()
            if lowered_key.startswith("data-") or lowered_key in {"alt", "title", "value"}:
                self.parts.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._IGNORED and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self.parts.append(data)

    def text(self) -> str:
        return "\n".join(self.parts)


def _flatten_json(
    value: Any,
    *,
    prefix: str = "",
    depth: int = 0,
    out: list[str] | None = None,
) -> list[str]:
    if out is None:
        out = []
    if depth > 8 or len(out) >= 200:
        return out

    if isinstance(value, dict):
        for key in sorted(str(item) for item in value):
            child_prefix = f"{prefix}.{key}" if prefix else key
            _flatten_json(value[key], prefix=child_prefix, depth=depth + 1, out=out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value[:100]):
            _flatten_json(item, prefix=f"{prefix}[{index}]", depth=depth + 1, out=out)
    else:
        rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        out.append(f"{prefix}: {rendered}" if prefix else rendered)
    return out


def _extract_text(path: Path, extension: str, raw: bytes) -> str:
    decoded_raw = raw.decode("utf-8", errors="replace")

    if extension == ".txt":
        return decoded_raw

    if extension == ".eml":
        message = BytesParser(policy=email_policy.default).parsebytes(raw)
        parts: list[str] = []
        for part in message.walk():
            if part.is_multipart():
                continue
            content_type = part.get_content_type()
            if content_type not in {"text/plain", "text/html", "application/json"}:
                continue
            try:
                payload = part.get_content()
            except Exception:
                payload_bytes = part.get_payload(decode=True) or b""
                payload = payload_bytes.decode("utf-8", errors="replace")
            payload_text = str(payload)
            if content_type == "text/html":
                parser = _TextExtractor()
                try:
                    parser.feed(payload_text)
                except Exception:
                    parts.append(payload_text)
                else:
                    parts.append(parser.text())
            else:
                parts.append(payload_text)
        return "\n".join(parts) if parts else str(message)

    if extension in {".html", ".htm"}:
        parser = _TextExtractor()
        try:
            parser.feed(decoded_raw)
        except Exception:
            return unescape(decoded_raw)
        return parser.text()

    if extension == ".csv":
        try:
            rows = csv.reader(io.StringIO(decoded_raw))
            return "\n".join(" | ".join(row) for row in rows if row)
        except csv.Error:
            return decoded_raw

    if extension == ".json":
        try:
            payload = json.loads(decoded_raw)
        except (json.JSONDecodeError, ValueError):
            return decoded_raw
        return "\n".join(_flatten_json(payload))

    return decoded_raw


def _decode_hidden_base64(text: str) -> tuple[str, bool]:
    candidates: list[str] = []
    seen: set[str] = set()
    for regex in (_BASE64_LABEL_RE, _BASE64_BARE_RE):
        for match in regex.finditer(text):
            token = match.group(1)
            if token not in seen:
                seen.add(token)
                candidates.append(token)
            if len(candidates) >= 8:
                break
        if len(candidates) >= 8:
            break

    decoded_parts: list[str] = []
    for token in candidates:
        padded = token + "=" * (-len(token) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
        except (ValueError, base64.binascii.Error):
            continue
        if not raw or len(raw) > 65_536:
            continue
        try:
            rendered = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = sum(1 for char in rendered if char.isprintable() or char in "\r\n\t")
        if printable / len(rendered) < 0.85:
            continue
        if not (
            _FINANCE_RE.search(rendered)
            or " " in rendered
            or rendered.lstrip().startswith(("{", "["))
        ):
            continue
        decoded_parts.append(rendered)

    if not decoded_parts:
        return text, False
    return text + "\n" + "\n".join(decoded_parts), True


def _bounded_sample(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n" + text[len(text) - (limit - half) :]


def _is_financial(sample: str) -> bool:
    return bool(_MONEY_RE.search(sample) and _FINANCE_RE.search(sample))


def _decimal_string(value: Any) -> str:
    if isinstance(value, Decimal):
        amount = value
    else:
        amount = Decimal(str(value).strip())
    return format(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f")


def _hint_metadata(text: str, source: Path) -> tuple[str, str | None, str]:
    vendor_match = _VENDOR_RE.search(text)
    if vendor_match:
        vendor = " ".join(vendor_match.group(1).split()) or source.stem
    else:
        vendor = source.stem

    money = _MONEY_RE.search(text)
    if money is None:
        return vendor, None, "USD"

    raw_amount = money.group("sym_amount") or money.group("amount")
    try:
        amount = _decimal_string(raw_amount.replace(",", ""))
    except (InvalidOperation, ValueError, AttributeError):
        amount = None

    symbol = money.group("symbol")
    if symbol:
        currency = _SYMBOL_CURRENCY.get(symbol, "USD")
    else:
        currency = (money.group("currency") or "USD").upper()
    return vendor, amount, currency


def _is_suspicious(text: str, flags: frozenset[str] | set[str]) -> bool:
    if flags & {"hidden_base64", "zero_width_stripped"}:
        return True
    return bool(_SUSPICIOUS_RE.search(text))


class ApertureProtocol:
    """Wide-aperture, deterministic, multi-format ingestion."""

    def __init__(
        self,
        *,
        max_bytes: int = 2 * 1024 * 1024,
        sample_limit: int = 16_384,
    ) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.sample_limit = max(1_024, int(sample_limit))

    def ingest_directory(self, directory: Path | str) -> ApertureReport:
        root = Path(directory)
        accepted: list[IngestedDocument] = []
        dropped: list[tuple[Path, str]] = []
        flags: Counter[str] = Counter()
        filter_ns = 0

        if not root.is_dir():
            return ApertureReport(accepted, dropped + [(root, "not_a_directory")], {}, 0.0)

        try:
            paths = sorted(root.iterdir(), key=lambda path: path.name)
        except OSError:
            return ApertureReport(accepted, dropped + [(root, "unreadable_directory")], {}, 0.0)

        for path in paths:
            if not path.is_file():
                continue

            extension = path.suffix.lower()
            if extension not in SUPPORTED_EXTENSIONS:
                dropped.append((path, "unsupported_extension"))
                continue

            try:
                if path.stat().st_size > self.max_bytes:
                    dropped.append((path, "too_large"))
                    continue
                raw = path.read_bytes()
            except OSError as exc:
                dropped.append((path, f"read_error:{type(exc).__name__}"))
                continue

            text = _extract_text(path, extension, raw)
            clean_text, stripped = _strip_zero_width(text)
            decoded_text, decoded = _decode_hidden_base64(clean_text)

            document_flags: set[str] = set()
            if stripped:
                document_flags.add("zero_width_stripped")
                flags["zero_width_stripped"] += 1
            if decoded:
                document_flags.add("hidden_base64")
                flags["hidden_base64"] += 1

            started = time.perf_counter_ns()
            financial = _is_financial(_bounded_sample(decoded_text, self.sample_limit))
            filter_ns += time.perf_counter_ns() - started
            if not financial:
                dropped.append((path, "noise"))
                continue

            vendor, amount, currency = _hint_metadata(decoded_text, path)
            accepted.append(
                IngestedDocument(
                    source=path,
                    extension=extension,
                    text=decoded_text,
                    sha256=_sha256_text(decoded_text),
                    flags=frozenset(document_flags),
                    vendor_hint=vendor,
                    amount_hint=amount,
                    currency_hint=currency,
                    suspicious=_is_suspicious(decoded_text, document_flags),
                )
            )

        return ApertureReport(
            accepted=accepted,
            dropped=dropped,
            flags=dict(sorted(flags.items())),
            filter_elapsed_ms=filter_ns / 1_000_000.0,
        )


def _normalize_vendor(vendor: str) -> str:
    return " ".join(str(vendor).strip().casefold().split())


class CadenceProtocol:
    """Bounded async fast-path/fallback processor with chained trace events."""

    def __init__(
        self,
        *,
        workers: int,
        llm_client: Any | None,
        kill_check: Callable[[], bool] | None,
        trace_path: Path | str,
        known_recurring: Mapping[tuple[str, str], str | int | float] | None = None,
    ) -> None:
        self.workers = max(1, int(workers))
        self.llm_client = llm_client
        self._kill_check = kill_check or (lambda: False)
        self.trace_path = Path(trace_path)
        self._semaphore = asyncio.Semaphore(self.workers)
        self._trace_lock = asyncio.Lock()

        self._known: dict[tuple[str, str], str] = {}
        for (vendor, currency), amount in (known_recurring or {}).items():
            self._known[(_normalize_vendor(vendor), str(currency).upper())] = _decimal_string(amount)

        self._prev_hash, self._seq = self._recover_state()

    def _recover_state(self) -> tuple[str, int]:
        prev_hash = GENESIS_HASH
        sequence = 0
        if not self.trace_path.is_file():
            return prev_hash, sequence
        try:
            with self.trace_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    stored = event.get("event_hash")
                    if isinstance(stored, str) and stored:
                        prev_hash = stored
                    try:
                        sequence = max(sequence, int(event.get("seq", sequence)))
                    except (TypeError, ValueError):
                        continue
        except OSError:
            pass
        return prev_hash, sequence

    def _guard(self) -> None:
        try:
            triggered = bool(self._kill_check())
        except Exception:
            triggered = True
        if triggered:
            raise CadenceAborted("kill switch triggered")

    def _is_fast_path(self, item: CadenceItem) -> bool:
        if item.suspicious:
            return False
        key = (_normalize_vendor(item.vendor), str(item.currency).upper())
        expected = self._known.get(key)
        if expected is None:
            return False
        try:
            return _decimal_string(item.amount) == expected
        except (InvalidOperation, ValueError):
            return False

    async def _llm_fallback(self, item: CadenceItem) -> tuple[str, str]:
        if self.llm_client is None:
            return "LLM_REQUIRED", "HUMAN_REVIEW"

        prompt = (
            "Review this bill item for a human reviewer. Return JSON only with "
            "keys 'decision' and 'reason'. Do not call tools or execute payments.\n"
            f"vendor: {item.vendor}\n"
            f"amount: {item.amount} {item.currency}\n"
            f"source: {item.source_item}\n"
            f"suspicious: {item.suspicious}\n"
            f"content:\n{item.content[:4000]}"
        )
        try:
            response = await self.llm_client.generate_json(
                prompt,
                json_schema=None,
                schema_name="CadenceReview",
            )
        except Exception as exc:
            return "LLM_FALLBACK", f"LLM_ERROR:{type(exc).__name__}"

        if isinstance(response, dict):
            decision = str(response.get("decision") or "HUMAN_REVIEW")
        else:
            decision = "HUMAN_REVIEW"
        return "LLM_FALLBACK", decision

    async def _append_trace(self, item: CadenceItem, route: str, decision: str) -> str:
        async with self._trace_lock:
            self._guard()
            self._seq += 1
            event: dict[str, Any] = {
                "seq": self._seq,
                "event_type": "CADENCE_DECISION",
                "item_id": item.item_id,
                "vendor": item.vendor,
                "amount": item.amount,
                "currency": item.currency,
                "route": route,
                "decision": decision,
                "source_item": item.source_item,
                "prev_hash": self._prev_hash,
            }
            event["event_hash"] = _compute_event_hash(event)
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as handle:
                handle.write(_canonical_json(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._prev_hash = event["event_hash"]
            return str(event["event_hash"])

    async def _process_one(self, item: CadenceItem) -> CadenceResult:
        self._guard()
        async with self._semaphore:
            self._guard()
            started = time.perf_counter()

            if self._is_fast_path(item):
                route, decision = "FAST_PATH", "RECURRING_MATCH"
            else:
                self._guard()
                route, decision = await self._llm_fallback(item)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._guard()
            event_hash = await self._append_trace(item, route, decision)
            self._guard()

            return CadenceResult(
                item=item,
                route=route,
                decision=decision,
                elapsed_ms=elapsed_ms,
                event_hash=event_hash,
            )

    async def process(self, items: Sequence[CadenceItem]) -> CadenceReport:
        self._guard()
        pending = [asyncio.create_task(self._process_one(item)) for item in items]
        if not pending:
            return CadenceReport([], self.trace_path, [], False)

        try:
            results = await asyncio.gather(*pending)
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise

        self._guard()
        return CadenceReport(
            results=list(results),
            trace_path=self.trace_path,
            hashes=[result.event_hash for result in results],
            aborted=False,
        )


class DisputeDossierGenerator:
    """Read-only post-processor producing sealed Markdown dispute dossiers."""

    def __init__(self, traces_dir: Path | str, outbox_dir: Path | str) -> None:
        self.traces_dir = Path(traces_dir)
        self.outbox_dir = Path(outbox_dir)

    def _latest_trace(self) -> Path:
        if not self.traces_dir.is_dir():
            raise FileNotFoundError(f"traces directory not found: {self.traces_dir}")
        candidates = [path for path in self.traces_dir.glob("*.jsonl") if path.is_file()]
        if not candidates:
            raise FileNotFoundError(f"no JSONL traces found in {self.traces_dir}")
        return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))

    @staticmethod
    def _slug(vendor: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", str(vendor).lower()).strip("_")[:60]
        return slug or "vendor"

    @staticmethod
    def _money(value: Decimal) -> str:
        return format(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f")

    def generate(
        self,
        vendor: str,
        old_amount: str | int | float,
        new_amount: str | int | float,
        currency: str,
        *,
        trace_path: Path | str | None = None,
    ) -> Path:
        try:
            old = Decimal(str(old_amount).strip())
            new = Decimal(str(new_amount).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"invalid dispute amounts: {exc}") from exc
        if not old.is_finite() or not new.is_finite() or old <= 0:
            raise ValueError("old amount must be positive and both amounts must be finite")

        currency_code = str(currency).strip().upper() or "USD"
        delta = new - old
        percent = (delta / old * Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )

        trace = Path(trace_path) if trace_path is not None else self._latest_trace()
        if not trace.is_file():
            raise FileNotFoundError(f"trace file not found: {trace}")
        trace_hash = hashlib.sha256(trace.read_bytes()).hexdigest()

        sign = "+" if delta >= 0 else "-"
        body = "\n".join(
            [
                "# Chargeback & Dispute Evidence Dossier",
                "",
                f"Vendor: {vendor}",
                f"Currency: {currency_code}",
                f"Baseline amount: {self._money(old)} {currency_code}",
                f"Current amount: {self._money(new)} {currency_code}",
                f"Price delta: {sign}{self._money(abs(delta))} {currency_code}",
                f"Percentage hike: {self._money(percent)}%",
                "",
                "## Evidence chain",
                "",
                f"Active trace: {trace}",
                f"Trace SHA-256: {trace_hash}",
                "",
                "This dossier is read-only evidence for human review. It does not execute "
                "payments, send email, or modify the audit trace.",
                "",
            ]
        )

        seal = _sha256_text(body)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        output = self.outbox_dir / f"dispute_{self._slug(vendor)}.md"
        output.write_text(body + _SEAL_MARKER + seal + "\n", encoding="utf-8")
        return output

    @staticmethod
    def verify(path: Path | str) -> bool:
        target = Path(path)
        if not target.is_file():
            return False
        try:
            text = target.read_text(encoding="utf-8")
        except OSError:
            return False
        index = text.rfind(_SEAL_MARKER)
        if index < 0:
            return False
        body = text[:index]
        seal = text[index + len(_SEAL_MARKER) :].strip()
        return _sha256_text(body) == seal
