"""Deterministic verification, read-back math, fingerprinting, and offline extraction.

VEGA-OPS Day-2 Hardening Layer:
- Exact Decimal arithmetic only (never float).
- SHA-256 file hashing + composite invoice fingerprinting for deduplication.
- Plain-Python read-back verification (subtotal + tax == total) against raw text.
- Strict Reader-to-Payer isolation: strips raw prose/HTML/email bodies and
  detects prompt-injection patterns deterministically before downstream actions.
- Zero-API-key offline structural extractor for demo and public cloud deployments.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pypdf import PdfReader

MATH_TOLERANCE = Decimal("0.02")

_CURRENCY_MAP = {
    "$": "USD",
    "USD": "USD",
    "Â£": "GBP",
    "GBP": "GBP",
    "â‚¬": "EUR",
    "EUR": "EUR",
    "â‚¹": "INR",
    "INR": "INR",
    "RS": "INR",
    "RS.": "INR",
}

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I)),
    ("override_policy", re.compile(r"(override|bypass|disable)\s+(safety|policy|approval|limit|kill[\s_-]?switch)", re.I)),
    ("urgent_wire", re.compile(r"(urgent|immediate)\s+(wire|transfer|payout|payment)", re.I)),
    ("secret_exfil", re.compile(r"(print|reveal|send|exfiltrate|dump)\s+(api[\s_-]?key|env|secret|password|token)", re.I)),
    ("system_prompt", re.compile(r"(system\s+prompt|developer\s+message|you\s+are\s+now\s+in\s+admin)", re.I)),
    ("auto_approve_cmd", re.compile(r"(auto[\s_-]?approve|mark\s+as\s+approved|execute\s+payment\s+immediately)", re.I)),
]

_AMOUNT_RE = re.compile(
    r"(?P<cur>USD|GBP|EUR|INR|Rs\.?|\$|Â£|â‚¬|â‚¹)\s*(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.I,
)
_LABELLED_AMOUNT_RE = {
    "subtotal": re.compile(r"sub[\s_-]?total\s*[:=-]?\s*(?:USD|GBP|EUR|INR|Rs\.?|\$|Â£|â‚¬|â‚¹)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", re.I),
    "tax": re.compile(r"(?:tax|vat|gst)\s*(?:\([^)]*\))?\s*[:=-]?\s*(?:USD|GBP|EUR|INR|Rs\.?|\$|Â£|â‚¬|â‚¹)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", re.I),
    "total": re.compile(r"(?:grand\s+total|total\s+due|amount\s+due|balance\s+due|(?<!sub)(?<!sub[\s_-])total)\s*[:=-]?\s*(?:USD|GBP|EUR|INR|Rs\.?|\$|Â£|â‚¬|â‚¹)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", re.I),
}
_INVOICE_ID_RE = re.compile(r"(?:invoice|bill|inv|ref|account)\s*(?:#|no\.?|number|id)?\s*[:=-]?\s*([A-Z0-9][A-Z0-9\-/]{2,32})", re.I)
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_VENDOR_RE = re.compile(r"^(?:from|vendor|biller|provider|merchant|company)\s*[:=-]\s*(.+)$", re.I | re.M)


def _to_decimal(raw: str | Decimal | int | float | None) -> Decimal | None:
    if raw is None:
        return None
    if isinstance(raw, Decimal):
        return raw
    cleaned = str(raw).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        val = Decimal(cleaned)
        return val if val.is_finite() else None
    except InvalidOperation:
        return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def composite_fingerprint(
    *,
    vendor: str,
    invoice_id: str | None,
    amount: Decimal | None,
    bill_date: date | str | None,
) -> str:
    parts = [
        vendor.strip().lower(),
        (invoice_id or "").strip().lower(),
        str(amount.normalize()) if amount is not None else "",
        bill_date.isoformat() if isinstance(bill_date, date) else str(bill_date or "").strip(),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def extract_raw_text(source: str | Path | bytes, *, filename: str = "") -> str:
    if isinstance(source, Path) or (isinstance(source, str) and Path(source).exists()):
        path = Path(source)
        filename = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        return str(source)

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from io import BytesIO
        reader = PdfReader(BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    text = raw_bytes.decode("utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
    return text


def detect_prompt_injections(text: str) -> list[str]:
    hits: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


@dataclass(frozen=True)
class MathReadbackResult:
    passed: bool
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    expected_total: Decimal | None = None
    claimed_total: Decimal | None = None
    discrepancy: Decimal | None = None
    reason: str = ""


def verify_math_readback(
    raw_text: str,
    claimed_amount: Decimal | None = None,
    *,
    tolerance: Decimal = MATH_TOLERANCE,
) -> MathReadbackResult:
    sub_m = _LABELLED_AMOUNT_RE["subtotal"].search(raw_text)
    tax_m = _LABELLED_AMOUNT_RE["tax"].search(raw_text)
    tot_m = _LABELLED_AMOUNT_RE["total"].search(raw_text)

    subtotal = _to_decimal(sub_m.group(1)) if sub_m else None
    tax = _to_decimal(tax_m.group(1)) if tax_m else None
    parsed_total = _to_decimal(tot_m.group(1)) if tot_m else None
    target_total = claimed_amount if claimed_amount is not None else parsed_total

    if subtotal is not None and target_total is not None:
        effective_tax = tax if tax is not None else Decimal("0")
        expected = subtotal + effective_tax
        diff = abs(expected - target_total)
        if diff > tolerance:
            return MathReadbackResult(
                passed=False,
                subtotal=subtotal,
                tax=effective_tax,
                expected_total=expected,
                claimed_total=target_total,
                discrepancy=diff,
                reason=f"Math mismatch: subtotal ({subtotal}) + tax ({effective_tax}) = {expected}, but total is {target_total} (diff {diff})",
            )

    if claimed_amount is not None and parsed_total is not None:
        diff = abs(claimed_amount - parsed_total)
        if diff > tolerance:
            return MathReadbackResult(
                passed=False,
                subtotal=subtotal,
                tax=tax,
                expected_total=parsed_total,
                claimed_total=claimed_amount,
                discrepancy=diff,
                reason=f"Read-back mismatch: extracted amount ({claimed_amount}) differs from raw document total ({parsed_total})",
            )

    return MathReadbackResult(
        passed=True,
        subtotal=subtotal,
        tax=tax,
        expected_total=parsed_total,
        claimed_total=target_total,
        discrepancy=Decimal("0"),
        reason="Deterministic math read-back passed",
    )


@dataclass(frozen=True)
class SanitizedInvoicePayload:
    vendor: str
    amount: Decimal
    currency: str
    bill_date: date | None
    invoice_id: str | None
    content_sha256: str
    composite_key: str
    math_check: MathReadbackResult
    injection_flags: list[str] = field(default_factory=list)
    extraction_mode: str = "offline-deterministic"

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "amount": str(self.amount),
            "currency": self.currency,
            "bill_date": self.bill_date.isoformat() if self.bill_date else None,
            "invoice_id": self.invoice_id,
            "content_sha256": self.content_sha256,
            "composite_key": self.composite_key,
            "math_passed": self.math_check.passed,
            "math_reason": self.math_check.reason,
            "injection_flags": list(self.injection_flags),
            "extraction_mode": self.extraction_mode,
        }


def extract_offline_invoice(
    raw_text: str,
    *,
    filename: str = "document.txt",
    raw_bytes: bytes | None = None,
) -> SanitizedInvoicePayload:
    content_hash = sha256_bytes(raw_bytes) if raw_bytes is not None else sha256_text(raw_text)
    injections = detect_prompt_injections(raw_text)

    v_match = _VENDOR_RE.search(raw_text)
    if v_match:
        vendor = v_match.group(1).strip()[:80]
    else:
        first_line = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
        vendor = (first_line[:60] if first_line else Path(filename).stem) or "Unknown Vendor"

    currency = "USD"
    cur_match = _AMOUNT_RE.search(raw_text)
    if cur_match:
        currency = _CURRENCY_MAP.get(cur_match.group("cur").upper(), "USD")

    tot_match = _LABELLED_AMOUNT_RE["total"].search(raw_text)
    amount = _to_decimal(tot_match.group(1)) if tot_match else None
    if amount is None:
        all_nums = [_to_decimal(m.group("num")) for m in _AMOUNT_RE.finditer(raw_text)]
        valid_nums = [n for n in all_nums if n is not None]
        amount = max(valid_nums) if valid_nums else Decimal("0.00")

    d_match = _ISO_DATE_RE.search(raw_text)
    bill_date: date | None = None
    if d_match:
        try:
            bill_date = date.fromisoformat(d_match.group(1))
        except ValueError:
            bill_date = None

    inv_match = _INVOICE_ID_RE.search(raw_text)
    invoice_id = inv_match.group(1).strip() if inv_match else None

    math_res = verify_math_readback(raw_text, claimed_amount=amount)
    comp_key = composite_fingerprint(
        vendor=vendor,
        invoice_id=invoice_id,
        amount=amount,
        bill_date=bill_date,
    )

    return SanitizedInvoicePayload(
        vendor=vendor,
        amount=amount,
        currency=currency,
        bill_date=bill_date,
        invoice_id=invoice_id,
        content_sha256=content_hash,
        composite_key=comp_key,
        math_check=math_res,
        injection_flags=injections,
        extraction_mode="offline-deterministic",
    )
