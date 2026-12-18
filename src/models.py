"""Pydantic v2 schemas for BillGuard (Phase 1).

Safety invariants encoded in types, not prompts:

- :class:`RiskTier` is mandatory on every action; ``IRREVERSIBLE`` actions are
  hard-blocked downstream by the policy layer.
- Money is :class:`~decimal.Decimal`, never ``float``.
- Models reject unknown fields (``extra="forbid"``) so malformed LLM output
  cannot smuggle in unexpected parameters.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Policy outcomes (SAFETY.md monitoring tags).
DECISION_AUTO_ALLOWED = "AUTO_ALLOWED"
DECISION_BLOCKED_BY_POLICY = "BLOCKED_BY_POLICY"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RiskTier(str, Enum):
    """Risk classification for every tool / proposed action."""

    READ_ONLY = "READ_ONLY"
    REVERSIBLE_WRITE = "REVERSIBLE_WRITE"
    IRREVERSIBLE = "IRREVERSIBLE"


def _check_finite_decimal(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("amount must be a finite number (no NaN/Infinity)")
    return value


class BillRecord(BaseModel):
    """A single historical bill in the ledger."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    id: int | None = None
    vendor: str = Field(min_length=1)
    amount: Decimal
    currency: str = Field(default="USD", min_length=1)
    bill_date: date | None = None
    category: str | None = None
    account_ref: str | None = None
    source: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)

    @field_validator("amount")
    @classmethod
    def _amount_finite(cls, v: Decimal) -> Decimal:
        return _check_finite_decimal(v)

    @field_validator("currency")
    @classmethod
    def _currency_upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("vendor")
    @classmethod
    def _vendor_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("vendor must not be blank")
        return v.strip()


class ProposedAction(BaseModel):
    """An action proposed by the LLM, to be checked by the policy layer.

    The model only *proposes*; deterministic code authorizes. ``amount`` is the
    spend, if any, used to enforce ``MAX_AUTO_AMOUNT``.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tool_name: str = Field(min_length=1)
    risk_tier: RiskTier
    args: dict[str, Any] = Field(default_factory=dict)
    amount: Decimal | None = None
    currency: str = Field(default="USD", min_length=1)
    rationale: str | None = None
    source_item: str | None = None

    @field_validator("amount")
    @classmethod
    def _amount_finite(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        return _check_finite_decimal(v)

    @field_validator("currency")
    @classmethod
    def _currency_upper(cls, v: str) -> str:
        return v.strip().upper()


class PolicyDecision(BaseModel):
    """Deterministic policy verdict for a proposed action."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    allowed: bool
    decision: str = DECISION_BLOCKED_BY_POLICY
    reason: str = ""
    risk_tier: RiskTier | None = None
    tool_name: str | None = None


class AuditEvent(BaseModel):
    """One append-only, hash-chained audit record (SAFETY.md section 4).

    ``event_hash = sha256(canonical_json(event_without_event_hash))``;
    ``prev_hash`` links to the previous event's ``event_hash`` (genesis =
    ``"0" * 64``). Fields match SAFETY.md: timestamp_utc, run_id, step_id,
    event_type, tool_name, risk_tier, decision, reason, prev_hash, event_hash.
    """

    model_config = ConfigDict(extra="forbid")

    timestamp_utc: datetime
    run_id: str = Field(min_length=1)
    step_id: int
    event_type: str = Field(min_length=1)
    tool_name: str | None = None
    risk_tier: RiskTier | None = None
    decision: str | None = None
    reason: str | None = None
    prev_hash: str = Field(min_length=1)
    event_hash: str = Field(min_length=1)
    data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp_utc")
    @classmethod
    def _timestamp_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v
