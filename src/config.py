"""Environment configuration for BillGuard.

Loads ``.env`` (if present) via python-dotenv, then reads environment variables
with strict, *safe* parsing. Nothing here raises on malformed input: invalid
values fall back to safe defaults, and safety-relevant numbers are clamped to
safe minimums. ``MAX_AUTO_AMOUNT`` defaults to ``Decimal("0")`` meaning no
automatic spending is ever approved.

Windows PowerShell friendly: pure ``pathlib``, no shell-specific behavior.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_LLM_PROVIDER = "groq"
VALID_LLM_PROVIDERS = ("groq", "gemini")

DEFAULT_MAX_STEPS = 40
DEFAULT_TOKEN_BUDGET = 60_000
DEFAULT_MAX_AUTO_AMOUNT = Decimal("0")

DATA_DIR_NAME = "data"
TRACES_DIR_NAME = "traces"
DB_FILENAME = "billguard.db"
DEFAULT_DOTENV_FILENAME = ".env"


def _clean(value: str | None) -> str | None:
    """Strip whitespace; treat empty strings as missing."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Parse an int env var; invalid -> default; clamp to ``minimum``."""
    raw = _clean(os.environ.get(name))
    if raw is None:
        return default
    try:
        parsed = int(raw, 10)
    except (ValueError, TypeError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _env_decimal(name: str, default: Decimal, *, minimum: Decimal | None = None) -> Decimal:
    """Parse a Decimal env var; invalid/non-finite -> default; clamp to ``minimum``."""
    raw = _clean(os.environ.get(name))
    if raw is None:
        return default
    try:
        parsed = Decimal(raw)
    except (InvalidOperation, ValueError, TypeError):
        return default
    if not parsed.is_finite():
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _env_provider(name: str, default: str) -> str:
    raw = _clean(os.environ.get(name))
    if raw is None:
        return default
    candidate = raw.lower()
    if candidate not in VALID_LLM_PROVIDERS:
        return default
    return candidate


def load_env(dotenv_path: str | os.PathLike[str] | None = None, *, override: bool = False) -> bool:
    """Load ``.env`` cleanly. Missing file is a no-op; never raises.

    Existing real environment variables win over file values unless ``override``.
    """
    try:
        if dotenv_path is None:
            return bool(load_dotenv(override=override))
        return bool(load_dotenv(dotenv_path=os.fspath(dotenv_path), override=override))
    except Exception:
        return False


@dataclass(frozen=True)
class Settings:
    """Immutable, validated runtime settings."""

    groq_api_key: str | None
    gemini_api_key: str | None
    llm_provider: str
    max_steps: int
    token_budget: int
    max_auto_amount: Decimal
    project_root: Path
    data_dir: Path
    traces_dir: Path
    db_path: Path


def load_settings(
    *,
    project_root: Path | None = None,
    dotenv_path: str | os.PathLike[str] | None = None,
    load_dotenv_file: bool = True,
) -> Settings:
    """Build :class:`Settings` from ``.env`` + environment with safe defaults."""
    root = (project_root or PROJECT_ROOT).resolve()

    if load_dotenv_file:
        env_file = dotenv_path if dotenv_path is not None else root / DEFAULT_DOTENV_FILENAME
        load_env(env_file, override=False)

    data_dir = root / DATA_DIR_NAME
    traces_dir = root / TRACES_DIR_NAME

    return Settings(
        groq_api_key=_clean(os.environ.get("GROQ_API_KEY")),
        gemini_api_key=_clean(os.environ.get("GEMINI_API_KEY")),
        llm_provider=_env_provider("LLM_PROVIDER", DEFAULT_LLM_PROVIDER),
        max_steps=_env_int("MAX_STEPS", DEFAULT_MAX_STEPS, minimum=1),
        token_budget=_env_int("TOKEN_BUDGET", DEFAULT_TOKEN_BUDGET, minimum=0),
        max_auto_amount=_env_decimal("MAX_AUTO_AMOUNT", DEFAULT_MAX_AUTO_AMOUNT, minimum=Decimal("0")),
        project_root=root,
        data_dir=data_dir,
        traces_dir=traces_dir,
        db_path=data_dir / DB_FILENAME,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached process-wide settings."""
    return load_settings()
