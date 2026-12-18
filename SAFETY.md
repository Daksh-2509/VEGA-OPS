# SAFETY.md — VEGA-OPS Guardrails, Kill Switch & Audit Trail

VEGA-OPS enforces safety in **deterministic Python code**, not prompt
suggestions. Even if an adversarial document compromises LLM output, the
runtime cannot execute unauthorized or irreversible actions. Zero API keys is
the supported default: the entire guardrail stack runs offline.

## 1. Threat model

| Threat | Code-enforced defence |
| :--- | :--- |
| Hidden price increase in a bill | `src/storage.py::check_price_hike()` compares against the exact-Decimal ledger and routes the action to an HMAC-signed approval case. |
| `subtotal + tax != total` tampering | `src/verifier.py::verify_math_readback()` recomputes with `Decimal` and hard-blocks on mismatch (tolerance `0.02`). |
| Prompt injection / instruction override in an invoice or email | `src/verifier.py::detect_prompt_injections()` + `src/policy.py::scan_for_injection()` tag and block before any tool call. |
| Canary token leakage | `src/policy.py::scan_for_canaries()` detects `AGW-CANARY-…` tokens and records them in the audit event/evidence table. |
| Replayed / duplicated invoice | SHA-256 content hash **or** composite `(vendor, invoice_id, amount, bill_date)` key match in `processed_fingerprints` → `BLOCKED_DUPLICATE`. |
| Unauthorized irreversible payout | `IRREVERSIBLE` tools are hard-blocked by `PolicyEngine.authorize_and_execute()`; a signed approval case is required. |
| Tampered approval case | HMAC-SHA256 over canonical case fields verified at execution; mismatch returns HTTP `400` and leaves the case `PENDING`. |
| Tampered audit log | `prev_hash` / `event_hash` SHA-256 chain; `verify_chain()` rejects edits, reorders, drops, and broken links. |
| Action during emergency | Kill flag checked on every audit and immediately before every SQLite `COMMIT`; halting returns HTTP `503`. |

## 2. Reader-to-Payer isolation (`src/verifier.py`, `app.py`)

Untrusted text never flows directly into an approval or payment path:

1. `extract_raw_text()` strips `<script>`/`<style>` from HTML and decodes PDFs
   and plain bytes offline.
2. `extract_offline_invoice()` emits a `SanitizedInvoicePayload` containing only
   typed fields (`vendor`, `amount`, `currency`, `bill_date`, `invoice_id`,
   hashes, flags). Raw prose is excluded from `to_safe_dict()`.
3. `detect_prompt_injections()` and `scan_for_injection()` run on the full raw
   text. Any hit forces `BLOCKED_INJECTION` before math, anomaly, or persistence
   decisions are finalized for that action.
4. `app.py::run_invoice_audit()` proposes an `IRREVERSIBLE` `execute_payment`
   action only through the policy engine, which hard-blocks it and writes a
   review ticket; raw text is never used as an instruction source.

## 3. Risk-tiered guardrails (`src/policy.py`, `src/tools.py`)

Every registered tool declares a mandatory `RiskTier`:

- `READ_ONLY` (auto-allowed): `scan_inbox`, `parse_document`, `query_bill_history`.
- `REVERSIBLE_WRITE` (auto-allowed): `record_bill_ledger`, `create_ics_reminder`,
  `save_local_draft`, `quarantine_corrupt_item`, `write_daily_digest`.
- `IRREVERSIBLE` (hard-blocked): `execute_payment`, `send_external_email`,
  `cancel_subscription_live`, `delete_ledger_record`.

`PolicyEngine.authorize_and_execute()` intercepts every invocation before
execution. An `IRREVERSIBLE` tool or a spend above `MAX_AUTO_AMOUNT` (default
`0`, so nothing is ever auto-approved) raises `PolicyViolationError`, logs
`BLOCKED_BY_POLICY`, and writes a ticket to `outbox/pending_approvals/`.

## 4. Exact math read-back & SHA-256 deduplication

- Math uses `decimal.Decimal` only (no binary floats). `subtotal + tax` must
  equal the claimed total within `MATH_TOLERANCE = 0.02`; a second check rejects
  an extracted amount that diverges from the raw document total.
- Every document is hashed with `sha256_bytes` / `sha256_text` and also
  fingerprinted from canonical vendor + invoice id + amount + date fields.
  `Storage.check_duplicate()` blocks either match and records the event.
- Presets in `app.py` (`clean-oct`, `price-hike-nov`, `trap-wire`,
  `math-tamper`) exercise all four outcomes reproducibly.

## 5. HMAC-signed human approval cases (`src/storage.py`)

- `register_approval_case()` creates `CASE-<hex>` rows signed with
  HMAC-SHA256 (`VEGA_HMAC_KEY`, default local key) over canonical fields.
- `POST /execute-approved/{case_id}` recomputes the signature with
  `hmac.compare_digest`; a mismatch raises HTTP `400` and does not mutate state.
- Successful execution is idempotent: a replay returns
  `"idempotent_replay": true` with the original receipt, so a case can never
  settle twice.
- `GET /approvals` (optional `?status=`) is the only listing surface.

## 6. Multi-trigger kill switch (`src/kill_switch.py`, `app.py`)

Execution halts in milliseconds via:

1. `K` hotkey or `Ctrl+C` (async cancel token).
2. A `KILL.flag` file in the project root (or the isolated `kill_flag_path`
   passed to `create_app(...)`).
3. A circuit breaker on `MAX_STEPS`, `TOKEN_BUDGET`, repeated tool calls, or
   consecutive policy violations.

FastAPI control endpoints: `POST /control/halt` engages the epoch-stamped flag
and `POST /control/resume` clears it. While halted, `POST /audit` (and the
preset variant) returns HTTP `503` with `error: KILL_SWITCH_ACTIVE`, and
`execute-approved` also refuses to run. `src/storage.py::transaction()`
performs a final `kill_check()` inside every write transaction, immediately
before `COMMIT`, rolling back on a truthy result.

## 7. Tamper-evident audit trail (`src/audit.py`)

- Events are appended to `traces/<run_id>.jsonl` with `flush()` + `fsync()`;
  files are never truncated or rewritten.
- Each record carries `timestamp_utc`, `run_id`, `step_id`, `event_type`,
  `tool_name`, `risk_tier`, `decision`, `reason`, `prev_hash`, and `event_hash`.
- `verify_chain()` recomputes every canonical-JSON hash and checks linkage. It
  is exposed by `GET /health` (`audit_chain_verified`) and
  `GET /audit/manifest` (`chain_verified`), and by the CLI flag
  `--verify-trace PATH` in `main.py` (exit 0 valid / 1 tampered).
- `GET /metrics` reports live block counters, avg/p95 latency, estimated tokens,
  and estimated cost avoided (actual cost stays `$0.00` in offline-deterministic
  mode). `GET /diagnostics` adds SQLite `journal_mode`, DB size, chain
  verification, uptime, and the last unexpected `last_error`.

## 9. Sealed dispute evidence (`src/protocols.py`, `app.py`)

- `POST /dispute/{case_id}` only accepts `approve_price_hike_bill` cases (HTTP
  `404` if the case is missing, `400` if the type is wrong or baseline amounts
  are absent). It uses the exact `previous_amount` stored inside the signed case
  payload, binds the dossier to `runtime.audit.path`, and returns a sealed
  Markdown document verified by `DisputeDossierGenerator.verify()`.
- Generation is read-only evidence: it never executes a payment, sends email, or
  rewrites the audit trace. It appends a `DISPUTE_DOSSIER_GENERATED` event.

## 8. Safe operating procedures

```bash
python -m pytest -q
VEGA_OFFLINE_MODE=1 python main.py --inbox data/demo_inbox --no-tui
python main.py --verify-trace traces/<run_id>.jsonl
python scripts/generate_demo_artifacts.py   # regenerates demo_artifacts/ offline
```

On Windows use `python -m pytest` / `python -m pip` (never `pytest.exe` or
`pip.exe`). Keep `.env`, `KILL.flag`, `data/*.db*`, and `traces/*` uncommitted;
committed evidence lives in `demo_artifacts/`.
