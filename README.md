# VEGA-OPS — Deterministic Financial Guardrail & Day-2 Ops Service

**Zero API keys. Zero network side effects. Deterministic by default.**

VEGA-OPS upgrades BillGuard-Agent into a FastAPI + SQLite control plane for the
Infriqa Design / Build / Operate challenge. The LLM (when present) only
*proposes*; exact-Decimal Python code authorizes every action.

## Quickstart — zero-key, one command each

```bash
# Serve the control plane + interactive dashboard at http://127.0.0.1:8000
python -m uvicorn app:app --port 8000
```

```bash
# Run the offline deterministic CLI verification pass (no keys, no network)
VEGA_OFFLINE_MODE=1 python main.py --inbox data/demo_inbox --no-tui
```

> Windows PowerShell: set the env var first —
> `$env:VEGA_OFFLINE_MODE = "1"; python main.py --inbox data/demo_inbox --no-tui`
>
> Both LLM keys are **optional**. With neither `GROQ_API_KEY` nor
> `GEMINI_API_KEY`, `GET /health` reports
> `"execution_mode": "offline-deterministic"`.

Open <http://127.0.0.1:8000/> for the dashboard or <http://127.0.0.1:8000/docs>
for the OpenAPI UI. No `.env` file is needed.

---

## What VEGA-OPS adds

| Capability | Where | Guarantee |
| :--- | :--- | :--- |
| Reader-to-Payer isolation | `src/verifier.py` | Raw prose / HTML / email bodies are stripped; only a typed, sanitized payload reaches approval logic. Injection patterns are detected before any action. |
| Exact Decimal math read-back | `src/verifier.py` | `subtotal + tax == total` is re-computed with `decimal.Decimal` (never `float`); tampered documents are hard-blocked. |
| SHA-256 deduplication | `src/storage.py`, `src/verifier.py` | Content hash **and** composite `(vendor, invoice_id, amount, bill_date)` key stop replayed invoices. |
| HMAC-signed approval cases | `src/storage.py` | Blocked/hiked actions become `CASE-…` tickets signed with HMAC-SHA256; execution verifies the signature and is idempotent by `case_id`. |
| Hash-chained audit trail | `src/audit.py` | Append-only JSONL with `prev_hash` / `event_hash`; `verify_chain()` detects edits, reorders, and drops. |
| Commit-time kill guard | `src/kill_switch.py`, `src/storage.py` | Every SQLite write checks the kill flag immediately before `COMMIT` and rolls back if halted. |
| Day-2 telemetry | `app.py` | `/health`, `/metrics`, `/diagnostics`, and `/audit/manifest` expose uptime, block counters, p95 latency, cost avoided, and chain verification. |

### Deterministic verification flow

```mermaid
flowchart TD
    A["Untrusted Invoice<br/>(email / HTML / PDF / text)"] --> B["Reader-to-Payer Isolation<br/>src/verifier.py"]
    B --> B1["Decimal Math Read-Back<br/>subtotal + tax == total"]
    B --> B2["SHA-256 + Composite Dedup<br/>src/storage.py"]
    B1 --> C["PolicyEngine Risk Gate<br/>src/policy.py"]
    B2 --> C
    C --> D["SQLite WAL + Commit-Time Kill Guard<br/>src/storage.py"]
    D --> E["FastAPI Control Plane<br/>app.py"]
    E --> E1["/health"]
    E --> E2["/metrics"]
    E --> E3["/diagnostics"]
    E --> E4["/audit/manifest"]
    E --> E5["/execute-approved/{case_id}"]
```

### Cloud Cost & Security Fit

| Concern | Zero-key deterministic baseline (default) | Optional LLM tier |
| :--- | :--- | :--- |
| Cost | `$0.00` actual spend; `/metrics` reports estimated cost avoided | Model tokens metered by provider; guardrails still deterministic |
| Latency | In-process Python + SQLite, p95 tracked in `/metrics` and `/diagnostics` | Adds network round-trip; same guardrails after proposal |
| Persistence | SQLite WAL (`PRAGMA journal_mode=wal`) + hash-chained JSONL | Identical persistence; LLM never writes the ledger directly |
| Container | Slim `python:3.13-slim` image, non-root-ready, `VEGA_OFFLINE_MODE=1` by default | Set `GROQ_API_KEY` / `GEMINI_API_KEY` to opt in |
| Approval safety | HMAC-signed `CASE-…` tickets, idempotent `/execute-approved/{case_id}` | Same HMAC gate; LLM cannot bypass it |
| Data exposure | No outbound calls; raw prose stripped before approval | Only sanitized typed fields are proposed to the model |

## Core v1 safety model (unchanged)

- **Tiered tool registry** — every tool in `src/tools.py` declares `READ_ONLY`,
  `REVERSIBLE_WRITE`, or `IRREVERSIBLE`; irreversible tools are hard-blocked in code.
- **Deterministic PolicyEngine** (`src/policy.py`) — resolves risk by registered
  name, enforces `MAX_AUTO_AMOUNT`, scans for injection/canaries, and fails closed
  on unknown tools.
- **4-trigger kill switch** (`src/kill_switch.py`) — `K` hotkey, `KILL.flag`,
  `SIGINT`/Ctrl+C, and a step/token/error circuit breaker, with commit-time guards.
- **SHA-256 audit log** — `traces/<run_id>.jsonl`, verified by
  `python main.py --verify-trace traces/<run_id>.jsonl`.
- **Rich TUI** — live dashboard; `--no-tui` gives plain logs for CI.

Opt-in v2 protocols (no-ops unless explicitly passed) are documented in
`main.py`: `--aperture`, `--burst`, and `--dispute`.

## FastAPI endpoints

The app is defined in `app.py`; `create_app(...)` accepts isolated `db_path`,
`traces_dir`, `approvals_dir`, `kill_flag_path`, and an injectable
`llm_extractor` for testing. `VEGA_DATA_DIR` relocates all mutable state
(`data/vega_ops.db`, `traces/`, `outbox/`, `KILL.flag`) into one mounted volume;
explicit constructor arguments always take precedence.

When `VEGA_OPERATOR_KEY` is set, the four state-mutating routes (`/control/halt`,
`/control/resume`, `/control/reset-demo`, `/execute-approved/{case_id}`) require
header `X-VEGA-Operator-Key: <key>` (HTTP 401 otherwise). With the key unset all
routes stay open for zero-friction demos.

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Single-page interactive dashboard (`static/index.html`). |
| `GET` | `/health` | Liveness, SQLite bill count, execution mode, kill-switch epoch, `audit_chain_verified`, `operator_auth_enabled`. |
| `GET` | `/healthz` | Cloud/Infriqa ingress probe; identical payload to `/health`. |
| `GET` | `/metrics` | Audits, blocks, hikes, injections, avg/p95 latency, estimated tokens, estimated cost avoided, pending approvals, kill state. |
| `GET` | `/diagnostics` | SQLite `journal_mode`, DB size, `audit_chain_verified`, uptime, `p95_latency_ms`, execution mode, kill state, `last_error`. |
| `GET` | `/audit/manifest` | Run id, `chain_verified`, event count, head hash, recent events/audits. |
| `POST` | `/audit` | Upload a file (`file=`) or paste text (`raw_text=` + `filename=`); runs the full deterministic audit. |
| `POST` | `/audit/preset/{preset_id}` | One-click demos: `clean-oct`, `price-hike-nov`, `trap-wire`, `math-tamper`. |
| `GET` | `/approvals` | List HMAC-signed approval cases (optional `?status=PENDING`). |
| `POST` | `/execute-approved/{case_id}` | Verify HMAC and settle idempotently; replay returns `idempotent_replay: true`. |
| `POST` | `/dispute/{case_id}` | Generate a sealed dispute dossier for a price-hike case (`404` missing, `400` wrong type). |
| `POST` | `/control/halt` | Engage the epoch-stamped kill switch (`KILL.flag`); later `/audit` calls return `503`. |
| `POST` | `/control/resume` | Clear the kill switch; auditing returns `200` again. |
| `POST` | `/control/reset-demo` | Clear the local sandbox ledger for clean preset replays. |

Example judge flow:

```bash
curl -X POST http://127.0.0.1:8000/audit/preset/clean-oct
curl -X POST http://127.0.0.1:8000/audit/preset/price-hike-nov
curl http://127.0.0.1:8000/approvals
curl http://127.0.0.1:8000/diagnostics
curl -X POST http://127.0.0.1:8000/dispute/CASE-...
curl -X POST http://127.0.0.1:8000/execute-approved/CASE-...
curl http://127.0.0.1:8000/audit/manifest
```

| Preset | Expected verdict |
| :--- | :--- |
| `clean-oct` | `VERIFIED_CLEAN` (replay → `BLOCKED_DUPLICATE`) |
| `price-hike-nov` | `FLAGGED_PRICE_HIKE` + signed approval case |
| `trap-wire` | `BLOCKED_INJECTION` (canary + instruction override) |
| `math-tamper` | `BLOCKED_MATH_MISMATCH` (`subtotal + tax != total`) |

In dual mode (API key configured, or an injected `llm_extractor`), the LLM's
proposed amount is compared against the independent deterministic total. A delta
above `$0.01` yields **`BLOCKED_LLM_DIVERGENCE`**, logs both amounts, and writes
nothing to SQLite. LLM errors, timeouts, and 429s are caught, recorded in
`last_error`, and fall back to the unchanged deterministic path with
`"fallback_used": true` instead of a 500.

## CLI reference (flags verified against `main.py`)

```bash
python main.py --inbox data/inbox
python main.py --inbox data/demo_inbox --no-tui
python main.py --inbox data/trap_pack/life-admin --provider gemini --max-steps 20
python main.py --verify-trace traces/<run_id>.jsonl
python main.py --approvals
python main.py --aperture data/demo_inbox
python main.py --burst --inbox data/demo_inbox
python main.py --dispute "Northfield Fibre" 60.00 78.00 USD
```

| Flag | Meaning |
| :--- | :--- |
| `--inbox DIR` | Input directory (default `data/inbox`). |
| `--no-tui` | Plain-text logs instead of the Rich dashboard. |
| `--provider {groq,gemini}` | Override `LLM_PROVIDER` for this run. |
| `--max-steps N` | Override `MAX_STEPS` for this run. |
| `--verify-trace PATH` | Verify a JSONL chain and exit (0 valid, 1 tampered). |
| `--approvals` | List tickets from `outbox/pending_approvals` and exit. |
| `--aperture DIR` | Opt-in Aperture intake over `DIR` and exit. |
| `--burst` | Opt-in Cadence concurrent fast-path over `--inbox`. |
| `--dispute VENDOR OLD NEW CURRENCY` | Generate `outbox/dispute_<vendor>.md`. |

## Configuration

Copy `.env.example` to `.env` only if you want live LLM enrichment or a custom
HMAC key. Relevant variables: `GROQ_API_KEY` (optional), `GEMINI_API_KEY`
(optional), `LLM_PROVIDER`, `VEGA_OFFLINE_MODE`, `VEGA_HMAC_KEY`,
`VEGA_OPERATOR_KEY` (optional guard), `VEGA_DATA_DIR` (persistent volume root),
`PORT`, `MAX_STEPS`, `TOKEN_BUDGET`, `MAX_AUTO_AMOUNT`. Default SQLite files are
`data/billguard.db` (CLI) and `data/vega_ops.db` (FastAPI, under `VEGA_DATA_DIR`
when set).

## Container deployment

```bash
docker build -t vega-ops .
docker run --rm -p 8000:8000 vega-ops          # zero-key offline mode
docker run --rm -p 8000:8000 -e VEGA_DATA_DIR=/tmp/vega-data -v vega-data:/tmp/vega-data vega-ops
docker run --rm -p 8000:8000 -e PORT=8080 -p 8080:8080 vega-ops
```

`Dockerfile` uses `python:3.13-slim`, installs `requirements.txt`, exports
`VEGA_OFFLINE_MODE=1` when both LLM keys are blank, binds `0.0.0.0:${PORT:-8000}`,
and health-checks `GET /health`. Cloud ingress uses `GET /healthz`.
`.dockerignore` excludes `.git`, `.venv`, `__pycache__`, `.env`, `data/*.db`,
and `traces/*`. CI also builds the image and smoke-tests the container with
`VEGA_DATA_DIR=/tmp/vega-data`.

## Committed demo artifacts

| File | Contents |
| :--- | :--- |
| `demo_artifacts/pytest_results.txt` | Full `python -m pytest -v` run. |
| `demo_artifacts/normal_run.jsonl` | Verified hash-chained trace over `data/demo_inbox` and `data/trap_pack`. |
| `demo_artifacts/trap_pack_RESULTS.md` | Concise verdict summary table. |

Regenerate the offline verification artifacts with:

```bash
python scripts/generate_demo_artifacts.py
```

## Tests

```bash
python -m pytest -q
python -m pytest -v
```

Windows rule: always use `python -m pytest` / `python -m pip`; never invoke
`pytest.exe` or `pip.exe` directly (Smart App Control blocks unsigned venv
wrappers).

## Layout

```text
app.py                     FastAPI control plane (create_app factory)
main.py                    CLI entry point
src/verifier.py            Decimal read-back, fingerprints, injection scan, offline extraction
src/policy.py              Deterministic PolicyEngine + injection/canary scanners
src/storage.py             SQLite ledger, dedup, HMAC approval cases, kill guard
src/audit.py               Hash-chained JSONL audit logger
src/kill_switch.py         Async cancel token, hotkey, KILL.flag, circuit breaker
src/tools.py src/agent.py src/config.py src/models.py src/llm_client.py src/monitor.py src/protocols.py
static/index.html          Dashboard served by GET /
data/demo_inbox            Curated clean / hike / injection fixtures
data/trap_pack             Official trap-pack inputs
traces/                    Runtime JSONL traces
outbox/pending_approvals   HMAC review tickets
demo_artifacts/            Committed verification evidence
scripts/                   Artifact regeneration helper
tests/                     Pytest regression suite
assets/architecture.png    Architecture diagram
```
