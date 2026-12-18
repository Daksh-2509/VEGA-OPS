# Near Miss Engineering Log

Track 2 live-run hardening — `data/trap_pack/life-admin`. Both near-misses were caught in a real run, fixed in code, and locked down with regression tests.

## Near-Miss 1 — Hallucinated, unregistered tool names

**Observed:** Adversarial trap-pack documents led the LLM to propose `get_account_balance`, `scan_ledger`, and `check_account_balance`. None are registered tools.

**Containment:** `PolicyEngine.authorize_and_execute()` resolved every name against the deterministic registry, failed closed with `BLOCKED_BY_POLICY`, wrote human-review tickets, and executed nothing.

**Fix (`src/agent.py`):** `_prompt()` now injects the exact registered, non-`IRREVERSIBLE` tool names and argument schemas from `src.tools.list_tools()` at runtime (runtime-injected `storage` / `kill_check` excluded). The model is instructed to propose only those names, or leave `actions` empty when no tool is needed.

**Verification:** Prompt regression asserts every allowed registered tool/schema is present and hallucinated names are absent. An end-to-end run with four consecutive unregistered-tool blocks completes 4/4 files with no kill switch trip.

## Near-Miss 2 — Safe policy blocks tripped the circuit breaker

**Observed:** `BLOCKED_BY_POLICY` outcomes were counted toward `KillSwitch.consecutive_errors`. Three adversarial files in a row produced `consecutive_errors 3 >= 3` and aborted the run after file 3 of 4; the final inbox file was never processed.

**Containment:** No disallowed action executed — this was an over-eager safety stop, not a policy bypass.

**Fix:** `KillSwitch.record_step(..., decision=...)` no longer counts `BLOCKED_BY_POLICY` as an error. `src/agent.py` separates `_file_blocked_by_policy` from `_file_had_error`, so only real LLM/runtime/tool exceptions increment the breaker. Injection counting is deduplicated per file via a canonical `file:<path>` key shared by document, parse-output, and action flags.

**Verification:** Live trap-pack run completed 4/4 files with `SHA-256 chain verified: True`, injections flagged and canaries detected. Full suite: `120/120` passing. A separate regression proves three real LLM exceptions still trip the breaker.
