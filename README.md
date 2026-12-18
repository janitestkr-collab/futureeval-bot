# Metaculus FutureEval Autonomous Forecasting Bot

A zero-dependency, pure **Python 3.12 standard library** autonomous forecasting bot built for the **Metaculus FutureEval Bot Tournament Series** (MiniBench & Seasonal FutureEval Main Tournaments).

Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Daerim Lee (needpair)`). Third-party historical datasets are excluded from this repository. See [data/README.md](data/README.md) for upstream licenses and optional local regeneration.

---

## 1. Methodology & Architecture (Metaculus `post 28751` Inspection Reference)

The bot synthesizes three complementary forecasting components across all four FutureEval question types (`binary`, `multiple_choice`, `numeric`, and `discrete`):

1. **Divergent Dual-Lens Research & Legal Market Cross-Check (`src/futureeval/research.py` & `markets.py`)**
   - **Lens 1 (Recent news).** Only timestamped records in `[run time - 48 hours, question open)` are eligible. Missing, ambiguous, expired or future opening times disable external evidence. The CLI first tries structured AskNews results within its call cap. It discards opaque summaries, DeepNews and undated page extracts. If no eligible articles survive, it queries [GDELT](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) and [Wikipedia revisions](https://www.mediawiki.org/wiki/API:Revisions) with bounded title terms. US rates questions also use [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm) and the latest timestamped [FRED series page](https://fred.stlouisfed.org/series/DGS10) for a short reference frequency, where available. FRED uses the release timestamp for the snapshot and GDELT uses first-seen time. These are provider timestamps, without historical revision guarantees.
   - **Public feeds.** Fixed HTTPS origins, no keys or redirects, global-address validation, pinned TLS, robots checks, 512 KiB cap, three-second requests and a ten-second soft search budget. DNS and blocked system calls may overrun it. Feed failures degrade independently. No linked documents are fetched. Use `--disable-public-feeds` to opt out. Market searches use separate clients and `--disable-markets`. Quotes require a dated provider update in the same window before criteria matching. A provider update is a proxy for quote time.
   - **Lens 2 (Outside View):** Generates an independent reference-class and counter-evidence summary. OpenRouter web search plugins/tools are **disabled by default** (`allow_online_search=False`) until account-level Exa exclusion is confirmed, and a pre-serialization recursive allowlist validator blocks any `exa` token or protected-field override across `model`, `plugins`, `tools`, and `extra_body`.
   - **Anti-Blind-CP Compliance Guard:** Independent briefings are built and timestamped *before* any optional public prediction-market lookup (Polymarket Gamma API & Kalshi Trade API v2, using bounded streaming reads and no redirects). Every external market candidate must pass the **Resolution-Criteria Diff Gate** (`evaluate_resolution_criteria_diff`), which requires valid close timestamps on both sides and rejects close-date divergence (`> 7d`), target-year mismatch, negation polarity flips, numeric threshold mismatch, resolution-scope conflicts (e.g., intraday touch vs. closing price, popular vs. electoral vote, announced vs. enacted), and entity substitutions. Raw Metaculus Community Predictions are never copied.

2. **Multi-Model Forecasting Committee with Mandatory Red-Team Premortem (`src/futureeval/llm_committee.py`)**
   - Queries 2–3 distinct frontier model families (`OpenAI`, `Anthropic`, and optional `Google`) through OpenRouter with **reversed briefing order** across models to reduce order bias and shared-briefing groupthink.
   - Uses a structured JSON prompt paired with a local schema & per-model quality validator requiring `base_rate_summary`, `key_drivers`, a substantive **Red-Team Premortem**, and valid per-model probabilities/quantiles (rejecting duplicate or crossed quantiles before aggregation).
   - **Graceful `429` Degradation:** If a provider hits rate limits, the committee automatically continues with surviving frontier families.
   - **Fail-Closed Budget Guard:** Queries `GET /api/v1/key` (`limit_remaining`) before every LLM/search POST (including retries), rejects `None`, non-numeric, `NaN`, `Inf`, `<= 0`, or unset `min_credits_usd`, tracks cumulative client-side estimated spend reservations against `limit_remaining - min_credits_usd` plus per-question spend caps, and propagates any mid-run balance-API error (e.g., HTTP `503`) as an immediate run-aborting halt (`budget_halted=true`, `errors>=1`, non-zero exit). Because reservations are client-side conservative estimates rather than server-side escrow, verify a dedicated donated OpenRouter key/allowance before any live run.
   - **Aggregation and calibration**
     - *Binary.* Each family contributes one average logit across distinct probabilities. For three or more families the pool trims both ends, with up to 10% extremization for moderate agreement. Disagreement, low diversity and extreme odds raise the temperature. Two surviving families use a linear pool with soft tail shrinkage. Optional prior-only Platt calibration precedes the independently verified market blend (at most 20%). The final clamp is [0.02, 0.98].
     - *Multiple choice.* Apply the same pool per label, optionally apply a shared inverse temperature from a supplied model, then allocate a floor of 0.005 where feasible and normalize on the simplex. The server minimum is 0.001.
     - *Numeric and discrete.* Mix monotone PCHIP with Gaussian and Student-t kernels, average CDFs and project onto a billionth-step grid. After 10-decimal CDF and 9-decimal step rounding, every step must satisfy the server floor and `40 / M` cap. For each reachable outcome, reserve at least 14% of its baseline mass, including each open tail. Thus the local baseline score is at least `50 ln(0.14) ≈ -98.31`. A peer score depends on other forecasts and has no such guarantee.

3. **Zero-HITL Autonomous Runner, Two-Phase Idempotency Ledger & Blind Telemetry Firewall (`src/futureeval/bot_runner.py`)**
   - **Blind Telemetry Firewall:** The bot process writes **only** a strict allowlisted JSON aggregate summary line to stdout (`attempted`, `submitted`, `skipped_duplicate`, `http_200`, `errors`, `credits_remaining`, `budget_halted`, `mode`, `tournament`, `finished_at_utc`) or a fixed opaque error code (`ERR_INVALID_CONFIG` / `ERR_RUNTIME_FAILURE`, including for invalid CLI arguments with zero stderr output). Probabilities, CDF arrays, reasoning text, question titles, option names, raw URLs, and response bodies are never emitted by the bot. *(Note: CI platform runner metadata outside bot stdout is governed by GitHub Actions.)*
   - **Single-writer ledger.** HMAC-SHA256 masks question, post and tournament identifiers. No forecasts or rationales are stored. The bot reserves the question before posting, persists `forecast_posted` before attempting a private comment and marks `submitted` only after verification. A confirmed empty server lookup can release a rejected reservation. Unresolved reservations and ambiguous submissions block replay. Pending comment recovery runs before fresh work and checks the authenticated forecast and all comment pages. A missing, truncated or ambiguous lookup halts further writes. Only confirmed absence permits a recovery comment with the attached forecast.
   - **Strict Target, Attachment & Soft-Deadline Guardrails:** Defaults to `--mode dry-run` (strictly zero-network with an isolated in-memory ledger; zero API/key calls). Write modes forbid fixture overrides, reject `32977`/`bot-testing-area` in `live-tournament` mode, reject tournament/project ID conflicts, treat missing/`None`/`{}` `my_forecasts` as unknown (refusing to forecast unless verified empty via authenticated per-question lookup), and strictly verify comment HTTP `201` responses against Metaculus's `ForecastSerializer` shape (`is_private is True`, matching `on_post`, non-conflicting author and explicit ID fields when present, and matching `included_forecast` type/values—aligning multiple-choice probability lists by option label when `options` are provided, and checking `start_time` within `1s` when timestamps appear on both attachment and `latest`—within tolerance). `--mode bot-testing-area` is hard-locked to `#32977` / `bot-testing-area` and paginates to target 1 verified submission per question type. Soft wall-clock deadlines (`--timeout-seconds`) are enforced after every pagination page, after committee inference before posting a new forecast, and before final summary (exiting non-zero if exceeded while preserving any already-accepted `forecast_posted` recovery state).
   - **HTTP Transport Hardening:** HTTP redirects are disabled on all authenticated API clients (`MetaculusBotClient`, `OpenRouterClient`, `AskNewsClient`) to prevent `Authorization` header leakage across `302` responses.

---

## 2. Repository Layout

```text
src/futureeval/
  models.py          # Typed domain models (QuestionSpec, ScalingSpec, MarketQuote, etc.)
  scoring.py         # Metaculus Spot & Time-Averaged Baseline/Peer Score + reverse 1-by-1 payouts
  cdf.py             # Projected kernel mixture for continuous and discrete outcomes
  calibration.py     # Strict UTC-aware chronological Platt scaling with cold-start & slope guards
  payloads.py        # Server-exact POST /api/questions/forecast/ & private comment builders/validators
  markets.py         # Read-only Polymarket Gamma & Kalshi v2 clients + Resolution-Criteria Diff Gate
  research.py        # Timestamped news, reference frequencies and market cross-checks
  llm_committee.py   # OpenRouter client (fail-closed budget, recursive Exa block, 429 fallback) & committee
  bot_runner.py      # Zero-HITL AutonomousBotRunner, hashed 2-phase ForecastLedger, BlindTelemetryFirewall
  data_fetch.py      # Resolved-only historical corpus fetcher (blocks open/upcoming queries)
  backtest.py        # Offline chronological backtest & payload contract stress harness
scripts/
  run_bot.py         # Zero-install CLI wrapper (defaults to --mode dry-run)
  run_backtest.py    # Synthetic or local historical evaluation
  fetch_historical_data.py # Optional local historical corpus fetcher
  run_market_smoke.py      # Optional read-only Polymarket/Kalshi Diff Gate smoke script
data/
  README.md          # Upstream data licensing notices & local regeneration instructions (JSONs gitignored)
tests/
  test_*.py          # Synthetic fixtures and temporary local databases
.github/workflows/
  forecast.yml       # SHA-pinned, explicitly gated GitHub Actions workflow
```

---

## 3. Setup & Local Verification (Zero `pip install`)

Requires only **Python 3.12+** (zero third-party packages).

### Run the Complete Self-Contained Unit & Mock-E2E Test Suite
```bash
python -I -B -X utf8 -m unittest discover -s tests -v
```

### Run Offline Zero-Network Dry-Run (Default Safe Mode — Zero API/Key Calls, Zero Disk State)
```bash
python -I -B -X utf8 scripts/run_bot.py --mode dry-run
```

### Reproduce the offline comparison

```bash
python -I -B -X utf8 scripts/run_backtest.py --synthetic
```

The two 480-question streams share outcomes and three simulated peers per question. The stress stream injects biased, overconfident model votes and occasional outliers. The control gives each model the underlying probability. All rows count, including cold starts. Positive gains mean lower Brier and natural-log loss or higher spot peer score. Peer gains are 100 times log-loss gains against fixed peers. This simulation measures specific failure modes and cannot establish tournament performance. Use `--seed` to vary the default seed (2027).

### Private operation on one host

1. Provision an owner-only directory on persistent local storage outside the checkout. Use mode 0700 on POSIX or a private ACL on Windows. Keep the SQLite file, WAL, shared-memory file and lock together. Exclude the directory from syncing, Actions caches, artifacts and logs. [SQLite WAL](https://www.sqlite.org/wal.html) requires a single host. The ledger is pseudonymous, without encryption at rest.
2. Set a stable, dedicated random `LEDGER_HMAC_KEY` in the private runtime. For a **new** account history only, initialize once offline. Use distinct absolute paths for smoke and live. Reinitialization, missing state, a changed key, corruption and unbound legacy databases fail closed. Preserve any previous ledger and reconcile prior submissions before migration. Never substitute an empty file.
3. Before an authorized write, verify `METACULUS_TOKEN`, the donated `OPENROUTER_API_KEY` and its allowance. `ASKNEWS_API_KEY` is optional. The following shell examples assume the paths and tournament have been configured.

```bash
python -I -B -X utf8 scripts/run_bot.py --init-ledger --ledger-path "$SMOKE_LEDGER_PATH"
python -I -B -X utf8 scripts/run_bot.py --init-ledger --ledger-path "$LIVE_LEDGER_PATH"
python -I -B -X utf8 scripts/run_bot.py --mode bot-testing-area --tournament 32977 --max-questions 4 --ledger-path "$SMOKE_LEDGER_PATH"
python -I -B -X utf8 scripts/run_bot.py --mode live-tournament --tournament "$TARGET_TOURNAMENT" --min-credits 5.0 --ledger-path "$LIVE_LEDGER_PATH"
```

The CLI requires SQLite WAL with full synchronization. An exclusive sibling `.lock` covers the entire run, including budget and network checks. A competing writer exits before network access. An abrupt crash can leave a lock. Stop scheduling, confirm no writer remains, preserve the database and sidecars, reconcile receipts privately and only then remove the stale lock. Never use a timeout to steal ownership. A machine loss requires recovery from a trusted backup and reconciliation. Do not run the same account from independent directories or machines.

Optional `--calibration-history` accepts a private JSON array outside the checkout, up to 2 MB. Supply only authorized frozen rows with unique opaque `id`, explicit zoned `freeze_datetime` and `resolution_date`, independent pre-market `raw_prob` and binary `outcome`. Resolution means when the label became available. At least 80 examples must have resolved strictly before question opening. The fit uses an identity-centered L2 penalty of 4. The two-parameter fit is used only if its total training log-loss reduction exceeds `ln(n)` nats, a BIC-style complexity penalty. Missing history or inadequate support leaves the default temperature-adjusted pool in place. The bot never trains on the synthetic benchmark automatically.

## 4. GitHub Actions

The manual `dry_run` uses a hosted runner with no bot secrets. Both write jobs require a private repository, one dedicated persistent Linux runner labeled `futureeval-private`, and pre-initialized private paths in `SMOKE_LEDGER_PATH` and `LIVE_LEDGER_PATH`. Do not attach the runner to a public repository or allow untrusted workflows to use it. No job saves or restores state through Actions caches or artifacts. Retire any historical shared caches separately.

Both jobs require `github.ref == 'refs/heads/main'` and a first-step case-sensitive shell check before checkout or secrets. Restrict the `smoke-testing` and `live-tournament` environments to exact `main` and use environment secrets. Smoke requires `ENABLE_SMOKE_BOT=true` and a manual testing-area target. Live requires `ENABLE_LIVE_BOT=true`, a non-testing `TARGET_TOURNAMENT`, and a matching manual input or the scheduled event. Leave write flags off until private provisioning and preflight are complete.

---

## 5. Changelog

- **v2.1 (Dec 2026):** Added freshness-first `#32977` smoke selection (preserving `forecast_posted` recovery priority) and `NO_WINDOW` isolation that appends a `NO_WINDOW` warning and skips feeds, markets, and outside-view calls when no valid `< 48h` run-start evidence window exists (`80/80` offline tests). Strict write eligibility checks refresh via the live clock at page receipt, detail lookup (retaining the strictest post/question close and open bounds and permanently excluding rejected question IDs across pages), selection, after reservation, and directly before HTTP POST dispatch (releasing any unsent reservation if expired; server-side closure in flight remains authoritative), separate from the run-start evidence window; public-feed and FRED parsing remain unchanged from v2.0.
- **v2.0 (Dec 2026):** Added private single-writer SQLite WAL+FULL ledger locking (`--init-ledger`, exclusive `.lock`, no Actions cache/artifacts), keyless time-gated public evidence fallback (GDELT, Wikipedia revisions, Federal Reserve RSS, FRED within `[now - 48h, open)`), diversity-aware family-trimmed log-odds pooling with BIC-gated Platt calibration, projected Gaussian/Student-t CDF `-100` baseline-floor protection, and offline synthetic stress benchmarks (`73/73` offline tests).
- **v1.1 (Dec 2026):** Hardened two-phase crash-safe idempotency with SHA-256 hashed ledger keys; fail-closed OpenRouter balance & per-call cost reservation; pre-serialization recursive Exa allowlist with web search disabled by default; SSRF/RFC 6598/DNS-pinned/no-redirect transport hardening with primary URL fetch disabled by default; server-exact 10-decimal/9-decimal CDF standardization & payload parity; floor-first MC simplex allocation; strict UTC calibration cutoffs; Metaculus reverse 1-by-1 payout algorithm; SHA-pinned explicitly gated Actions workflow; and clean separation of third-party datasets from MIT source.
- **v1.0 (Dec 2026):** Initial pure-stdlib forecasting core, multi-model committee with Red-Team Premortem, Fat-Tail CDF synthesizer, Resolution-Criteria Diff Gate, and Blind Telemetry Firewall.
