# Metaculus FutureEval Autonomous Forecasting Bot

A zero-dependency, pure **Python 3.12 standard library** autonomous forecasting bot built for the **Metaculus FutureEval Bot Tournament Series** (MiniBench & Seasonal FutureEval Main Tournaments).

Licensed under the **MIT License** (`Copyright (c) 2026 Daerim Lee (needpair)`) for full transparency, reproducibility, and compliance with Metaculus open-source inspection rules (`post 28751`). Third-party historical datasets are excluded from this repository (see [data/README.md](data/README.md) for upstream licenses and optional local regeneration).

---

## 1. Methodology & Architecture (Metaculus `post 28751` Inspection Reference)

The bot synthesizes three complementary forecasting components across all four FutureEval question types (`binary`, `multiple_choice`, `numeric`, and `discrete`):

1. **Divergent Dual-Lens Research & Legal Market Cross-Check (`src/futureeval/research.py` & `markets.py`)**
   - **Lens 1 (Recent News):** Queries AskNews `/v1/news/search` unconditionally within the `1 <= hours_back <= 48` 1-call real-time window (zero archive bypass, cumulative session call cap; DeepNews disabled by default). Arbitrary primary-URL fetching (`enable_url_fetch`) is **disabled by default**; when explicitly opted in, `PrimarySourceExtractor` enforces `http`/`https`-only schemes, global-unicast-IP-only checks (blocking loopback, private, link-local, multicast, reserved, IPv4-mapped IPv6, and RFC 6598 `100.64.0.0/10`), fail-closed DNS resolution, DNS-pinned TLS connections with certificate/hostname verification, zero HTTP redirects, fail-closed `robots.txt` handling (blocking on `3xx`/`401`/`403`/`429`/`5xx` including `503`), streaming byte limits (`512 KiB` doc / `64 KiB` robots), and per-chunk wall-clock deadlines with remaining socket timeouts propagated before each read (without claiming OS thread preemption of a blocked syscall).
   - **Lens 2 (Outside View):** Generates an independent reference-class and counter-evidence summary. OpenRouter web search plugins/tools are **disabled by default** (`allow_online_search=False`) until account-level Exa exclusion is confirmed, and a pre-serialization recursive allowlist validator blocks any `exa` token or protected-field override across `model`, `plugins`, `tools`, and `extra_body`.
   - **Anti-Blind-CP Compliance Guard:** Independent briefings are built and timestamped *before* any optional public prediction-market lookup (Polymarket Gamma API & Kalshi Trade API v2, using bounded streaming reads and no redirects). Every external market candidate must pass the **Resolution-Criteria Diff Gate** (`evaluate_resolution_criteria_diff`), which requires valid close timestamps on both sides and rejects close-date divergence (`> 7d`), target-year mismatch, negation polarity flips, numeric threshold mismatch, resolution-scope conflicts (e.g., intraday touch vs. closing price, popular vs. electoral vote, announced vs. enacted), and entity substitutions. Raw Metaculus Community Predictions are never copied.

2. **Multi-Model Forecasting Committee with Mandatory Red-Team Premortem (`src/futureeval/llm_committee.py`)**
   - Queries 2–3 distinct frontier model families (`OpenAI`, `Anthropic`, and optional `Google`) through OpenRouter with **reversed briefing order** across models to reduce order bias and shared-briefing groupthink.
   - Uses a structured JSON prompt paired with a local schema & per-model quality validator requiring `base_rate_summary`, `key_drivers`, a substantive **Red-Team Premortem**, and valid per-model probabilities/quantiles (rejecting duplicate or crossed quantiles before aggregation).
   - **Graceful `429` Degradation:** If a provider hits rate limits, the committee automatically continues with surviving frontier families.
   - **Fail-Closed Budget Guard:** Queries `GET /api/v1/key` (`limit_remaining`) before every LLM/search POST (including retries), rejects `None`, non-numeric, `NaN`, `Inf`, `<= 0`, or unset `min_credits_usd`, tracks cumulative client-side estimated spend reservations against `limit_remaining - min_credits_usd` plus per-question spend caps, and propagates any mid-run balance-API error (e.g., HTTP `503`) as an immediate run-aborting halt (`budget_halted=true`, `errors>=1`, non-zero exit). Because reservations are client-side conservative estimates rather than server-side escrow, verify a dedicated donated OpenRouter key/allowance before any live run.
   - **Principled Aggregation (No Code Extremization):**
     - *Binary:* Plain arithmetic mean across models, optional damped post-independent blend with Diff-Gate-verified public markets (strictly capped at `<= 20%` weight with explicit divergence note), chronological UTC Platt scaling hook (`PlattModel`), and `[0.02, 0.98]` clamping.
     - *Multiple Choice:* Plain arithmetic mean per option, optional Platt MC hook, floor-first simplex allocation (distinguishing Metaculus server active bounds `[0.001, 0.999]` from the bot's `0.005` target floor), and post-rounding verification summing to `1.0`.
     - *Continuous (`numeric`, `cdf_size = 201`) & Discrete (`discrete`, `cdf_size = inbound_outcome_count + 1`):* Synthesizes each model's quantiles via a **Fat-Tail CDF** (`95%` Fritsch-Carlson monotone PCHIP + `5%` Student-$t$ $\nu=4$ protective tail), averages in CDF space, and projects through a server-exact `standardize_cdf()` using NumPy-exact float64 `np_round` parity matching Metaculus's 10-decimal CDF rounding, 9-decimal diff/floor rounding (`np_round(0.01 / M, 9)`), and `40 / M` cap with zero tolerance slack. All JSON payloads serialize with `allow_nan=False`.

3. **Zero-HITL Autonomous Runner, Two-Phase Idempotency Ledger & Blind Telemetry Firewall (`src/futureeval/bot_runner.py`)**
   - **Blind Telemetry Firewall:** The bot process writes **only** a strict allowlisted JSON aggregate summary line to stdout (`attempted`, `submitted`, `skipped_duplicate`, `http_200`, `errors`, `credits_remaining`, `budget_halted`, `mode`, `tournament`, `finished_at_utc`) or a fixed opaque error code (`ERR_INVALID_CONFIG` / `ERR_RUNTIME_FAILURE`, including for invalid CLI arguments with zero stderr output). Probabilities, CDF arrays, reasoning text, question titles, option names, raw URLs, and response bodies are never emitted by the bot. *(Note: CI platform runner metadata outside bot stdout is governed by GitHub Actions.)*
   - **Two-Phase Idempotency Ledger (`ForecastLedger`, Best-Effort Cache in CI):** Persists keyed HMAC-SHA256 hashed question/post/tournament identifiers (using `LEDGER_HMAC_KEY`, falling back to `METACULUS_TOKEN`, or a non-secret namespace with a `RuntimeWarning` if neither is set; zero plaintext IDs, probabilities, or text persisted) in local SQLite or JSON. Persists `forecast_posted` immediately after HTTP `201` forecast receipt and **before** posting the private comment. On re-run (when the prior ledger survives), pending `forecast_posted` recoveries are prioritized before fresh candidates (per question type in `bot-testing-area`) and checked before skipping populated `my_forecasts`; recovery verifies authenticated server `my_forecasts.latest`, paginates all `GET /api/comments/` pages (halting all remaining writes in the run with an error on HTTP `404`/non-`200`, page-cap truncation, or an ambiguous existing attachment on the same post rather than blindly posting), and posts a neutral recovery comment (`included_forecast=True`, without re-posting the forecast or original rationale) only when confirmed absent. Optional atomic submission (`POST /api/questions/bulk-forecast-comment/`) is also supported. **Persistence limitation:** GitHub Actions `actions/cache` is **best-effort only** (subject to eviction, branch/fork-PR cache scoping, and no cross-runner single-writer lock); private durable storage and multi-runner mutual exclusion are not built in and require an external private persistent store.
   - **Strict Target, Attachment & Soft-Deadline Guardrails:** Defaults to `--mode dry-run` (strictly zero-network with an isolated in-memory ledger; zero API/key calls). Write modes forbid fixture overrides, reject `32977`/`bot-testing-area` in `live-tournament` mode, reject tournament/project ID conflicts, treat missing/`None`/`{}` `my_forecasts` as unknown (refusing to forecast unless verified empty via authenticated per-question lookup), and strictly verify comment HTTP `201` responses against Metaculus's `ForecastSerializer` shape (`is_private is True`, matching `on_post`, non-conflicting author and explicit ID fields when present, and matching `included_forecast` type/values—aligning multiple-choice probability lists by option label when `options` are provided, and checking `start_time` within `1s` when timestamps appear on both attachment and `latest`—within tolerance). `--mode bot-testing-area` is hard-locked to `#32977` / `bot-testing-area` and paginates to target 1 verified submission per question type. Soft wall-clock deadlines (`--timeout-seconds`) are enforced after every pagination page, after committee inference before posting a new forecast, and before final summary (exiting non-zero if exceeded while preserving any already-accepted `forecast_posted` recovery state).
   - **HTTP Transport Hardening:** HTTP redirects are disabled on all authenticated API clients (`MetaculusBotClient`, `OpenRouterClient`, `AskNewsClient`) to prevent `Authorization` header leakage across `302` responses.

---

## 2. Repository Layout

```text
src/futureeval/
  models.py          # Typed domain models (QuestionSpec, ScalingSpec, MarketQuote, etc.)
  scoring.py         # Metaculus Spot & Time-Averaged Baseline/Peer Score + reverse 1-by-1 payouts
  cdf.py             # Server-exact standardize_cdf() (201 & discrete M+1) + Student-t PCHIP Fat-Tail CDF
  calibration.py     # Strict UTC-aware chronological Platt scaling with cold-start & slope guards
  payloads.py        # Server-exact POST /api/questions/forecast/ & private comment builders/validators
  markets.py         # Read-only Polymarket Gamma & Kalshi v2 clients + Resolution-Criteria Diff Gate
  research.py        # AskNews 48h client, hardened opt-in HTML extractor, DivergentResearchPipeline
  llm_committee.py   # OpenRouter client (fail-closed budget, recursive Exa block, 429 fallback) & committee
  bot_runner.py      # Zero-HITL AutonomousBotRunner, hashed 2-phase ForecastLedger, BlindTelemetryFirewall
  data_fetch.py      # Resolved-only historical corpus fetcher (blocks open/upcoming queries)
  backtest.py        # Offline chronological backtest & payload contract stress harness
scripts/
  run_bot.py         # Zero-install CLI wrapper (defaults to --mode dry-run)
  run_backtest.py    # Optional offline chronological backtest runner (uses local data dir)
  fetch_historical_data.py # Optional local historical corpus fetcher
  run_market_smoke.py      # Optional read-only Polymarket/Kalshi Diff Gate smoke script
data/
  README.md          # Upstream data licensing notices & local regeneration instructions (JSONs gitignored)
tests/
  test_*.py          # Self-contained pure-stdlib unittest suite (0 external data, 0 in-repo writes)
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

### Run Live Smoke Test on Unscored Bot Testing Area (`#32977`)
Set required environment variables (`METACULUS_TOKEN`, `OPENROUTER_API_KEY`, optional `ASKNEWS_API_KEY`):
```bash
python -I -B -X utf8 scripts/run_bot.py --mode bot-testing-area --tournament 32977 --max-questions 4
```

### Run Autonomous Live Tournament Cycle (Zero-HITL Blind Telemetry)
```bash
python -I -B -X utf8 scripts/run_bot.py --mode live-tournament --tournament <TOURNAMENT_ID_OR_SLUG> --min-credits 5.0
```

---

## 4. GitHub Actions Automation

The workflow in `.github/workflows/forecast.yml` pins all actions to immutable 40-character commit SHAs and separates execution into three strictly gated jobs:

1. **`dry_run` (`workflow_dispatch`, `mode=dry-run`):** Runs the self-contained test suite and offline zero-network dry-run with **zero secrets** passed to the job.
2. **`smoke_test` (`workflow_dispatch`, `mode=bot-testing-area`):** Requires `github.ref == 'refs/heads/main'` PLUS a first-step exact case-sensitive shell gate (`[ "$GITHUB_REF" = "refs/heads/main" ]`) executed **before** checkout, cache restore, or any secret exposure, repository variable `ENABLE_SMOKE_BOT=true`, and explicit `tournament_id` equal to `32977` or `bot-testing-area`. Bot secrets (`METACULUS_TOKEN`, `OPENROUTER_API_KEY`, optional `ASKNEWS_API_KEY`/`LEDGER_HMAC_KEY`) are scoped strictly to the bot execution step after those gates (also restrict the `smoke-testing` GitHub Environment deployment branches to exact `main` in repository settings).
3. **`live_forecast` (`schedule` or `workflow_dispatch`, `mode=live-tournament`):** Requires `github.ref == 'refs/heads/main'` PLUS the same first-step exact case-sensitive `[ "$GITHUB_REF" = "refs/heads/main" ]` gate before checkout, cache restore, or secret exposure, repository variable `ENABLE_LIVE_BOT=true`, `vars.TARGET_TOURNAMENT` non-empty and not `32977`/`bot-testing-area`, and (on `workflow_dispatch`) exact `inputs.tournament_id == vars.TARGET_TOURNAMENT`. Bot secrets are scoped strictly to the bot execution step after those gates (also restrict the `live-tournament` GitHub Environment deployment branches to exact `main`). Actions cache keys include `github.run_attempt` and are **best-effort only** (no private durable persistence or single-writer lock).

---

## 5. Changelog

- **v1.1 (Dec 2026):** Hardened two-phase crash-safe idempotency with SHA-256 hashed ledger keys; fail-closed OpenRouter balance & per-call cost reservation; pre-serialization recursive Exa allowlist with web search disabled by default; SSRF/RFC 6598/DNS-pinned/no-redirect transport hardening with primary URL fetch disabled by default; server-exact 10-decimal/9-decimal CDF standardization & payload parity; floor-first MC simplex allocation; strict UTC calibration cutoffs; Metaculus reverse 1-by-1 payout algorithm; SHA-pinned explicitly gated Actions workflow; and clean separation of third-party datasets from MIT source.
- **v1.0 (Dec 2026):** Initial pure-stdlib forecasting core, multi-model committee with Red-Team Premortem, Fat-Tail CDF synthesizer, Resolution-Criteria Diff Gate, and Blind Telemetry Firewall.
