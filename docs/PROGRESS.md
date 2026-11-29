# Progress checkpoint

**Last updated:** 2026-11-28 · **Mode:** paper (default) · **Live trading:** disabled · **Broker connections made:** none

## Done
| Area | Status |
|---|---|
| Foundation: config (frozen), SQLite memory, data hub (ccxt/yfinance/csv/xlsx/synthetic), indicators | ✅ |
| Strategies: 5 builtin + JSON-spec (validated whitelist, no exec) | ✅ |
| Backtest engine (no look-ahead), walk-forward, one-shot holdout, Deflated Sharpe, cost stress | ✅ |
| Risk manager, kill switch, min order + cash buffer, mode gates (validated-only evidence), HMAC authorization | ✅ |
| Paper broker (fees, slippage, stops), execution routing, semi-live approval queue (fingerprint + `yes <id>`) | ✅ |
| AI layer: Anthropic/OpenAI-compatible/mock adapters, 28 tools, trading agent, research agent, HTTP API | ✅ |
| **Journal** (research + paper, all required fields) with exploratory/validated separation | ✅ new |
| **Failure cases** (suspected causes) + **checks** (shadow → active, evidence bars) + **regression fixtures** | ✅ new |
| **Versions / change proposals / head-to-head comparison / rollback / auto-rollback** | ✅ new |
| **Alerts** (information only, ring once) | ✅ new |
| trader-skill review + `NOTICE` (MIT attribution) | ✅ new |
| Docs: README, docs/LEARNING.md, this file | ✅ |

## Added (session 3)
- `tradeai/computer.py` computer use (off by default; OCR-text reads, guarded input, never an order path), `tradeai/ui.py` local app (`cli app`), `tests/test_computer.py` (14 tests). Real-screen use untested.

## Checks run (this session)
- `python -m pytest -q` → **100 passed** (53 pre-existing, after fixing 3 real defects found by running them; 47 new)
- `python -m tradeai.cli demo` → end-to-end OK (validation rejects pure-noise data for all 5 strategies; paper replay; journal + learning summary)
- Not run: anything against a real exchange/broker/LLM API (no keys, network allowlist, and live trading is out of scope).

## Defects found and fixed this session
1. Trading agent / tool passed raw deployment params without merging strategy defaults (`KeyError`).
2. `validate_spec` accepted out-of-range indicator params (failed only at run time) — now rejected at definition.
3. Two tests had wrong expectations (same-mode "demotion"; abstract `LiveBroker` instantiation).
4. DB `select` default ordering assumed an `id` column.
5. Circular import between `backtest.validate` and `learning` (resolved with lazy package init).

## Remaining blockers / open items
1. **Real-market paper phase has not started.** Everything was exercised on synthetic data. Need real history (`fetch`/`import-ohlcv`) and ≥ 30 days / ≥ 50 validated paper trades before any promotion question is even valid.
2. **Live journaling not implemented** (live brokers don't call the journal). Must be added and tested before enabling live.
3. **Live brokers (CCXT/Alpaca) untested against a real exchange/broker**; MT5 is a stub; Expert Option intentionally not integrated (see README).
4. LLM adapters tested only with stubbed SDKs (message-format tests), not live API calls.
5. Failure classification is heuristic; checks stay in shadow until enough real cases accumulate (by design).
6. Gate thresholds (`validation`, `gates`, `learning`) are conservative defaults, not tuned to your markets — review them with your own data.
7. Your explicit authorization is required (and not requested) for: `live_enabled`, `TRADEAI_ALLOW_LIVE`, `authorize semi_live`, `authorize full_live`.

## Next steps
1. Set `data_source`/symbols, fetch real history, run `validate` on candidate strategies (few, motivated hypotheses — each costs statistical budget).
2. Run `cycle` on a schedule in paper mode; review `journal`, `failures`, `review` weekly.
3. Compare `paper` vs `paper_rules` (`weaknesses`) to see whether the LLM filter adds value.
4. Only after the evidence bars are met: revisit semi-live (implement live journaling first).
