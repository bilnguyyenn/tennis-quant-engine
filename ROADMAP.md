# Roadmap

The model and infrastructure are built; remaining gains come from protecting
the bankroll, tightening execution, and letting evidence decide when to scale.

## Phase 0 — Operate (no code)
- [ ] Run `python update_all.py` weekly (data freshness is the #1 live-performance factor)
- [ ] Bet the system as designed for 3–4 weeks: flat 1–2% stakes, maker entries,
      scanner-qualified bets only, auto-settle daily → accumulate 30–50 settled bets

## Phase 1 — Protect the bankroll
- [x] Risk caps: max bets/day, max open exposure, max bets/tournament (strategy_config.json)
- [x] Auto-settle pending bets on app launch (captures CLV before prices purge)

## Phase 2 — Tighten execution
- [x] Steam detection: re-check sharp lines near match start for pending bets;
      movement toward pick = confirmation, away = warning
- [ ] Scheduled weekly refresh (launchd/cron running update_all.py Sunday nights)

## Phase 3 — Evidence-gated scaling (after ~50 settled bets)
| Ledger CLV | Action |
|---|---|
| ≥ +1¢ avg | Edge is real → scale stakes to 2–3%, consider per-tour thresholds |
| ≈ 0 | Don't scale; lean on maker-only entries + steam filtering |
| ≤ −1¢ | Stop and investigate bet timing — buying stale prices |

- [ ] Only if CLV positive: add best-of-5/tier/round/indoor features at a retrain;
      consider authenticated Kalshi order placement

**Deliberately skipped:** new ML architectures, deeper hyperparameter searches,
more data sources — evaluation showed the closing line already prices in nearly
everything; remaining alpha is execution and discipline.
