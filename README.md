# 🎾 Quant Tennis Engine for Kalshi

Predicts ATP/WTA match winners with calibrated XGBoost models blended against
market prices, finds +EV bets on Kalshi prediction markets, sizes them, and
tracks real results (P/L + Closing Line Value).

> **Research software, not financial advice.** Predictions and backtests can be
> wrong, markets can move, and you can lose your full stake. No result in this
> repository is a promise of future performance. Follow local laws, platform
> rules, age requirements, and personal loss limits. See [DISCLAIMER.md](DISCLAIMER.md).

**Stack:** Python · XGBoost · Optuna · scikit-learn · pandas · Streamlit ·
Kalshi API · The Odds API · web scraping (curl_cffi / BeautifulSoup)

**Highlights**
- Point-in-time feature engineering over 1M+ matches (Elo with surface/hot-form
  variants, serve/return analytics, fatigue, Markov-chain match simulation) —
  zero look-ahead leakage
- Platt-calibrated probabilities + logit-space blending with market prices,
  fit on a temporal out-of-sample slice
- Walk-forward strategy optimization with a validation gate (parameters are
  rejected unless they stay profitable on data the optimizer never saw)
- Backtests hard-anchored after the model's training cutoff, with Kalshi fee
  modeling, slippage, maker/taker execution comparison, and bootstrap CIs
- Live bet ledger with automatic settlement via the Kalshi API and Closing
  Line Value tracking

## ⚡ Setup from scratch

```bash
git clone https://github.com/bilnguyyenn/tennis-quant-engine.git
cd tennis-quant-engine
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp strategy_config.example.json strategy_config.json

python download_data.py            # licensed Sackmann-compatible data
python update_all.py --data-only   # closing odds + Elo/rankings scrapes
python build_dataset.py            # engineer the training dataset (~30 min)
python train_model_v3.py           # train + calibrate models (~30 min)
python optimize_strategy.py        # fit betting thresholds (validation-gated)

streamlit run app.py
```

The canonical Sackmann ATP/WTA repositories were unavailable during the
public-release audit. `download_data.py` now checks the source before writing
and exits with a clear error instead of silently building an incomplete
dataset. If you have an authorized compatible mirror, configure it with:

```bash
export TENNIS_ATP_BASE_URL="https://your-authorized-host/tennis_atp"
export TENNIS_WTA_BASE_URL="https://your-authorized-host/tennis_wta"
python download_data.py
```

Do not use an arbitrary mirror without confirming its provenance and license.
See [DATA_SOURCES.md](DATA_SOURCES.md) before downloading, scraping, sharing,
or commercially using any data.

Optional: set `ODDS_API_KEY` in the environment or `odds_api_key` in the
ignored `strategy_config.json` (free at the-odds-api.com) for live sharp-book lines, and
`export DISCORD_WEBHOOK_URL=...` for Discord alerts.

Optional (recommended): create a **read-only Kalshi API key** (kalshi.com →
Settings → API) and export

```bash
export KALSHI_API_KEY_ID="..."
export KALSHI_PRIVATE_KEY_PATH="$HOME/.kalshi/private_key.pem"
```

to enable one-click **bankroll sync** and **real fill-price import** (measures
your actual slippage and confirms maker fills). The client (`kalshi_auth.py`)
is strictly read-only — it cannot place orders.

---

## 🚀 Daily workflow

```bash
streamlit run app.py
```

1. **Kalshi tab → Fetch Markets → 🤖 Run Auto-Scan.**
   Each qualifying match shows the AI pick, edge, and (with the sharp feed on)
   a divergence line: 🟢 means Kalshi is underpricing your pick vs the sharp
   books — those are the best bets. Sort by **"Sharp Divergence (best first)"**.
2. **Place the bet on Kalshi.** Prefer a **resting limit order** (maker) at the
   quoted price — Kalshi charges makers no fee, which is worth ~5% yield.
   Match the sidebar "Order Entry Mode" to how you actually enter.
3. **Click 💰 Betted** — the bet auto-logs to the 📒 Bet Ledger.
4. **Next day: 📒 Bet Ledger → 🔄 Auto-Settle via Kalshi.** Results, P/L, and
   CLV fill in automatically (or run `python bet_ledger.py` from a terminal).

**Sizing:** use **Flat / Unit Betting at 1–2% of bankroll per bet**.
Kelly mode will pass on most qualifying bets — with the market blend on, the
model's own stated edge is smaller than fees, and the validated profit comes
from flat-staking the whole signal, not from Kelly-sized cherry-picks.

---

## 🗓️ Weekly maintenance (important!)

Stale data quietly degrades picks — the sidebar warns when the dataset is >7
days old. One command refreshes everything:

```bash
python update_all.py        # ~60-90 min, mostly training
```

This chains: Sackmann match data → closing odds → Elo/rankings scrapes →
`build_dataset.py` → `train_model_v3.py` → `evaluate_model.py` →
`optimize_strategy.py` → `daily_backtest.py`. Restart the app afterward.

The optimizer only overwrites `strategy_config.json` if the new thresholds
stay profitable on validation data it never optimized on. If it prints
**"VALIDATION GATE FAILED"**, the old config is kept — do not force it.

---

## 🧠 How the predictions work (and why the numbers look "small")

- **Raw model** → XGBoost on 31 features (Elo, surface Elo, form, serve/return
  stats, fatigue, H2H…). Honest finding: alone it does **not** beat the
  closing line — almost no public-data model does.
- **Calibrated** → Platt scaling fixes over/under-confidence so probabilities
  mean what they say.
- **Blended** → calibrated prob merged with the market price (sharp book if
  the Odds API key is set, else Kalshi's own price). This kills phantom edges;
  what survives is real divergence. That's why edges are ~1–3%, not 10%.
- **What the strategy tests:** divergence between selected Kalshi favorite
  prices and the sharp consensus. Any historical yield is specific to its
  sample, assumptions, timing, and execution. This repository does not bundle
  the private ledger or trained artifacts needed to reproduce a personal result.

**CLV (Closing Line Value)** = closing price minus your entry price.
Sustained positive CLV ⇒ the edge is real, keep going (even through a losing
week). Negative CLV with winning bets ⇒ you've been lucky — don't scale up.

---

## 📂 What's what

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (single match / backtest / Kalshi scanner + ledger) |
| `strategy_config.json` | **Single source of truth** for thresholds, fees, Kelly, entry mode, Odds API key. Written by the optimizer — don't hand-edit thresholds |
| `strategy.py` | All betting math (fees, Kelly, vig removal, qualification) |
| `calibration.py` | Platt calibrator + model/market blend |
| `pipeline.py` | Live feature engineering + inference (loads `models/*_bundle.pkl`) |
| `bet_ledger.py` | Bet log, auto-settlement via Kalshi API, P/L + CLV (`bets_ledger.csv`) |
| `live_odds.py` | Sharp-book odds via The Odds API (key in strategy_config.json) |
| `kalshi_auth.py` | Read-only authenticated Kalshi client: balance sync + real fills (env-var creds) |
| `notify.py` | Discord webhook helper (used by update_all.py for completion/failure alerts) |
| `update_all.py` | One-command weekly refresh chain |
| `build_dataset.py` | Rebuilds `historical_data.csv` (point-in-time features, Pinnacle-first odds) |
| `train_model_v3.py` | Trains + calibrates models → `models/*_model_bundle.pkl` + `metadata.json` |
| `evaluate_model.py` | Honest scorecard: raw vs calibrated vs blended vs the closing line |
| `daily_backtest.py` | Out-of-sample backtest, hard-anchored after the training cutoff |
| `optimize_strategy.py` | Walk-forward threshold search with validation gate (writes the config) |
| `test_strategy_calibration.py` | Money-math tests — run after touching strategy/calibration/ledger |
| `discord_bot.py` | Optional: scans every 15 min, alerts to Discord |

## 🔧 Useful commands

```bash
python daily_backtest.py            # how would the current config have done? (+ taker vs maker)
python evaluate_model.py            # does the model still track the closing line?
python optimize_strategy.py         # re-tune thresholds (validation-gated)
python bet_ledger.py                # settle pending bets from the terminal
python test_strategy_calibration.py # verify the money math after code changes
python update_all.py --data-only    # quick data refresh without retraining
python -m pytest -q                 # run the automated checks
```

## 🔐 Security and public hosting

The app accepts only HTTPS URLs from `kalshi.com` and `tennistonic.com`, and
the scraper enforces the TennisTonic hostname again at the network boundary.
Keep API credentials in environment variables or ignored local files. Never
commit ledgers, logs, model artifacts, or private keys.

Public hosting has a larger attack surface than publishing source code. Review
[SECURITY.md](SECURITY.md), run behind authentication where practical, apply
resource limits, and keep dependencies updated.

## 📜 Data rights

The source-code license does **not** grant rights to third-party match, odds,
ranking, or scraped data. Sackmann-derived data is identified as CC BY-NC-SA
4.0, which requires attribution, share-alike treatment for adaptations, and
non-commercial use. Other providers have their own terms. See
[DATA_SOURCES.md](DATA_SOURCES.md).

## ⚠️ Rules worth keeping

1. **Never copy backtest yield into expectations.** The validation-window
   number (in `strategy_config.json` → `provenance.val_yield`) is the honest one,
   and even that is a small sample.
2. **Don't bet outside the band.** The thresholds exist because edges outside
   them were noise. "It looks really confident" is not a reason.
3. **Check `evaluate_model.py` after every retrain.** If blended log loss is
   *significantly worse* than Vegas, stop betting until investigated.
4. **Review CLV every ~30 settled bets.** It decides whether to scale up,
   hold, or stop — not the P/L.
