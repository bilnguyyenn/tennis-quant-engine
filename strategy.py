"""Single source of truth for betting strategy parameters and money math.

Every consumer (app.py, discord_bot.py, daily_backtest.py, optimize_strategy.py,
pipeline.py) reads thresholds from strategy_config.json through
load_strategy_config() and uses the fee/Kelly/edge implementations here.
optimize_strategy.py is the only writer of strategy_config.json.

All probabilities/prices in this module are 0-1 fractions unless a name says
otherwise (e.g. p_model_pct is 0-100).
"""

import json
import os

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'strategy_config.json')

KALSHI_FEE_RATE_DEFAULT = 0.07

DEFAULTS = {
    # Bet qualification thresholds (Optuna walk-forward output)
    "min_confidence": 64.93,        # model prob in %, must be >= this
    "min_edge": 0.0157,             # model prob - market prob (fractions)
    "max_edge": 0.1361,             # caps "too good to be true" edges
    "min_market_prob": 0.5959,      # only bet favorites in this implied band
    "max_market_prob": 0.9449,
    # Sizing
    "kelly_multiplier": 0.25,       # quarter Kelly
    "kelly_cap": 0.05,              # max fraction of bankroll on one bet
    # Execution
    "fee_rate": KALSHI_FEE_RATE_DEFAULT,   # Kalshi taker fee = rate * p * (1-p)
    "slippage_cents": 1,            # assume fills 1c worse than the quoted price
    "entry_mode": "taker",          # "taker" = market order (fee+slippage); "maker" = resting limit (no fee, fills at quote)
    # Risk caps (enforced as warnings in the app's ledger/scanner)
    "max_bets_per_day": 6,
    "max_open_exposure_pct": 0.15,  # pending stakes as a fraction of bankroll
    "max_bets_per_tournament": 3,   # same-tournament outcomes are correlated
    # Risk gate: when True, the app caps recommended stakes at 1.5% of bankroll
    # until bet_ledger.scaling_gate() returns SCALE_OK (proven positive CLV).
    # Set False to bet your chosen size without that cap (STOP warnings still show).
    "clv_gate_enabled": True,
    # Modeling
    "use_market_blend": True,       # blend calibrated model prob with market prob
    # Scanner policy: flag picks whose sharp-book prob minus all-in entry cost
    # (the model-free edge, in cents) falls below this. 0 = flag negative-EV-vs-sharps.
    "min_sharp_divergence_cents": 0,
    # ITF markets: include ITF (W/M 15-100) in scanning/betting. ITF now has its
    # own Elo + heavy models (itf_elo.py / train_itf_models.py); False = ATP/WTA only.
    "allow_itf": False,
    # ── Per-tier threshold overrides ──
    # Each tour can override any gate param above. ATP/WTA are written by
    # optimize_strategy.py (per-tour walk-forward vs the closing line). ITF-M/ITF-W
    # CANNOT be optimized from history — no ITF market prices exist to backtest
    # against — so these are sensible forward-test starting points, refined from
    # divergence_tracker.py `report` as settled bets accumulate. A tour with no
    # entry here just inherits the global defaults.
    "tiers": {
        "ITF-M": {"min_confidence": 55.0, "min_edge": 0.04, "max_edge": 0.20,
                  "min_market_prob": 0.40, "max_market_prob": 0.95},
        "ITF-W": {"min_confidence": 55.0, "min_edge": 0.04, "max_edge": 0.20,
                  "min_market_prob": 0.40, "max_market_prob": 0.95},
    },
    # Optional live sharp-book odds (The Odds API); None disables the feature
    "odds_api_key": None,
    "provenance": {
        "source": "defaults",
        "optimized_at": None,
        "opt_window": None,
        "val_yield": None,
    },
}

_cache = {"mtime": None, "cfg": None}


def load_strategy_config(path=None, force_reload=False):
    """Defaults merged with strategy_config.json; cached on file mtime."""
    path = path or CONFIG_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None

    if not force_reload and _cache["cfg"] is not None and _cache["mtime"] == mtime:
        return _cache["cfg"]

    cfg = dict(DEFAULTS)
    if mtime is not None:
        try:
            with open(path) as f:
                cfg.update(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"⚠️ strategy_config.json unreadable ({e}); using defaults")

    # Environment variables are safer for hosted deployments and take
    # precedence over the ignored local JSON file.
    env_odds_key = os.environ.get("ODDS_API_KEY", "").strip()
    if env_odds_key:
        cfg["odds_api_key"] = env_odds_key

    _cache["mtime"] = mtime
    _cache["cfg"] = cfg
    return cfg


def save_strategy_config(cfg, path=None):
    path = path or CONFIG_PATH
    with open(path, 'w') as f:
        json.dump(cfg, f, indent=2)
    _cache["mtime"] = None  # force re-read next load


def kalshi_fee(price, fee_rate=KALSHI_FEE_RATE_DEFAULT):
    """Kalshi taker fee per share at a given price (0-1)."""
    return fee_rate * price * (1.0 - price)


def effective_cost(price, fee_rate=KALSHI_FEE_RATE_DEFAULT, slippage_cents=0, entry_mode="taker"):
    """All-in cost per share.

    taker: quoted price + slippage, plus Kalshi taker fee at the fill price.
    maker: resting limit order at the quoted price — no fee, no slippage
           (risk is non-fill, which costs opportunity, not money).
    """
    if entry_mode == "maker":
        return min(price, 0.99)
    fill = min(price + slippage_cents / 100.0, 0.99)
    return fill + kalshi_fee(fill, fee_rate)


def remove_vig_power(p_a_raw, p_b_raw):
    """Power-method vig removal on raw implied probabilities (binary search on k)."""
    if p_a_raw <= 0 or p_b_raw <= 0:
        return 0.5, 0.5
    low, high = 0.0, 10.0
    for _ in range(50):
        k = (low + high) / 2.0
        if (p_a_raw ** k + p_b_raw ** k) > 1.0:
            low = k
        else:
            high = k
    return p_a_raw ** high, p_b_raw ** high


def compute_edge(p_model, p_market):
    return p_model - p_market


def tier_config(tour, cfg=None):
    """Effective config for a tour: global defaults merged with cfg['tiers'][tour].

    Lets ATP / WTA / ITF-M / ITF-W carry their own gate thresholds. A tour with
    no override (or tour=None) just gets the global config unchanged.
    """
    cfg = cfg or load_strategy_config()
    overrides = (cfg.get("tiers") or {}).get(tour)
    if not overrides:
        return cfg
    merged = dict(cfg)
    merged.update(overrides)
    return merged


def net_edge(p_model, ask_price, cfg=None, tour=None):
    """Edge net of all execution costs: p_model − effective all-in cost.

    ask_price is the RAW exchange ask (0-1 fraction, no UI fee). This is the
    number that must be positive for a bet to make money in expectation.
    """
    cfg = tier_config(tour, cfg) if tour else (cfg or load_strategy_config())
    cost = effective_cost(ask_price, cfg["fee_rate"], cfg.get("slippage_cents", 0),
                          cfg.get("entry_mode", "taker"))
    return p_model - cost


def qualifies(p_model_pct, p_market, cfg=None, ask_price=None, tour=None):
    """All three gates: confidence, edge band, market-probability band.

    When ask_price (raw exchange ask, 0-1) is given, the edge band applies to
    the NET edge after execution costs (fees + slippage per entry_mode) —
    a bet whose stated edge is eaten by costs no longer qualifies. Without
    ask_price it falls back to the legacy raw edge vs p_market.

    Pass `tour` (ATP/WTA/ITF-M/ITF-W) to apply that tier's threshold overrides.
    """
    cfg = tier_config(tour, cfg) if tour else (cfg or load_strategy_config())
    if ask_price is not None and ask_price > 0:
        edge = net_edge(p_model_pct / 100.0, ask_price, cfg)
    else:
        edge = compute_edge(p_model_pct / 100.0, p_market)
    return (
        p_model_pct >= cfg["min_confidence"]
        and cfg["min_edge"] <= edge <= cfg["max_edge"]
        and cfg["min_market_prob"] <= p_market <= cfg["max_market_prob"]
    )


def kelly_fraction(p_win, true_cost):
    """Raw Kelly fraction for a binary contract bought at true_cost per $1 payout."""
    if true_cost <= 0 or true_cost >= 1:
        return 0.0
    b = (1.0 / true_cost) - 1.0
    return ((b * p_win) - (1.0 - p_win)) / b


def bet_size(p_model_pct, p_market, bankroll, cfg=None, sizing="KELLY", base_unit=10.0,
             kelly_multiplier=None, kelly_cap=None, ask_price=None, tour=None):
    """Dollar bet size; 0.0 if the bet doesn't qualify or Kelly is non-positive.

    ask_price (raw exchange ask, 0-1) is what you actually pay — Kelly must be
    priced off it. Falling back to p_market is wrong whenever a sharp line
    replaced the market prob; the fallback exists only for legacy callers.
    Pass `tour` to size with that tier's thresholds.
    """
    cfg = tier_config(tour, cfg) if tour else (cfg or load_strategy_config())
    if not qualifies(p_model_pct, p_market, cfg, ask_price=ask_price):
        return 0.0

    if sizing == "FLAT":
        return min(base_unit, bankroll)

    cost_basis = ask_price if (ask_price is not None and ask_price > 0) else p_market
    cost = effective_cost(cost_basis, cfg["fee_rate"], cfg.get("slippage_cents", 0),
                          cfg.get("entry_mode", "taker"))
    k = kelly_fraction(p_model_pct / 100.0, cost)
    if k <= 0:
        return 0.0

    mult = cfg["kelly_multiplier"] if kelly_multiplier is None else kelly_multiplier
    cap = cfg["kelly_cap"] if kelly_cap is None else kelly_cap
    return bankroll * min(k * mult, cap)
