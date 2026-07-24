"""Out-of-sample backtest, hard-anchored to the model's training cutoff.

The window is always (train_cutoff, latest] read from models/metadata.json, so
the model can never be scored on matches it trained on. Probabilities go
through the same calibration + market-blend path the live app uses.

Primary metric: flat-stake yield with a bootstrap 95% CI (order-independent,
no compounding luck). The Quarter-Kelly compounded bankroll sim is kept as a
secondary, familiar view.
"""

import json
import os
import re
import sys
import unicodedata

import joblib
import numpy as np
import pandas as pd

from config import FEATURES
from calibration import apply_calibrator, apply_blend
from strategy import load_strategy_config, kelly_fraction

# ======================================================================
# ⚙️ BACKTESTER SETTINGS
# ======================================================================
STARTING_BANKROLL = 1000.00
BET_SIZING_STRATEGY = "FLAT"   # "FLAT", "QUARTER_KELLY", "HALF_KELLY", "FULL_KELLY"
BANKROLL_UPDATE_MODE = "DAILY"          # "CONSTANT", "DAILY", "PER_BET"
BASE_BET_SIZE = 50.00
STRICT_DATA_MODE = True
FLAT_STAKE = 50.00                      # stake for the primary flat-yield metric
BOOTSTRAP_N = 10_000
# The dataset only has Vegas CLOSING probabilities — no historical Kalshi order
# books. A Kalshi taker buys at the ask, which sits above the fair price line:
# proxy ask = vegas_prob + SPREAD_PROXY_CENTS. Replace with the empirical
# median (Fill_Price_Cents − vegas close) from the bet ledger as fills accrue.
SPREAD_PROXY_CENTS = 2.0
# Resting maker limits don't always fill, and misses are adversely selected
# (you fill more when the price moves against you). Used to discount maker
#-mode confidence, not per-fill profit.
MAKER_FILL_RATE = 0.70
# ======================================================================


def assert_selectable(cfg):
    """Guard the invariant that bet selection picks at most one side per match.

    Both pick_side (this module) and optimize_strategy._bet_outcomes rely on
    min_confidence > 50: if it were <= 50, both sides of the same match could
    clear the confidence gate, double-counting bets and corrupting every yield
    figure. Fail loudly rather than silently mis-score.
    """
    mc = float(cfg.get('min_confidence', 0))
    if mc <= 50.0:
        raise ValueError(
            f"min_confidence={mc} <= 50: both sides of a match can qualify, which "
            "double-counts bets and corrupts yields. Set min_confidence > 50 in "
            "strategy_config.json."
        )


def sim_entry_cost(v, fee_rate, slippage_cents, entry_mode):
    """Simulated all-in cost per share given only the Vegas closing prob `v`.

    taker: proxy ask (v + spread) + slippage, plus Kalshi fee at the fill.
    maker: resting limit at the fair price line v — no fee, no slippage
           (fill risk is handled separately via MAKER_FILL_RATE).
    Accepts scalars or numpy arrays.
    """
    if entry_mode == "maker":
        return np.minimum(v, 0.99)
    fill = np.minimum(v + (SPREAD_PROXY_CENTS + slippage_cents) / 100.0, 0.99)
    return fill + fee_rate * fill * (1.0 - fill)


def _normalize(name):
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', name.lower().strip())


_player_db_cache = {}


def is_player_valid(player_name, ta_set, rk_set, check_ta, check_rk):
    if player_name in _player_db_cache:
        return _player_db_cache[player_name]

    norm_name = _normalize(player_name)
    input_parts = set(norm_name.split())

    def check_db(db_set):
        if norm_name in db_set:
            return True
        for db_name in db_set:
            db_parts = set(db_name.split())
            if input_parts.issubset(db_parts) or db_parts.issubset(input_parts):
                return True
        return False

    in_ta = check_db(ta_set) if check_ta else True
    in_rk = check_db(rk_set) if check_rk else True

    is_valid = in_ta and in_rk
    _player_db_cache[player_name] = is_valid
    return is_valid


def load_train_cutoff():
    meta_path = os.path.join('models', 'metadata.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "models/metadata.json not found — run train_model_v3.py first. "
            "The backtest refuses to run without a known training cutoff."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    cutoffs = [pd.Timestamp(v['train_cutoff']) for v in meta.values() if v.get('train_cutoff')]
    return max(cutoffs)


def _load_bundle(tour):
    from pipeline import load_model_bundle
    return load_model_bundle(tour)


def prepare_backtest_frame(strict=STRICT_DATA_MODE, verbose=True):
    """Strictly-OOS frame with final (calibrated+blended) probabilities precomputed.

    Returns (df, train_cutoff). df columns added: Tour, p_final_a, vegas_prob_a.
    Shared with optimize_strategy.py so both score the exact same universe.
    """
    cfg = load_strategy_config()
    train_cutoff = load_train_cutoff()

    df = pd.read_csv('historical_data.csv')
    df = df.dropna(subset=['Player_A_Won', 'Match_Date', 'Vegas_Implied_Prob_A'])
    df['Match_Date'] = pd.to_datetime(df['Match_Date'])
    df = df[df['Match_Date'] > train_cutoff].sort_values('Match_Date').reset_index(drop=True)

    if verbose:
        print(f"🔒 Window anchored to train cutoff: ({train_cutoff.date()}, {df['Match_Date'].max().date()}] "
              f"— {len(df):,} matches, zero training overlap")

    if strict:
        ta_players, ranked_players = set(), set()
        ta_exists = os.path.exists('ta_elo_ratings.csv')
        rk_exists = os.path.exists('global_rankings.csv')
        if ta_exists:
            ta_players = set(pd.read_csv('ta_elo_ratings.csv')['Normalized_Name'].dropna().apply(_normalize))
        if rk_exists:
            ranked_players = set(pd.read_csv('global_rankings.csv')['Normalized_Name'].dropna().apply(_normalize))
        n0 = len(df)
        mask = df.apply(lambda r: is_player_valid(r['Player_A'], ta_players, ranked_players, ta_exists, rk_exists)
                        and is_player_valid(r['Player_B'], ta_players, ranked_players, ta_exists, rk_exists), axis=1)
        df = df[mask].reset_index(drop=True)
        if verbose:
            print(f"🛡️  Strict Data Mode: filtered {n0 - len(df):,} obscure/ITF matches → {len(df):,} remain")

    # Tour routing
    tour_map = {}
    for path, tour in [('data_full/atp_players.csv', 'ATP'), ('data_full/wta_players.csv', 'WTA')]:
        if os.path.exists(path):
            pl = pd.read_csv(path, low_memory=False)
            for _, r in pl.iterrows():
                tour_map[_normalize(f"{r.get('name_first', '')} {r.get('name_last', '')}")] = tour
    df['Tour'] = df['Player_A'].apply(lambda x: tour_map.get(_normalize(x), 'ATP'))

    # Calibrated + (optionally) blended probabilities, per tour
    df['p_final_a'] = 0.5
    for tour in ['ATP', 'WTA']:
        m = (df['Tour'] == tour).values
        if m.sum() == 0:
            continue
        bundle = _load_bundle(tour)
        import feature_prep
        X = feature_prep.model_matrix(df.loc[m, FEATURES], bundle)
        p_raw = bundle['model'].predict_proba(X)[:, 1]
        p_cal = apply_calibrator(p_raw, bundle.get('calibrator'))
        if cfg.get('use_market_blend', True) and bundle.get('blend') is not None:
            p_fin = apply_blend(p_cal, df.loc[m, 'Vegas_Implied_Prob_A'].values, bundle['blend'])
        else:
            p_fin = p_cal
        df.loc[m, 'p_final_a'] = p_fin

    df['vegas_prob_a'] = df['Vegas_Implied_Prob_A'].astype(float)
    return df, train_cutoff


def pick_side(row, cfg):
    """Returns (pick, prob_pct, market_prob, won) for the qualifying side, else None.

    The edge band gates the NET edge (model prob − simulated all-in cost),
    matching strategy.qualifies(ask_price=...) and the optimizer.
    """
    pa = row['p_final_a'] * 100.0
    pb = 100.0 - pa
    va = row['vegas_prob_a']
    vb = 1.0 - va
    fee_rate = cfg['fee_rate']
    slip = cfg.get('slippage_cents', 0)
    entry_mode = cfg.get('entry_mode', 'taker')

    def gate(p_pct, v):
        edge = p_pct / 100.0 - float(sim_entry_cost(v, fee_rate, slip, entry_mode))
        return (p_pct >= cfg['min_confidence']
                and cfg['min_edge'] <= edge <= cfg['max_edge']
                and cfg['min_market_prob'] <= v <= cfg['max_market_prob'])

    if gate(pa, va):
        return row['Player_A'], pa, va, row['Player_A_Won'] == 1
    if gate(pb, vb):
        return row['Player_B'], pb, vb, row['Player_A_Won'] == 0
    return None


def run_recent_pnl_backtest():
    cfg = load_strategy_config()
    assert_selectable(cfg)
    print(f"\n📊 OUT-OF-SAMPLE BACKTEST (anchored to training cutoff)")
    print(f"💰 Sizing: {BET_SIZING_STRATEGY} | Update Mode: {BANKROLL_UPDATE_MODE} | "
          f"Slippage: {cfg.get('slippage_cents', 0)}¢ | Blend: {'ON' if cfg.get('use_market_blend') else 'OFF'}")
    if cfg.get('entry_mode', 'taker') == 'maker':
        print("⚠️  MAKER yields assume fills at the fair-value line (no fee, no spread). "
              "Live maker fills are worse (you rest at bid+1 and miss when the price runs "
              "against you) — trust the ledger's measured fill-vs-ask over this number.")

    df, train_cutoff = prepare_backtest_frame()

    # Optional --days N: shrink (never grow) the window
    if '--days' in sys.argv:
        days = int(sys.argv[sys.argv.index('--days') + 1])
        start = df['Match_Date'].max() - pd.Timedelta(days=days)
        if start < train_cutoff:
            raise ValueError(f"--days {days} would reach before train cutoff {train_cutoff.date()} — refusing.")
        df = df[df['Match_Date'] >= start].reset_index(drop=True)

    fee_rate = cfg['fee_rate']
    slip = cfg.get('slippage_cents', 0)
    entry_mode = cfg.get('entry_mode', 'taker')

    bets = []  # (date, tour, matchup, pick, prob_pct, market, won, cost, cost_maker)
    for _, row in df.iterrows():
        picked = pick_side(row, cfg)
        if picked is None:
            continue
        pick, prob_pct, market, won = picked
        cost = float(sim_entry_cost(market, fee_rate, slip, entry_mode))
        if cost >= 1.0:
            continue
        bets.append({
            'date': row['Match_Date'], 'tour': row['Tour'],
            'matchup': f"{row['Player_A']} vs {row['Player_B']}",
            'pick': pick, 'prob_pct': prob_pct, 'market': market,
            'won': bool(won), 'cost': cost,
            'cost_taker': float(sim_entry_cost(market, fee_rate, slip, 'taker')),
            'cost_maker': float(sim_entry_cost(market, fee_rate, slip, 'maker')),
        })

    if not bets:
        print("\n⚠️ No qualifying bets in the window under the current strategy config.")
        return

    # ── PRIMARY: flat-stake yield + bootstrap CI ──
    profits = np.array([(1.0 / b['cost'] - 1.0) * FLAT_STAKE if b['won'] else -FLAT_STAKE for b in bets])
    n = len(profits)
    total_staked = n * FLAT_STAKE
    flat_yield = profits.sum() / total_staked * 100

    rng = np.random.default_rng(42)
    boot = rng.choice(profits, size=(BOOTSTRAP_N, n), replace=True).sum(axis=1) / total_staked * 100
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    # ── SECONDARY: compounded Kelly bankroll sim (runs alongside the flat log) ──
    k_frac_map = {"QUARTER_KELLY": 0.25, "HALF_KELLY": 0.50, "FULL_KELLY": 1.0, "FLAT": 0.0}
    k_frac = k_frac_map.get(BET_SIZING_STRATEGY, 0.0)
    running, working, current_date = STARTING_BANKROLL, STARTING_BANKROLL, None
    kelly_wagered = 0.0
    kelly_bets = 0
    flat_running = 0.0

    print("-" * 126)
    print(f"{'Date':<12} | {'Tour':<4} | {'Matchup':<33} | {'AI Pick':<15} | {'Edge':<6} | "
          f"{'Flat Result':<18} | {'Flat P/L':<9} | {'Kelly Bet'}")
    print("-" * 126)

    for b in bets:
        d = b['date'].date()
        if BANKROLL_UPDATE_MODE == "DAILY":
            if current_date != d:
                current_date, working = d, running
        elif BANKROLL_UPDATE_MODE == "CONSTANT":
            working = STARTING_BANKROLL
        else:
            working = running

        # Kelly sizing off the model's own (blended) probability — can be $0
        # when the stated edge is smaller than fees+slippage.
        kelly_bet = 0.0
        if k_frac > 0:
            k = kelly_fraction(b['prob_pct'] / 100.0, b['cost'])
            if k > 0:
                kelly_bet = working * min(k * k_frac, cfg['kelly_cap'])
        else:
            kelly_bet = min(BASE_BET_SIZE, working)

        if kelly_bet > 0:
            kelly_wagered += kelly_bet
            kelly_bets += 1
            if b['won']:
                running += kelly_bet * (1.0 / b['cost'] - 1.0)
            else:
                running -= kelly_bet

        edge = b['prob_pct'] / 100.0 - b['market']
        if b['won']:
            flat_profit = FLAT_STAKE * (1.0 / b['cost'] - 1.0)
            res = f"✅ WIN (+${flat_profit:.2f})"
        else:
            flat_profit = -FLAT_STAKE
            res = f"❌ LOSS (-${FLAT_STAKE:.2f})"
        flat_running += flat_profit

        matchup = b['matchup'][:30] + "..." if len(b['matchup']) > 31 else b['matchup']
        kelly_str = f"${kelly_bet:.2f}" if kelly_bet > 0 else "PASS"
        print(f"{b['date'].strftime('%Y-%m-%d'):<12} | {b['tour']:<4} | {matchup:<33} | "
              f"{b['pick'][:14]:<15} | +{edge*100:.1f}% | {res:<18} | ${flat_running:<8.2f} | {kelly_str}")

    wins = sum(1 for b in bets if b['won'])
    print("-" * 126)
    print("\n📈 SUMMARY")
    print(f"Window            : ({train_cutoff.date()}, {df['Match_Date'].max().date()}]")
    print(f"Total Bets        : {n}")
    print(f"Win Rate          : {wins/n*100:.1f}% ({wins}-{n-wins})")
    print(f"\n— PRIMARY (flat ${FLAT_STAKE:.0f} stakes, order-independent, entry: {entry_mode.upper()}) —")
    print(f"Flat Yield        : {flat_yield:+.2f}%   (95% CI: {ci_lo:+.2f}% … {ci_hi:+.2f}%, {BOOTSTRAP_N:,} bootstraps)")
    print(f"Flat P/L          : ${profits.sum():+.2f} on ${total_staked:.0f} staked")
    if ci_lo <= 0 <= ci_hi:
        print("⚠️  CI includes 0 — the edge is NOT yet statistically distinguishable from break-even.")

    # Execution-cost comparison: same bets, taker vs maker fills
    for mode_label, cost_key in [(f'TAKER (ask proxy +{SPREAD_PROXY_CENTS:.0f}¢ spread, fee + slippage)', 'cost_taker'),
                                 (f'MAKER (resting limit, no fee; ~{MAKER_FILL_RATE:.0%} fill assumed)', 'cost_maker')]:
        p_mode = np.array([(1.0 / b[cost_key] - 1.0) * FLAT_STAKE if b['won'] else -FLAT_STAKE for b in bets])
        print(f"   {mode_label:<58}: yield {p_mode.sum()/total_staked*100:+.2f}%  (P/L ${p_mode.sum():+.2f} per filled bet)")
    print(f"\n— SECONDARY ({BET_SIZING_STRATEGY} compounded, {BANKROLL_UPDATE_MODE}) —")
    print(f"Final Bankroll    : ${running:.2f}  (P/L ${running - STARTING_BANKROLL:+.2f}, "
          f"yield {((running - STARTING_BANKROLL) / kelly_wagered * 100) if kelly_wagered else 0:+.2f}%, "
          f"{kelly_bets}/{n} bets sized)")
    if k_frac > 0 and kelly_bets < n:
        print(f"ℹ️  Kelly passed on {n - kelly_bets} qualifying bets: with the market blend ON, the model's")
        print(f"   stated edge is usually smaller than fees+slippage, so Kelly math sizes them $0.")
        print(f"   This strategy's validated profit comes from flat staking — use Flat / Unit Betting")
        print(f"   (~1-2% of bankroll per bet) in the app instead of Kelly while the blend is enabled.")

    for tour in ['ATP', 'WTA']:
        tb = [b for b in bets if b['tour'] == tour]
        if not tb:
            continue
        tp = np.array([(1.0 / b['cost'] - 1.0) * FLAT_STAKE if b['won'] else -FLAT_STAKE for b in tb])
        tw = sum(1 for b in tb if b['won'])
        print(f"\n{tour}: {len(tb)} bets | win rate {tw/len(tb)*100:.1f}% | flat yield {tp.sum()/(len(tb)*FLAT_STAKE)*100:+.2f}%")


if __name__ == "__main__":
    run_recent_pnl_backtest()
