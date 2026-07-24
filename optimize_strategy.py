"""Walk-forward strategy threshold optimization with a validation gate.

The out-of-sample window (anchored to the model train cutoff, shared with
daily_backtest.prepare_backtest_frame) is split by calendar days: the first
60% is the optimization window, the last 40% is a validation window the
optimizer never sees. The objective is a t-statistic proxy
(flat_profit / sqrt(n_bets)) so Optuna prefers statistically real edges over
lucky compounding runs.

Bet selection gates the NET edge — model prob minus the simulated all-in cost
(daily_backtest.sim_entry_cost: Vegas close + spread proxy + slippage + Kalshi
fee for takers; the fair price line for makers) — matching
strategy.qualifies(ask_price=...) in the live app. Both entry modes are
optimized; maker scores are discounted by sqrt(MAKER_FILL_RATE) because
resting limits don't always fill (and misses are adversely selected).

Validation gate (all must hold before strategy_config.json is written):
  • >= MIN_BETS_VAL bets in the validation window
  • bootstrap 95% CI lower bound of validation flat yield > 0
  • positive total profit in >= 2 of 3 contiguous time slices
Otherwise the existing config is kept and a warning is printed.

This script is the ONLY writer of strategy_config.json.
"""

import warnings
from datetime import datetime

import numpy as np
import optuna

from strategy import load_strategy_config, save_strategy_config

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ======================================================================
# ⚙️ OPTIMIZER SETTINGS
# ======================================================================
N_TRIALS = 2000              # per entry mode
OPT_FRACTION = 0.60          # first 60% of calendar days → optimize; rest → validate
MIN_BETS_OPT = 30            # hard floor inside the objective
MIN_BETS_VAL = 25            # validation gate floor
TOP_K_FOR_VALIDATION = 20    # candidates re-scored on the validation window
BOOTSTRAP_N = 10_000
ENTRY_MODES = ['taker', 'maker']
# ======================================================================


def _bet_outcomes(p_final_a, vegas_a, won_a, dates, params, fee_rate, slippage_cents,
                  entry_mode, sim_entry_cost):
    """Vectorized flat-stake profit per qualifying bet under a parameter set.

    Returns (profits_per_$1, bet_dates) over both sides of every match.
    Selection uses the NET edge: p − sim_entry_cost(v).
    """
    pa = p_final_a * 100.0
    pb = 100.0 - pa
    va = vegas_a
    vb = 1.0 - va

    def side(p_pct, v, won):
        cost = sim_entry_cost(v, fee_rate, slippage_cents, entry_mode)
        edge = p_pct / 100.0 - cost
        mask = ((p_pct >= params['min_confidence'])
                & (edge >= params['min_edge']) & (edge <= params['max_edge'])
                & (v >= params['min_market_prob']) & (v <= params['max_market_prob'])
                & (cost < 1.0))
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return np.empty(0), idx
        profits = np.where(won[idx], 1.0 / cost[idx] - 1.0, -1.0)
        return profits, idx

    prof_a, idx_a = side(pa, va, won_a)
    prof_b, idx_b = side(pb, vb, ~won_a)
    profits = np.concatenate([prof_a, prof_b])
    bet_dates = np.concatenate([dates[idx_a], dates[idx_b]])
    return profits, bet_dates


def t_score(profits):
    n = len(profits)
    if n == 0:
        return -1e9, 0.0
    total = profits.sum()
    return total / np.sqrt(n), total / n * 100  # (score, yield %)


def validation_gate(profits, dates, min_bets=MIN_BETS_VAL, n_boot=BOOTSTRAP_N, seed=42):
    """Hard gate on the unseen window. Returns (passed, stats dict)."""
    n = len(profits)
    stats = {'n_bets': n, 'yield': None, 'ci_lo': None, 'ci_hi': None, 'slices_pos': None}
    if n < min_bets:
        return False, stats
    stats['yield'] = profits.sum() / n * 100

    rng = np.random.default_rng(seed)
    boot = rng.choice(profits, size=(n_boot, n), replace=True).sum(axis=1) / n * 100
    stats['ci_lo'], stats['ci_hi'] = np.percentile(boot, [2.5, 97.5])

    order = np.argsort(dates)
    chunks = np.array_split(profits[order], 3)
    stats['slices_pos'] = sum(1 for c in chunks if len(c) and c.sum() > 0)

    passed = stats['ci_lo'] > 0 and stats['slices_pos'] >= 2
    return passed, stats


def run_strategy_optimizer():
    from daily_backtest import (prepare_backtest_frame, sim_entry_cost,
                                SPREAD_PROXY_CENTS, MAKER_FILL_RATE, assert_selectable)

    cfg = load_strategy_config()
    assert_selectable(cfg)
    fee_rate = cfg['fee_rate']
    slip = cfg.get('slippage_cents', 0)

    print(f"\n🤖 PER-TIER WALK-FORWARD OPTIMIZER "
          f"({N_TRIALS:,} trials × {len(ENTRY_MODES)} modes, net-edge, t-score objective)")
    print("   ITF-M/ITF-W are NOT optimized here — no historical ITF market prices exist to")
    print("   backtest against; their tier params come from divergence_tracker.py forward-test.")
    df, train_cutoff = prepare_backtest_frame()

    tiers = dict(cfg.get('tiers') or {})
    wrote = []
    for tour in ['ATP', 'WTA']:
        sub = df[df['Tour'] == tour].reset_index(drop=True)
        print(f"\n{'='*72}\n🎾 Optimizing {tour} ({len(sub):,} matches)\n{'='*72}")
        best, passed, gs, win = _optimize_one_tour(sub, fee_rate, slip)
        if best is None:
            print(f"   no {tour} candidate reached the validation floor — tier untouched.")
            continue
        if not passed:
            print(f"   🛑 {tour} GATE FAILED: best {best['entry_mode']} yield {gs['yield']:+.2f}% on "
                  f"{gs['n_bets']} bets | CI [{gs['ci_lo']:+.2f}%,{gs['ci_hi']:+.2f}%] | "
                  f"{gs['slices_pos']}/3 slices — tier untouched (this is the gate working).")
            continue
        p = best['params']
        tiers[tour] = {
            **p, 'entry_mode': best['entry_mode'],
            'provenance': {
                'source': 'optimize_strategy.py per-tier walk-forward',
                'optimized_at': datetime.now().isoformat(timespec='seconds'),
                'val_window_bets': gs['n_bets'], 'val_yield': round(gs['yield'], 2),
                'val_ci_95': [round(gs['ci_lo'], 2), round(gs['ci_hi'], 2)],
                'val_slices_positive': f"{gs['slices_pos']}/3", 'n_trials': N_TRIALS,
            },
        }
        wrote.append(tour)
        print(f"   🏆 {tour} PASSED: {best['entry_mode']} | yield {gs['yield']:+.2f}% on {gs['n_bets']} bets "
              f"| CI [{gs['ci_lo']:+.2f}%,{gs['ci_hi']:+.2f}%]")

    if wrote:
        new_cfg = dict(cfg)
        new_cfg['tiers'] = tiers
        save_strategy_config(new_cfg)
        print(f"\n💾 strategy_config.json: wrote tier params for {', '.join(wrote)}. "
              f"Tours without a passing tier inherit the global config.")
    else:
        print("\n🛑 No tour passed its validation gate — strategy_config.json untouched. "
              "Against efficient closing lines there is no after-cost edge to optimize; "
              "do NOT lower the bar to force params through.")


def _optimize_one_tour(df, fee_rate, slip):
    """Optimize + validate on one tour's frame subset.

    Returns (best|None, passed, gate_stats|None, window_str). Mirrors the global
    optimizer's logic (60/40 split, taker+maker, top-K validation, hard gate).
    """
    from daily_backtest import sim_entry_cost, MAKER_FILL_RATE

    days = np.sort(df['Match_Date'].dt.normalize().unique())
    if len(days) < 10:
        print("   ⚠️ too few days to optimize this tour safely.")
        return None, False, None, None
    split_day = days[int(len(days) * OPT_FRACTION)]
    opt_mask = (df['Match_Date'] < split_day).values
    val_mask = ~opt_mask
    print(f"   🗓️  Optimize n={opt_mask.sum():,} | Validate n={val_mask.sum():,}")

    arrays = {}
    for name, mask in [('opt', opt_mask), ('val', val_mask)]:
        sub = df[mask]
        arrays[name] = (sub['p_final_a'].values.astype(float),
                        sub['vegas_prob_a'].values.astype(float),
                        (sub['Player_A_Won'].values == 1),
                        sub['Match_Date'].values.astype('datetime64[D]'))

    def score_params(params, which, entry_mode):
        p, v, w, d = arrays[which]
        return _bet_outcomes(p, v, w, d, params, fee_rate, slip, entry_mode, sim_entry_cost)

    best_per_mode = {}
    for entry_mode in ENTRY_MODES:
        mode_discount = np.sqrt(MAKER_FILL_RATE) if entry_mode == 'maker' else 1.0

        def objective(trial, _mode=entry_mode, _disc=mode_discount):
            params = {
                'min_confidence': trial.suggest_float('min_confidence', 55.0, 72.0),
                'min_edge': trial.suggest_float('min_edge', 0.0, 0.060),
                'max_edge': trial.suggest_float('max_edge', 0.080, 0.250),
                'min_market_prob': trial.suggest_float('min_market_prob', 0.35, 0.65),
                'max_market_prob': trial.suggest_float('max_market_prob', 0.70, 0.95),
            }
            profits, _ = score_params(params, 'opt', _mode)
            if len(profits) < MIN_BETS_OPT:
                return -1e9
            return t_score(profits)[0] * _disc

        study = optuna.create_study(direction='maximize',
                                    sampler=optuna.samplers.TPESampler(seed=42, multivariate=True))
        study.optimize(objective, n_trials=N_TRIALS, n_jobs=-1, show_progress_bar=False)

        completed = [t for t in study.trials if t.value is not None and t.value > -1e8]
        top = sorted(completed, key=lambda t: t.value, reverse=True)[:TOP_K_FOR_VALIDATION]
        best = None
        for t in top:
            vp, vd = score_params(dict(t.params), 'val', entry_mode)
            if len(vp) < MIN_BETS_VAL:
                continue
            v_score, v_yield = t_score(vp)
            v_score *= mode_discount
            if best is None or v_score > best['v_score']:
                best = {'params': dict(t.params), 'entry_mode': entry_mode, 'v_score': v_score,
                        'v_yield': v_yield, 'val_profits': vp, 'val_dates': vd}
        if best is not None:
            best_per_mode[entry_mode] = best
            print(f"   {entry_mode}: best val yield {best['v_yield']:+.2f}% on {len(best['val_profits'])} bets")
        else:
            print(f"   {entry_mode}: no candidate reached {MIN_BETS_VAL} validation bets.")

    if not best_per_mode:
        return None, False, None, str(split_day)
    best = max(best_per_mode.values(), key=lambda b: b['v_score'])
    passed, gs = validation_gate(best['val_profits'], best['val_dates'])
    return best, passed, gs, str(split_day)


if __name__ == "__main__":
    run_strategy_optimizer()
