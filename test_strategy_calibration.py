"""Tests for the money math (strategy.py) and probability math (calibration.py).

Run:  /opt/miniconda3/bin/python -m pytest test_strategy_calibration.py -q
(or:  /opt/miniconda3/bin/python test_strategy_calibration.py)

These guard the code paths that directly size and select real-money bets —
run them after any change to strategy.py, calibration.py, or bet_ledger.py.
"""

import numpy as np

import calibration as cal
import strategy as strat
import bet_ledger


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


# ── strategy.py ──────────────────────────────────────────────────────

def test_kalshi_fee():
    approx(strat.kalshi_fee(0.5), 0.0175)          # peak at 50c
    approx(strat.kalshi_fee(0.0), 0.0)
    approx(strat.kalshi_fee(1.0), 0.0)
    approx(strat.kalshi_fee(0.3), strat.kalshi_fee(0.7))   # symmetric


def test_effective_cost_taker_vs_maker():
    taker = strat.effective_cost(0.62, slippage_cents=1, entry_mode="taker")
    maker = strat.effective_cost(0.62, slippage_cents=1, entry_mode="maker")
    assert maker == 0.62                            # no fee, no slippage
    assert taker > 0.63                             # 1c slip + fee
    assert strat.effective_cost(0.995, entry_mode="maker") == 0.99  # clamped


def test_remove_vig_power():
    pa, pb = strat.remove_vig_power(0.55, 0.50)     # 105% book
    approx(pa + pb, 1.0, 1e-6)                      # de-vigged sums to 1
    assert pa > pb                                  # ordering preserved
    assert strat.remove_vig_power(0.0, 0.5) == (0.5, 0.5)  # degenerate input


def test_kelly_fraction():
    # p=0.70 buying at 0.65 all-in: b=0.538, k=(0.538*0.7-0.3)/0.538
    b = (1 / 0.65) - 1
    approx(strat.kelly_fraction(0.70, 0.65), ((b * 0.7) - 0.3) / b, 1e-12)
    assert strat.kelly_fraction(0.60, 0.65) < 0     # -EV → negative
    assert strat.kelly_fraction(0.70, 0.0) == 0.0   # degenerate cost
    assert strat.kelly_fraction(0.70, 1.0) == 0.0


def _test_cfg(**over):
    cfg = dict(strat.DEFAULTS)
    cfg.update({'min_confidence': 60.0, 'min_edge': 0.01, 'max_edge': 0.15,
                'min_market_prob': 0.50, 'max_market_prob': 0.90})
    cfg.update(over)
    return cfg


def test_qualifies_gates():
    cfg = _test_cfg()
    assert strat.qualifies(70.0, 0.65, cfg)                 # all gates pass
    assert not strat.qualifies(59.0, 0.55, cfg)             # confidence gate
    assert not strat.qualifies(70.0, 0.695, cfg)            # edge below min
    assert not strat.qualifies(90.0, 0.55, cfg)             # edge above max (trap cap)
    assert not strat.qualifies(70.0, 0.45, cfg)             # market band low
    assert not strat.qualifies(99.0, 0.95, cfg)             # market band high


def test_bet_size_modes():
    cfg = _test_cfg(kelly_multiplier=0.25, kelly_cap=0.05, entry_mode="maker", slippage_cents=0)
    assert strat.bet_size(50.0, 0.65, 1000, cfg) == 0.0     # not qualifying → 0
    flat = strat.bet_size(70.0, 0.65, 1000, cfg, sizing="FLAT", base_unit=10)
    assert flat == 10.0
    kelly = strat.bet_size(70.0, 0.65, 1000, cfg, sizing="KELLY")
    assert 0 < kelly <= 50.0                                # capped at 5% of 1000
    # taker fees can flip small edges to no-bet
    cfg_taker = _test_cfg(entry_mode="taker", slippage_cents=2)
    small_edge = strat.bet_size(66.0, 0.65, 1000, cfg_taker, sizing="KELLY")
    assert small_edge == 0.0


# ── calibration.py ───────────────────────────────────────────────────

def test_logit_round_trip():
    p = np.array([0.01, 0.3, 0.5, 0.9, 0.99])
    assert np.allclose(cal.from_logit(cal.to_logit(p)), p, atol=1e-9)


def test_calibrator_identity_and_shrink():
    p = np.array([0.6, 0.7, 0.8])
    assert np.allclose(cal.apply_calibrator(p, None), p)            # None passthrough
    ident = cal.apply_calibrator(p, {'a': 1.0, 'b': 0.0})
    assert np.allclose(ident, p, atol=1e-9)                         # identity params
    shrunk = cal.apply_calibrator(p, {'a': 0.5, 'b': 0.0})
    assert np.all(np.abs(shrunk - 0.5) < np.abs(p - 0.5))           # a<1 shrinks toward 0.5


def test_fit_calibrator_recovers_overconfidence():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.2, 0.8, 5000)
    y = (rng.uniform(size=5000) < true_p).astype(int)
    # overconfident raw probs: push logits 1.5x from center
    p_raw = cal.from_logit(1.5 * cal.to_logit(true_p))
    fitted = cal.fit_calibrator(p_raw, y)
    assert 0.5 < fitted['a'] < 0.85                                 # learns to shrink (~1/1.5)
    p_fixed = cal.apply_calibrator(p_raw, fitted)
    # calibrated probs closer to truth than raw
    assert np.abs(p_fixed - true_p).mean() < np.abs(p_raw - true_p).mean()


def test_blend_passthrough_and_market_pull():
    p_model = 0.70
    assert cal.apply_blend(p_model, None, {'alpha': 1, 'beta': 1, 'intercept': 0}) == p_model
    assert cal.apply_blend(p_model, 0.60, None) == p_model
    # market-dominant blend pulls toward market
    blended = float(cal.apply_blend(p_model, 0.60, {'alpha': 0.1, 'beta': 0.9, 'intercept': 0.0}))
    assert 0.60 < blended < 0.70
    assert abs(blended - 0.60) < abs(blended - 0.70)


# ── bet_ledger.py P/L math ──────────────────────────────────────────

def test_ledger_pnl():
    win_taker = bet_ledger.compute_pnl({'Result': 'WIN', 'Price_Cents': 65.0, 'Stake': 10.0, 'Entry_Mode': 'taker'})
    win_maker = bet_ledger.compute_pnl({'Result': 'WIN', 'Price_Cents': 65.0, 'Stake': 10.0, 'Entry_Mode': 'maker'})
    assert win_maker > win_taker > 0                                # fees reduce winnings
    approx(win_maker, round(10 * (1 / 0.65 - 1), 2), 0.011)
    assert bet_ledger.compute_pnl({'Result': 'LOSS', 'Price_Cents': 65.0, 'Stake': 10.0, 'Entry_Mode': 'taker'}) == -10.0
    void = bet_ledger.compute_pnl(
        {'Result': 'VOID', 'Price_Cents': 65.0, 'Stake': 10.0, 'Entry_Mode': 'taker'}
    )
    assert void < 0  # exchange voids settle at 50¢/share; a 65¢ entry is not refunded at par


def test_ledger_name_matching():
    assert bet_ledger._same_player("C. Alcaraz", "Carlos Alcaraz")
    assert bet_ledger._same_player("Barbora Krejcikova", "barbora krejcikova")
    assert not bet_ledger._same_player("Hanne Vandewinkel", "Barbora Krejcikova")


# ── net-edge qualification & ask-priced sizing ──────────────────────

def test_net_edge_and_cost_aware_qualifies():
    cfg = _test_cfg(entry_mode="taker", slippage_cents=1, fee_rate=0.07)
    # p=66.5%, market 65%: raw edge 1.5% passes the legacy gate...
    assert strat.qualifies(66.5, 0.65, cfg)
    # ...but with the actual ask known, taker costs (~2.6c) eat it → rejected
    assert not strat.qualifies(66.5, 0.65, cfg, ask_price=0.65)
    # maker entry pays no fee/slippage → same bet qualifies again
    cfg_maker = _test_cfg(entry_mode="maker", slippage_cents=1)
    assert strat.qualifies(66.5, 0.65, cfg_maker, ask_price=0.65)
    # net_edge math: p − effective_cost
    ne = strat.net_edge(0.70, 0.65, cfg)
    approx(ne, 0.70 - strat.effective_cost(0.65, 0.07, 1, "taker"), 1e-12)


def test_bet_size_prices_off_ask_not_market():
    # Sharp prob replaced the market prob (0.60) but the Kalshi ask is 65c —
    # Kelly must be priced off what you actually pay (0.65), shrinking the bet.
    cfg = _test_cfg(entry_mode="maker", slippage_cents=0, min_edge=0.0)
    sized_at_market = strat.bet_size(70.0, 0.60, 1000, cfg, sizing="KELLY")
    sized_at_ask = strat.bet_size(70.0, 0.60, 1000, cfg, sizing="KELLY", ask_price=0.65)
    assert 0 < sized_at_ask < sized_at_market


# ── blend alpha clamp ────────────────────────────────────────────────

def test_fit_blend_clamps_negative_alpha():
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.3, 0.8, 4000)
    y = (rng.uniform(size=4000) < p_true).astype(int)
    p_market = cal.from_logit(cal.to_logit(p_true) + rng.normal(0, 0.1, 4000))
    # model that is actively ANTI-signal (inverted information)
    p_model_bad = cal.from_logit(-0.8 * cal.to_logit(p_true) + rng.normal(0, 0.3, 4000))
    blend = cal.fit_blend(p_model_bad, p_market, y)
    assert blend['alpha'] >= 0.0
    assert blend.get('mode') == 'market_only'
    # a genuinely useful model keeps a positive alpha and 'full' mode
    p_model_good = cal.from_logit(cal.to_logit(p_true) + rng.normal(0, 0.2, 4000))
    blend_good = cal.fit_blend(p_model_good, p_market, y)
    assert blend_good['alpha'] > 0.0
    assert blend_good.get('mode') == 'full'


# ── ledger: fill-price preference, NOFILL, per-mode yield ────────────

def test_pnl_prefers_fill_price_and_handles_nofill():
    # logged ask 65c but actually filled at 63c → PnL must use 63c
    row = {'Result': 'WIN', 'Price_Cents': 65.0, 'Fill_Price_Cents': 63.0,
           'Stake': 10.0, 'Entry_Mode': 'maker'}
    approx(bet_ledger.compute_pnl(row), round(10 * (1 / 0.63 - 1), 2), 0.011)
    assert bet_ledger.entry_price_cents(row) == 63.0
    assert bet_ledger.compute_pnl({'Result': 'NOFILL', 'Price_Cents': 65.0,
                                   'Stake': 10.0, 'Entry_Mode': 'maker'}) == 0.0
    # taker fee applied exactly once on the raw ask
    win_taker = bet_ledger.compute_pnl({'Result': 'WIN', 'Price_Cents': 65.0,
                                        'Stake': 10.0, 'Entry_Mode': 'taker'})
    cost = 0.65 + strat.kalshi_fee(0.65)
    approx(win_taker, round(10 * (1 / cost - 1), 2), 0.011)


def _ledger_df(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    for c in bet_ledger.COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[bet_ledger.COLUMNS]


def test_settle_summary_splits_modes_and_excludes_nofill():
    df = _ledger_df([
        {'Ticker': 'T1', 'Matchup': 'A vs B', 'Result': 'WIN', 'Price_Cents': 60.0,
         'Stake': 10.0, 'Entry_Mode': 'maker', 'Fill_Status': 'FILLED'},
        {'Ticker': 'T2', 'Matchup': 'C vs D', 'Result': 'LOSS', 'Price_Cents': 60.0,
         'Stake': 10.0, 'Entry_Mode': 'taker', 'Fill_Status': 'FILLED'},
        {'Ticker': 'T3', 'Matchup': 'E vs F', 'Result': 'NOFILL', 'Price_Cents': 60.0,
         'Stake': 10.0, 'Entry_Mode': 'maker', 'Fill_Status': 'NOFILL'},
    ])
    _, summ = bet_ledger.settle_and_summarize(df)
    assert summ['n_settled'] == 2          # NOFILL excluded
    assert summ['n_nofill'] == 1
    assert set(summ['yield_by_mode']) == {'maker', 'taker'}
    assert summ['fill_rate'] == 0.5        # 1 of 2 resolved maker bets filled
    # CLV uses entry vs close: add closes and re-check
    df.loc[0, 'Close_Prob'] = 64.0
    _, summ2 = bet_ledger.settle_and_summarize(df)
    approx(summ2['avg_clv_cents'], 4.0, 1e-6)


def test_scaling_gate_states():
    # Not enough evidence → HOLD
    few = _ledger_df([{'Ticker': f'T{i}', 'Result': 'WIN', 'Price_Cents': 60.0,
                       'Stake': 10.0, 'Close_Prob': 62.0} for i in range(10)])
    status, _ = bet_ledger.scaling_gate(few)
    assert status == 'HOLD'
    # Strong positive CLV on a big sample → SCALE_OK
    import numpy as _np
    rng = _np.random.default_rng(2)
    good = _ledger_df([{'Ticker': f'G{i}', 'Result': 'WIN' if i % 2 else 'LOSS',
                        'Price_Cents': 60.0, 'Stake': 10.0,
                        'Close_Prob': 60.0 + 2.5 + rng.normal(0, 1)} for i in range(80)])
    status, _ = bet_ledger.scaling_gate(good)
    assert status == 'SCALE_OK'
    # Clearly negative CLV → STOP
    bad = _ledger_df([{'Ticker': f'B{i}', 'Result': 'WIN' if i % 2 else 'LOSS',
                       'Price_Cents': 60.0, 'Stake': 10.0,
                       'Close_Prob': 58.0} for i in range(60)])
    status, _ = bet_ledger.scaling_gate(bad)
    assert status == 'STOP'


# ── optimizer validation gate ────────────────────────────────────────

def test_validation_gate_rejects_noise_accepts_signal():
    from optimize_strategy import validation_gate
    rng = np.random.default_rng(3)
    dates = np.arange('2026-01-01', '2026-04-01', dtype='datetime64[D]')[:90]
    # zero-mean noise must fail the gate the vast majority of the time
    fails = 0
    for s in range(40):
        profits = np.random.default_rng(s).normal(0.0, 1.0, 90)
        ok, _ = validation_gate(profits, dates, min_bets=25, n_boot=2000, seed=s)
        fails += (not ok)
    assert fails >= 38  # >= 95%
    # constant positive yield must pass
    ok, gs = validation_gate(np.full(90, 0.03), dates, min_bets=25, n_boot=2000)
    assert ok and gs['ci_lo'] > 0 and gs['slices_pos'] == 3
    # below the bet floor → fail regardless of yield
    ok, _ = validation_gate(np.full(10, 0.5), dates[:10], min_bets=25)
    assert not ok


def test_sim_entry_cost_modes():
    from daily_backtest import sim_entry_cost, SPREAD_PROXY_CENTS
    maker = float(sim_entry_cost(0.65, 0.07, 1, 'maker'))
    taker = float(sim_entry_cost(0.65, 0.07, 1, 'taker'))
    approx(maker, 0.65, 1e-12)                       # fair line, no fee
    fill = 0.65 + (SPREAD_PROXY_CENTS + 1) / 100.0   # spread proxy + slippage
    approx(taker, fill + 0.07 * fill * (1 - fill), 1e-12)
    arr = sim_entry_cost(np.array([0.5, 0.65]), 0.07, 1, 'taker')
    assert arr.shape == (2,)                          # vectorized


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"✅ {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"❌ {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
