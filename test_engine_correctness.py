"""Correctness invariants for the backtest + optimizer money path.

These lock the guarantees that the optimizer (which WRITES strategy_config.json)
and the backtest (which REPORTS yields) agree with each other and with the live
money math. A break here means every threshold and yield the engine produces is
suspect, so run after any change to daily_backtest.py, optimize_strategy.py, or
strategy.py.

Run:  /opt/miniconda3/bin/python test_engine_correctness.py
(or:  /opt/miniconda3/bin/python -m pytest test_engine_correctness.py -q)

Loads the real out-of-sample frame once (models + historical_data.csv), so the
first test is slow (~10-20s); the frame is cached for the rest.
"""

from pathlib import Path

import numpy as np
import pytest

import strategy as strat
from daily_backtest import (prepare_backtest_frame, sim_entry_cost, pick_side,
                            assert_selectable, SPREAD_PROXY_CENTS)
from optimize_strategy import (_bet_outcomes, validation_gate, OPT_FRACTION,
                               MIN_BETS_VAL)

_FRAME = {}


def _frame():
    if 'df' not in _FRAME:
        required = [
            Path("historical_data.csv"),
            Path("models/atp_model_bundle.pkl"),
            Path("models/wta_model_bundle.pkl"),
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            pytest.skip("integration artifacts are not published: " + ", ".join(missing))
        try:
            import xgboost  # noqa: F401
        except Exception as exc:
            pytest.skip(f"XGBoost runtime unavailable: {exc}")
        df, cut = prepare_backtest_frame(verbose=False)
        _FRAME['df'], _FRAME['cut'] = df, cut
    return _FRAME['df']


def _cfg(**over):
    base = dict(strat.DEFAULTS)
    base.update(over)
    return base


# Several valid configs (min_confidence > 50 so selection picks one side/match).
_CONFIGS = [
    _cfg(min_confidence=62.44, min_edge=0.0594, max_edge=0.1691,
         min_market_prob=0.592, max_market_prob=0.829, entry_mode='maker'),
    _cfg(min_confidence=55.0, min_edge=0.0, max_edge=0.25,
         min_market_prob=0.50, max_market_prob=0.95, entry_mode='taker'),
    _cfg(min_confidence=60.0, min_edge=0.01, max_edge=0.20,
         min_market_prob=0.55, max_market_prob=0.90, entry_mode='maker'),
    _cfg(min_confidence=68.0, min_edge=0.02, max_edge=0.15,
         min_market_prob=0.60, max_market_prob=0.85, entry_mode='taker'),
]


def _opt_profits(df, cfg):
    p = df['p_final_a'].values.astype(float)
    v = df['vegas_prob_a'].values.astype(float)
    w = (df['Player_A_Won'].values == 1)
    d = df['Match_Date'].values.astype('datetime64[D]')
    prof, _ = _bet_outcomes(p, v, w, d, cfg, cfg['fee_rate'],
                            cfg.get('slippage_cents', 0), cfg.get('entry_mode', 'taker'),
                            sim_entry_cost)
    return prof


def _count_pickside(df, cfg):
    return sum(1 for _, r in df.iterrows() if pick_side(r, cfg) is not None)


# ── selection parity: the two scripts must select the same bet set ──

def test_selection_parity_across_configs():
    df = _frame()
    for cfg in _CONFIGS:
        n_bt = _count_pickside(df, cfg)
        n_opt = len(_opt_profits(df, cfg))
        assert n_bt == n_opt, (f"selection drift for entry={cfg['entry_mode']} "
                               f"conf={cfg['min_confidence']}: backtest {n_bt} vs optimizer {n_opt}")


def test_no_double_counting_when_conf_above_50():
    df = _frame()
    p = df['p_final_a'].values * 100.0
    for cfg in _CONFIGS:
        both = ((p >= cfg['min_confidence']) & ((100.0 - p) >= cfg['min_confidence'])).sum()
        assert both == 0, f"{both} matches clear confidence on BOTH sides at conf={cfg['min_confidence']}"


def test_assert_selectable_guard():
    assert_selectable({'min_confidence': 50.01})          # ok
    for bad in (50.0, 49.9, 0):
        try:
            assert_selectable({'min_confidence': bad})
            assert False, f"min_confidence={bad} should raise"
        except ValueError:
            pass


# ── cost parity: backtest cost == live money-math cost (modulo spread proxy) ──

def test_cost_parity_with_effective_cost():
    for v in [0.10, 0.30, 0.50, 0.62, 0.80, 0.95, 0.99]:
        # maker: identical (both = min(v, 0.99), no fee/slippage)
        sim_m = float(sim_entry_cost(v, 0.07, 1, 'maker'))
        eff_m = strat.effective_cost(v, 0.07, 1, 'maker')
        assert abs(sim_m - eff_m) < 1e-12, f"maker cost drift at v={v}: {sim_m} vs {eff_m}"
        # taker: sim adds the spread proxy to estimate the ask from a fair prob,
        # so it must equal effective_cost fed the proxy ask (v + spread).
        sim_t = float(sim_entry_cost(v, 0.07, 1, 'taker'))
        eff_t = strat.effective_cost(min(v + SPREAD_PROXY_CENTS / 100.0, 0.99), 0.07, 1, 'taker')
        assert abs(sim_t - eff_t) < 1e-12, f"taker cost drift at v={v}: {sim_t} vs {eff_t}"


# ── validation gate logic ──

def _dates(n):
    return np.array(['2026-01-01'], dtype='datetime64[D]') + np.arange(n)


def test_validation_gate_below_floor_fails():
    # (ok may be a numpy bool, so assert truthiness rather than `is False`)
    ok, stats = validation_gate(np.full(MIN_BETS_VAL - 1, 0.5), _dates(MIN_BETS_VAL - 1))
    assert not ok and stats['n_bets'] == MIN_BETS_VAL - 1


def test_validation_gate_strong_positive_passes():
    n = max(MIN_BETS_VAL, 40)
    ok, stats = validation_gate(np.full(n, 0.5), _dates(n))
    assert ok and stats['ci_lo'] > 0 and stats['slices_pos'] == 3


def test_validation_gate_zero_mean_fails():
    n = max(MIN_BETS_VAL, 40)
    prof = np.array([1.0, -1.0] * (n // 2))          # mean ~0 → CI spans 0
    ok, stats = validation_gate(prof, _dates(len(prof)))
    assert not ok and stats['ci_lo'] < 0


def test_validation_gate_slice_counting():
    # contiguous thirds: +, -, +  → exactly 2 of 3 slices positive
    prof = np.concatenate([np.full(10, 1.0), np.full(10, -1.0), np.full(10, 1.0)])
    _, stats = validation_gate(prof, _dates(30))
    assert stats['slices_pos'] == 2


# ── 60/40 split integrity ──

def test_split_non_overlapping_and_ordered():
    df = _frame()
    days = np.sort(df['Match_Date'].dt.normalize().unique())
    split = days[int(len(days) * OPT_FRACTION)]
    opt = (df['Match_Date'] < split).values
    val = ~opt
    assert opt.sum() > 0 and val.sum() > 0
    assert (opt & val).sum() == 0                    # disjoint
    assert (opt | val).all()                         # covers every row
    assert df['Match_Date'][opt].max() < df['Match_Date'][val].min()   # val strictly later


# ── determinism: seeded, so repeated runs are bit-identical ──

def test_selection_is_deterministic():
    df = _frame()
    cfg = _CONFIGS[0]
    assert _count_pickside(df, cfg) == _count_pickside(df, cfg)
    assert np.array_equal(_opt_profits(df, cfg), _opt_profits(df, cfg))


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
        except Exception as e:
            failed += 1
            print(f"💥 {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
