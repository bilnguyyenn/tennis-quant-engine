"""Tests for the modules added this session: kalshi_auth fill parsing, the
betslip card exporter, and the divergence forward-tester.

Run:  /opt/miniconda3/bin/python test_new_modules.py
(or:  /opt/miniconda3/bin/python -m pytest test_new_modules.py -q)

No network or clipboard side effects — Kalshi/API calls are monkeypatched with
fixtures, and the divergence log is faked in memory.
"""

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bet_ledger


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


# ── kalshi_auth.get_fills: must parse BOTH old and new Kalshi payloads ──

def test_get_fills_new_dollar_format():
    import kalshi_auth as ka
    saved = ka.is_configured, ka._get
    try:
        ka.is_configured = lambda: True
        ka._get = lambda path, params=None: {'fills': [{
            'side': 'yes', 'yes_price_dollars': '0.6000', 'no_price_dollars': '0.4000',
            'count_fp': '21.06', 'ticker': 'KXWTAMATCH-X', 'created_time': 't1'}]}
        out = ka.get_fills()
        assert len(out) == 1
        approx(out[0]['price_cents'], 60.0)
        approx(out[0]['count'], 21.06)
        assert out[0]['ticker'] == 'KXWTAMATCH-X'
    finally:
        ka.is_configured, ka._get = saved


def test_get_fills_old_integer_format():
    import kalshi_auth as ka
    saved = ka.is_configured, ka._get
    try:
        ka.is_configured = lambda: True
        ka._get = lambda path, params=None: {'fills': [{
            'side': 'yes', 'yes_price': 60, 'no_price': 40, 'count': 5,
            'ticker': 'Y', 'created_time': 't'}]}
        out = ka.get_fills()
        approx(out[0]['price_cents'], 60.0)
        approx(out[0]['count'], 5.0)
    finally:
        ka.is_configured, ka._get = saved


def test_get_fills_no_side_uses_no_price():
    import kalshi_auth as ka
    saved = ka.is_configured, ka._get
    try:
        ka.is_configured = lambda: True
        ka._get = lambda path, params=None: {'fills': [{
            'side': 'no', 'yes_price_dollars': '0.5500', 'no_price_dollars': '0.4500',
            'count_fp': '10', 'ticker': 'Z', 'created_time': 't'}]}
        out = ka.get_fills()
        approx(out[0]['price_cents'], 45.0)        # pays the NO price
        assert out[0]['side'] == 'no'
    finally:
        ka.is_configured, ka._get = saved


# ── betslip_export pure helpers ──

def test_cents_to_american():
    import betslip_export as bs
    assert bs.cents_to_american(60) == '-150'      # favorite: risk 60 to make 40
    assert bs.cents_to_american(40) == '+150'      # underdog
    assert bs.cents_to_american(50) == 'EVEN'
    assert bs.cents_to_american(0) == '—'
    assert bs.cents_to_american(100) == '—'
    assert bs.cents_to_american(None) == '—'


def test_stake_str_dollars_and_units():
    import betslip_export as bs
    assert bs._stake_str(100, None) == '$100'
    assert bs._stake_str(75, 50) == '1.5u'         # the bug we fixed (was "1.50uu")
    assert bs._stake_str(50, 50) == '1u'
    assert bs._stake_str(125, 50) == '2.5u'
    assert bs._stake_str(None, None) == '—'


def _fixture_ledger():
    rows = [
        {'Timestamp': '2026-06-12 07:22', 'Ticker': 'A', 'Matchup': 'X vs Y', 'Pick': 'X',
         'Price_Cents': 60.0, 'Stake': 50.0, 'Result': 'WIN', 'PnL': 30.0, 'Fill_Price_Cents': 60.0},
        {'Timestamp': '2026-06-12 08:00', 'Ticker': 'B', 'Matchup': 'P vs Q', 'Pick': 'Q',
         'Price_Cents': 55.0, 'Stake': 50.0, 'Result': 'LOSS', 'PnL': -50.0, 'Fill_Price_Cents': 55.0},
        {'Timestamp': '2026-06-13 00:40', 'Ticker': 'C', 'Matchup': 'M vs N', 'Pick': 'M',
         'Price_Cents': 69.0, 'Stake': 50.0, 'Result': 'PENDING', 'PnL': None, 'Fill_Price_Cents': 69.0},
    ]
    df = pd.DataFrame(rows)
    for c in bet_ledger.COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[bet_ledger.COLUMNS]


def test_summarize_pnl_and_winrate():
    import betslip_export as bs
    df = _fixture_ledger()
    s = bs.summarize(df)
    expected_pnl = sum(
        bet_ledger.compute_pnl(row)
        for _, row in df[df['Result'].isin(['WIN', 'LOSS'])].iterrows()
    )
    approx(s['pnl'], expected_pnl)
    assert s['wins'] == 1 and s['losses'] == 1 and s['n'] == 2
    approx(s['win_rate'], 50.0)
    approx(s['staked'], 100.0)
    approx(s['roi'], expected_pnl)
    assert s['pending'] == 1


def test_render_smoke():
    import betslip_export as bs
    df = _fixture_ledger()
    img = bs.render(df, bs.summarize(df), SimpleNamespace(title='Test', unit=None))
    assert img.size[0] >= 1040 and img.size[1] > 200
    buf = io.BytesIO(); img.save(buf, format='PNG')
    assert len(buf.getvalue()) > 1000              # produced a real PNG


# ── divergence_tracker ──

def test_tour_routing():
    import divergence_tracker as dt
    assert dt._tour('KXATPMATCH-26JUN12X') == 'ATP'
    assert dt._tour('KXWTAMATCH-26JUN12X') == 'WTA'
    assert dt._tour('KXITFWMATCH-26JUN12X') == 'ITF-W'
    assert dt._tour('KXITFMATCH-26JUN12X') == 'ITF-M'


def test_pfinal_alpha_zero_is_market():
    import divergence_tracker as dt
    # market_only blend with beta=1, intercept=0 → identity on the sharp prob
    blends = {'ATP': {'alpha': 0.0, 'beta': 1.0, 'intercept': 0.0, 'mode': 'market_only'}}
    approx(dt._pfinal(0.65, 'ATP', blends), 0.65, 1e-9)
    # no blend available → fall back to the raw sharp prob
    approx(dt._pfinal(0.65, 'ATP', {}), 0.65, 1e-12)


def test_report_smoke_on_fixture():
    import divergence_tracker as dt
    saved = dt._load_log
    try:
        # two settled paper bets: one won, one lost
        dt._load_log = lambda: pd.DataFrame([
            {'logged_at': '2026-06-12T10:00:00', 'ticker': 'A', 'tour': 'WTA',
             'pick_side': 'YES', 'qualifies': True, 'cost_taker': 0.60, 'cost_maker': 0.58,
             'net_maker_c': 3.0, 'result': 'yes'},
            {'logged_at': '2026-06-12T11:00:00', 'ticker': 'B', 'tour': 'ATP',
             'pick_side': 'NO', 'qualifies': False, 'cost_taker': 0.50, 'cost_maker': 0.48,
             'net_maker_c': -1.0, 'result': 'yes'},
        ])
        dt.report()                                # must run without raising
    finally:
        dt._load_log = saved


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
