"""Bet ledger: logs every bet you actually place and tracks realized P/L + CLV.

CLV (Closing Line Value) — the price you got vs the sharp closing price — is
the strongest known leading indicator of long-run profitability. Positive
average CLV with negative short-term P/L means keep going; negative CLV with
positive P/L means you've been lucky.

CSV columns (bets_ledger.csv):
  Timestamp, Ticker, Matchup, Pick, Model_Prob, Market_Prob, Price_Cents,
  Stake, Entry_Mode, Sharp_Prob, Close_Prob, Result (PENDING/WIN/LOSS/VOID/NOFILL),
  PnL, Limit_Price_Cents, Fill_Price_Cents, Fill_Status, Net_Edge_At_Entry,
  Kalshi_Ask_Cents, Platform

Price_Cents MUST be the raw exchange ask (no Kalshi UI fee, never a de-vigged
probability) — compute_pnl adds the taker fee itself, and CLV compares this
entry price to the close. Fill_Price_Cents (actual fill) supersedes it for
money math when present.

Platform is 'kalshi' (default) or 'polymarket'. Polymarket charges a taker fee
on sports markets (rate*p*(1-p), sports rate 0.03 — same shape as Kalshi's but
lower; makers pay nothing), so compute_pnl applies it for polymarket takers, and
auto_settle resolves them against the Polymarket Gamma API (Ticker holds the
condition id) instead of Kalshi. Rows written before this column existed are
treated as 'kalshi'.
"""

import os
import re
import time
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd
import requests

from strategy import load_strategy_config, kalshi_fee

KALSHI_API_BASE = "https://external-api.kalshi.com/trade-api/v2"

# Polymarket US fee rates (fee/rebate = rate*p*(1-p)). Single-sourced from
# polymarket_us_client so the tab-4 comparison and ledger P/L can never drift;
# fall back to the known values if that module can't be imported.
try:
    from polymarket_us_client import POLY_FEE_RATE, POLY_MAKER_REBATE_RATE
except Exception:
    POLY_FEE_RATE = 0.05          # taker fee rate (theta)
    POLY_MAKER_REBATE_RATE = 0.0125  # maker rebate rate (received → lowers cost)

LEDGER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bets_ledger.csv')

COLUMNS = ['Timestamp', 'Ticker', 'Matchup', 'Pick', 'Model_Prob', 'Market_Prob',
           'Price_Cents', 'Stake', 'Entry_Mode', 'Sharp_Prob', 'Close_Prob', 'Result', 'PnL',
           'Limit_Price_Cents', 'Fill_Price_Cents', 'Fill_Status', 'Net_Edge_At_Entry',
           'Kalshi_Ask_Cents', 'Platform']


def load_ledger():
    if os.path.exists(LEDGER_PATH):
        df = pd.read_csv(LEDGER_PATH)
        for c in COLUMNS:
            if c not in df.columns:
                df[c] = None
        # Rows logged before multi-venue support are all Kalshi.
        df['Platform'] = df['Platform'].fillna('kalshi').replace('', 'kalshi')
        return df[COLUMNS]
    return pd.DataFrame(columns=COLUMNS)


def _row_platform(row):
    """'polymarket' or 'kalshi' (default) for a ledger row."""
    p = str(row.get('Platform') or '').strip().lower()
    return 'polymarket' if p in ('polymarket', 'poly') else 'kalshi'


def save_ledger(df):
    df[COLUMNS].to_csv(LEDGER_PATH, index=False)


def log_bet(ticker, matchup, pick, model_prob_pct, market_prob, price_cents, stake,
            sharp_prob=None, entry_mode=None, limit_price_cents=None, fill_status=None,
            net_edge=None, platform='kalshi'):
    """Append a bet. Duplicate tickers with PENDING status are updated, not duplicated.

    price_cents must be the RAW exchange ask (no UI fee, not a de-vigged prob).
    Maker bets default to Fill_Status UNFILLED until confirmed via confirm_fill().
    platform is 'kalshi' (default) or 'polymarket'; for Polymarket, `ticker` is
    the market condition id and there is no trading fee.
    """
    cfg = load_strategy_config()
    df = load_ledger()
    mode = entry_mode or cfg.get('entry_mode', 'taker')
    if fill_status is None:
        fill_status = 'UNFILLED' if mode == 'maker' else 'FILLED'
    row = {
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'Ticker': ticker,
        'Matchup': matchup,
        'Pick': pick,
        'Model_Prob': round(float(model_prob_pct), 1),
        'Market_Prob': round(float(market_prob) * 100, 1),
        'Price_Cents': round(float(price_cents), 1),
        'Stake': round(float(stake), 2),
        'Entry_Mode': mode,
        'Sharp_Prob': round(float(sharp_prob) * 100, 1) if sharp_prob is not None else None,
        'Close_Prob': None,
        'Result': 'PENDING',
        'PnL': None,
        'Limit_Price_Cents': round(float(limit_price_cents), 1) if limit_price_cents is not None else None,
        'Fill_Price_Cents': None,
        'Fill_Status': fill_status,
        'Net_Edge_At_Entry': round(float(net_edge), 4) if net_edge is not None else None,
        'Kalshi_Ask_Cents': round(float(price_cents), 1),
        'Platform': 'polymarket' if str(platform).lower() in ('polymarket', 'poly') else 'kalshi',
    }
    pending_same = (df['Ticker'] == ticker) & (df['Result'] == 'PENDING')
    if pending_same.any():
        idx = df.index[pending_same][0]
        for k, v in row.items():
            df.loc[idx, k] = v
    elif df.empty:
        df = pd.DataFrame([row], columns=COLUMNS)
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_ledger(df)
    return df


def entry_price_cents(row):
    """Best-known entry price: actual fill if recorded, else the logged raw ask."""
    for col in ('Fill_Price_Cents', 'Price_Cents'):
        try:
            v = float(row.get(col))
            if v == v and v > 0:  # not NaN
                return v
        except (TypeError, ValueError):
            continue
    return None


def compute_pnl(row):
    """Realized P/L for a settled row given its entry price/mode and stake.

    Price_Cents/Fill_Price_Cents are raw exchange prices — the taker fee is
    added here exactly once.
    """
    if row['Result'] == 'NOFILL':
        return 0.0   # order never filled → no position
    price_c = entry_price_cents(row)
    try:
        stake = float(row['Stake'])
    except (TypeError, ValueError):
        return None
    if price_c is None:
        return 0.0 if row['Result'] == 'VOID' else None
    price = price_c / 100.0
    # Taker pays rate*p*(1-p); maker rests at its limit. On Kalshi a maker pays
    # no fee; on Polymarket US a maker earns a REBATE (rate*p*(1-p)) that lowers
    # effective entry cost. Kalshi taker rate (0.07) > Polymarket US taker (0.05).
    is_maker = row.get('Entry_Mode') == 'maker'
    if _row_platform(row) == 'polymarket':
        if is_maker:
            cost = price - kalshi_fee(price, fee_rate=POLY_MAKER_REBATE_RATE)   # rebate
        else:
            cost = price + kalshi_fee(price, fee_rate=POLY_FEE_RATE)
    elif is_maker:
        cost = price                                                            # Kalshi maker: no fee
    else:
        cost = price + kalshi_fee(price)
    if cost <= 0 or cost >= 1:
        return 0.0 if row['Result'] == 'VOID' else None
    # shares = stake / all-in cost; each share pays $1 on a win, $0 on a loss, and
    # $0.50 on a void/walkover (both Kalshi and Polymarket settle voids at 50¢/share,
    # NOT a stake refund — so a sub-50¢ entry profits and an over-50¢ entry loses).
    if row['Result'] == 'WIN':
        return round(stake * (1.0 / cost - 1.0), 2)
    if row['Result'] == 'LOSS':
        return round(-stake, 2)
    if row['Result'] == 'VOID':
        return round(stake * (0.5 / cost - 1.0), 2)
    return None


def confirm_fill(ticker, fill_price_cents=None, filled=True):
    """Mark the most recent bet on `ticker` as FILLED (at fill_price_cents if
    given) or NOFILL. Returns the updated DataFrame, or None if no row found."""
    df = load_ledger()
    match = df.index[df['Ticker'] == ticker]
    if len(match) == 0:
        return None
    idx = match[-1]
    if filled:
        df.loc[idx, 'Fill_Status'] = 'FILLED'
        if fill_price_cents is not None:
            df.loc[idx, 'Fill_Price_Cents'] = round(float(fill_price_cents), 1)
    else:
        df.loc[idx, 'Fill_Status'] = 'NOFILL'
        if df.loc[idx, 'Result'] in ('PENDING',):
            df.loc[idx, 'Result'] = 'NOFILL'
            df.loc[idx, 'PnL'] = 0.0
    if df.loc[idx, 'Result'] in ('WIN', 'LOSS', 'VOID'):
        df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])
    save_ledger(df)
    return df


# ──────────────────────────────────────────────────────────────────────
# AUTO-SETTLEMENT VIA KALSHI PUBLIC API
# ──────────────────────────────────────────────────────────────────────

def _norm_name(name):
    n = ''.join(c for c in unicodedata.normalize('NFD', str(name)) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', n.lower()).strip()


def _same_player(pick, candidate):
    """Fuzzy name equality robust to 'C. Alcaraz' vs 'Carlos Alcaraz' style feeds."""
    a, b = _norm_name(pick), _norm_name(candidate)
    if not a or not b:
        return False
    if a == b:
        return True
    if a.split()[-1] == b.split()[-1]:  # same last name is decisive in a 2-player market
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.85


def fetch_market(ticker, timeout=10, retries=2):
    """Fetch one market from Kalshi's public API; returns dict or None."""
    for attempt in range(retries + 1):
        try:
            r = requests.get(f"{KALSHI_API_BASE}/markets/{ticker}", timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json().get('market', {})
        except requests.RequestException:
            if attempt == retries:
                return None
            time.sleep(1)
    return None


def _yes_side_player(market):
    """The player the market's YES contract pays on. Note: Kalshi V2 match
    markets are 'Will X win?' — no_sub_title does NOT name the opponent, so
    only the YES side is identifiable from the payload."""
    yes_p = (market.get('yes_sub_title') or market.get('yes_title') or '').strip()
    if not yes_p:
        m = re.match(r'Will (.+?) win', market.get('title', ''), re.IGNORECASE)
        if m:
            yes_p = m.group(1).strip()
    return yes_p


def _settle_poly_row(df, idx):
    """Settle one PENDING Polymarket row against the Polymarket US API (Ticker =
    market slug). Mutates df in place; returns a report line, or None if nothing
    to report."""
    import polymarket_us_client as pm
    row = df.loc[idx]
    cid = str(row['Ticker']).strip()
    res = pm.fetch_market_result(cid)
    if res is None:
        return f"❓ {row['Matchup']}: Polymarket market not found (condition {cid[:10]}…) — left pending."
    if not res['resolved']:
        return f"⏳ {row['Matchup']}: Polymarket market not resolved yet."

    outs, prices = res['outcomes'], res['prices']
    pick = str(row['Pick']).strip()
    if pick.lower() == 'nan':
        pick = ''
    # Which outcome is the pick, and which one won (price ≈ 1)?
    pick_i = next((i for i, o in enumerate(outs) if pick and _same_player(pick, o)), None)
    win_i = next((i for i, p in enumerate(prices) if p is not None and p >= 0.99), None)

    if win_i is None:
        df.loc[idx, 'Result'] = 'VOID'
        df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])   # void settles at 50¢/share
        return (f"⚪ {row['Matchup']}: Polymarket void/tie (50¢/share) "
                f"→ {df.loc[idx, 'PnL']:+.2f}.")
    if pick_i is None:
        return (f"❓ {row['Matchup']}: Polymarket resolved but pick '{pick or '—'}' couldn't be "
                f"matched to outcomes {outs} — set Result manually.")

    # CLV: last traded price for the pick side (outcomes[0]'s price is last_price)
    last = res.get('last_price')
    if last is not None and pd.isna(row.get('Close_Prob')):
        df.loc[idx, 'Close_Prob'] = round((last if pick_i == 0 else 1.0 - last) * 100, 1)

    won = (pick_i == win_i)
    df.loc[idx, 'Result'] = 'WIN' if won else 'LOSS'
    df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])
    return (f"{'✅' if won else '❌'} {row['Matchup']}: pick {pick} → "
            f"{'WIN' if won else 'LOSS'} ({df.loc[idx, 'PnL']:+.2f}) [Polymarket]")


def auto_settle(max_lookups=50, pause_s=0.35):
    """Settle PENDING ledger rows against Kalshi market results.

    For each pending row: fetch the market by ticker; if it has a result
    ('yes'/'no'), figure out which player won and mark the row WIN/LOSS by
    fuzzy-matching against the logged Pick. Also fills Close_Prob from the
    market's last traded price (pick-side) so CLV tracks automatically.

    Returns (updated_df, report: list[str]).
    """
    df = load_ledger()
    report = []
    pending_idx = df.index[df['Result'] == 'PENDING'].tolist()
    if not pending_idx:
        return df, ["No pending bets to settle."]

    looked_up = 0
    for idx in pending_idx:
        if looked_up >= max_lookups:
            report.append(f"⏸️ Stopped after {max_lookups} lookups (rate-limit safety); run again for the rest.")
            break
        row = df.loc[idx]
        ticker = str(row['Ticker']).strip()
        if not ticker or ticker.lower() == 'nan':
            continue

        # Polymarket rows settle against the Gamma API, not Kalshi.
        if _row_platform(row) == 'polymarket':
            try:
                msg = _settle_poly_row(df, idx)
            except Exception as e:  # noqa: BLE001 - one bad row shouldn't abort the sweep
                msg = f"❓ {row['Matchup']}: Polymarket settle error — {e}"
            if msg:
                report.append(msg)
            looked_up += 1
            time.sleep(pause_s)
            continue

        market = fetch_market(ticker)
        looked_up += 1
        time.sleep(pause_s)

        if market is None:
            report.append(f"❓ {ticker}: market not found on Kalshi (renamed or too old) — left pending.")
            continue

        result = (market.get('result') or '').lower()
        status = (market.get('status') or '').lower()

        if result not in ('yes', 'no'):
            if status in ('settled', 'finalized'):
                df.loc[idx, 'Result'] = 'VOID'
                df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])   # void settles at 50¢/share
                report.append(f"⚪ {ticker}: walkover/void (50¢/share) → {df.loc[idx, 'PnL']:+.2f}.")
            else:
                report.append(f"⏳ {ticker}: not settled yet (status: {status or 'unknown'}).")
            continue

        yes_p = _yes_side_player(market)
        pick = str(row['Pick']).strip()
        if pick.lower() == 'nan':
            pick = ''

        # Is the logged pick the YES side of this ticker? The market payload
        # only names the YES player; the opponent comes from the Matchup column
        # (whose first name is always the YES side — see app.py P1_Name).
        names = [s.strip() for s in str(row['Matchup']).split(' vs ')]
        pick_is_yes = None
        if pick and yes_p and _same_player(pick, yes_p):
            pick_is_yes = True
        elif pick and len(names) == 2 and any(_same_player(pick, n) for n in names):
            pick_is_yes = False

        # CLV: last traded YES price, flipped if the pick is the NO side
        last_price = market.get('last_price')
        if last_price and pd.isna(row.get('Close_Prob')) and pick_is_yes is not None:
            df.loc[idx, 'Close_Prob'] = float(last_price) if pick_is_yes else 100.0 - float(last_price)

        if pick_is_yes is None:
            who = yes_p or 'YES side'
            outcome = f"{who} {'won' if result == 'yes' else 'lost'}"
            report.append(f"❓ {ticker}: settled ({outcome}) but pick '{pick or '—'}' couldn't be "
                          f"matched to either player — set Result manually.")
            continue

        won = (result == 'yes') == pick_is_yes
        # Maker bets whose fill was never confirmed can't be settled to WIN/LOSS —
        # the user must confirm fill (or mark no-fill) in the ledger first.
        if str(row.get('Fill_Status')) == 'UNFILLED':
            report.append(f"⚠️ {row['Matchup']}: market settled ({pick} would "
                          f"{'WIN' if won else 'LOSE'}) but your maker order's fill was never "
                          f"confirmed — confirm fill or mark no-fill in the ledger tab.")
            continue
        df.loc[idx, 'Result'] = 'WIN' if won else 'LOSS'
        df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])
        report.append(f"{'✅' if won else '❌'} {row['Matchup']}: pick {pick} → "
                      f"{'WIN' if won else 'LOSS'} ({df.loc[idx, 'PnL']:+.2f})")

    save_ledger(df)
    return df, report


def settle_and_summarize(df):
    """Fill PnL for settled rows; return (df, summary dict)."""
    df = df.copy()
    for idx, row in df.iterrows():
        if row['Result'] in ('WIN', 'LOSS', 'VOID'):
            df.loc[idx, 'PnL'] = compute_pnl(row)

    settled = df[df['Result'].isin(['WIN', 'LOSS'])]            # win/loss record basis
    graded = df[df['Result'].isin(['WIN', 'LOSS', 'VOID'])]     # money basis (voids settle at 50¢)
    pnl = pd.to_numeric(graded['PnL'], errors='coerce').sum()
    staked = pd.to_numeric(graded['Stake'], errors='coerce').sum()

    # CLV: best-known entry price (fill > logged ask) vs closing prob or sharp prob
    ref = pd.to_numeric(df['Close_Prob'], errors='coerce').fillna(
        pd.to_numeric(df['Sharp_Prob'], errors='coerce'))
    entry = pd.to_numeric(df['Fill_Price_Cents'], errors='coerce').fillna(
        pd.to_numeric(df['Price_Cents'], errors='coerce'))
    clv = (ref - entry).dropna()

    # Maker fill diagnostics: fill rate and realized savings vs the ask
    maker = df[df['Entry_Mode'] == 'maker']
    maker_resolved = maker[maker['Fill_Status'].isin(['FILLED', 'PARTIAL', 'NOFILL'])]
    n_maker_filled = int(maker_resolved['Fill_Status'].isin(['FILLED', 'PARTIAL']).sum())
    fill_rate = (n_maker_filled / len(maker_resolved)) if len(maker_resolved) else None
    fills = pd.to_numeric(df['Fill_Price_Cents'], errors='coerce')
    asks = pd.to_numeric(df['Kalshi_Ask_Cents'], errors='coerce').fillna(
        pd.to_numeric(df['Price_Cents'], errors='coerce'))
    fill_vs_ask = (fills - asks).dropna()

    yield_by_mode = {}
    for mode, grp in graded.groupby(graded['Entry_Mode'].fillna('taker')):
        g_pnl = pd.to_numeric(grp['PnL'], errors='coerce').sum()
        g_staked = pd.to_numeric(grp['Stake'], errors='coerce').sum()
        yield_by_mode[mode] = {
            'n': len(grp),
            'pnl': round(float(g_pnl), 2),
            'yield_pct': round(float(g_pnl / g_staked * 100), 2) if g_staked else 0.0,
        }

    # Per-venue split (kalshi vs polymarket) — same P/L + yield breakdown.
    plat = df['Platform'].map(lambda p: 'polymarket' if str(p).lower() in ('polymarket', 'poly') else 'kalshi')
    yield_by_platform = {}
    for venue, grp in graded.groupby(plat.reindex(graded.index)):
        g_pnl = pd.to_numeric(grp['PnL'], errors='coerce').sum()
        g_staked = pd.to_numeric(grp['Stake'], errors='coerce').sum()
        yield_by_platform[venue] = {
            'n': len(grp),
            'pnl': round(float(g_pnl), 2),
            'yield_pct': round(float(g_pnl / g_staked * 100), 2) if g_staked else 0.0,
        }
    n_platforms = int(plat.nunique())

    return df, {
        'n_total': len(df),
        'n_pending': int((df['Result'] == 'PENDING').sum()),
        'n_settled': len(settled),
        'n_nofill': int((df['Result'] == 'NOFILL').sum()),
        'wins': int((settled['Result'] == 'WIN').sum()),
        'pnl': round(float(pnl), 2) if len(graded) else 0.0,
        'yield_pct': round(float(pnl / staked * 100), 2) if staked else 0.0,
        'avg_clv_cents': round(float(clv.mean()), 2) if len(clv) else None,
        'n_clv': len(clv),
        'fill_rate': round(float(fill_rate), 3) if fill_rate is not None else None,
        'avg_fill_vs_ask_cents': round(float(fill_vs_ask.mean()), 2) if len(fill_vs_ask) else None,
        'yield_by_mode': yield_by_mode,
        'yield_by_platform': yield_by_platform,
        'n_platforms': n_platforms,
    }


def import_fills():
    """Pull real fills from the authenticated Kalshi API into the ledger.

    Matches fills to rows by ticker (PENDING or unconfirmed first), sets
    Fill_Price_Cents (volume-weighted) + Fill_Status=FILLED, and reports the
    measured slippage vs the ask logged at bet time. Returns (df, report).
    """
    import kalshi_auth
    df = load_ledger()
    if not kalshi_auth.is_configured():
        return df, ["🔑 Kalshi API not configured — set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH."]

    fills = kalshi_auth.get_fills()
    if not fills:
        return df, ["No fills returned from Kalshi (or fetch failed)."]

    by_ticker = {}
    for f in fills:
        by_ticker.setdefault(f['ticker'], []).append(f)

    if 'Fill_Status' in df.columns:
        df['Fill_Status'] = df['Fill_Status'].astype('object')
    report, slippages = [], []
    already_synced = 0
    for idx, row in df.iterrows():
        ticker = str(row['Ticker']).strip()
        if ticker not in by_ticker:
            continue
        already = str(row.get('Fill_Status'))
        if already == 'FILLED' and pd.notna(row.get('Fill_Price_Cents')):
            already_synced += 1
            continue
        fl = by_ticker[ticker]
        total_ct = sum(f['count'] for f in fl) or 1
        vwap = sum(f['price_cents'] * f['count'] for f in fl) / total_ct
        df.loc[idx, 'Fill_Price_Cents'] = round(vwap, 1)
        df.loc[idx, 'Fill_Status'] = 'FILLED'
        if df.loc[idx, 'Result'] in ('WIN', 'LOSS', 'VOID'):
            df.loc[idx, 'PnL'] = compute_pnl(df.loc[idx])
        ask = pd.to_numeric(row.get('Kalshi_Ask_Cents'), errors='coerce')
        if pd.isna(ask):
            ask = pd.to_numeric(row.get('Price_Cents'), errors='coerce')
        if pd.notna(ask):
            slippages.append(vwap - ask)
            report.append(f"✅ {row['Matchup']}: filled @ {vwap:.1f}¢ (logged ask {ask:.1f}¢, slip {vwap-ask:+.1f}¢)")
        else:
            report.append(f"✅ {row['Matchup']}: filled @ {vwap:.1f}¢ (no ask logged — slippage not measured)")

    if slippages:
        med = sorted(slippages)[len(slippages) // 2]
        report.append(f"📏 Measured slippage on {len(slippages)} fills: median {med:+.1f}¢ "
                      f"(compare to slippage_cents in strategy_config.json and "
                      f"SPREAD_PROXY_CENTS in daily_backtest.py).")
    if not report:
        if already_synced:
            report = [f"✅ Up to date — all {already_synced} matched ledger row(s) already have real fill prices."]
        else:
            report = ["No ledger rows matched any Kalshi fills (tickers in the ledger don't appear "
                      "in your recent Kalshi fills)."]
    save_ledger(df)
    return df, report


def scaling_gate(df=None, n_boot=5000, seed=42):
    """ROADMAP Phase-3 evidence gate: should stakes scale beyond ~1.5% flat?

    Returns (status, reason):
      SCALE_OK — >= 50 settled bets, >= 30 CLV samples, and the bootstrap 95%
                 CI lower bound of avg CLV >= +1¢. The edge is real; 2-3%
                 stakes are justified.
      STOP     — avg CLV <= -1¢ on >= 30 samples: you're buying stale prices.
      HOLD     — anything else (not enough evidence or CLV ≈ 0).
    """
    df = load_ledger() if df is None else df
    settled = df[df['Result'].isin(['WIN', 'LOSS'])]
    ref = pd.to_numeric(df['Close_Prob'], errors='coerce').fillna(
        pd.to_numeric(df['Sharp_Prob'], errors='coerce'))
    entry = pd.to_numeric(df['Fill_Price_Cents'], errors='coerce').fillna(
        pd.to_numeric(df['Price_Cents'], errors='coerce'))
    clv = (ref - entry).dropna().values
    n_settled, n_clv = len(settled), len(clv)

    if n_clv >= 30 and clv.mean() <= -1.0:
        return 'STOP', (f"avg CLV {clv.mean():+.1f}¢ on {n_clv} bets — you are consistently buying "
                        f"WORSE than closing prices. Stop and investigate bet timing before risking more.")
    if n_settled < 50 or n_clv < 30:
        return 'HOLD', (f"not enough evidence yet ({n_settled} settled, {n_clv} CLV samples; "
                        f"need 50 settled + 30 CLV). Stay at ~1.5% flat stakes.")

    import numpy as np
    rng = np.random.default_rng(seed)
    boot = rng.choice(clv, size=(n_boot, n_clv), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    if ci_lo >= 1.0:
        return 'SCALE_OK', (f"avg CLV {clv.mean():+.1f}¢ (95% CI [{ci_lo:+.1f}¢, {ci_hi:+.1f}¢], "
                            f"n={n_clv}) — the edge is real; scaling to 2-3% stakes is justified.")
    return 'HOLD', (f"avg CLV {clv.mean():+.1f}¢ (95% CI [{ci_lo:+.1f}¢, {ci_hi:+.1f}¢], n={n_clv}) "
                    f"— not yet distinguishable from zero. Hold at ~1.5% flat stakes.")


def check_steam():
    """Compare current sharp lines against entry prices for PENDING bets.

    Sharp line moved toward your pick = confirmation (you beat the move);
    moved away = the market disagrees — consider skipping similar spots.
    One API snapshot covers all pending bets. Returns list of report lines.
    """
    import live_odds
    if not live_odds.is_enabled():
        return ["📡 Sharp feed disabled — set odds_api_key in strategy_config.json."]

    df = load_ledger()
    pending = df[df['Result'] == 'PENDING']
    if pending.empty:
        return ["No pending bets to check."]

    live_odds.fetch_sharp_events(force=True)  # one snapshot for all lookups
    report = []
    for _, row in pending.iterrows():
        names = [s.strip() for s in str(row['Matchup']).split(' vs ')]
        pick = str(row['Pick']).strip()
        if len(names) != 2 or not pick or pick.lower() == 'nan':
            continue
        opponent = names[1] if _same_player(pick, names[0]) else names[0]
        sharp_now, book = live_odds.lookup_sharp_prob(pick, opponent)
        if sharp_now is None:
            report.append(f"⚪ {row['Matchup']}: no live sharp line found.")
            continue
        try:
            entry = float(row['Price_Cents'])
        except (TypeError, ValueError):
            continue
        move = sharp_now * 100 - entry
        if move >= 1.0:
            report.append(f"🟢 {row['Matchup']}: sharps now {sharp_now*100:.0f}¢ vs your {entry:.0f}¢ "
                          f"({move:+.1f}¢) — line moved TOWARD your pick ({book}). Positive expected CLV.")
        elif move <= -2.0:
            report.append(f"🔴 {row['Matchup']}: sharps now {sharp_now*100:.0f}¢ vs your {entry:.0f}¢ "
                          f"({move:+.1f}¢) — market moved AGAINST your pick ({book}).")
        else:
            report.append(f"⚪ {row['Matchup']}: sharp line {sharp_now*100:.0f}¢ ≈ your entry ({move:+.1f}¢).")
    return report or ["No pending bets could be matched to live sharp lines."]


if __name__ == "__main__":
    print("🔄 Auto-settling pending bets via Kalshi API...")
    df, report = auto_settle()
    for line in report:
        print("  " + line.replace('**', ''))
    df, summ = settle_and_summarize(df)
    save_ledger(df)
    print(f"\n📒 Ledger: {summ['n_settled']} settled ({summ['wins']} wins) | "
          f"{summ['n_pending']} pending | P/L ${summ['pnl']:+.2f} ({summ['yield_pct']:+.1f}%)"
          + (f" | avg CLV {summ['avg_clv_cents']:+.1f}¢" if summ['avg_clv_cents'] is not None else ""))
