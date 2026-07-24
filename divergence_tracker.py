"""Forward-test harness for the Kalshi-vs-sharp divergence strategy.

The model has no after-cost edge against closing lines (blend α=0, see
models/metadata.json), so the live edge — Kalshi's retail price drifting from
the sharp-book line — cannot be backtested: there are no historical Kalshi
order books. This script builds that history going forward:

  python divergence_tracker.py            # scan: snapshot Kalshi vs sharps, print bets
  python divergence_tracker.py settle     # fill in results for finished matches
  python divergence_tracker.py report     # paper-trading yield by divergence bucket

Every scan appends one row per matched market to divergence_log.csv whether or
not it qualifies — sub-threshold rows are the control group that shows where
the edge starts. After a few weeks `report` IS the backtest, on the only data
that can prove this strategy: real Kalshi quotes vs real sharp lines.

Strictly read-only / paper: nothing here places orders.
"""

import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import live_odds
import pinnacle_odds
import itf_fair_value
import strategy as strat
from bet_ledger import fetch_market
from calibration import to_logit, from_logit
from kalshi_client import KalshiApiClient

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'divergence_log.csv')
FLAT_STAKE = 10.0
MAKER_FILL_RATE = 0.70   # keep in sync with daily_backtest.py
# A resting maker buy can realistically improve only a few cents off the ask. In
# thin/wide markets, "rest at bid+1" assumes a fill at a price nobody will sell to
# you (e.g. 2¢ on a bid1/ask8 market), which fabricates huge fake payouts when a
# cheap longshot wins. Cap the improvement so maker yields stay realistic.
MAKER_IMPROVE_CENTS = 3.0

COLUMNS = [
    'logged_at', 'ticker', 'tour', 'p1', 'p2', 'start_time', 'sharp_book',
    'sharp_prob_p1', 'pfinal_p1', 'kalshi_imp_p1',
    'yes_ask_c', 'yes_bid_c', 'no_ask_c', 'no_bid_c',
    'pick_side', 'pick_player', 'pick_fair', 'cost_taker', 'cost_maker',
    'net_taker_c', 'net_maker_c', 'qualifies',
    'result', 'settled_at',
]


def _tour(ticker):
    if ticker.startswith('KXATPMATCH'):
        return 'ATP'
    if ticker.startswith('KXWTAMATCH'):
        return 'WTA'
    if ticker.startswith('KXITFWMATCH'):
        return 'ITF-W'
    return 'ITF-M'


def _load_blends():
    """Per-tour market-only blend params from models/metadata.json, or {}.

    Only usable without the model when α=0 (market_only). If a future retrain
    earns the model real weight (α>0), fall back to the raw sharp prob here —
    the app still applies the full blend.
    """
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'metadata.json')
    blends = {}
    try:
        with open(path) as f:
            meta = json.load(f)
        for tour, v in meta.items():
            b = v.get('blend') or {}
            if b.get('mode') == 'market_only' or float(b.get('alpha', 1)) == 0.0:
                blends[tour] = b
    except (OSError, ValueError):
        pass
    return blends


def _pfinal(sharp_prob, tour, blends):
    """The app's final probability for this market prob (α=0 ⇒ no model needed)."""
    b = blends.get('WTA' if tour in ('WTA', 'ITF-W') else 'ATP')
    if b is None:
        return float(sharp_prob)
    return float(from_logit(b['beta'] * to_logit(np.array([sharp_prob])) + b['intercept'])[0])


def _load_log():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=COLUMNS)


def compute_divergences(cfg=None):
    """Fetch sharp lines (Pinnacle → Odds API) + Kalshi markets, score divergence.

    Returns (rows, bets, unmatched, meta) and does NOT print or log — both the CLI
    scan() and the Streamlit app call this so their logic can't drift.
      rows      : every matched market (dict, ready to log/render)
      bets      : the qualifying subset
      unmatched : 'A vs B  [tour]' strings for markets with no sharp line
      meta      : {pin, odds, odds_on, allow_itf, n_markets, error}
    """
    cfg = cfg or strat.load_strategy_config()
    blends = _load_blends()
    allow_itf = cfg.get('allow_itf', False)
    if allow_itf and not itf_fair_value.is_available():
        allow_itf = False

    pin_events = pinnacle_odds.fetch_sharp_events()
    odds_on = live_odds.is_enabled()
    odds_events = live_odds.fetch_sharp_events() if odds_on else []
    meta = {'pin': len(pin_events), 'odds': len(odds_events), 'odds_on': odds_on,
            'allow_itf': allow_itf, 'n_markets': 0, 'error': None}

    def _sharp(p1, p2):
        prob, book = pinnacle_odds.lookup_sharp_prob(p1, p2)
        if prob is not None:
            return prob, book
        if odds_on:
            return live_odds.lookup_sharp_prob(p1, p2)
        return None, None

    if not pin_events and not odds_events and not allow_itf:
        meta['error'] = f"No sharp source reachable (Pinnacle: {pinnacle_odds.last_error['msg']}) and ITF off."
        return [], [], [], meta

    client = KalshiApiClient()
    ev_resp = client.get_tennis_events(max_pages=50, verbose=False)
    if not ev_resp.success:
        meta['error'] = f"Kalshi fetch failed: {ev_resp.error}"
        return [], [], [], meta
    # 8–92¢ band: skip extreme longshots/heavy favorites where maker fills are
    # unrealistic and the cheap-contract yield mirage lives. The bettable edges
    # are in the middle.
    mk_resp = client.extract_tennis_markets(ev_resp.data, min_price_cents=8, max_price_cents=92, verbose=False)
    markets = mk_resp.data or []
    meta['n_markets'] = len(markets)

    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    fee, slip = cfg['fee_rate'], cfg.get('slippage_cents', 0)
    rows, bets, unmatched = [], [], []

    for m in markets:
        tour = _tour(m.ticker)
        is_itf = tour.startswith('ITF')
        if is_itf:
            if not allow_itf:
                continue                          # only-ATP/WTA mode: don't even log ITF
            # Prefer a real Pinnacle/sharp line when one exists for this ITF event;
            # otherwise fall back to the ITF model fair value.
            sharp_p1, book = _sharp(m.player1.name, m.player2.name)
            if sharp_p1 is not None:
                pfin_p1, source = sharp_p1, book
            else:
                pfin_p1 = itf_fair_value.fair_prob(m.player1.name, m.player2.name, tour)
                source = 'ITF-Elo'
                if pfin_p1 is None:               # no sharp line AND both players unrated
                    unmatched.append(f"{m.player1.name} vs {m.player2.name}  [{tour}, no line/unrated]")
                    continue
        else:
            sharp_p1, source = _sharp(m.player1.name, m.player2.name)
            if sharp_p1 is None:
                unmatched.append(f"{m.player1.name} vs {m.player2.name}  [{tour}]")
                continue
            pfin_p1 = _pfinal(sharp_p1, tour, blends)
        imp_p1, _ = m.get_implied_probabilities()

        # Evaluate both sides; the pick is whichever has more net taker edge.
        sides = []
        for side, fair, imp, ask_c, bid_c, player in [
            ('YES', pfin_p1, imp_p1, m.yes_ask_cents, m.yes_bid_cents, m.player1.name),
            ('NO', 1.0 - pfin_p1, 1.0 - imp_p1, m.no_ask_cents, m.no_bid_cents, m.player2.name),
        ]:
            if not ask_c or ask_c <= 1 or ask_c >= 99:
                continue
            cost_taker = strat.effective_cost(ask_c / 100.0, fee, slip, 'taker')
            # rest just above the bid, but never more than MAKER_IMPROVE_CENTS below
            # the ask (you won't fill a limit far below the ask in a thin market)
            maker_c = max((bid_c or 0) + 1.0, ask_c - MAKER_IMPROVE_CENTS)
            maker_c = max(1.0, min(maker_c, ask_c - 1.0))
            sides.append({
                'side': side, 'fair': fair, 'imp': imp, 'ask_c': ask_c, 'player': player,
                'cost_taker': cost_taker, 'cost_maker': maker_c / 100.0,
                'net_taker_c': (fair - cost_taker) * 100.0,
                'net_maker_c': (fair - maker_c / 100.0) * 100.0,
            })
        if not sides:
            continue
        pick = max(sides, key=lambda s: s['net_taker_c'])

        # Qualification uses this tour's tier thresholds (ITF-M/ITF-W carry their
        # own; ATP/WTA inherit global unless optimize_strategy wrote tier params).
        ok = strat.qualifies(pick['fair'] * 100.0, pick['imp'], cfg,
                             ask_price=pick['ask_c'] / 100.0, tour=tour)

        # Guard against ITF-Elo phantom edges: when the fair value comes from the
        # (thin-data) ITF model rather than a sharp line, and the model DISAGREES
        # WITH KALSHI ON WHO WINS — model says the pick wins (>50%) but Kalshi
        # prices it as the underdog (<50%) — that "edge" is almost always the model
        # being wrong, not Kalshi. Don't call it a qualifying bet.
        flip = (source == 'ITF-Elo'
                and (pick['fair'] - 0.5) * (pick['imp'] - 0.5) < 0
                and abs(pick['fair'] - pick['imp']) > 0.05)
        if flip:
            ok = False

        rows.append({
            'logged_at': now, 'ticker': m.ticker, 'tour': tour,
            'p1': m.player1.name, 'p2': m.player2.name,
            'start_time': m.start_time.isoformat() if m.start_time else '',
            'sharp_book': source, 'sharp_prob_p1': round(pfin_p1, 4),
            'pfinal_p1': round(pfin_p1, 4), 'kalshi_imp_p1': round(imp_p1, 4),
            'yes_ask_c': m.yes_ask_cents, 'yes_bid_c': m.yes_bid_cents,
            'no_ask_c': m.no_ask_cents, 'no_bid_c': m.no_bid_cents,
            'pick_side': pick['side'], 'pick_player': pick['player'],
            'pick_fair': round(pick['fair'], 4), 'pick_ask_c': pick['ask_c'],
            'cost_taker': round(pick['cost_taker'], 4), 'cost_maker': round(pick['cost_maker'], 4),
            'net_taker_c': round(pick['net_taker_c'], 2), 'net_maker_c': round(pick['net_maker_c'], 2),
            'qualifies': ok, 'model_flip': bool(flip), 'result': '', 'settled_at': '',
        })
        if ok:
            bets.append(rows[-1])

    return rows, bets, unmatched, meta


def log_rows(rows):
    """Append divergence rows to divergence_log.csv (the forward-test record)."""
    if not rows:
        return 0
    prev = _load_log()
    log = pd.DataFrame(rows) if prev.empty else pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
    log.to_csv(LOG_PATH, index=False)
    return len(rows)


def scan():
    """CLI: compute divergences, log them, print qualifying bets + diagnostics."""
    rows, bets, unmatched, meta = compute_divergences()
    print(f"📡 Sharp lines: Pinnacle direct {meta['pin']}"
          + (f" + Odds API {meta['odds']} (quota {live_odds.quota['remaining']})" if meta['odds_on'] else "")
          + (" | ITF model fallback ON" if meta['allow_itf'] else " | ITF off (allow_itf=false)"))
    if meta['error']:
        print(f"🛑 {meta['error']}")
        return
    print(f"   {meta['n_markets']} Kalshi markets scanned")
    if unmatched:
        print(f"\n🔍 {len(unmatched)} market(s) had no sharp-line match:")
        for u in unmatched[:15]:
            print(f"     • {u}")
        if len(unmatched) > 15:
            print(f"     … and {len(unmatched) - 15} more")
    if not rows:
        print("🛑 No Kalshi market matched a sharp line.")
        return

    log_rows(rows)
    matched = pd.DataFrame(rows)
    print(f"\n📝 Logged {len(rows)} matched markets → {os.path.basename(LOG_PATH)} "
          f"({int((matched['net_maker_c'] > 0).sum())} with positive maker edge)")

    if bets:
        print(f"\n🎯 {len(bets)} QUALIFYING BET(S) right now (net of all costs):")
        for b in sorted(bets, key=lambda r: -r['net_taker_c']):
            print(f"   {b['tour']:<5} {b['pick_player']:<24} {b['pick_side']:<3} on {b['ticker']}")
            print(f"         sharp fair {b['pick_fair']*100:.1f}¢ vs ask — taker net {b['net_taker_c']:+.1f}¢, "
                  f"or rest a maker limit at {b['cost_maker']*100:.0f}¢ (net {b['net_maker_c']:+.1f}¢, no fee)")
    else:
        print("\n💤 No qualifying bets right now — Kalshi is in line with the sharps.")

    top = matched.sort_values('net_maker_c', ascending=False).head(5)
    print("\n📊 Closest to the line (top 5 by maker net edge):")
    for _, r in top.iterrows():
        print(f"   {r['net_maker_c']:+5.1f}¢ maker | {r['net_taker_c']:+5.1f}¢ taker | "
              f"{r['tour']:<5} {r['pick_player']} ({r['pick_side']}) — {r['ticker']}")


def settle(max_lookups=80, pause_s=0.3):
    log = _load_log()
    if log.empty:
        print("No log yet — run a scan first.")
        return
    open_tickers = log.loc[log['result'].isna() | (log['result'] == ''), 'ticker'].unique()
    if len(open_tickers) == 0:
        print("✅ All logged markets already settled.")
        return
    print(f"🔎 Checking {min(len(open_tickers), max_lookups)} of {len(open_tickers)} open markets...")
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    n_done = 0
    for ticker in open_tickers[:max_lookups]:
        mkt = fetch_market(ticker)
        time.sleep(pause_s)
        if mkt is None:
            continue
        result = (mkt.get('result') or '').lower()
        status = (mkt.get('status') or '').lower()
        if result in ('yes', 'no'):
            log.loc[log['ticker'] == ticker, ['result', 'settled_at']] = [result, now]
            n_done += 1
        elif status in ('settled', 'finalized'):
            log.loc[log['ticker'] == ticker, ['result', 'settled_at']] = ['void', now]
            n_done += 1
    log.to_csv(LOG_PATH, index=False)
    print(f"✅ Settled {n_done} markets; {len(open_tickers) - n_done} still open.")


# Bucket definitions shared by the text report and the GUI (report_data) so the
# two can never drift. PROB_BINS slice the pick's model win-probability; TOUR_ORDER
# fixes the row order in every per-tour table.
PROB_BINS = [(0.00, 0.20, '< 20% (deep longshot)'), (0.20, 0.30, '20–30%'),
             (0.30, 0.40, '30–40%'), (0.40, 0.50, '40–50%'),
             (0.50, 0.60, '50–60%'), (0.60, 0.70, '60–70%'),
             (0.70, 0.80, '70–80%'), (0.80, 1.01, '≥ 80% (heavy fav)')]
EDGE_BINS = [(-np.inf, 0, '≤ 0¢ (control: no edge)'), (0, 2, '0–2¢'),
             (2, 4, '2–4¢'), (4, np.inf, '> 4¢')]
TOUR_ORDER = ['ATP', 'WTA', 'ITF-M', 'ITF-W']
SOURCES = [('Pinnacle/sharp', 'PINNACLE / SHARP LINE (proven)', '💠'),
           ('ITF-Elo', 'ITF-ELO MODEL (your model — speculative)', '🧪')]


def _prepare_obs(log=None):
    """Settled log → one scored observation per market (won + per-mode P&L + source).

    Shared by report() (text) and report_data() (GUI). Returns None if nothing is
    settled yet. One observation per ticker: the first qualifying snapshot if any
    (the moment you would actually have bet), else the first snapshot (control).
    """
    log = _load_log() if log is None else log
    settled = log[log['result'].isin(['yes', 'no'])].copy()
    if settled.empty:
        return None

    settled['logged_at'] = pd.to_datetime(settled['logged_at'], format='ISO8601')
    settled = settled.sort_values('logged_at')
    qual_first = settled[settled['qualifies'] == True].groupby('ticker').head(1)
    rest_first = settled[~settled['ticker'].isin(qual_first['ticker'])].groupby('ticker').head(1)
    obs = pd.concat([qual_first, rest_first], ignore_index=True)

    obs['won'] = obs.apply(lambda r: (r['result'] == 'yes') == (r['pick_side'] == 'YES'), axis=1)

    # Recompute the maker price from the stored bid/ask under the CURRENT realistic
    # model (cap improvement to MAKER_IMPROVE_CENTS off the ask), so old rows logged
    # with the optimistic "rest at bid+1" assumption don't keep showing fake yields.
    def _maker_cost(r):
        ask = r.get('pick_ask_c')
        bid = r.get('yes_bid_c') if r.get('pick_side') == 'YES' else r.get('no_bid_c')
        try:
            ask = float(ask); bid = float(bid) if pd.notna(bid) else 0.0
        except (TypeError, ValueError):
            return r.get('cost_maker')
        mc = max(bid + 1.0, ask - MAKER_IMPROVE_CENTS)
        mc = max(1.0, min(mc, ask - 1.0))
        return mc / 100.0
    if 'pick_ask_c' in obs.columns:
        obs['cost_maker'] = obs.apply(_maker_cost, axis=1)

    for mode in ['taker', 'maker']:
        obs[f'pnl_{mode}'] = np.where(
            obs['won'], (1.0 / obs[f'cost_{mode}'] - 1.0) * FLAT_STAKE, -FLAT_STAKE)

    sb = obs['sharp_book'] if 'sharp_book' in obs.columns else pd.Series('', index=obs.index)
    pick_fair = obs['pick_fair'] if 'pick_fair' in obs.columns else pd.Series(np.nan, index=obs.index)
    obs['pick_prob'] = pd.to_numeric(pick_fair, errors='coerce')
    obs['source'] = np.where(sb == 'ITF-Elo', 'ITF-Elo', 'Pinnacle/sharp')
    return obs


def _stats(df):
    """n / win% / taker yield% / maker yield% for a subset, or None if empty."""
    n = len(df)
    if n == 0:
        return None
    return {
        'n': n,
        'win': round(df['won'].mean() * 100, 1),
        'taker': round(df['pnl_taker'].sum() / (n * FLAT_STAKE) * 100, 2),
        'maker': round(df['pnl_maker'].sum() / (n * FLAT_STAKE) * 100, 2),
    }


BEST_ZONE_MIN_N = 8     # don't crown a "best zone" on fewer than this many obs


def _fmt_range(lo, hi):
    """Render a win-prob span as a human label from the ACTUAL bet bounds, e.g.
    '32–47%'. lo/hi are real observed pick probabilities, not grid points."""
    return f'{lo * 100:.0f}–{hi * 100:.0f}%'


def _best_range(df, min_n=BEST_ZONE_MIN_N):
    """Most ROBUST contiguous win-prob range in df, with DATA-DRIVEN bounds.

    Bounds are not snapped to a fixed 5% grid — they sit on the actual pick
    probabilities of your bets. We sort the bets by win-prob and test every
    contiguous window of ≥ min_n of them, labelling each by the real min/max prob
    it spans (so '32–47%' means bets literally ran 32%→47%, with no phantom width
    over gaps where you placed nothing).

    Ranked so the cheap-contract mirage can't win: raw maker yield is unbounded-up
    for cheap longshots (one lucky 15¢ winner pays +6× stake), so instead of
    maximizing yield we score each window by the LOWER CONFIDENCE BOUND of its
    per-bet maker P&L (mean − 1 s.e.) and require it to
      • hold ≥ min_n bets,
      • have a positive LCB (edge survives normal variance), and
      • stay profitable after dropping its single best bet (jackknife).
    Windows that don't clear all three aren't crowned; a tour with no robust zone
    returns None. Returns {'lo','hi','label', n, win, taker, maker} or None.
    """
    d = df[pd.to_numeric(df['pick_prob'], errors='coerce').notna()].sort_values('pick_prob')
    if len(d) < min_n:
        return None
    probs = d['pick_prob'].to_numpy(dtype=float)
    pnl_all = d['pnl_maker'].to_numpy(dtype=float)
    best = None
    for i in range(len(d) - min_n + 1):
        for j in range(i + min_n, len(d) + 1):      # window = bets [i, j)
            pnl = pnl_all[i:j]
            n = len(pnl)
            mean = pnl.mean()
            se = pnl.std(ddof=1) / np.sqrt(n) if n > 1 else abs(mean)
            lcb = mean - se                          # ~1 s.e. below mean P&L
            jack = pnl.sum() - pnl.max()             # total minus the single best bet
            if lcb <= 0 or jack <= 0:
                continue
            key = (round(lcb, 4), n)                 # robust first, then wider sample
            if best is None or key > best['_key']:
                lo, hi = probs[i], probs[j - 1]      # real span of the included bets
                best = {'lo': lo, 'hi': hi, 'label': _fmt_range(lo, hi),
                        '_key': key, **_stats(d.iloc[i:j])}
    if best:
        best.pop('_key')
    return best


def implied_calibration(prob, window=0.06, log=None, min_n=15):
    """Historical actual win-rate for sides priced near `prob` (Kalshi-implied).

    The SofaScore-style "odds say X%, but they actually win Y%" stat, computed from
    settled forward-test markets. Each market contributes BOTH sides — player1 at
    kalshi_imp_p1 (won iff result=='yes') and player2 at 1−kalshi_imp_p1 (won iff
    'no') — so the curve is symmetric and uses every settled obs twice. Looks at a
    ±`window` band around `prob`. Returns (actual_winrate, n); actual_winrate is
    None when fewer than min_n nearby samples (don't show a number you can't trust).

    Note: this is MARKET-WIDE calibration at a price, not a single player's history.
    """
    try:
        prob = float(prob)
    except (TypeError, ValueError):
        return None, 0
    log = _load_log() if log is None else log
    s = log[log['result'].isin(['yes', 'no'])]
    if s.empty:
        return None, 0
    imp = pd.to_numeric(s['kalshi_imp_p1'], errors='coerce').to_numpy(dtype=float)
    won_yes = (s['result'] == 'yes').to_numpy()
    probs = np.concatenate([imp, 1.0 - imp])
    wins = np.concatenate([won_yes, ~won_yes]).astype(float)
    m = np.isfinite(probs) & (np.abs(probs - prob) <= window)
    n = int(m.sum())
    if n < min_n:
        return None, n
    return float(wins[m].mean()), n


def bucket_label(prob):
    """Win-prob → its PROB_BINS bucket label (or None if unparseable)."""
    try:
        p = float(prob)
    except (TypeError, ValueError):
        return None
    for lo, hi, lbl in PROB_BINS:
        if lo <= p < hi:
            return lbl
    return None


def tour_bucket_yields(log=None, min_n=3):
    """Historical forward-test yield of every (source, tour, win-prob bucket) slice.

    Returns {(source, tour, bucket_label): {n, win, taker, maker}} for slices with
    at least `min_n` settled obs. The live scanner looks up a pick's own
    source+tour+bucket here to show how that exact slice has actually paid — a
    directional badge, NOT a gate (samples are tiny). source is 'Pinnacle/sharp'
    or 'ITF-Elo'; tour is ATP/WTA/ITF-M/ITF-W.
    """
    obs = _prepare_obs(log)
    if obs is None:
        return {}
    out = {}
    for srcname, _label, _emoji in SOURCES:
        src = obs[obs['source'] == srcname]
        for tour in src['tour'].unique():
            tsrc = src[src['tour'] == tour]
            for lo, hi, lbl in PROB_BINS:
                s = _stats(tsrc[(tsrc['pick_prob'] >= lo) & (tsrc['pick_prob'] < hi)])
                if s and s['n'] >= min_n:
                    out[(srcname, tour, lbl)] = s
    return out


def report():
    obs = _prepare_obs()
    if obs is None:
        print("No settled paper bets yet — run scans daily, then `settle` after matches finish.")
        return

    def line(label, st_, indent=3):
        if st_ is None:
            return
        pad = ' ' * indent
        w = 28 - (indent - 3)
        print(f"{pad}{label:<{w}} n={st_['n']:<4} win {st_['win']:5.1f}% | "
              f"taker yield {st_['taker']:+7.2f}% | maker yield {st_['maker']:+7.2f}% "
              f"(×{MAKER_FILL_RATE:.0%} fill)")

    print(f"\n📈 PAPER FORWARD-TEST — {len(obs)} settled markets "
          f"({obs['logged_at'].min().date()} → {obs['logged_at'].max().date()})")

    # Fair-value SOURCE matters more than anything: a Pinnacle-backed bet rides a
    # proven sharp line; an ITF-Elo bet rides your own (unproven) model estimate.
    # Judge them in fully separate sections — never average an ITF-Elo yield in with
    # a sharp one, or read one source's bins as if they were the other's.
    for srcname, label, _emoji in SOURCES:
        src = obs[obs['source'] == srcname]
        print(f"\n═══ {label} ═══   n={len(src)}")
        if src.empty:
            print("   (no settled markets from this source yet)")
            continue

        line('ALL QUALIFYING', _stats(src[src['qualifies'] == True]))
        print("\n  — By maker net edge at log time (incl. non-qualifying control) —")
        for lo, hi, lbl in EDGE_BINS:
            line(lbl, _stats(src[(src['net_maker_c'] > lo) & (src['net_maker_c'] <= hi)]))

        # By model win-probability of the PICK, broken out FOR EACH TOUR. A +edge bet
        # on a side the model only gives 25% to win is a longshot whose "edge" is mostly
        # the cheap-contract mirage; splitting by win-prob within each tour keeps a
        # 30%-to-win ITF-W pick from being averaged in with an ATP coin-flip.
        print("\n  — By model win-probability of the pick, per tour (all obs, incl. control) —")
        tours = [t for t in TOUR_ORDER if (src['tour'] == t).any()]
        for tour in tours + ['ALL TOURS']:
            tsrc = src if tour == 'ALL TOURS' else src[src['tour'] == tour]
            print(f"\n   ▸ {tour}  (n={len(tsrc)})")
            for lo, hi, lbl in PROB_BINS:
                line(lbl, _stats(tsrc[(tsrc['pick_prob'] >= lo) & (tsrc['pick_prob'] < hi)]), indent=6)
            print(f"      {'─' * 60}")
            line('TOTAL', _stats(tsrc), indent=6)

    n_q = int((obs['qualifies'] == True).sum())
    if n_q < 50:
        print(f"\nℹ️  {n_q}/50 qualifying observations — keep collecting before trusting any yield here.")


def report_data(log=None):
    """Structured forward-test stats for the GUI — mirrors report() exactly.

    Returns None if nothing is settled, else a dict:
      n_obs, n_qual, date_min, date_max,
      sources: {srcname: {'qualifying': stats|None,
                          'by_edge': DataFrame[label,n,win,taker,maker],
                          'by_prob_tour': DataFrame[tour,bucket,n,win,taker,maker]}}
    Source keys that have no settled markets map to None.
    """
    obs = _prepare_obs(log)
    if obs is None:
        return None

    out = {
        'n_obs': len(obs),
        'n_qual': int((obs['qualifies'] == True).sum()),
        'date_min': obs['logged_at'].min().date(),
        'date_max': obs['logged_at'].max().date(),
        'sources': {},
    }
    for srcname, _label, _emoji in SOURCES:
        src = obs[obs['source'] == srcname]
        if src.empty:
            out['sources'][srcname] = None
            continue

        edge_rows = []
        for lo, hi, lbl in EDGE_BINS:
            s = _stats(src[(src['net_maker_c'] > lo) & (src['net_maker_c'] <= hi)])
            if s:
                edge_rows.append({'Edge bucket': lbl, **s})

        prob_rows = []
        best_rows = []
        tours = [t for t in TOUR_ORDER if (src['tour'] == t).any()]
        for tour in tours + ['ALL TOURS']:
            tsrc = src if tour == 'ALL TOURS' else src[src['tour'] == tour]
            for lo, hi, lbl in PROB_BINS:
                s = _stats(tsrc[(tsrc['pick_prob'] >= lo) & (tsrc['pick_prob'] < hi)])
                if s:
                    prob_rows.append({'Tour': tour, 'Win-prob bucket': lbl, **s})
            # per-tour total across all buckets
            ts = _stats(tsrc)
            if ts:
                prob_rows.append({'Tour': tour, 'Win-prob bucket': 'TOTAL', **ts})
            # best zone = the highest-yield contiguous win-prob RANGE (data-driven
            # bounds like 55–75%), not the single best fixed display bucket
            if tour != 'ALL TOURS':
                best = _best_range(tsrc)
                if best is not None:
                    best_rows.append({'Tour': tour, 'Best win-prob zone': best['label'],
                                      'n': best['n'], 'win': best['win'],
                                      'taker': best['taker'], 'maker': best['maker']})

        out['sources'][srcname] = {
            'qualifying': _stats(src[src['qualifies'] == True]),
            'by_edge': pd.DataFrame(edge_rows),
            'by_prob_tour': pd.DataFrame(prob_rows),
            'best_zones': pd.DataFrame(best_rows),
        }
    return out


def auto():
    """Hands-off forward test: log new divergences, settle finished ones, report.

    This is what the scheduled job runs — each pass logs fresh Kalshi-vs-Pinnacle
    snapshots, grades any matches that finished since last time, and prints the
    running yield. Fully automatic; you just read the report.
    """
    print(f"\n{'='*64}\n⏱️  AUTO FORWARD-TEST  {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n{'='*64}")
    scan()
    print("\n— settling finished matches —")
    settle()
    print("\n— current forward-test report —")
    report()


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'scan'
    if cmd == 'scan':
        scan()
    elif cmd == 'settle':
        settle()
    elif cmd == 'report':
        report()
    elif cmd == 'auto':
        auto()
    else:
        print(__doc__)
