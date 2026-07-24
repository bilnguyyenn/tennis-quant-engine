"""Polymarket tennis market client (read-only, public API).

Polymarket prices many of the same tennis matches as Kalshi (Grand Slams,
ATP/WTA tour, and a good chunk of ITF) and currently charges **no trading fee**,
so for the player you're backing it is sometimes the cheaper venue. This module
lets the app pull open tennis *match-winner* markets and compare them to Kalshi.

Public surface:
  get_tennis_matches()              -> list[PolyMatch]   open H2H winner markets + prices
  find_match(p1, p2, matches)       -> (PolyMatch, same_orientation) | (None, None)
  fetch_market_result(condition_id) -> dict | None       for ledger settlement

Conventions (to line up with the Kalshi ledger):
  * prices are in CENTS (0-100), p1 == outcomes[0], p2 == outcomes[1]
  * `same_orientation` from find_match is True when Kalshi's player-1 maps to
    Polymarket's outcomes[0] (p1), False when it maps to outcomes[1] (p2)
No auth required — these are the same public endpoints the website uses.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional

import requests

GAMMA_BASE = "https://gamma-api.polymarket.com"

# Polymarket charges a TAKER fee on sports markets (effective 2026-03-30):
#   fee_per_share = rate * price * (1 - price)   — same shape as Kalshi's fee.
# Sports uses rate 0.03 (peak ~0.75% at 50¢); makers pay nothing; no fee on
# winnings. The exact rate is read per-market from `feeSchedule.rate` when
# present, falling back to this default. Mirror: bet_ledger.POLY_FEE_RATE.
POLY_FEE_RATE = 0.03

# Sub-markets inside a match event we must NOT treat as the match winner
# (over/under, total sets, per-set winners, doubles bundles, etc.).
_SKIP_RE = re.compile(
    r'\b(o/u|over|under|total|set\b|game[s]?\b|tie ?break|doubles|'
    r'how many|correct score|first to|number of)\b', re.I)


# ──────────────────────────────────────────────────────────────────────
# Name helpers (kept consistent with live_odds / bet_ledger fuzzy matching)
# ──────────────────────────────────────────────────────────────────────

def _norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFD', str(s))
                if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', ' ', s.lower()).strip()


def _sim(a, b):
    """Name similarity with a last-name-match bonus (same scheme as live_odds)."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    bonus = 0.2 if a.split()[-1] == b.split()[-1] else 0.0
    return min(SequenceMatcher(None, a, b).ratio() + bonus, 1.0)


def _parse_list(v):
    """Gamma returns `outcomes`/`outcomePrices` as JSON-encoded strings."""
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        try:
            return [str(x) for x in json.loads(v)]
        except (json.JSONDecodeError, ValueError):
            return []
    return []


def _parse_dt(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace('Z', '+00:00'))
    except (ValueError, TypeError):
        return None


def _market_fee_rate(m):
    """Per-market Polymarket taker fee rate (0 if fees disabled on this market)."""
    if str(m.get('feesEnabled')).lower() not in ('true', '1'):
        return 0.0
    sched = m.get('feeSchedule')
    if isinstance(sched, str):
        try:
            sched = json.loads(sched)
        except (json.JSONDecodeError, ValueError):
            sched = {}
    try:
        return float((sched or {}).get('rate', POLY_FEE_RATE))
    except (TypeError, ValueError):
        return POLY_FEE_RATE


def _is_player_outcomes(outs):
    """True when the two outcomes look like player names, not yes/no or over/under."""
    if len(outs) != 2:
        return False
    for o in outs:
        ol = o.strip().lower()
        if ol in ('yes', 'no') or ol.startswith('over') or ol.startswith('under'):
            return False
    return True


def _align_names(full_names, outcomes):
    """Map the two full names parsed from the event title onto the outcome order
    (Polymarket outcomes are usually last names). Falls back to the outcomes."""
    if len(full_names) == 2:
        aligned = []
        for out in outcomes:
            last = _norm(out).split()[-1] if _norm(out) else ''
            match = next((fn for fn in full_names
                          if last and _norm(fn).split()[-1] == last), None)
            aligned.append(match.strip() if match else out.strip())
        if aligned[0] != aligned[1]:
            return aligned[0], aligned[1]
    return outcomes[0].strip(), outcomes[1].strip()


# ──────────────────────────────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────────────────────────────

@dataclass
class PolyMatch:
    event_title: str
    slug: str
    condition_id: str
    p1_name: str            # full name aligned to outcomes[0]
    p2_name: str            # full name aligned to outcomes[1]
    p1_ask_cents: float     # cost to BUY p1 (cents)
    p2_ask_cents: float     # cost to BUY p2 (cents)
    p1_prob: float          # mid-implied win prob 0-1
    p2_prob: float
    fee_rate: float = POLY_FEE_RATE   # taker fee rate; fee = rate*p*(1-p)
    start_time: Optional[datetime] = None


def _extract_match(ev):
    """Pull the single H2H match-winner market out of a tennis event, or None."""
    title = str(ev.get('title') or '').strip()
    low = title.lower()
    if ' vs ' not in low or 'doubles' in low or 'winner' in low:
        return None  # futures / doubles bundles aren't single H2H matches

    cand = None
    for m in ev.get('markets', []):
        outs = _parse_list(m.get('outcomes'))
        q = str(m.get('question') or '').strip()
        if not _is_player_outcomes(outs) or _SKIP_RE.search(q):
            continue
        if str(m.get('closed')).lower() in ('true', '1') or m.get('closed') is True:
            continue
        if q == title:           # the canonical match-winner market
            cand = (m, outs)
            break
        if cand is None:
            cand = (m, outs)
    if cand is None:
        return None
    m, outs = cand

    prices = _parse_list(m.get('outcomePrices'))
    try:
        mid0, mid1 = float(prices[0]), float(prices[1])
    except (IndexError, ValueError, TypeError):
        return None

    # Ask to BUY p1 = bestAsk on its token; ask to BUY p2 = 1 - bestBid (the
    # complementary side of the same binary book). Fall back to mids if no book.
    bb, ba = m.get('bestBid'), m.get('bestAsk')
    try:
        p1_ask = float(ba) * 100 if ba not in (None, '') else mid0 * 100
        p2_ask = (1.0 - float(bb)) * 100 if bb not in (None, '') else mid1 * 100
    except (ValueError, TypeError):
        p1_ask, p2_ask = mid0 * 100, mid1 * 100
    if not (0 < p1_ask < 100 and 0 < p2_ask < 100):
        return None

    full = re.split(r'\s+vs\.?\s+', title.split(':')[-1].strip(), flags=re.I)
    p1_name, p2_name = _align_names(full, outs)

    return PolyMatch(
        event_title=title,
        slug=str(ev.get('slug') or ''),
        condition_id=str(m.get('conditionId') or ''),
        p1_name=p1_name, p2_name=p2_name,
        p1_ask_cents=round(p1_ask, 1), p2_ask_cents=round(p2_ask, 1),
        p1_prob=round(mid0, 4), p2_prob=round(mid1, 4),
        fee_rate=_market_fee_rate(m),
        start_time=_parse_dt(ev.get('startDate') or ev.get('startTime')),
    )


def get_tennis_matches(max_pages=8, page_size=100, timeout=20):
    """Every open tennis H2H match-winner market on Polymarket, as PolyMatch."""
    matches, seen = [], set()
    for page in range(max_pages):
        params = {'tag_slug': 'tennis', 'closed': 'false',
                  'limit': page_size, 'offset': page * page_size}
        try:
            r = requests.get(f"{GAMMA_BASE}/events", params=params, timeout=timeout)
            r.raise_for_status()
            events = r.json()
        except (requests.RequestException, ValueError):
            break
        if not events:
            break
        for ev in events:
            m = _extract_match(ev)
            if m and m.condition_id and m.condition_id not in seen:
                seen.add(m.condition_id)
                matches.append(m)
        if len(events) < page_size:
            break
    return matches


def find_match(p1, p2, matches, min_sim=0.72):
    """Best Polymarket match for a (p1, p2) Kalshi matchup.

    Returns (PolyMatch, same_orientation) where same_orientation is True when
    Kalshi's p1 maps to the Polymarket p1 (outcomes[0]); False when it maps to
    p2. Returns (None, None) if nothing clears `min_sim`.
    """
    best, best_score, best_orient = None, min_sim, True
    for m in matches:
        s_same = min(_sim(p1, m.p1_name), _sim(p2, m.p2_name))   # p1↔p1, p2↔p2
        s_flip = min(_sim(p1, m.p2_name), _sim(p2, m.p1_name))   # p1↔p2, p2↔p1
        if s_same >= s_flip and s_same > best_score:
            best, best_score, best_orient = m, s_same, True
        elif s_flip > best_score:
            best, best_score, best_orient = m, s_flip, False
    return (best, best_orient) if best else (None, None)


def fetch_market_result(condition_id, timeout=12):
    """Fetch a market by condition id for settlement. Returns a dict:
        {resolved: bool, outcomes: [a, b], prices: [pa, pb], last_price: float|None}
    where a resolved market has one price ≈ 1.0 (the winner). None on failure."""
    try:
        r = requests.get(f"{GAMMA_BASE}/markets",
                         params={'condition_ids': condition_id}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError):
        return None
    items = data if isinstance(data, list) else data.get('data', [])
    if not items:
        return None
    m = items[0]
    prices = _parse_list(m.get('outcomePrices'))
    try:
        prices = [float(p) for p in prices]
    except (ValueError, TypeError):
        prices = []
    resolved = (str(m.get('umaResolutionStatus') or '').lower() == 'resolved'
                or m.get('closed') in (True, 'true', 'True', '1'))
    last = m.get('lastTradePrice')
    return {
        'resolved': bool(resolved),
        'outcomes': _parse_list(m.get('outcomes')),
        'prices': prices,
        'last_price': float(last) if last not in (None, '') else None,
    }
