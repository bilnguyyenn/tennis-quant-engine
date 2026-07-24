"""Polymarket **US** tennis market client (CFTC-regulated DCM).

Drop-in replacement for `polymarket_client` that pulls odds from the
**US-regulated** Polymarket exchange (separate liquidity pool from the
international/Gamma book) instead of `gamma-api.polymarket.com`.

It exposes the SAME public surface as `polymarket_client` so the rest of the
app (tab 4, bet_ledger) can use it without other changes:

  get_tennis_matches()              -> list[PolyMatch]   open H2H moneyline markets + prices
  find_match(p1, p2, matches)       -> (PolyMatch, same_orientation) | (None, None)
  fetch_market_result(market_ref)   -> dict | None       for ledger settlement
  PolyMatch                         dataclass (identical fields)
  POLY_FEE_RATE                     module constant

Conventions (to line up with the Kalshi/ledger code path):
  * prices are in CENTS (0-100), p1 == long side, p2 == short side
  * `same_orientation` from find_match is True when the caller's player-1 maps
    to this client's p1 (the long side), False when it maps to p2.

Auth: Polymarket US uses Ed25519 request signing (headers X-PM-Access-Key /
X-PM-Timestamp / X-PM-Signature; message = f"{timestamp_ms}{METHOD}{path}").
Public market-data and events endpoints do NOT require auth, but credentials
are loaded from `polymarket_us_credentials.json` (gitignored) and used
automatically for any endpoint that needs them (e.g. settlement/portfolio).

NOTE ON FIELD MAPPING: the parsing below is built from the published OpenAPI
schema (docs.polymarket.us). The live tennis JSON could differ in small ways,
so the parser is deliberately defensive and tries several field locations.
Run `smoke_test_polymarket_us.py` once on a machine that can reach the API to
confirm the real shape and tighten anything that needs it.
"""

import base64
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional

import requests

# ──────────────────────────────────────────────────────────────────────
# Endpoints & config
# ──────────────────────────────────────────────────────────────────────
# Public market-data / sports endpoints are served by the gateway host per the
# official OpenAPI specs; the authenticated trading host is api.polymarket.us.
# Both are overridable via env vars. get_tennis_matches() will try the gateway
# first and fall back to the api host + alternate paths so a host/version change
# doesn't silently break odds.
GATEWAY_BASE = os.getenv("POLYMARKET_US_GATEWAY", "https://gateway.polymarket.us")
API_BASE = os.getenv("POLYMARKET_US_API", "https://api.polymarket.us")

CREDENTIALS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "polymarket_us_credentials.json")

# US taker fee: fee_per_contract = THETA * price * (1 - price), THETA = 0.06
# (raised from 0.05; same shape as Kalshi's / international Polymarket's fee;
# makers get a rebate). Mirror in bet_ledger.POLY_FEE_RATE.
POLY_FEE_RATE = 0.06
# Maker REBATE rate: a maker RECEIVES rate*p*(1-p) (25% of the taker fee), so a
# resting/maker fill lowers effective cost rather than adding to it.
POLY_MAKER_REBATE_RATE = 0.0125

# Sport slug + the moneyline market identifiers we care about.
_TENNIS_SLUG = "tennis"
_MONEYLINE_TYPES = {
    "moneyline", "SPORTS_MARKET_TYPE_MONEYLINE", "sports_market_type_moneyline"}
# Sub-markets we must never treat as the match winner.
_SKIP_RE = re.compile(
    r'\b(spread|total|over|under|set\b|games?\b|tie ?break|doubles|prop|'
    r'handicap|first to|number of|correct score)\b', re.I)


# ──────────────────────────────────────────────────────────────────────
# Name helpers (kept consistent with polymarket_client / live_odds matching)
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


def _parse_dt(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace('Z', '+00:00').replace(' ', 'T', 1))
    except (ValueError, TypeError):
        return None


def _amount(a):
    """Extract a float from a Polymarket US Amount object {value, currency},
    a bare number, or a numeric string. Returns None if not parseable."""
    if a is None:
        return None
    if isinstance(a, dict):
        a = a.get('value')
    try:
        return float(a)
    except (TypeError, ValueError):
        return None


# ──────────────────────────────────────────────────────────────────────
# Auth (Ed25519) — only needed for authenticated endpoints
# ──────────────────────────────────────────────────────────────────────
def _load_creds():
    try:
        with open(CREDENTIALS_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _parse_json_list(v):
    """Gamma-style fields (`outcomes`/`outcomePrices`) arrive as JSON strings."""
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        try:
            return [str(x) for x in json.loads(v)]
        except (json.JSONDecodeError, ValueError):
            return []
    return []


def _auth_headers(method, path):
    """Build Ed25519 auth headers for a request. Returns {} if no credentials
    are configured (public endpoints work without them)."""
    creds = _load_creds()
    kid, sec = creds.get("key_id"), creds.get("secret_key")
    if not kid or not sec:
        return {}
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
        pk = ed25519.Ed25519PrivateKey.from_private_bytes(base64.b64decode(sec)[:32])
        ts = str(int(time.time() * 1000))
        sig = base64.b64encode(pk.sign(f"{ts}{method}{path}".encode())).decode()
        return {
            "X-PM-Access-Key": kid,
            "X-PM-Timestamp": ts,
            "X-PM-Signature": sig,
            "Content-Type": "application/json",
        }
    except Exception:
        return {}


def _get(base, path, params=None, timeout=20, auth=False):
    """GET base+path. Signs the request when auth=True (or always sends creds if
    present is unnecessary for public reads). Returns parsed JSON or None."""
    url = f"{base}{path}"
    headers = _auth_headers("GET", path) if auth else {}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


# ──────────────────────────────────────────────────────────────────────
# Data model (identical to polymarket_client.PolyMatch)
# ──────────────────────────────────────────────────────────────────────
@dataclass
class PolyMatch:
    event_title: str
    slug: str
    condition_id: str       # market id/slug used for settlement on US
    p1_name: str            # full name of the long side
    p2_name: str            # full name of the short side
    p1_ask_cents: float     # cost to BUY p1 (cents)
    p2_ask_cents: float     # cost to BUY p2 (cents)
    p1_prob: float          # implied win prob 0-1
    p2_prob: float
    fee_rate: float = POLY_FEE_RATE
    start_time: Optional[datetime] = None


# ──────────────────────────────────────────────────────────────────────
# Parsing
# ──────────────────────────────────────────────────────────────────────
def _is_closed(obj):
    return any(str(obj.get(k)).lower() in ('true', '1') for k in ('closed', 'archived', 'hidden'))


def _market_is_moneyline(m):
    """True when a market is the full-match moneyline (not spread/total/prop)."""
    q = str(m.get('question') or m.get('title') or '')
    if _SKIP_RE.search(q):
        return False
    if m.get('sportsMarketTypeV2') in _MONEYLINE_TYPES:
        return True
    if str(m.get('marketType') or '').lower() == 'moneyline':
        return True
    if str(m.get('sportsMarketType') or '').lower() in _MONEYLINE_TYPES:
        return True
    # Fall back: a 2-sided market with no spread/total line is effectively H2H.
    sides = m.get('marketSides') or []
    return len(sides) == 2 and not m.get('line')


def _side_name(side, event):
    """Best-effort player name for a market side."""
    for key in ('description', 'identifier'):
        v = side.get(key)
        if v:
            return str(v).strip()
    team = side.get('team') or {}
    if isinstance(team, dict) and team.get('name'):
        return str(team['name']).strip()
    # participantId → look up on event.participants
    pid = side.get('participantId')
    for p in (event.get('participants') or []):
        if str(p.get('id')) == str(pid):
            for src in (p.get('player'), p.get('team'), p.get('nominee')):
                if isinstance(src, dict) and src.get('name'):
                    return str(src['name']).strip()
    return ''


def _side_price(side):
    """Implied probability (0-1) for a side, from its quote/price."""
    p = _amount(side.get('quote'))
    if p is None:
        p = _amount(side.get('price'))
    return p


def _names_from_title(title):
    """Split an event title 'A vs B' into two names."""
    core = title.split(':')[-1].strip()
    parts = re.split(r'\s+vs\.?\s+', core, flags=re.I)
    return [p.strip() for p in parts] if len(parts) == 2 else []


def _extract_match(ev):
    """Pull a single H2H moneyline match out of a US tennis event, or None."""
    title = str(ev.get('title') or ev.get('slug') or '').strip()
    if not title or _is_closed(ev):
        return None

    # Find the moneyline market.
    market = next((m for m in (ev.get('markets') or [])
                   if not _is_closed(m) and _market_is_moneyline(m)), None)
    if market is None:
        return None

    sides = [s for s in (market.get('marketSides') or [])
             if str(s.get('tradable')).lower() in ('true', '1', 'none')
             or s.get('tradable') is None or s.get('tradable') is True]
    if len(sides) != 2:
        sides = market.get('marketSides') or []
    if len(sides) != 2:
        return None

    # Order: p1 = long side, p2 = short side.
    long_first = sides if str(sides[0].get('long')).lower() in ('true', '1') else sides[::-1]
    s1, s2 = long_first[0], long_first[1]

    p1_prob = _side_price(s1)
    p2_prob = _side_price(s2)
    if p1_prob is None and p2_prob is not None:
        p1_prob = 1.0 - p2_prob
    if p2_prob is None and p1_prob is not None:
        p2_prob = 1.0 - p1_prob
    if p1_prob is None or p2_prob is None:
        return None
    if not (0 < p1_prob < 1 and 0 < p2_prob < 1):
        return None

    p1_name = _side_name(s1, ev)
    p2_name = _side_name(s2, ev)
    if not p1_name or not p2_name or p1_name == p2_name:
        title_names = _names_from_title(title)
        if len(title_names) == 2:
            p1_name = p1_name or title_names[0]
            p2_name = p2_name or title_names[1]
    if not p1_name or not p2_name:
        return None

    # Settlement + BBO endpoints key off the *market* slug, so prefer it.
    cid = str(market.get('slug') or market.get('id') or '')
    start = (_parse_dt(ev.get('startTime')) or _parse_dt(ev.get('startDate'))
             or _parse_dt(market.get('gameStartTime')))

    return PolyMatch(
        event_title=title,
        slug=str(ev.get('slug') or market.get('slug') or ''),
        condition_id=cid,
        p1_name=p1_name, p2_name=p2_name,
        p1_ask_cents=round(p1_prob * 100, 1), p2_ask_cents=round(p2_prob * 100, 1),
        p1_prob=round(p1_prob, 4), p2_prob=round(p2_prob, 4),
        fee_rate=POLY_FEE_RATE,
        start_time=start,
    )


# ──────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────
def _fetch_tennis_events(max_pages=8, page_size=100, timeout=20):
    """Fetch raw tennis events, trying gateway/api hosts and known paths."""
    candidates = [
        (GATEWAY_BASE, f"/v2/sports/{_TENNIS_SLUG}/events"),
        (API_BASE, f"/v2/sports/{_TENNIS_SLUG}/events"),
        (API_BASE, "/v1/events"),  # generic fallback
    ]
    for base, path in candidates:
        events = []
        ok = False
        for page in range(max_pages):
            params = {"limit": page_size, "offset": page * page_size}
            if path.endswith("/events") and "/sports/" not in path:
                params["sport"] = _TENNIS_SLUG  # generic /v1/events filter
            data = _get(base, path, params=params, timeout=timeout)
            if data is None:
                break
            ok = True
            page_events = data.get("events") if isinstance(data, dict) else data
            if not page_events:
                break
            events.extend(page_events)
            if len(page_events) < page_size:
                break
        if ok and events:
            return events
    return []


def get_tennis_matches(max_pages=8, page_size=100, timeout=20):
    """Every open tennis H2H moneyline market on Polymarket US, as PolyMatch."""
    matches, seen = [], set()
    for ev in _fetch_tennis_events(max_pages, page_size, timeout):
        m = _extract_match(ev)
        if m and m.condition_id and m.condition_id not in seen:
            seen.add(m.condition_id)
            matches.append(m)
    return matches


def find_match(p1, p2, matches, min_sim=0.72):
    """Best Polymarket US match for a (p1, p2) matchup.

    Returns (PolyMatch, same_orientation) where same_orientation is True when
    the caller's p1 maps to this client's p1 (long side); False when it maps to
    p2. Returns (None, None) if nothing clears `min_sim`."""
    best, best_score, best_orient = None, min_sim, True
    for m in matches:
        s_same = min(_sim(p1, m.p1_name), _sim(p2, m.p2_name))
        s_flip = min(_sim(p1, m.p2_name), _sim(p2, m.p1_name))
        if s_same >= s_flip and s_same > best_score:
            best, best_score, best_orient = m, s_same, True
        elif s_flip > best_score:
            best, best_score, best_orient = m, s_flip, False
    return (best, best_orient) if best else (None, None)


def fetch_bbo(market_slug, timeout=12):
    """Live best bid/offer for a market (its long/p1 side), as 0-1 floats.
    Returns {'ask': float|None, 'bid': float|None, 'last': float|None} or None.
    Public endpoint — no auth required."""
    for base in (GATEWAY_BASE, API_BASE):
        data = _get(base, f"/v1/markets/{market_slug}/bbo", timeout=timeout)
        if not data:
            continue
        md = data.get("marketData", data) if isinstance(data, dict) else {}
        ask, bid = _amount(md.get("bestAsk")), _amount(md.get("bestBid"))
        last = _amount(md.get("lastTradePx")) or _amount(md.get("currentPx"))
        if ask is not None or bid is not None or last is not None:
            return {"ask": ask, "bid": bid, "last": last}
    return None


def apply_bbo(match, bbo):
    """Apply a fetched BBO dict to a PolyMatch in place (no network). p1 is the
    long side: its ask is bestAsk; p2's ask is the complement of the long bestBid.
    Caller can cache `bbo` to avoid refetching on every UI rerun. Returns match."""
    if not bbo:
        return match
    ask, bid, last = bbo.get("ask"), bbo.get("bid"), bbo.get("last")
    if ask is not None and 0 < ask < 1:
        match.p1_ask_cents = round(ask * 100, 1)
    if bid is not None and 0 < bid < 1:
        match.p2_ask_cents = round((1.0 - bid) * 100, 1)
    if last is not None and 0 < last < 1:
        match.p1_prob = round(last, 4)
        match.p2_prob = round(1.0 - last, 4)
    return match


def refresh_prices(match, timeout=12):
    """Fetch live BBO and apply it to `match` (in place). Returns the same match.
    For UI loops that rerun frequently, prefer caching fetch_bbo() and calling
    apply_bbo() to stay under the rate limit."""
    return apply_bbo(match, fetch_bbo(match.condition_id, timeout=timeout))


def _fetch_market(ref, timeout=12):
    """Market metadata by slug. Correct path is /v1/market/slug/{slug} (singular
    'market'); it returns names + outcomes even after the market settles."""
    for base in (GATEWAY_BASE, API_BASE):
        data = _get(base, f"/v1/market/slug/{ref}", timeout=timeout)
        if data:
            return data.get("market", data) if isinstance(data, dict) else None
    return None


def _market_outcomes(m):
    """The two outcome names, LONG side first (so they align with the settlement
    price, which is quoted for the long side).

    Order strictly by the `long` flag on marketSides — the settlement price is
    the long side's price, so trusting the outcomes[] JSON order (which may not
    be long-first) could mis-assign the winner. Only fall back to outcomes[]
    when marketSides are unusable."""
    if not m:
        return []
    sides = m.get("marketSides") or []
    if len(sides) == 2:
        ordered = sides if str(sides[0].get("long")).lower() in ("true", "1") else sides[::-1]
        names = [_side_name(s, m) for s in ordered]
        if all(names):
            return names
    outs = _parse_json_list(m.get("outcomes"))
    return [o.strip() for o in outs] if len(outs) == 2 else []


def fetch_market_result(market_ref, timeout=12):
    """Fetch a settled US market for ledger settlement. Returns a dict:
        {resolved: bool, outcomes: [long, short], prices: [p_long, p_short],
         last_price: float|None}
    A resolved market has the winner's price ≈ 1.0 (0.5/0.5 = void/tie). None if
    the market can't be found at all.

    `market_ref` is the market slug stored as the ledger Ticker."""
    ref = str(market_ref).strip()
    m = _fetch_market(ref, timeout)
    outcomes = _market_outcomes(m)

    # 1) Settlement endpoint — long-side settlement price (0 / 0.5 / 1).
    #    Returns {"slug","settlement"}; 404 (→ None) while the market is unsettled.
    for base in (GATEWAY_BASE, API_BASE):
        data = _get(base, f"/v1/markets/{ref}/settlement", timeout=timeout)
        if data and "settlement" in data:
            spx = _amount(data.get("settlement"))
            if spx is not None:
                return {"resolved": True, "outcomes": outcomes,
                        "prices": [spx, round(1.0 - spx, 4)],
                        "last_price": _closing_last(ref, timeout)}

    # 2) Fall back to the market object: closed/expired + outcomePrices (long-first).
    if m is not None:
        resolved = _is_closed(m) or str(m.get("ep3Status") or "").lower() in ("settled", "expired")
        prices = [_amount(p) for p in _parse_json_list(m.get("outcomePrices"))][:2]
        if resolved and len(prices) == 2 and None not in prices:
            return {"resolved": True, "outcomes": outcomes, "prices": prices,
                    "last_price": _closing_last(ref, timeout)}
        return {"resolved": False, "outcomes": outcomes, "prices": prices, "last_price": None}
    return None


def _closing_last(ref, timeout=12):
    """Closing-line reference for CLV: the long side's last traded / current
    price, but only if it's a real mid (0<p<1) — a resolved 0/1 isn't useful as
    a closing line. Returns None when no meaningful last trade is available."""
    bbo = fetch_bbo(ref, timeout=timeout)
    last = bbo.get("last") if bbo else None
    return last if (last is not None and 0.0 < last < 1.0) else None
