"""Optional live sharp-book odds via The Odds API (the-odds-api.com).

Disabled unless strategy_config.json has an "odds_api_key". Free tier
(~500 credits/month) is plenty for manual single-match checks; the bulk
scanner intentionally does NOT call this to avoid burning the quota.

Why this exists: Kalshi is a soft retail market. The most reliable edge is
divergence between Kalshi's price and the sharp-book consensus, so when a
sharp price is available we feed THAT to the model+market blend instead of
Kalshi's own price.
"""

import datetime
import re
import time
import unicodedata
from difflib import SequenceMatcher

import requests

from strategy import load_strategy_config, remove_vig_power

API_BASE = "https://api.the-odds-api.com/v4"
CACHE_TTL_SECONDS = 300
PREFERRED_BOOKS = ("pinnacle", "betfair_ex_eu", "marathonbet")

_cache = {"ts": 0.0, "events": None}
# Last seen The Odds API quota headers (x-requests-remaining/-used), for display
quota = {"remaining": None, "used": None}


def is_enabled():
    return bool(load_strategy_config().get("odds_api_key"))


def _norm(name):
    n = ''.join(c for c in unicodedata.normalize('NFD', str(name)) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', n.lower()).strip()


def _name_sim(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    # last-name containment counts for a lot in tennis feeds ("C. Alcaraz" vs "Carlos Alcaraz")
    bonus = 0.2 if (a.split()[-1] == b.split()[-1]) else 0.0
    return min(SequenceMatcher(None, a, b).ratio() + bonus, 1.0)


def fetch_sharp_events(force=False):
    """All live/upcoming tennis h2h events with de-vigged probabilities.

    Returns a list of {'p1', 'p2', 'prob_p1', 'book', 'sport'} or [] when the
    feature is disabled or the API errors (never raises into the app).
    """
    cfg = load_strategy_config()
    key = cfg.get("odds_api_key")
    if not key:
        return []

    now = time.time()
    if not force and _cache["events"] is not None and now - _cache["ts"] < CACHE_TTL_SECONDS:
        return _cache["events"]

    events = []
    try:
        sports = requests.get(f"{API_BASE}/sports", params={"apiKey": key}, timeout=15).json()
        tennis_keys = [s["key"] for s in sports if isinstance(s, dict)
                       and s.get("key", "").startswith("tennis_") and s.get("active")]

        for sk in tennis_keys:
            resp = requests.get(
                f"{API_BASE}/sports/{sk}/odds",
                params={"apiKey": key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal"},
                timeout=15,
            )
            if resp.headers.get("x-requests-remaining") is not None:
                quota["remaining"] = resp.headers.get("x-requests-remaining")
                quota["used"] = resp.headers.get("x-requests-used")
            if resp.status_code != 200:
                continue
            for ev in resp.json():
                # Skip in-play/started matches: an in-play sharp price reflects the
                # current score, not a pre-match fair value, so comparing it to a
                # (pre-match) Kalshi price fabricates fake divergences. Mirrors the
                # live-match exclusion in pinnacle_odds.py.
                ct = ev.get("commence_time")
                if ct:
                    try:
                        if datetime.datetime.fromisoformat(ct.replace("Z", "+00:00")) <= \
                           datetime.datetime.now(datetime.timezone.utc):
                            continue
                    except (ValueError, TypeError):
                        pass
                best = None
                books = {b.get("key"): b for b in ev.get("bookmakers", [])}
                for pb in PREFERRED_BOOKS:
                    if pb in books:
                        best = books[pb]
                        break
                if best is None and books:
                    best = next(iter(books.values()))
                if best is None:
                    continue
                try:
                    outcomes = best["markets"][0]["outcomes"]
                    o1, o2 = outcomes[0], outcomes[1]
                    p1_raw, p2_raw = 1.0 / float(o1["price"]), 1.0 / float(o2["price"])
                    p1_true, _ = remove_vig_power(p1_raw, p2_raw)
                    events.append({
                        "p1": o1["name"], "p2": o2["name"],
                        "prob_p1": p1_true, "book": best.get("key"), "sport": sk,
                    })
                except (KeyError, IndexError, ValueError, ZeroDivisionError):
                    continue
    except Exception as e:
        print(f"⚠️ live_odds: sharp odds fetch failed ({e})")
        return _cache["events"] or []

    _cache.update(ts=now, events=events)
    return events


def lookup_sharp_prob(player_a, player_b, min_sim=0.72):
    """Vig-free sharp prob that player_a wins, or None if no confident match.

    Returns (prob_a, book_label) | (None, None).
    """
    for ev in fetch_sharp_events():
        s_direct = min(_name_sim(player_a, ev["p1"]), _name_sim(player_b, ev["p2"]))
        s_flipped = min(_name_sim(player_a, ev["p2"]), _name_sim(player_b, ev["p1"]))
        if s_direct >= min_sim and s_direct >= s_flipped:
            return ev["prob_p1"], ev["book"]
        if s_flipped >= min_sim:
            return 1.0 - ev["prob_p1"], ev["book"]
    return None, None
