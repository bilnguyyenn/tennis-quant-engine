"""Direct Pinnacle sharp lines via Pinnacle's internal 'arcadia' JSON API.

Mirrors live_odds.py's interface (is_enabled / fetch_sharp_events /
lookup_sharp_prob) so divergence_tracker can use it as the sharp fair value.
Advantage over The Odds API: no monthly request cap, and Pinnacle prices many
ITF events (the same soft markets Kalshi lists) — two HTTP calls fetch every
tennis line.

⚠️ This hits Pinnacle's undocumented internal API (the one its own website uses):
  • It is read-only public odds for personal betting research, but scraping it is
    against Pinnacle's ToS — use at your own discretion.
  • The guest API key and endpoints are undocumented and can change/rotate, which
    will silently break this. live_odds.py (The Odds API) remains the stable
    fallback.
  • Be gentle: results are cached 5 min; don't hammer it or your IP gets blocked.
"""

import time

import requests

from strategy import remove_vig_power
from live_odds import _norm, _name_sim   # reuse the same name matching

BASE = "https://guest.api.arcadia.pinnacle.com/0.1"
SPORT_TENNIS = 33
API_KEY = "CmX2KcMrXuFmNg6YFbmTxE0y9CIrOi0R"   # public guest key from the frontend; may rotate
HEADERS = {
    "X-API-Key": API_KEY,
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://www.pinnacle.com/",
}
CACHE_TTL_SECONDS = 300

_cache = {"ts": 0.0, "events": None}
last_error = {"msg": None}


def is_enabled():
    """Always available (no account/key to configure beyond the public guest key)."""
    return True


def _american_to_implied(a):
    a = float(a)
    return (-a) / (-a + 100.0) if a < 0 else 100.0 / (a + 100.0)


def fetch_sharp_events(force=False):
    """All tennis matchups with de-vigged Pinnacle win probabilities.

    Returns a list of {'p1','p2','prob_p1','book','league'} or [] on error
    (never raises into the app). Two calls: matchups + bulk straight markets.
    """
    now = time.time()
    if not force and _cache["events"] is not None and now - _cache["ts"] < CACHE_TTL_SECONDS:
        return _cache["events"]

    try:
        mu = requests.get(f"{BASE}/sports/{SPORT_TENNIS}/matchups", headers=HEADERS, timeout=20)
        mk = requests.get(f"{BASE}/sports/{SPORT_TENNIS}/markets/straight", headers=HEADERS, timeout=20)
        if mu.status_code != 200 or mk.status_code != 200:
            last_error["msg"] = f"HTTP matchups={mu.status_code} markets={mk.status_code}"
            return _cache["events"] or []

        # moneyline (full match, period 0) prices keyed by matchupId → {designation: american}
        prices = {}
        for m in mk.json():
            if m.get("type") == "moneyline" and m.get("period") == 0:
                prices[m.get("matchupId")] = {p.get("designation"): p.get("price")
                                              for p in m.get("prices", []) if p.get("designation")}

        events = []
        for m in mu.json():
            parts = m.get("participants") or []
            if m.get("type") != "matchup" or len(parts) != 2:
                continue
            # Skip LIVE/in-play matches — their odds reflect the current score, not
            # a pre-match fair value, so comparing them to a (pre-match) Kalshi price
            # produces garbage divergences. Divergence betting must be pre-match.
            if m.get("isLive") or str(m.get("status", "")).lower() == "started":
                continue
            pr = prices.get(m.get("id"))
            if not pr or "home" not in pr or "away" not in pr:
                continue
            by_align = {p.get("alignment"): p.get("name") for p in parts}
            home, away = by_align.get("home"), by_align.get("away")
            if not home or not away:
                continue
            ih, ia = _american_to_implied(pr["home"]), _american_to_implied(pr["away"])
            p_home, _ = remove_vig_power(ih, ia)              # de-vig
            events.append({"p1": home, "p2": away, "prob_p1": p_home,
                           "book": "pinnacle", "league": m.get("league", {}).get("name", "")})
        _cache.update(ts=now, events=events)
        last_error["msg"] = None
        return events
    except Exception as e:
        last_error["msg"] = str(e)
        return _cache["events"] or []


def lookup_sharp_prob(player_a, player_b, min_sim=0.72):
    """Vig-free Pinnacle prob that player_a wins, or (None, None) if no match.

    Same signature as live_odds.lookup_sharp_prob so it's a drop-in.
    """
    for ev in fetch_sharp_events():
        s_direct = min(_name_sim(player_a, ev["p1"]), _name_sim(player_b, ev["p2"]))
        s_flip = min(_name_sim(player_a, ev["p2"]), _name_sim(player_b, ev["p1"]))
        if s_direct >= min_sim and s_direct >= s_flip:
            return ev["prob_p1"], "pinnacle"
        if s_flip >= min_sim:
            return 1.0 - ev["prob_p1"], "pinnacle"
    return None, None


if __name__ == "__main__":
    evs = fetch_sharp_events(force=True)
    if not evs:
        print(f"No events (error: {last_error['msg']})")
    else:
        print(f"✅ {len(evs)} Pinnacle tennis lines (incl. ITF). Sample:")
        for e in evs[:12]:
            print(f"   {e['prob_p1']*100:5.1f}%  {e['p1']:<22} vs {e['p2']:<22} [{e['league']}]")
