"""Fair-value win probabilities for ITF matches, from the ITF Elo ratings.

ITF markets have no sharp book to anchor against (Pinnacle doesn't price the
W/M 15-100 circuit), so for the soft-market divergence play we use these Elo
ratings as the fair value instead. Validation (itf_elo.py) showed the OVERALL
Elo predicts ITF outcomes better than the surface blend, so that's what we use.

  from itf_fair_value import fair_prob
  p = fair_prob("Aoi Ito", "Sijia Wei", "ITF-W")   # P(first player wins), or None

tour must be 'ITF-M' or 'ITF-W' (matches the Kalshi ticker routing
KXITFMATCH -> ITF-M, KXITFWMATCH -> ITF-W). Returns None when either player is
unrated, so the caller can skip pricing that market.
"""

import functools
import os

import pandas as pd

from itf_elo import normalize_name

RATINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'itf_elo_ratings.csv')
MIN_MATCHES = 15        # below this a player's Elo is still near the 1500 cold-start → don't price


@functools.lru_cache(maxsize=1)
def _pools():
    """{tour: {normalized_name: (overall_elo, matches)}} or {} if ratings missing."""
    if not os.path.exists(RATINGS_PATH):
        return {}
    df = pd.read_csv(RATINGS_PATH)
    out = {}
    for tour, sub in df.groupby('Tour'):
        out[tour] = {n: (float(e), int(m)) for n, e, m in
                     zip(sub['Normalized_Name'], sub['Elo_Overall'], sub['Matches'])}
    return out


def is_available():
    return bool(_pools())


def _lookup(pool, name):
    """(elo, matches) for a player, with last-name/subset matching, or None."""
    n = normalize_name(name)
    if not n:
        return None
    if n in pool:
        return pool[n]
    parts = set(n.split())
    if not parts:
        return None
    for k, v in pool.items():
        kp = set(k.split())
        if parts <= kp or kp <= parts:        # "c alcaraz" ⊆ "carlos alcaraz"
            return v
    return None


def fair_prob(player1, player2, tour):
    """Vig-free P(player1 beats player2) from ITF Elo.

    Returns None when either player is unrated OR has fewer than MIN_MATCHES ITF
    matches — a cold-start Elo near 1500 produces meaningless (often wildly
    overconfident) probabilities, so we refuse to price those rather than emit a
    fake edge.
    """
    pool = _pools().get(tour)
    if not pool:
        return None
    a, b = _lookup(pool, player1), _lookup(pool, player2)
    if a is None or b is None:
        return None
    (e1, m1), (e2, m2) = a, b
    if m1 < MIN_MATCHES or m2 < MIN_MATCHES:
        return None
    return 1.0 / (1.0 + 10.0 ** ((e2 - e1) / 400.0))


if __name__ == "__main__":
    print("ITF ratings available:", is_available())
    if is_available():
        pools = _pools()
        for t, pool in pools.items():
            print(f"  {t}: {len(pool):,} players rated")
