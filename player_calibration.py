"""Per-player calibration vs the closing (Pinnacle) line.

The SofaScore-style "the odds imply X%, but they actually win Y%" — done honestly.
Built from data/{atp,wta}_odds_*.csv (tennis-data.co.uk: Winner/Loser + Pinnacle
decimal odds PSW/PSL). For each match the winner is one observation at its de-vigged
fair implied probability (won=1) and the loser another (won=0). Per player we then
have an (implied, won) history, from which we report:

  • actual win%   vs  average fair-implied%   over n matches
  • raw edge      = actual − implied  (percentage points)
  • SHRUNK edge   = raw × n/(n+K)  — pulls thin samples toward 0 so a 12-match
                    hot streak can't masquerade as a real edge
  • significance  — is |edge| beyond ~2 standard errors of the line being right?

Raw "player beats the line" is mostly noise (markets price ability; over-performance
regresses to the mean). The shrink + significance flag exist to say so out loud.
"""
import glob
import os
import re
import unicodedata
from functools import lru_cache

import pandas as pd

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
SHRINK_K = 40    # prior strength in "matches"; edge keeps n/(n+K) of its raw size
MIN_N = 10       # don't report a number on fewer than this many career matches


def _strip(s):
    """lowercase, drop accents and non-letters → 'O'Connell' == 'oconnell'."""
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z]', '', s.lower())


def _odds_key(name):
    """Odds-file name 'Van Assche L.' → 'vanassche|l' (surname | first-initial)."""
    toks = str(name).replace('.', '').split()
    if len(toks) < 2:
        return None
    initial = _strip(toks[-1])[:1]
    surname = _strip(''.join(toks[:-1]))
    return f"{surname}|{initial}" if surname and initial else None


def _query_keys(full_name):
    """App name 'Luca Van Assche' (First … Last) → candidate keys, trying 1–3
    trailing tokens as the surname so multi-word surnames still match."""
    toks = [t for t in re.split(r'\s+', str(full_name).strip()) if t]
    if len(toks) < 2:
        return []
    initial = _strip(toks[0])[:1]
    if not initial:
        return []
    keys = []
    for k in (1, 2, 3):
        if k < len(toks):
            surname = _strip(''.join(toks[-k:]))
            if surname:
                keys.append(f"{surname}|{initial}")
    return keys


@lru_cache(maxsize=1)
def _table():
    """{key: [n, sum_won, sum_implied, sum_var]} over all odds files (cached once)."""
    rows = {}
    for path in glob.glob(os.path.join(_DIR, '*_odds_*.csv')):
        try:
            df = pd.read_csv(path, usecols=lambda c: c in ('Winner', 'Loser', 'PSW', 'PSL'))
        except (OSError, ValueError):
            continue
        if not {'Winner', 'Loser', 'PSW', 'PSL'} <= set(df.columns):
            continue
        psw = pd.to_numeric(df['PSW'], errors='coerce')
        psl = pd.to_numeric(df['PSL'], errors='coerce')
        ok = psw.notna() & psl.notna() & (psw > 1) & (psl > 1)
        df, psw, psl = df[ok], psw[ok], psl[ok]
        inv_w, inv_l = 1.0 / psw, 1.0 / psl
        fair_w = (inv_w / (inv_w + inv_l)).to_numpy()   # de-vigged fair implied for winner
        for names, imps, won in ((df['Winner'].to_numpy(), fair_w, 1.0),
                                 (df['Loser'].to_numpy(), 1.0 - fair_w, 0.0)):
            for nm, p in zip(names, imps):
                key = _odds_key(nm)
                if not key:
                    continue
                e = rows.get(key)
                if e is None:
                    e = rows[key] = [0, 0.0, 0.0, 0.0]
                e[0] += 1
                e[1] += won
                e[2] += p
                e[3] += p * (1.0 - p)                    # Bernoulli var if the line is right
    return rows


def lookup(full_name):
    """Per-player calibration dict, or None if the player isn't in the odds data
    (e.g. ITF/Challenger players) or has < MIN_N matches on record.

    Keys: n, actual%, implied%, edge_pp, shrunk_pp, ci_pp, sig (bool).
    """
    tbl = _table()
    e = next((tbl[k] for k in _query_keys(full_name) if k in tbl), None)
    if e is None or e[0] < MIN_N:
        return None
    n, sum_won, sum_imp, sum_var = e
    actual, implied = sum_won / n, sum_imp / n
    edge = actual - implied
    shrunk = edge * n / (n + SHRINK_K)
    se = (sum_var ** 0.5) / n if sum_var > 0 else 0.0   # SE under "line is right" null
    ci = 1.96 * se
    return {'n': n, 'actual': actual * 100, 'implied': implied * 100,
            'edge': edge * 100, 'shrunk': shrunk * 100, 'ci': ci * 100,
            'sig': ci > 0 and abs(edge) > ci}
