"""ITF Elo ratings — separate pools for men (ITF-M) and women (ITF-W).

Why separate pools: ITF players almost never appear in the main ta_elo file (we
measured ~3% coverage), and mixing ITF results into the ATP/WTA Elo inflates
both. So this builds a self-contained Elo from the ITF match history itself —
the foundation for an ITF fair-value estimate the existing model can't provide.

Method (Jeff Sackmann's tennis Elo, tennisabstract.com/blog 2019-12-03):
  expected(A beats B) = 1 / (1 + 10^((Elo_B - Elo_A)/400))
  per-player K decays with matches played:  K = 250 / (matches + 5)^0.4
  winner += K_w * (1 - expected_w);  loser += K_l * (0 - expected_l)
Matches are processed in chronological + within-tournament round order, because
Elo is path-dependent.

Routing matches Kalshi tickers: KXITFMATCH -> ITF-M, KXITFWMATCH -> ITF-W
(same convention as KXATPMATCH/KXWTAMATCH for the main models).

  python itf_elo.py            # build both pools, validate, save ratings
  python itf_elo.py --since 2015

Output: itf_elo_ratings.csv (Normalized_Name, Tour, Elo, Matches, Last_Date).
"""

import argparse
import glob
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

START_YEAR_DEFAULT = 2013          # enough history for ratings to settle
WARMUP_MATCHES = 5                 # both players need this many priors before a match counts in validation
SURF_WEIGHT = 0.5                  # blend = SURF_WEIGHT*surface_elo + (1-SURF_WEIGHT)*overall_elo
SURFACES = ('Hard', 'Clay', 'Grass')
ITF_TIERS = {'15', '25', '35', '40', '50', '75', '100'}   # ITF money tiers (excludes WTA-tour G/I/PM/P and Challenger 'C')
ROUND_ORDER = {'Q1': 0, 'Q2': 1, 'Q3': 2, 'Q4': 3, 'RR': 3, 'ER': 3,
               'R128': 4, 'R64': 5, 'R32': 6, 'R16': 7, 'QF': 8, 'SF': 9, 'F': 10, 'BR': 10}

SOURCES = {
    'ITF-M': 'data_full/atp_matches_futures_*.csv',
    'ITF-W': 'data_full/wta_matches_qual_itf_*.csv',
}


def normalize_name(name):
    if not isinstance(name, str):
        return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', name.lower().strip())


def load_matches(pattern, since_year):
    """ITF matches for one gender, filtered to ITF tiers, in play order."""
    frames = []
    for f in glob.glob(pattern):
        yr = re.search(r'(\d{4})', os.path.basename(f))
        if not yr or int(yr.group(1)) < since_year:
            continue
        try:
            d = pd.read_csv(f, low_memory=False,
                            usecols=lambda c: c in ('tourney_date', 'tourney_level', 'surface', 'round',
                                                    'match_num', 'winner_name', 'loser_name',
                                                    'winner_rank', 'loser_rank'))
            frames.append(d)
        except Exception as e:
            print(f"   ⚠️ skip {f}: {e}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=['winner_name', 'loser_name', 'tourney_date'])
    df['tourney_level'] = df['tourney_level'].astype(str).str.strip()
    df = df[df['tourney_level'].isin(ITF_TIERS)].copy()
    df['tourney_date'] = pd.to_numeric(df['tourney_date'], errors='coerce')
    df = df.dropna(subset=['tourney_date'])
    df['round_rank'] = df['round'].map(ROUND_ORDER).fillna(5).astype(int)
    df['match_num'] = pd.to_numeric(df.get('match_num'), errors='coerce').fillna(0)
    df = df.sort_values(['tourney_date', 'round_rank', 'match_num']).reset_index(drop=True)
    return df


def expected(ra, rb):
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def k_factor(n):
    return 250.0 / ((n + 5) ** 0.4)


def norm_surface(s):
    s = str(s).strip().capitalize()
    return s if s in SURFACES else 'Hard'   # Carpet / unknown → Hard


def _blended(player, surf, elo, nmatch, elo_s, nmatch_s):
    """Surface-blended rating: lean on surface Elo once a player has surface history,
    else fall back to overall. Falls back to 1500 for unseen players."""
    ov = elo.get(player, 1500.0)
    sv = elo_s.get((player, surf))
    if sv is None or nmatch_s.get((player, surf), 0) < WARMUP_MATCHES:
        return ov
    return SURF_WEIGHT * sv + (1.0 - SURF_WEIGHT) * ov


def build_and_validate(df, label):
    """Run overall + per-surface Elo chronologically; collect pre-match predictions.

    Returns (ratings_df, preds). Each preds row carries both the overall-only and
    the surface-blended favorite win prob, so the validation can show whether the
    surface refinement actually helps. Collected only once BOTH players have
    WARMUP_MATCHES priors.
    """
    elo, nmatch, last_date = {}, {}, {}
    elo_s, nmatch_s = {}, {}        # keyed by (player, surface)
    preds = []

    for r in df.itertuples(index=False):
        w = normalize_name(r.winner_name)
        l = normalize_name(r.loser_name)
        if not w or not l or w == l:
            continue
        surf = norm_surface(getattr(r, 'surface', 'Hard'))
        rw, rl = elo.get(w, 1500.0), elo.get(l, 1500.0)
        nw, nl = nmatch.get(w, 0), nmatch.get(l, 0)
        rws, rls = elo_s.get((w, surf), 1500.0), elo_s.get((l, surf), 1500.0)
        nws, nls = nmatch_s.get((w, surf), 0), nmatch_s.get((l, surf), 0)

        # ---- predictions BEFORE the update (no leakage) ----
        if nw >= WARMUP_MATCHES and nl >= WARMUP_MATCHES:
            p_overall = expected(max(rw, rl), min(rw, rl))
            bw = _blended(w, surf, elo, nmatch, elo_s, nmatch_s)
            bl = _blended(l, surf, elo, nmatch, elo_s, nmatch_s)
            p_blend = expected(max(bw, bl), min(bw, bl))
            fav_won = 1 if rw >= rl else 0               # winner is always 'w' in the source data
            fav_won_blend = 1 if bw >= bl else 0
            wr, lr = getattr(r, 'winner_rank', np.nan), getattr(r, 'loser_rank', np.nan)
            rank_fav_won = (1 if wr < lr else 0) if (pd.notna(wr) and pd.notna(lr) and wr != lr) else None
            preds.append({'p_overall': p_overall, 'fav_won': fav_won,
                          'p_blend': p_blend, 'fav_won_blend': fav_won_blend,
                          'rank_fav_won': rank_fav_won, 'date': int(r.tourney_date)})

        # ---- Elo updates (overall + surface) ----
        ew = expected(rw, rl)
        elo[w] = rw + k_factor(nw) * (1.0 - ew)
        elo[l] = rl + k_factor(nl) * (0.0 - (1.0 - ew))
        nmatch[w], nmatch[l] = nw + 1, nl + 1
        ews = expected(rws, rls)
        elo_s[(w, surf)] = rws + k_factor(nws) * (1.0 - ews)
        elo_s[(l, surf)] = rls + k_factor(nls) * (0.0 - (1.0 - ews))
        nmatch_s[(w, surf)], nmatch_s[(l, surf)] = nws + 1, nls + 1
        last_date[w] = last_date[l] = int(r.tourney_date)

    rows = []
    for p in elo:
        rows.append({
            'Normalized_Name': p, 'Tour': label,
            'Elo_Overall': round(elo[p], 1),
            'Elo_Hard': round(elo_s.get((p, 'Hard'), elo[p]), 1),
            'Elo_Clay': round(elo_s.get((p, 'Clay'), elo[p]), 1),
            'Elo_Grass': round(elo_s.get((p, 'Grass'), elo[p]), 1),
            'Matches': nmatch[p], 'Last_Date': last_date[p],
        })
    ratings = pd.DataFrame(rows).sort_values('Elo_Overall', ascending=False).reset_index(drop=True)
    return ratings, preds


def _metrics(p, y):
    eps = 1e-12
    pc = np.clip(p, eps, 1 - eps)
    return (-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)),   # log loss
            np.mean((p - y) ** 2),                                 # brier
            y.mean() * 100)                                        # favorite win rate


def report_validation(preds, label):
    if len(preds) < 200:
        print(f"   ⚠️ {label}: only {len(preds)} post-warmup matches — too few to validate.")
        return
    po = np.array([d['p_overall'] for d in preds]); yo = np.array([d['fav_won'] for d in preds])
    pb = np.array([d['p_blend'] for d in preds]);   yb = np.array([d['fav_won_blend'] for d in preds])
    ll_o, br_o, acc_o = _metrics(po, yo)
    ll_b, br_b, acc_b = _metrics(pb, yb)
    rk = [d['rank_fav_won'] for d in preds if d['rank_fav_won'] is not None]
    rank_acc = (np.mean(rk) * 100) if rk else None

    print(f"\n📊 {label} Elo validation — {len(preds):,} post-warmup matches "
          f"(both players ≥{WARMUP_MATCHES} priors)")
    print(f"   {'predictor':<22}{'fav win%':>10}{'log loss':>11}{'brier':>9}")
    print(f"   {'overall Elo':<22}{acc_o:>9.1f}%{ll_o:>11.4f}{br_o:>9.4f}")
    print(f"   {'surface-blended Elo':<22}{acc_b:>9.1f}%{ll_b:>11.4f}{br_b:>9.4f}")
    if rank_acc is not None:
        print(f"   {'ITF rank (baseline)':<22}{rank_acc:>9.1f}%{'—':>11}{'—':>9}  (on {len(rk):,} ranked)")
    print(f"   coin flip log loss = {-np.log(0.5):.4f}")
    better = "surface blend helps ✅" if ll_b < ll_o - 1e-4 else ("surface ≈ overall (no gain)" if abs(ll_b-ll_o) <= 1e-4 else "surface slightly worse")
    print(f"   → {better}  (blend log loss {ll_b:.4f} vs overall {ll_o:.4f})")

    # calibration of the better predictor
    p, y = (pb, yb) if ll_b <= ll_o else (po, yo)
    which = 'surface-blended' if ll_b <= ll_o else 'overall'
    print(f"\n   Calibration ({which}: does a predicted X% favorite win X%?):")
    print(f"   {'pred band':<14}{'n':>7}{'predicted':>11}{'realized':>10}")
    for lo in np.arange(0.5, 1.0, 0.05):
        hi = lo + 0.05
        m = (p >= lo) & (p < hi)
        if m.sum() == 0:
            continue
        print(f"   {f'{lo:.2f}-{hi:.2f}':<14}{int(m.sum()):>7}{p[m].mean()*100:>10.1f}%{y[m].mean()*100:>9.1f}%")
    gap = abs(p.mean() - y.mean()) * 100
    verdict = "well-calibrated ✅" if gap < 2.0 else ("usable, slight bias" if gap < 4 else "miscalibrated ⚠️")
    print(f"   overall: predicted {p.mean()*100:.1f}% vs realized {y.mean()*100:.1f}%  →  {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', type=int, default=START_YEAR_DEFAULT)
    args = ap.parse_args()

    all_ratings = []
    for label, pattern in SOURCES.items():
        print(f"\n{'='*64}\n🎾 Building {label} Elo (from {pattern}, {args.since}+)\n{'='*64}")
        df = load_matches(pattern, args.since)
        if df.empty:
            print(f"   ⚠️ no matches found for {label}")
            continue
        print(f"   {len(df):,} ITF matches, {df['tourney_date'].min():.0f}–{df['tourney_date'].max():.0f}")
        ratings, preds = build_and_validate(df, label)
        print(f"   {len(ratings):,} players rated")
        report_validation(preds, label)
        all_ratings.append(ratings)

    if all_ratings:
        out = pd.concat(all_ratings, ignore_index=True)
        out.to_csv('itf_elo_ratings.csv', index=False)
        print(f"\n💾 Saved {len(out):,} ratings → itf_elo_ratings.csv")
        for label in SOURCES:
            top = out[out['Tour'] == label].head(5)
            if not top.empty:
                print(f"\n   Top {label}:")
                for _, r in top.iterrows():
                    print(f"      {r['Elo_Overall']:.0f}  {r['Normalized_Name']} "
                          f"(H{r['Elo_Hard']:.0f}/C{r['Elo_Clay']:.0f}, {int(r['Matches'])} matches)")


if __name__ == "__main__":
    main()
