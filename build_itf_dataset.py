"""Build the ITF training dataset (same 32 features as the ATP/WTA models).

build_dataset.py only emits a row when it finds Vegas odds for the match, and it
deliberately excludes ITF — so it can't produce ITF training data. This reuses
its (stateless) feature helpers but:
  • loads the ITF/futures match files instead of main-tour,
  • builds a self-contained ITF Elo per gender (no main-tour mixing/inflation),
  • emits a row for every completed match WITHOUT requiring odds (ITF has none),
  • splits men (futures) and women (qual_itf) into separate ITF-M / ITF-W pools.

Output: itf_historical_data.csv with a `Tour` column (ITF-M / ITF-W), Match_Date,
Player_A/Player_B/Player_A_Won, and the 32 config.FEATURES. Feeds the ITF model
training (train on this, no market blend — the model prob IS the fair value).

  python build_itf_dataset.py [--since 2013]
"""

import argparse
import glob
import os
import random
import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from config import FEATURES, DEFAULT_ELO, DEFAULT_HEIGHT, DEFAULT_AGE
from build_dataset import (parse_adv_stats, calc_avg, calc_advanced_momentum, calc_clutch,
                           get_altitude_flag, calculate_game_diff, is_deciding_set,
                           get_total_games, update_elo, compute_hot_elo, ELO_HOT_WINDOW)
from pipeline import markov_tennis_simulation

ITF_TIERS = {'15', '25', '35', '40', '50', '75', '100'}
ROUND_ORDER = {'Q1': 0, 'Q2': 1, 'Q3': 2, 'RR': 3, 'R128': 4, 'R64': 5, 'R32': 6,
               'R16': 7, 'QF': 8, 'SF': 9, 'F': 10}
SOURCES = {'ITF-M': 'data_full/atp_matches_futures_*.csv',
           'ITF-W': 'data_full/wta_matches_qual_itf_*.csv'}
random.seed(42)


def _load(pattern, since):
    frames = []
    for f in glob.glob(pattern):
        yr = re.search(r'(\d{4})', os.path.basename(f))
        if yr and int(yr.group(1)) >= since:
            frames.append(pd.read_csv(f, low_memory=False))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=['winner_name', 'loser_name', 'tourney_date', 'winner_id', 'loser_id'])
    df['tourney_level'] = df['tourney_level'].astype(str).str.strip()
    df = df[df['tourney_level'].isin(ITF_TIERS)].copy()
    df['tdate'] = pd.to_datetime(df['tourney_date'].astype(int).astype(str), format='%Y%m%d', errors='coerce')
    df = df.dropna(subset=['tdate'])
    df['round_rank'] = df['round'].map(ROUND_ORDER).fillna(5).astype(int)
    df['match_num'] = pd.to_numeric(df.get('match_num'), errors='coerce').fillna(0)
    return df.sort_values(['tdate', 'round_rank', 'match_num']).reset_index(drop=True)


def _num(v, default=np.nan):
    try:
        f = float(v)
        return f if not pd.isna(f) else default
    except (TypeError, ValueError):
        return default


def build_pool(df, tour):
    """Replicate build_dataset's stateful feature loop for one ITF gender pool."""
    ytd_o, recent_f, adv_stats, h2h = {}, {}, {}, {}
    elo_overall, elo_surface, elo_hotform = {}, {}, {}
    career_matches, career_wins, career_vs_lefty = {}, {}, {}
    fatigue, deciding_m, deciding_w = {}, {}, {}
    rows = []

    for row in df.itertuples(index=False):
        surf = str(getattr(row, 'surface', 'Hard')).strip()
        if surf not in ('Hard', 'Clay', 'Grass'):
            surf = 'Hard'
        t_name = str(getattr(row, 'tourney_name', ''))
        w_id, l_id = str(row.winner_id), str(row.loser_id)
        w_name, l_name = str(row.winner_name), str(row.loser_name)
        sc = getattr(row, 'score', '')
        is_walkover = 'W/O' in str(sc).upper() or 'W/O' in w_name.upper()

        off = {10: 6, 9: 5, 8: 4, 7: 3, 6: 1}.get(int(getattr(row, 'round_rank', 5)), 0)
        mdate = row.tdate + pd.Timedelta(days=off)

        if w_id not in ytd_o.get(mdate.year, {}):
            ytd_o.setdefault(mdate.year, {})
        for pid in (w_id, l_id):
            ytd_o[mdate.year].setdefault(pid, [0, 0])
            recent_f.setdefault(pid, [])
            adv_stats.setdefault(pid, {'All': [], 'Hard': [], 'Clay': [], 'Grass': []})
            if pid not in career_matches:
                career_matches[pid] = career_wins[pid] = 0
                career_vs_lefty[pid] = [0, 0]
                deciding_m[pid] = deciding_w[pid] = 0
                elo_overall[pid] = DEFAULT_ELO
                elo_surface[pid] = {'Hard': DEFAULT_ELO, 'Clay': DEFAULT_ELO, 'Grass': DEFAULT_ELO}
                elo_hotform[pid] = deque(maxlen=ELO_HOT_WINDOW)
                fatigue[pid] = []
        h2h_key = tuple(sorted([w_id, l_id]))
        h2h.setdefault(h2h_key, {w_id: 0, l_id: 0})
        h2h[h2h_key].setdefault(w_id, 0); h2h[h2h_key].setdefault(l_id, 0)

        # --- dynamic features (pre-match state only) ---
        w_ytd = (ytd_o[mdate.year][w_id][0] + 2) / (sum(ytd_o[mdate.year][w_id]) + 4)
        l_ytd = (ytd_o[mdate.year][l_id][0] + 2) / (sum(ytd_o[mdate.year][l_id]) + 4)
        ml21 = len([m for m in recent_f[w_id] if (mdate - m[0]).days <= 21]) - \
               len([m for m in recent_f[l_id] if (mdate - m[0]).days <= 21])
        w_mom, w_streak = calc_advanced_momentum(recent_f[w_id], mdate)
        l_mom, l_streak = calc_advanced_momentum(recent_f[l_id], mdate)
        w_dpct = deciding_w[w_id] / deciding_m[w_id] if deciding_m[w_id] else 0.5
        l_dpct = deciding_w[l_id] / deciding_m[l_id] if deciding_m[l_id] else 0.5
        w_r10 = [m for m in recent_f[w_id] if (mdate - m[0]).days < 180][-10:]
        l_r10 = [m for m in recent_f[l_id] if (mdate - m[0]).days < 180][-10:]
        w_dom = sum(m[1] for m in w_r10[-5:]) / 5.0 if w_r10 else 0.0
        l_dom = sum(m[1] for m in l_r10[-5:]) / 5.0 if l_r10 else 0.0
        cut = mdate - pd.Timedelta(days=3)
        fat = sum(mn for d, mn in fatigue[w_id] if cut <= d < mdate) - \
              sum(mn for d, mn in fatigue[l_id] if cut <= d < mdate)

        w_ss = adv_stats[w_id][surf] if adv_stats[w_id][surf] else adv_stats[w_id]['All']
        l_ss = adv_stats[l_id][surf] if adv_stats[l_id][surf] else adv_stats[l_id]['All']
        w_st, l_st = calc_avg(w_ss[-50:]), calc_avg(l_ss[-50:])

        w_ht = _num(getattr(row, 'winner_ht', np.nan), DEFAULT_HEIGHT)
        l_ht = _num(getattr(row, 'loser_ht', np.nan), DEFAULT_HEIGHT)
        w_age = _num(getattr(row, 'winner_age', np.nan), DEFAULT_AGE)
        l_age = _num(getattr(row, 'loser_age', np.nan), DEFAULT_AGE)
        w_hand = str(getattr(row, 'winner_hand', 'R'))[:1] or 'R'
        l_hand = str(getattr(row, 'loser_hand', 'R'))[:1] or 'R'

        w_wp = career_wins[w_id] / career_matches[w_id] if career_matches[w_id] else 0.5
        l_wp = career_wins[l_id] / career_matches[l_id] if career_matches[l_id] else 0.5
        w_vl = career_vs_lefty[w_id][0] / career_vs_lefty[w_id][1] if career_vs_lefty[w_id][1] else w_wp
        l_vl = career_vs_lefty[l_id][0] / career_vs_lefty[l_id][1] if career_vs_lefty[l_id][1] else l_wp
        lefty = 0.0
        if l_hand == 'L' and w_hand == 'R':
            lefty = w_vl - w_wp
        elif w_hand == 'L' and l_hand == 'R':
            lefty = -(l_vl - l_wp)
        ace_d = (w_st['Ace%'] if pd.notna(w_st['Ace%']) else 0) - (l_st['Ace%'] if pd.notna(l_st['Ace%']) else 0)
        alt = get_altitude_flag(t_name)
        markov_w = markov_tennis_simulation(w_st.get('SPW'), w_st.get('RPW'), l_st.get('SPW'), l_st.get('RPW'))
        markov_l = markov_tennis_simulation(l_st.get('SPW'), l_st.get('RPW'), w_st.get('SPW'), w_st.get('RPW'))

        feat = {
            'Markov_Prob_A': markov_w / 100.0,
            'Dom_Diff': np.clip(w_dom - l_dom, -30, 30),
            'YTD_Diff': w_ytd - l_ytd,
            'Momentum_Diff': np.clip(w_mom - l_mom, -1.0, 1.0),
            'Streak_Diff': np.clip(w_streak - l_streak, -15, 15),
            'Deciding_Set_Win_Diff': np.clip(w_dpct - l_dpct, -1.0, 1.0),
            'Fatigue_Diff': np.clip(fat, -300, 300),
            'Matches_L21_Diff': ml21,
            'Age_Diff': w_age - l_age,
            'Height_Diff': w_ht - l_ht,
            'True_Lefty_Adv': lefty,
            'Alt_Serve_Adv': alt * np.clip(ace_d, -8.0, 8.0),
            'Hold_Diff': w_st['Hold%'] - l_st['Hold%'],
            'Brk_Diff': w_st['Brk%'] - l_st['Brk%'],
            'Ace_Diff': w_st['Ace%'] - l_st['Ace%'],
            '1stIn_Diff': w_st['1stIn%'] - l_st['1stIn%'],
            '1stW_Diff': w_st['1st%W'] - l_st['1st%W'],
            '2ndW_Diff': w_st['2nd%W'] - l_st['2nd%W'],
            'DF_Diff': w_st['DF%'] - l_st['DF%'],
            'Clutch_Diff': calc_clutch(w_st) - calc_clutch(l_st),
            'SPW_Diff': w_st['SPW'] - l_st['SPW'],
            'RPW_Diff': w_st['RPW'] - l_st['RPW'],
            'TPW_Diff': w_st['TPW'] - l_st['TPW'],
            'DR_Diff': w_st['DR'] - l_st['DR'],
            'Win_Pct_Diff': w_st['Win%'] - l_st['Win%'],
            'Set_Pct_Diff': w_st['Set%'] - l_st['Set%'],
            'Game_Pct_Diff': w_st['Game%'] - l_st['Game%'],
            'TB_Pct_Diff': w_st['TB%'] - l_st['TB%'],
            'H2H_Diff': h2h[h2h_key][w_id] - h2h[h2h_key][l_id],
            'Elo_Diff': np.clip(elo_overall[w_id] - elo_overall[l_id], -400, 400),
            'Elo_Surf_Diff': np.clip(elo_surface[w_id].get(surf, DEFAULT_ELO) - elo_surface[l_id].get(surf, DEFAULT_ELO), -400, 400),
            'Elo_Hot_Diff': np.clip(compute_hot_elo(elo_hotform[w_id]) - compute_hot_elo(elo_hotform[l_id]), -400, 400),
        }
        meta = {'Match_Date': mdate, 'Tour': tour, 'Surface': surf, 'Winner': w_name, 'Loser': l_name}

        if random.random() > 0.5:
            feat.update({'Player_A': w_name, 'Player_B': l_name, 'Player_A_Won': 1})
            rows.append({**meta, **feat})
        else:
            flip = {k: (np.nan if pd.isna(v) else -v) for k, v in feat.items() if k != 'Markov_Prob_A'}
            flip['Markov_Prob_A'] = markov_l / 100.0
            flip.update({'Player_A': l_name, 'Player_B': w_name, 'Player_A_Won': 0})
            rows.append({**meta, **flip})

        # --- state updates (post-match) ---
        if not is_walkover:
            elo_overall[w_id], elo_overall[l_id] = update_elo(
                elo_overall[w_id], elo_overall[l_id], career_matches[w_id], career_matches[l_id])
            if surf in ('Hard', 'Clay', 'Grass'):
                elo_surface[w_id][surf], elo_surface[l_id][surf] = update_elo(
                    elo_surface[w_id][surf], elo_surface[l_id][surf], career_matches[w_id], career_matches[l_id])
            elo_hotform[w_id].append((elo_overall[l_id], True))
            elo_hotform[l_id].append((elo_overall[w_id], False))

        ytd_o[mdate.year][w_id][0] += 1
        ytd_o[mdate.year][l_id][1] += 1
        career_matches[w_id] += 1; career_matches[l_id] += 1
        career_wins[w_id] += 1
        if l_hand == 'L':
            career_vs_lefty[w_id][1] += 1; career_vs_lefty[w_id][0] += 1
        if w_hand == 'L':
            career_vs_lefty[l_id][1] += 1
        h2h[h2h_key][w_id] += 1
        g_diff, sets = calculate_game_diff(sc)
        recent_f[w_id].append((mdate, g_diff * (elo_overall[l_id] / 1500.0), sets, 1))
        recent_f[l_id].append((mdate, -g_diff * (elo_overall[w_id] / 1500.0), sets, 0))
        if is_deciding_set(sc):
            deciding_m[w_id] += 1; deciding_m[l_id] += 1; deciding_w[w_id] += 1
        mins = _num(getattr(row, 'minutes', np.nan))
        if pd.isna(mins) or mins <= 0:
            mins = get_total_games(sc) * 4.5
        fatigue[w_id].append((mdate, mins)); fatigue[l_id].append((mdate, mins))
        ws, ls = parse_adv_stats(row._asdict(), 'w_'), parse_adv_stats(row._asdict(), 'l_')
        if ws:
            adv_stats[w_id]['All'].append(ws); adv_stats[w_id][surf].append(ws)
        if ls:
            adv_stats[l_id]['All'].append(ls); adv_stats[l_id][surf].append(ls)

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', type=int, default=2013)
    args = ap.parse_args()

    all_rows = []
    for tour, pattern in SOURCES.items():
        print(f"🎾 {tour}: loading {pattern} ({args.since}+)...")
        df = _load(pattern, args.since)
        if df.empty:
            print(f"   ⚠️ no matches for {tour}"); continue
        print(f"   {len(df):,} ITF matches → engineering features (this takes a few min)...")
        rows = build_pool(df, tour)
        print(f"   {len(rows):,} feature rows")
        all_rows.extend(rows)

    out = pd.DataFrame(all_rows)
    cols = ['Match_Date', 'Tour', 'Surface', 'Winner', 'Loser', 'Player_A', 'Player_B', 'Player_A_Won'] + list(FEATURES)
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv('itf_historical_data.csv', index=False)
    print(f"\n💾 Saved {len(out):,} rows → itf_historical_data.csv")
    for tour in SOURCES:
        sub = out[out['Tour'] == tour]
        if not sub.empty:
            nan_rate = sub[list(FEATURES)].isna().mean().mean() * 100
            print(f"   {tour}: {len(sub):,} rows, mean feature NaN {nan_rate:.1f}%, "
                  f"win-balance {sub['Player_A_Won'].mean():.3f}")


if __name__ == "__main__":
    main()
