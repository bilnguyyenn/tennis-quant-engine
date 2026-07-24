import pandas as pd
import numpy as np
import random
import re
import os
import difflib

# Deterministic perspective flips so historical_data.csv is reproducible build-to-build
random.seed(42)
from collections import deque
from config import FEATURES, DEFAULT_ELO, DEFAULT_HEIGHT, DEFAULT_AGE
from pipeline import markov_tennis_simulation

# ==========================================
# PURE SACKMANN ELO MATH (NO MULTIPLIERS)
# ==========================================
def expected_elo(rating_a, rating_b):
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

def get_k_factor(matches_played):
    """Sackmann's exact dynamic K-factor."""
    return 250.0 / ((matches_played + 5.0) ** 0.4)

def update_elo(winner_elo, loser_elo, winner_matches, loser_matches):
    exp_w = expected_elo(winner_elo, loser_elo)
    
    k_winner = get_k_factor(winner_matches)
    k_loser = get_k_factor(loser_matches)
    
    new_w = winner_elo + k_winner * (1.0 - exp_w)
    new_l = loser_elo  + k_loser * (0.0 - (1.0 - exp_w))
    
    return new_w, new_l

ELO_HOT_WINDOW = 9   

def compute_hot_elo(match_history):
    elo = DEFAULT_ELO
    matches = 0
    for opp_elo, won in match_history:
        exp = expected_elo(elo, opp_elo)
        k = get_k_factor(matches)
        elo += k * ((1.0 if won else 0.0) - exp)
        matches += 1
    return elo

# ==========================================
# VEGAS ODDS & TRUE DATE MERGE HELPER
# ==========================================
def get_last_word(name, is_td=False):
    n = str(name).lower().replace('-', '').replace('.', '').replace("'", "")
    parts = n.split()
    if not parts: return "unknown"
    if is_td and len(parts) > 1: return parts[-2]
    return parts[-1]

def _first_valid_odds(row, cols):
    """Return the first positive numeric odds among cols (NaN-aware, unlike Series.get)."""
    for c in cols:
        v = row.get(c, np.nan)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if pd.notna(v) and v > 0:
            return v
    return np.nan

def load_vegas_odds_db(start_year=2015, end_year=2026):
    print("🏦 Loading true historical Vegas closing lines and Exact Match Dates...")
    odds_db = {}
    matches_found = 0
    
    for year in range(start_year, end_year + 1):
        for tour in ['atp', 'wta']:
            filepath = f"data/{tour}_odds_{year}.csv"
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath, low_memory=False)
                    for _, r in df.iterrows():
                        try:
                            dt = pd.to_datetime(r['Date'], errors='coerce')
                            if pd.isna(dt): continue
                            y, m = dt.year, dt.month
                            
                            w_name = get_last_word(r['Winner'], is_td=True)
                            l_name = get_last_word(r['Loser'], is_td=True)
                            
                            # Pinnacle (PS) is the sharpest closing line — prefer it over the book average
                            w_odds = _first_valid_odds(r, ['PSW', 'AvgW', 'B365W', 'MaxW'])
                            l_odds = _first_valid_odds(r, ['PSL', 'AvgL', 'B365L', 'MaxL'])
                            
                            if pd.notna(w_odds) and pd.notna(l_odds) and float(w_odds) > 0 and float(l_odds) > 0:
                                prob_w = (1.0 / float(w_odds)) / ((1.0 / float(w_odds)) + (1.0 / float(l_odds)))
                                odds_db[(y, m, w_name, l_name)] = {'prob': prob_w, 'true_date': dt}
                                matches_found += 1
                        except:
                            pass
                except Exception as e:
                    pass
                    
    print(f"✅ Loaded exact Vegas lines & True Dates for {matches_found:,} matches!")
    return odds_db


def load_tml_data(start_year=2005, end_year=2026):
    print(f"📡 Loading deep ATP/WTA/ITF datasets from data_full/ directory ({start_year}-{end_year})...")
    df_list = []
    
    for year in range(start_year, end_year + 1):
        file_variants = [
            f"data_full/atp_matches_{year}.csv",
            f"data_full/atp_matches_qual_chall_{year}.csv",
            f"data_full/atp_matches_futures_{year}.csv",
            f"data_full/wta_matches_{year}.csv",
            f"data_full/wta_matches_qual_itf_{year}.csv"
        ]
        
        for path in file_variants:
            if os.path.exists(path):
                try: 
                    df_list.append(pd.read_csv(path, low_memory=False))
                except Exception: 
                    pass

    if not df_list: 
        raise ValueError("❌ No data files found. Run download_data.py first.")
        
    master_df = pd.concat(df_list, ignore_index=True)
    master_df['tourney_date'] = pd.to_datetime(master_df['tourney_date'], format='%Y%m%d', errors='coerce')
    master_df = master_df.dropna(subset=['tourney_date'])
    
    master_df['match_num'] = pd.to_numeric(master_df['match_num'], errors='coerce').fillna(0)
    master_df = master_df.sort_values(['tourney_date', 'match_num'], ascending=[True, True]).reset_index(drop=True)
    
    master_df['winner_rank'] = pd.to_numeric(master_df['winner_rank'], errors='coerce').fillna(1200.0)
    master_df['loser_rank'] = pd.to_numeric(master_df['loser_rank'], errors='coerce').fillna(1200.0)
    
    print(f"✅ Loaded {len(master_df):,} total matches across all tiers in perfect chronological order!")
    return master_df

def calculate_game_diff(score_str):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper(): return 0, 0
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    if not sets: return 0, 0
    return (sum(int(s[0]) for s in sets) - sum(int(s[1]) for s in sets)), len(sets)

def get_total_games(score_str):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper(): return 20
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    return sum(int(s[0]) + int(s[1]) for s in sets) if sets else 20

def is_deciding_set(score_str):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper() or 'RET' in str(score_str).upper():
        return False
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    if len(sets) == 3 or len(sets) == 5:
        return True
    return False

def parse_score_metrics(score_str, is_winner):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper():
        return 0, 0, 0, 0, 0, 0
    sets = str(score_str).split()
    sets_w, sets_tot, games_w, games_tot, tb_w, tb_tot = 0, 0, 0, 0, 0, 0
    for s in sets:
        m = re.match(r'^(\d+)-(\d+)(?:\((\d+)\))?', s)
        if not m: continue
        w_g, l_g = int(m.group(1)), int(m.group(2))
        sets_tot += 1
        if w_g > l_g: sets_w += 1 if is_winner else 0
        elif l_g > w_g: sets_w += 0 if is_winner else 1
        games_tot += (w_g + l_g)
        games_w += w_g if is_winner else l_g
        if w_g == 7 and l_g == 6:
            tb_tot += 1; tb_w += 1 if is_winner else 0
        elif l_g == 7 and w_g == 6:
            tb_tot += 1; tb_w += 0 if is_winner else 1
    return sets_w, sets_tot, games_w, games_tot, tb_w, tb_tot

def get_phys(name, db):
    name = str(name).lower().strip()
    if name in db: return db[name]
    matches = difflib.get_close_matches(name, db.keys(), n=1, cutoff=0.7)
    if matches: return db[matches[0]]
    return {'height': DEFAULT_HEIGHT, 'hand': 'R', 'dob': None}

def calc_age(match_date, dob):
    if dob is None or pd.isna(dob): return DEFAULT_AGE
    return (match_date - dob).days / 365.25

def calc_clutch(st):
    bp_s = st.get('BPSave%')
    brk = st.get('Brk%')
    spw = st.get('SPW')
    rpw = st.get('RPW')
    if pd.isna(bp_s): bp_s = 60.0
    if pd.isna(brk): brk = 20.0
    if pd.isna(spw): spw = 65.0
    if pd.isna(rpw): rpw = 35.0
    return (bp_s + brk) - (spw + rpw)

def calc_advanced_momentum(player_recent_matches, current_date):
    if not player_recent_matches:
        return 0.5, 0 
        
    valid_matches = [m for m in player_recent_matches if (current_date - m[0]).days < 180]
    if not valid_matches:
        return 0.5, 0
        
    valid_matches = sorted(valid_matches, key=lambda x: x[0], reverse=True)
    
    streak = 0
    current_result = valid_matches[0][3]
    for m in valid_matches:
        if m[3] == current_result:
            streak += 1 if current_result == 1 else -1
        else:
            break
            
    weighted_wins = 0.0
    total_weight = 0.0
    for m in valid_matches:
        days_ago = max(0, (current_date - m[0]).days)
        weight = 0.95 ** days_ago
        weighted_wins += m[3] * weight
        total_weight += weight
        
    ema_mom = weighted_wins / total_weight if total_weight > 0 else 0.5
    return round(ema_mom, 3), streak

def parse_adv_stats(row, prefix):
    opp = 'l_' if prefix == 'w_' else 'w_'
    is_winner = (prefix == 'w_')
    try:
        if pd.isna(row['score']) or 'W/O' in str(row['score']).upper(): return None
        
        sg = float(row[f'{prefix}SvGms'])
        bp_f, bp_s = float(row[f'{prefix}bpFaced']), float(row[f'{prefix}bpSaved'])
        holds = sg - (bp_f - bp_s)
        rg = float(row[f'{opp}SvGms'])
        o_bp_f, o_bp_s = float(row[f'{opp}bpFaced']), float(row[f'{opp}bpSaved'])
        breaks = o_bp_f - o_bp_s
        aces = float(row[f'{prefix}ace'])
        svpt = float(row[f'{prefix}svpt'])
        f_in = float(row[f'{prefix}1stIn'])
        f_w = float(row[f'{prefix}1stWon'])
        s_w  = float(row[f'{prefix}2ndWon'])
        s_in = svpt - f_in
        df   = float(row[f'{prefix}df'])
        spw = f_w + s_w
        spt = svpt
        o_svpt = float(row[f'{opp}svpt'])
        o_f_w = float(row[f'{opp}1stWon'])
        o_s_w = float(row[f'{opp}2ndWon'])
        rpw = o_svpt - (o_f_w + o_s_w)
        rpt = o_svpt
        sets_w, sets_tot, games_w, games_tot, tb_w, tb_tot = parse_score_metrics(row['score'], is_winner)
        win_w, win_tot = 1 if is_winner else 0, 1

        if pd.isna(sg) or sg <= 0 or rg <= 0 or svpt <= 0 or o_svpt <= 0: return None
        return (sg, holds, rg, breaks, aces, svpt, f_in, f_w, s_w, s_in, bp_f, bp_s, df, 
                spw, spt, rpw, rpt, win_w, win_tot, sets_w, sets_tot, games_w, games_tot, tb_w, tb_tot)
    except: return None

def calc_avg(stat_list):
    if not stat_list: 
        return {
            'Hold%': np.nan, 'Brk%': np.nan, 'Ace%': np.nan, '1stIn%': np.nan, '1st%W': np.nan,
            '2nd%W': np.nan, 'BPSave%': np.nan, 'DF%': np.nan, 'SPW': np.nan, 'RPW': np.nan,
            'TPW': np.nan, 'DR': np.nan, 'Win%': np.nan, 'Set%': np.nan, 'Game%': np.nan, 'TB%': np.nan,
            'Matches': 0.0
        }
        
    unzipped = list(zip(*stat_list))
    sg, h, rg, b, ac, svpt, fin, fw, sw, sin_, bpf, bps, df, spw, spt, rpw, rpt, win_w, win_tot, sets_w, sets_tot, games_w, games_tot, tb_w, tb_tot = [sum(x) for x in unzipped]
    
    spw_pct = (spw/spt*100) if spt>0 else np.nan
    rpw_pct = (rpw/rpt*100) if rpt>0 else np.nan
    spl_pct = 100.0 - spw_pct if pd.notna(spw_pct) else np.nan
    
    return {
        'Hold%':   (h/sg*100) if sg>0 else np.nan,
        'Brk%':    (b/rg*100) if rg>0 else np.nan,
        'Ace%':    (ac/svpt*100) if svpt>0 else np.nan,
        '1stIn%':  (fin/svpt*100) if svpt>0 else np.nan,
        '1st%W':   (fw/fin*100) if fin>0 else np.nan,
        '2nd%W':   (sw/sin_*100) if sin_>0 else np.nan,
        'BPSave%': (bps/bpf*100) if bpf>0 else np.nan,
        'DF%':     (df/svpt*100) if svpt>0 else np.nan,
        'SPW':     spw_pct,
        'RPW':     rpw_pct,
        'TPW':     ((spw+rpw)/(spt+rpt)*100) if (spt+rpt)>0 else np.nan,
        'DR':      (rpw_pct / spl_pct) if pd.notna(spl_pct) and spl_pct > 0 else np.nan,
        'Win%':    (win_w/win_tot*100) if win_tot>0 else np.nan,
        'Set%':    (sets_w/sets_tot*100) if sets_tot>0 else np.nan,
        'Game%':   (games_w/games_tot*100) if games_tot>0 else np.nan,
        'TB%':     (tb_w/tb_tot*100) if tb_tot>0 else np.nan,
        'Matches': float(win_tot)
    }

def get_altitude_flag(t_name):
    if pd.isna(t_name) or not t_name: return 0
    name = str(t_name).lower()
    high_alt_cities = ['bogota', 'quito', 'gstaad', 'kitzbuhel', 'madrid', 'chengdu', 'sofia', 
                       'salt lake', 'albuquerque', 'denver', 'calgary', 'mexico city', 
                       'san luis potosi', 'leon', 'morelos', 'aguascalientes', 'medellin', 
                       'cali', 'sao paulo', 'la paz', 'cochabamba', 'sucre', 'aspen']
    return 1 if any(city in name for city in high_alt_cities) else 0

def build_quant_dataset():
    odds_db = load_vegas_odds_db()
    raw_df = load_tml_data()
    
    print("🧬 Loading combined ATP & WTA physical traits & Age profiles...")
    player_db = {}
    
    for p_file in ["data_full/atp_players.csv", "data_full/wta_players.csv"]:
        if os.path.exists(p_file):
            df_p = pd.read_csv(p_file, low_memory=False)
            for _, r in df_p.iterrows():
                fname, lname = str(r.get('name_first', '')), str(r.get('name_last', ''))
                full_name = f"{fname} {lname}".lower().strip()
                hgt = r.get('height', DEFAULT_HEIGHT); hgt = DEFAULT_HEIGHT if pd.isna(hgt) else hgt
                hnd = r.get('hand', 'R'); hnd = 'R' if pd.isna(hnd) or hnd not in ['R', 'L', 'U'] else hnd
                
                dob_raw = r.get('dob', np.nan)
                dob = None
                if pd.notna(dob_raw):
                    try:
                        dob_str = str(int(float(dob_raw)))
                        if len(dob_str) == 8:
                            dob = pd.to_datetime(dob_str, format='%Y%m%d')
                    except: pass

                player_db[full_name] = {'height': hgt, 'hand': hnd, 'dob': dob}
    
    print("🧠 Engineering dynamic features...")
    ytd_o, recent_f, adv_stats, p_names, h2h_tracker = {}, {}, {}, {}, {}
    elo_overall, elo_surface, elo_hotform = {}, {}, {}
    career_matches, career_wins, career_vs_lefty = {}, {}, {}
    fatigue_tracker = {}
    
    career_deciding_matches = {}
    career_deciding_wins = {}
    
    dataset = []
    
    for _, row in raw_df.iterrows():
        yr, tourney_date, surf = row['tourney_date'].year, row['tourney_date'], str(row['surface']).strip()
        month = tourney_date.month
        t_name = str(row.get('tourney_name', 'Unknown'))
        
        # 🛡️ STRICT DATA MODE (Historical): Ignore ITF/Futures matches completely
        level = str(row.get('tourney_level', 'A')).upper()
        if level in ['S', 'F', '15', '25', '35', '50', '75', '100']: 
            continue # This prevents Elo inflation and keeps the data pure!
            
        if level == 'G': tier = 'Grand Slam'
        elif level == 'M': tier = 'Masters 1000'
        elif level == 'C': tier = 'Challenger'
        else: tier = 'Tour'
        
        if surf not in ['Hard', 'Clay', 'Grass']: surf = 'Hard'
        w_id, l_id, w_name, l_name = str(row['winner_id']), str(row['loser_id']), str(row['winner_name']), str(row['loser_name'])
        w_rk, l_rk, sc = row['winner_rank'], row['loser_rank'], row['score']
        
        # 🎯 SACKMANN WALKOVER RULE
        is_walkover = 'W/O' in str(sc).upper() or 'W/O' in w_name.upper()

        w_merge_name = get_last_word(w_name)
        l_merge_name = get_last_word(l_name)
        
        match_data = odds_db.get((yr, month, w_merge_name, l_merge_name))
        if match_data is None: match_data = odds_db.get((yr, month - 1 if month > 1 else 12, w_merge_name, l_merge_name))
        if match_data is None: match_data = odds_db.get((yr, month + 1 if month < 12 else 1, w_merge_name, l_merge_name))
        
        if match_data is not None:
            implied_prob_w = match_data['prob']
            true_match_date = match_data['true_date']
            has_real_odds = True
        else:
            implied_prob_w = None
            has_real_odds = False
            round_str = str(row.get('round', '')).upper()
            offset = 0
            if round_str in ['F']: offset = 6
            elif round_str in ['SF']: offset = 5
            elif round_str in ['QF']: offset = 4
            elif round_str in ['R16']: offset = 3
            elif round_str in ['R32']: offset = 1
            true_match_date = tourney_date + pd.Timedelta(days=offset)
        
        p_names[w_id], p_names[l_id] = w_name, l_name
        if yr not in ytd_o: ytd_o[yr] = {}
        for pid in [w_id, l_id]:
            if pid not in ytd_o[yr]: ytd_o[yr][pid] = [0, 0]
            if pid not in recent_f: recent_f[pid] = []
            if pid not in adv_stats: adv_stats[pid] = {'All': [], 'Hard': [], 'Clay': [], 'Grass': []}
            if pid not in career_matches: 
                career_matches[pid] = 0
                career_wins[pid] = 0
                career_vs_lefty[pid] = [0, 0] 
                career_deciding_matches[pid] = 0 
                career_deciding_wins[pid] = 0    
            if pid not in elo_overall:
                elo_overall[pid] = DEFAULT_ELO
                elo_surface[pid] = {'Hard': DEFAULT_ELO, 'Clay': DEFAULT_ELO, 'Grass': DEFAULT_ELO}
                elo_hotform[pid] = deque(maxlen=ELO_HOT_WINDOW)
            if pid not in fatigue_tracker: fatigue_tracker[pid] = []
            
        h2h_key = tuple(sorted([w_id, l_id]))
        if h2h_key not in h2h_tracker: h2h_tracker[h2h_key] = {w_id: 0, l_id: 0}

        w_ytd = (ytd_o[yr][w_id][0]+2) / (sum(ytd_o[yr][w_id])+4)
        l_ytd = (ytd_o[yr][l_id][0]+2) / (sum(ytd_o[yr][l_id])+4)
        
        w_r21 = [m for m in recent_f[w_id] if (true_match_date - m[0]).days <= 21]
        l_r21 = [m for m in recent_f[l_id] if (true_match_date - m[0]).days <= 21]
        matches_l21_diff_w = len(w_r21) - len(l_r21)
        
        w_mom, w_streak = calc_advanced_momentum(recent_f[w_id], true_match_date)
        l_mom, l_streak = calc_advanced_momentum(recent_f[l_id], true_match_date)
        
        w_deciding_pct = career_deciding_wins[w_id] / career_deciding_matches[w_id] if career_deciding_matches[w_id] > 0 else 0.5
        l_deciding_pct = career_deciding_wins[l_id] / career_deciding_matches[l_id] if career_deciding_matches[l_id] > 0 else 0.5
        
        w_r10 = [m for m in recent_f[w_id] if (true_match_date - m[0]).days < 180][-10:]
        l_r10 = [m for m in recent_f[l_id] if (true_match_date - m[0]).days < 180][-10:]
        w_dom = sum(m[1] for m in w_r10[-5:]) / 5.0 if w_r10 else 0.0
        l_dom = sum(m[1] for m in l_r10[-5:]) / 5.0 if l_r10 else 0.0

        cutoff_date = true_match_date - pd.Timedelta(days=3)
        w_fatigue_mins = sum(mins for d, mins in fatigue_tracker[w_id] if cutoff_date <= d < true_match_date)
        l_fatigue_mins = sum(mins for d, mins in fatigue_tracker[l_id] if cutoff_date <= d < true_match_date)
        fatigue_diff_w = w_fatigue_mins - l_fatigue_mins

        w_surf_stats = adv_stats[w_id][surf] if len(adv_stats[w_id][surf]) > 0 else adv_stats[w_id]['All']
        l_surf_stats = adv_stats[l_id][surf] if len(adv_stats[l_id][surf]) > 0 else adv_stats[l_id]['All']
        
        w_st = calc_avg(w_surf_stats[-50:])
        l_st = calc_avg(l_surf_stats[-50:])
        
        wp, lp = get_phys(w_name, player_db), get_phys(l_name, player_db)
        
        w_age = calc_age(true_match_date, wp['dob'])
        l_age = calc_age(true_match_date, lp['dob'])
        
        w_win_pct = career_wins[w_id] / career_matches[w_id] if career_matches[w_id] > 0 else 0.5
        l_win_pct = career_wins[l_id] / career_matches[l_id] if career_matches[l_id] > 0 else 0.5
        w_vs_lefty_pct = career_vs_lefty[w_id][0] / career_vs_lefty[w_id][1] if career_vs_lefty[w_id][1] > 0 else w_win_pct
        l_vs_lefty_pct = career_vs_lefty[l_id][0] / career_vs_lefty[l_id][1] if career_vs_lefty[l_id][1] > 0 else l_win_pct

        true_lefty_adv_w = 0.0
        if lp['hand'] == 'L' and wp['hand'] == 'R':
            true_lefty_adv_w = w_vs_lefty_pct - w_win_pct
        elif wp['hand'] == 'L' and lp['hand'] == 'R':
            true_lefty_adv_w = -(l_vs_lefty_pct - l_win_pct)
        
        ace_diff_w = (w_st['Ace%'] if pd.notna(w_st['Ace%']) else 0) - (l_st['Ace%'] if pd.notna(l_st['Ace%']) else 0)
        alt_flag = get_altitude_flag(t_name)

        if has_real_odds:
            implied_prob_l = 1.0 - implied_prob_w
            
            markov_w = markov_tennis_simulation(w_st.get('SPW'), w_st.get('RPW'), l_st.get('SPW'), l_st.get('RPW'))
            markov_l = markov_tennis_simulation(l_st.get('SPW'), l_st.get('RPW'), w_st.get('SPW'), w_st.get('RPW'))

            feature_row = {
                'Rank_Diff': np.clip(l_rk - w_rk, -300, 300),
                'Vegas_Implied_Prob_A': implied_prob_w,
                
                'Dom_Diff': np.clip(w_dom - l_dom, -30, 30),
                'YTD_Diff': w_ytd - l_ytd, 
                'Momentum_Diff': np.clip(w_mom - l_mom, -1.0, 1.0),
                'Streak_Diff': np.clip(w_streak - l_streak, -15, 15), 
                'Deciding_Set_Win_Diff': np.clip(w_deciding_pct - l_deciding_pct, -1.0, 1.0), 
                'Fatigue_Diff': np.clip(fatigue_diff_w, -300, 300),
                
                'Matches_L21_Diff': matches_l21_diff_w,
                'Age_Diff': w_age - l_age,
                'Height_Diff': wp['height'] - lp['height'],
                'True_Lefty_Adv': true_lefty_adv_w,
                
                'Alt_Serve_Adv': alt_flag * np.clip(ace_diff_w, -8.0, 8.0),
                
                'Hold_Diff':  w_st['Hold%'] - l_st['Hold%'], 
                'Brk_Diff':   w_st['Brk%'] - l_st['Brk%'],
                'Ace_Diff':   w_st['Ace%'] - l_st['Ace%'],
                '1stIn_Diff': w_st['1stIn%'] - l_st['1stIn%'],
                '1stW_Diff':  w_st['1st%W'] - l_st['1st%W'],
                '2ndW_Diff':  w_st['2nd%W'] - l_st['2nd%W'],
                'DF_Diff':    w_st['DF%'] - l_st['DF%'],
                
                'Clutch_Diff': calc_clutch(w_st) - calc_clutch(l_st),
                
                'SPW_Diff':   w_st['SPW'] - l_st['SPW'],
                'RPW_Diff':   w_st['RPW'] - l_st['RPW'],
                'TPW_Diff':   w_st['TPW'] - l_st['TPW'],
                'DR_Diff':    w_st['DR'] - l_st['DR'],
                
                'Win_Pct_Diff':  w_st['Win%'] - l_st['Win%'],
                'Set_Pct_Diff':  w_st['Set%'] - l_st['Set%'],
                'Game_Pct_Diff': w_st['Game%'] - l_st['Game%'],
                'TB_Pct_Diff':   w_st['TB%'] - l_st['TB%'],

                'H2H_Diff': h2h_tracker[h2h_key][w_id] - h2h_tracker[h2h_key][l_id],
                'Elo_Diff':      np.clip(elo_overall[w_id] - elo_overall[l_id], -400, 400),
                'Elo_Surf_Diff': np.clip(elo_surface[w_id].get(surf, DEFAULT_ELO) - elo_surface[l_id].get(surf, DEFAULT_ELO), -400, 400),
                'Elo_Hot_Diff':  np.clip(compute_hot_elo(elo_hotform[w_id]) - compute_hot_elo(elo_hotform[l_id]), -400, 400),
            }
            
            meta = {
                'Match_Date': true_match_date,
                'Tournament': t_name,
                'Tournament_Tier': tier,
                'Surface': surf,
                'Winner': w_name,
                'Loser': l_name
            }
            
            if random.random() > 0.5:
                feature_row['Player_A'] = w_name
                feature_row['Player_B'] = l_name
                feature_row['Player_A_Won'] = 1
                feature_row['Markov_Prob_A'] = markov_w / 100.0
                dataset.append({**meta, **feature_row})
            else:
                flipped_row = {}
                for key in feature_row:
                    if key in ['Vegas_Implied_Prob_A', 'Markov_Prob_A']: continue
                    if not pd.isna(feature_row.get(key, np.nan)):
                        flipped_row[key] = -feature_row[key]
                    else:
                        flipped_row[key] = np.nan
                flipped_row['Player_A'] = l_name
                flipped_row['Player_B'] = w_name
                flipped_row['Player_A_Won'] = 0
                flipped_row['Vegas_Implied_Prob_A'] = implied_prob_l
                flipped_row['Markov_Prob_A'] = markov_l / 100.0
                dataset.append({**meta, **flipped_row})

        # 🎯 PURE ELO UPDATES (Only if match actually happened)
        if not is_walkover:
            new_w_elo, new_l_elo = update_elo(elo_overall[w_id], elo_overall[l_id], career_matches[w_id], career_matches[l_id])
            elo_overall[w_id], elo_overall[l_id] = new_w_elo, new_l_elo

            if surf in ('Hard', 'Clay', 'Grass'):
                nw_s, nl_s = update_elo(elo_surface[w_id][surf], elo_surface[l_id][surf], career_matches[w_id], career_matches[l_id])
                elo_surface[w_id][surf], elo_surface[l_id][surf] = nw_s, nl_s

            elo_hotform[w_id].append((elo_overall[l_id], True))
            elo_hotform[l_id].append((elo_overall[w_id], False))

        ytd_o[yr][w_id][0] += 1
        ytd_o[yr][l_id][1] += 1
        career_matches[w_id] += 1
        career_matches[l_id] += 1
        career_wins[w_id] += 1
        
        if lp['hand'] == 'L':
            career_vs_lefty[w_id][1] += 1
            career_vs_lefty[w_id][0] += 1 
        if wp['hand'] == 'L':
            career_vs_lefty[l_id][1] += 1
            
        h2h_tracker[h2h_key][w_id] += 1
        g_diff, sets = calculate_game_diff(sc)
        
        w_opp_elo = elo_overall[l_id]
        l_opp_elo = elo_overall[w_id]
        recent_f[w_id].append((true_match_date, g_diff * (w_opp_elo / 1500.0), sets, 1))
        recent_f[l_id].append((true_match_date, -g_diff * (l_opp_elo / 1500.0), sets, 0))
        
        if is_deciding_set(sc):
            career_deciding_matches[w_id] += 1
            career_deciding_matches[l_id] += 1
            career_deciding_wins[w_id] += 1
        
        try:
            match_mins = float(row.get('minutes', np.nan))
            if pd.isna(match_mins) or match_mins <= 0:
                match_mins = get_total_games(sc) * 4.5
        except:
            match_mins = get_total_games(sc) * 4.5
            
        fatigue_tracker[w_id].append((true_match_date, match_mins))
        fatigue_tracker[l_id].append((true_match_date, match_mins))
        
        ws, ls = parse_adv_stats(row, 'w_'), parse_adv_stats(row, 'l_')
        if ws: 
            adv_stats[w_id]['All'].append(ws)
            adv_stats[w_id][surf].append(ws)
        if ls: 
            adv_stats[l_id]['All'].append(ls)
            adv_stats[l_id][surf].append(ls)

    full_df = pd.DataFrame(dataset)

    print(f"\n📊 Dataset stats: {len(full_df):,} rows generated")
    full_df.to_csv('historical_data.csv', index=False)
    print("💾 Saved historical_data.csv mapped with Real Vegas Odds, Exact Dates, 72-Hour True Fatigue, and Altitude Physics!")
    
    print("💾 Exporting Final Internal Elo Ratings for Live Scanner...")
    elo_export = []
    for pid, name in p_names.items():
        elo_export.append({
            'Player': name,
            'Elo_Overall': round(elo_overall.get(pid, 1500.0), 1),
            'Elo_Hard': round(elo_surface[pid]['Hard'], 1),
            'Elo_Clay': round(elo_surface[pid]['Clay'], 1),
            'Elo_Grass': round(elo_surface[pid]['Grass'], 1),
            'Elo_Hot': round(compute_hot_elo(elo_hotform[pid]), 1)
        })
    pd.DataFrame(elo_export).to_csv('player_elo_ratings.csv', index=False)

    print("💾 Exporting Local Advanced Stats Database...")
    export = []
    last_date = pd.to_datetime(raw_df['tourney_date'].max()) + pd.Timedelta(days=7)
    for pid, name in p_names.items():
        mom, _ = calc_advanced_momentum(recent_f[pid], last_date)
        for surf in ['All', 'Hard', 'Clay', 'Grass']:
            if len(adv_stats[pid][surf]) >= 15:
                st = calc_avg(adv_stats[pid][surf][-50:])
                export.append({
                    'Player': name, 'Surface': surf,
                    'Matches': st['Matches'], 'Win%': round(st['Win%'], 1) if pd.notna(st['Win%']) else np.nan,
                    'Set%': round(st['Set%'], 1) if pd.notna(st['Set%']) else np.nan, 
                    'Game%': round(st['Game%'], 1) if pd.notna(st['Game%']) else np.nan,
                    'TB%': round(st['TB%'], 1) if pd.notna(st['TB%']) else np.nan, 'MS': 0,
                    'Hold%': round(st['Hold%'],1) if pd.notna(st['Hold%']) else np.nan, 
                    'Brk%': round(st['Brk%'],1) if pd.notna(st['Brk%']) else np.nan, 
                    'Ace%': round(st['Ace%'],1) if pd.notna(st['Ace%']) else np.nan,
                    '1stIn%': round(st['1stIn%'],1) if pd.notna(st['1stIn%']) else np.nan, 
                    '1st%W': round(st['1st%W'],1) if pd.notna(st['1st%W']) else np.nan,
                    '2nd%W': round(st['2nd%W'],1) if pd.notna(st['2nd%W']) else np.nan,
                    'BPSave%': round(st['BPSave%'],1) if pd.notna(st['BPSave%']) else np.nan, 
                    'DF%': round(st['DF%'],2) if pd.notna(st['DF%']) else np.nan,
                    'SPW': round(st['SPW'], 1) if pd.notna(st['SPW']) else np.nan, 
                    'RPW': round(st['RPW'], 1) if pd.notna(st['RPW']) else np.nan, 
                    'TPW': round(st['TPW'], 1) if pd.notna(st['TPW']) else np.nan, 
                    'DR': round(st['DR'], 2) if pd.notna(st['DR']) else np.nan,
                    'Momentum': round(mom, 2),
                })
    pd.DataFrame(export).to_csv('advanced_player_stats.csv', index=False)
    print("✅ Build Complete!")

if __name__ == "__main__": build_quant_dataset()