import pandas as pd
import numpy as np
import re
import joblib
import os
import math
import unicodedata
import difflib
import dateutil.parser
from surfaces import map_tournament_surface
from config import FEATURES, DEFAULT_RANK, DEFAULT_ELO, DEFAULT_HEIGHT, DEFAULT_AGE
from calibration import apply_calibrator, apply_blend
from strategy import load_strategy_config


def load_model_bundle(tour):
    """Load a versioned model bundle, falling back to the legacy bare-XGB pickle.

    Bundle dict: {'version', 'model', 'calibrator', 'blend', 'features',
    'train_cutoff', ...}. Legacy pickles are wrapped as version-1 bundles with
    no calibrator/blend so inference degrades gracefully.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bundle_path = os.path.join(base_dir, 'models', f"{tour.lower()}_model_bundle.pkl")
    if os.path.exists(bundle_path):
        bundle = joblib.load(bundle_path)
        if isinstance(bundle, dict) and 'model' in bundle:
            return bundle

    legacy_path = os.path.join(base_dir, f"{tour.lower()}_ml_model.pkl")
    return {
        'version': 1,
        'model': joblib.load(legacy_path),
        'calibrator': None,
        'blend': None,
        'features': list(FEATURES),
        'train_cutoff': None,
    }

# ── ELO HELPERS ──────────────────────────────────────────────────────────────
_elo_cache = None

def _normalize(name):
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    name = re.sub(r'[^a-zA-Z\s]', '', name).lower().strip()
    return ' '.join(name.split())

def load_elo_ratings():
    global _elo_cache
    if _elo_cache is not None:
        return _elo_cache
        
    base_dir = os.path.dirname(os.path.abspath(__file__))
    calc_path = os.path.join(base_dir, 'player_elo_ratings.csv')
    ta_path = os.path.join(base_dir, 'ta_elo_ratings.csv')

    cache = {}
    
    if os.path.exists(calc_path):
        df_calc = pd.read_csv(calc_path)
        for _, row in df_calc.iterrows():
            norm = _normalize(str(row['Player']))
            cache[norm] = {
                'overall': float(row.get('Elo_Overall', DEFAULT_ELO)),
                'Hard':    float(row.get('Elo_Hard',    DEFAULT_ELO)),
                'Clay':    float(row.get('Elo_Clay',    DEFAULT_ELO)),
                'Grass':   float(row.get('Elo_Grass',   DEFAULT_ELO)),
                'hot':     float(row.get('Elo_Hot',     DEFAULT_ELO)),
                'source':  'Calc'
            }

    if os.path.exists(ta_path):
        df_ta = pd.read_csv(ta_path)
        for _, row in df_ta.iterrows():
            norm = _normalize(str(row['Player']))
            if norm not in cache:
                cache[norm] = {'hot': DEFAULT_ELO}
            cache[norm]['overall'] = float(row.get('Elo_Overall', DEFAULT_ELO))
            cache[norm]['Hard'] = float(row.get('Elo_Hard', DEFAULT_ELO))
            cache[norm]['Clay'] = float(row.get('Elo_Clay', DEFAULT_ELO))
            cache[norm]['Grass'] = float(row.get('Elo_Grass', DEFAULT_ELO))
            cache[norm]['source'] = 'TA'

    _elo_cache = cache
    return cache

def get_elo(player_name, surface='All Surfaces', default=DEFAULT_ELO):
    cache = load_elo_ratings()
    norm = _normalize(player_name)
    entry = cache.get(norm)
    
    if not entry:
        keys = list(cache.keys())
        matches = difflib.get_close_matches(norm, keys, n=1, cutoff=0.80)
        entry = cache[matches[0]] if matches else None
        
    if not entry:
        return default, default, default, "N/A"
        
    surf_key_map = {'Hard': 'Hard', 'Clay': 'Clay', 'Grass': 'Grass', 'Indoor Hard': 'Hard'}
    surf_elo = entry.get(surf_key_map.get(surface, 'overall'), entry.get('overall', default))
    hot_elo  = entry.get('hot', default)
    overall_elo = entry.get('overall', default)
    source = entry.get('source', 'Calc')
    
    return overall_elo, surf_elo, hot_elo, source

def get_surface_dynamically(t_name):
    if pd.isna(t_name) or not t_name: return "Hard"
    try:
        if os.path.exists("dynamic_surfaces.csv"):
            df = pd.read_csv("dynamic_surfaces.csv")
            match = df[df["Tournament"].str.lower() == str(t_name).strip().lower()]
            if not match.empty:
                return match.iloc[0]["Surface"]
            
            clean_name = re.sub(r'(?i)\b(challenger|chall\.|chall|ch|m15|w15|m25|w25|w50|w75|w100)\b', '', str(t_name)).strip().lower()
            match = df[df["Tournament"].str.contains(clean_name, case=False, na=False)]
            if not match.empty:
                return match.iloc[0]["Surface"]
    except: pass
    return map_tournament_surface(t_name)

def _parse_date_robust(d):
    if pd.isna(d) or str(d).strip() == "": return pd.NaT
    s = str(d).strip()
    s = re.sub(r'\b(\d{2})$', r'20\1', s)
    try:
        return pd.to_datetime(s)
    except Exception:
        return pd.NaT

def compute_live_hot_elo(player_name: str, recent_df, default: float = DEFAULT_ELO) -> float:
    ELO_HOT_K      = 64
    ELO_HOT_WINDOW = 9

    try:
        if recent_df is None or len(recent_df) == 0: return default
        
        p_clean = str(player_name).strip().lower()
        player_rows = []
        
        for _, row in recent_df.iterrows():
            row_p = str(row.get('Player', '')).strip().lower()
            if row_p == p_clean:
                player_rows.append(row)
                
        if len(player_rows) == 0: return default
        
        pm = pd.DataFrame(player_rows)
        if 'Date' in pm.columns:
            pm['_dt'] = pm['Date'].apply(_parse_date_robust)
            pm = pm.dropna(subset=['_dt']).sort_values('_dt', ascending=True)

        window = pm.tail(ELO_HOT_WINDOW)
        if len(window) == 0: return default

        elo_cache = load_elo_ratings()

        def _opp_overall_elo(opp_name: str) -> float:
            norm = _normalize(str(opp_name))
            entry = elo_cache.get(norm)
            if not entry:
                candidates = list(elo_cache.keys())
                close = difflib.get_close_matches(norm, candidates, n=1, cutoff=0.80)
                entry = elo_cache[close[0]] if close else None
            if entry: return entry['overall']
            return DEFAULT_ELO

        elo = default
        for _, row in window.iterrows():
            opp_elo = _opp_overall_elo(row.get('Opponent', ''))
            res_str = str(row.get('Result', '')).strip().upper()
            won = (res_str == 'W')
            exp = 1.0 / (1.0 + 10 ** ((opp_elo - elo) / 400.0))
            elo += ELO_HOT_K * ((1.0 if won else 0.0) - exp)

        return round(elo, 1)
    except Exception:
        return default

def calculate_implied_probability(american_odds):
    if american_odds == 0: return 0.0
    if american_odds < 0: return (abs(american_odds) / (abs(american_odds) + 100)) * 100
    else: return (100 / (american_odds + 100)) * 100

def parse_wl(wl_str):
    if pd.isna(wl_str): return 0, 0
    nums = re.findall(r'\d+', str(wl_str))
    if len(nums) >= 2: return int(nums[0]), int(nums[1])
    return 0, 0

def parse_game_differential(score_str, result):
    if not score_str or 'W/O' in str(score_str).upper(): return 0 
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    if not sets: return 0
    left_sum = sum(int(s[0]) for s in sets)
    right_sum = sum(int(s[1]) for s in sets)
    res_clean = str(result).strip().upper()
    return left_sum - right_sum if res_clean == 'W' else right_sum - left_sum

def get_estimated_minutes(score_str):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper(): return 90
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    total_games = sum(int(s[0]) + int(s[1]) for s in sets) if sets else 20
    return total_games * 4.5

def engineer_features(recent_df, ytd_df, player_a, player_b, rank_dict, target_surface):
    surface_map = {'All Surfaces': 'Sum.', 'Hard': 'Hard', 'Clay': 'Clay', 'Grass': 'Grass', 'Indoor Hard': 'I.hard'}
    surf_col_name = surface_map.get(target_surface, 'Sum.')
    
    if not recent_df.empty and 'Date' in recent_df.columns:
        recent_df['_dt'] = recent_df['Date'].apply(_parse_date_robust)

    if not recent_df.empty:
        if 'Surface' not in recent_df.columns or recent_df['Surface'].isnull().all():
            recent_df['Surface'] = recent_df['Tournament'].apply(get_surface_dynamically)
        else:
            mask = recent_df['Surface'].isna() | (recent_df['Surface'] == '')
            if mask.any():
                recent_df.loc[mask, 'Surface'] = recent_df.loc[mask, 'Tournament'].apply(get_surface_dynamically)

    ytd_records = []
    
    def strict_match(name_a, name_b):
        return str(name_a).strip().lower() == str(name_b).strip().lower()

    for player in [player_a, player_b]:
        surf_w, surf_l, overall_w, overall_l = 0, 0, 0, 0
        
        if not ytd_df.empty:
            ytd_clean = ytd_df.copy()
            ytd_clean['Player_Clean'] = ytd_clean['Player'].astype(str).str.strip().str.lower()
            p_target = str(player).strip().lower()
            
            p_stats = ytd_clean[(ytd_clean['Player_Clean'] == p_target) & (ytd_clean['Year'].astype(str).str.contains('Total', case=False, na=False))]
            if p_stats.empty:
                p_stats = ytd_clean[(ytd_clean['Player_Clean'] == p_target) & (ytd_clean['Year'].astype(str).str.contains('2026', na=False))]
                
            if not p_stats.empty:
                if 'Sum.' in p_stats.columns: overall_w, overall_l = parse_wl(p_stats['Sum.'].iloc[0])
                if surf_col_name in p_stats.columns: surf_w, surf_l = parse_wl(p_stats[surf_col_name].iloc[0])
                
                if (surf_w + surf_l) == 0 and (overall_w + overall_l) > 0:
                    overall_rate = overall_w / (overall_w + overall_l)
                    blended_rate = (overall_rate + 0.5) / 2
                    surf_w, surf_l = blended_rate * 10, (1.0 - blended_rate) * 10
        
        if (overall_w + overall_l) == 0 and not recent_df.empty:
            p_clean = str(player).strip().lower()
            p_recent = recent_df[recent_df['Player'].astype(str).str.strip().str.lower() == p_clean].copy()
            
            if not p_recent.empty:
                p_recent['Result_Clean'] = p_recent['Result'].astype(str).str.strip().str.upper()
                overall_w = (p_recent['Result_Clean'] == 'W').sum()
                overall_l = (p_recent['Result_Clean'] == 'L').sum()
                
                if target_surface != "All Surfaces":
                    p_surf = p_recent[p_recent['Surface'] == target_surface]
                    surf_w = (p_surf['Result_Clean'] == 'W').sum()
                    surf_l = (p_surf['Result_Clean'] == 'L').sum()
                else:
                    surf_w, surf_l = overall_w, overall_l
        
        overall_matches = overall_w + overall_l
        surf_matches = surf_w + surf_l
        
        if surf_matches == 0: bayesian_win_rate = 0.5
        elif surf_matches < 15:
            surf_wr_raw = surf_w / surf_matches if surf_matches > 0 else 0.5
            overall_wr = overall_w / (overall_w + overall_l) if (overall_w + overall_l) > 0 else 0.5
            surf_weight = surf_matches / 15.0
            bayesian_win_rate = surf_wr_raw * surf_weight + overall_wr * (1.0 - surf_weight)
        else: bayesian_win_rate = surf_w / surf_matches

        ytd_records.append({
            'Player': player, 
            'YTD_Wins': surf_w, 
            'YTD_Losses': surf_l, 
            'Overall_Matches': overall_matches, 
            'YTD_Win_Rate': bayesian_win_rate,
        })
        
    ytd_stats = pd.DataFrame(ytd_records)

    if not recent_df.empty:
        def force_map_name(n):
            if strict_match(n, player_a): return player_a
            if strict_match(n, player_b): return player_b
            return n
        recent_df['Player'] = recent_df['Player'].apply(force_map_name)
        
        if target_surface != "All Surfaces":
            filtered_dfs = []
            for p_name in [player_a, player_b]:
                p_matches = recent_df[recent_df['Player'] == p_name].copy()
                p_surf = p_matches[p_matches['Surface'] == target_surface]
                if not p_surf.empty:
                    filtered_dfs.append(p_surf)
                else:
                    filtered_dfs.append(p_matches)
            if filtered_dfs:
                recent_df = pd.concat(filtered_dfs)

    if recent_df.empty:
        merged = ytd_stats.copy()
        merged['Recent_Matches'] = 0
        merged['Avg_Dominance_Score'] = 0.0
        return merged

    recent_df['Game_Diff'] = recent_df.apply(lambda row: parse_game_differential(row['Score'], row['Result']), axis=1)
    
    recent_df['True_Opp_Elo'] = recent_df['Opponent'].apply(lambda name: get_elo(_normalize(name))[0])
    recent_df['Dominance_Score'] = recent_df['Game_Diff'] * (recent_df['True_Opp_Elo'] / 1500.0)
    
    recent_stats = recent_df.groupby('Player').agg(Recent_Matches=('Result', 'count'), Avg_Dominance_Score=('Dominance_Score', 'mean')).reset_index()

    merged_stats = pd.merge(ytd_stats, recent_stats, on='Player', how='outer')
    merged_stats = merged_stats.fillna({'Recent_Matches': 0, 'Avg_Dominance_Score': 0.0})
    merged_stats['Player'] = pd.Categorical(merged_stats['Player'], categories=[player_a, player_b], ordered=True)
    merged_stats = merged_stats.sort_values('Player').reset_index(drop=True)
    
    return merged_stats

def get_altitude_flag(t_name):
    if pd.isna(t_name) or not t_name: return 0
    name = str(t_name).lower()
    high_alt_cities = ['bogota', 'quito', 'gstaad', 'kitzbuhel', 'madrid', 'chengdu', 'sofia', 
                       'salt lake', 'albuquerque', 'denver', 'calgary', 'mexico city', 
                       'san luis potosi', 'leon', 'morelos', 'aguascalientes', 'medellin', 
                       'cali', 'sao paulo', 'la paz', 'cochabamba', 'sucre', 'aspen']
    return 1 if any(city in name for city in high_alt_cities) else 0

def markov_tennis_simulation(spw_a, rpw_a, spw_b, rpw_b):
    if pd.isna(spw_a): spw_a = 65.0
    if pd.isna(rpw_a): rpw_a = 35.0
    if pd.isna(spw_b): spw_b = 65.0
    if pd.isna(rpw_b): rpw_b = 35.0
    
    p_a = ((spw_a / 100.0) + (1.0 - (rpw_b / 100.0))) / 2.0
    p_b = ((spw_b / 100.0) + (1.0 - (rpw_a / 100.0))) / 2.0
    
    p_a = max(0.1, min(0.9, p_a))
    p_b = max(0.1, min(0.9, p_b))

    def prob_game(p):
        q = 1 - p
        return (p**4) + 4*(p**4)*q + 10*(p**4)*(q**2) + (20*(p**5)*(q**3)) / (p**2 + q**2)

    def prob_tiebreak(pa, pb):
        p = (pa + (1 - pb)) / 2.0 
        q = 1 - p
        prob = sum(math.comb(6+i, i) * (p**7) * (q**i) for i in range(6))
        prob += math.comb(12, 6) * (p**6) * (q**6) * (p**2) / (p**2 + q**2)
        return prob

    g_a = prob_game(p_a)
    g_b = prob_game(p_b)

    def get_set_prob(a_serves_first):
        memo = {}
        def dp(games_a, games_b):
            if games_a == 6 and games_b <= 4: return 1.0
            if games_b == 6 and games_a <= 4: return 0.0
            if games_a == 7 and games_b == 5: return 1.0
            if games_b == 7 and games_a == 5: return 0.0
            if games_a == 6 and games_b == 6: return prob_tiebreak(p_a, p_b)

            state = (games_a, games_b)
            if state in memo: return memo[state]

            is_a_serve = ((games_a + games_b) % 2 == 0) if a_serves_first else ((games_a + games_b) % 2 != 0)
            win_game_prob = g_a if is_a_serve else (1 - g_b)

            ans = win_game_prob * dp(games_a + 1, games_b) + (1 - win_game_prob) * dp(games_a, games_b + 1)
            memo[state] = ans
            return ans
        return dp(0, 0)

    s_a = (get_set_prob(True) + get_set_prob(False)) / 2.0
    match_a = (s_a**2) + 2 * (s_a**2) * (1 - s_a)
    return match_a * 100.0

# ── INSTITUTIONAL IMPUTATION & ALPHA METRICS ──
TOUR_AVG = {
    'Hold%': 75.0, 'Brk%': 20.0, 'Ace%': 5.0, '1stIn%': 60.0,
    '1st%W': 65.0, '2nd%W': 50.0, 'DF%': 4.0, 'BPSave%': 60.0,
    'SPW': 62.0, 'RPW': 38.0, 'TPW': 50.0, 'DR': 1.0,
    'Win%': 50.0, 'Set%': 50.0, 'Game%': 50.0, 'TB%': 50.0
}

def get_stat(adv, key):
    if not adv: return TOUR_AVG.get(key, 0.0)
    val = adv.get(key, np.nan)
    if pd.isna(val): return TOUR_AVG.get(key, 0.0)
    return val

def calc_clutch(adv):
    bps = get_stat(adv, 'BPSave%')
    brk = get_stat(adv, 'Brk%')
    spw = get_stat(adv, 'SPW')
    rpw = get_stat(adv, 'RPW')
    return (bps + brk) - (spw + rpw)

def calc_age(phys):
    if not phys: return DEFAULT_AGE
    dob = phys.get('dob')
    if pd.isna(dob) or not dob: return DEFAULT_AGE
    try:
        if isinstance(dob, str): dob = pd.to_datetime(dob)
        return (pd.Timestamp.now() - dob).days / 365.25
    except:
        return DEFAULT_AGE

# 📈 NEW: EXPONENTIAL MOMENTUM & STREAK PARSER
def calc_advanced_momentum(player_name, rdf):
    if rdf is None or len(rdf) == 0: return 0.5, 0
    p_clean = str(player_name).strip().lower()
    
    pm = rdf[rdf['Player'].astype(str).str.strip().str.lower() == p_clean].copy()
    if pm.empty: return 0.5, 0
    if '_dt' not in pm.columns: return 0.5, 0
    
    pm = pm.dropna(subset=['_dt']).sort_values('_dt', ascending=False)
    
    now = pd.Timestamp.now()
    valid_matches = []
    
    for _, r in pm.iterrows():
        days_ago = (now - r['_dt']).days
        if days_ago < 180:
            won = 1 if str(r['Result']).strip().upper() == 'W' else 0
            valid_matches.append((days_ago, won))
            
    if not valid_matches: return 0.5, 0
    
    streak = 0
    current_result = valid_matches[0][1]
    for m in valid_matches:
        if m[1] == current_result:
            streak += 1 if current_result == 1 else -1
        else:
            break
            
    weighted_wins = 0.0
    total_weight = 0.0
    for days_ago, won in valid_matches:
        weight = 0.95 ** max(0, days_ago)
        weighted_wins += won * weight
        total_weight += weight
        
    ema_mom = weighted_wins / total_weight if total_weight > 0 else 0.5
    return round(ema_mom, 3), streak

# 📈 NEW: DECIDING SET PARSER
def is_deciding_set(score_str):
    if pd.isna(score_str) or 'W/O' in str(score_str).upper() or 'RET' in str(score_str).upper():
        return False
    sets = re.findall(r'(\d+)-(\d+)', str(score_str))
    if len(sets) == 3 or len(sets) == 5:
        return True
    return False

def calc_deciding_set_pct(player_name, rdf):
    if rdf is None or len(rdf) == 0: return 0.5
    p_clean = str(player_name).strip().lower()
    pm = rdf[rdf['Player'].astype(str).str.strip().str.lower() == p_clean]
    if pm.empty: return 0.5
    
    deciding_wins = 0
    deciding_total = 0
    
    for _, r in pm.iterrows():
        if is_deciding_set(r.get('Score', '')):
            deciding_total += 1
            if str(r.get('Result', '')).strip().upper() == 'W':
                deciding_wins += 1
                
    if deciding_total == 0: return 0.5
    return deciding_wins / deciding_total


_ML_MODELS_CACHE = {}

def calculate_ml_probabilities(stats_df, h2h_a, h2h_b, rank_a, rank_b, phys_a, phys_b, adv_a, adv_b, vegas_prob_a, recent_df=None, ytd_df=None, target_surface="All Surfaces", rank_dict=None, tournament_name="Unknown", tour="ATP"):
    global _ML_MODELS_CACHE
    import os

    pA, pB = stats_df.iloc[0], stats_df.iloc[1]

    height_a = phys_a.get('height', DEFAULT_HEIGHT) if phys_a else DEFAULT_HEIGHT
    height_b = phys_b.get('height', DEFAULT_HEIGHT) if phys_b else DEFAULT_HEIGHT
    
    age_a = calc_age(phys_a)
    age_b = calc_age(phys_b)

    true_lefty_adv = 0.0
    hand_a = phys_a.get('hand', 'R') if phys_a else 'R'
    hand_b = phys_b.get('hand', 'R') if phys_b else 'R'
    if hand_a == 'L' and hand_b == 'R': true_lefty_adv = 0.03
    elif hand_a == 'R' and hand_b == 'L': true_lefty_adv = -0.03

    elo_a_overall, elo_a_surf, elo_a_hot, src_a = get_elo(pA['Player'], target_surface)
    elo_b_overall, elo_b_surf, elo_b_hot, src_b = get_elo(pB['Player'], target_surface)

    if recent_df is not None and not recent_df.empty:
        elo_a_hot = compute_live_hot_elo(pA['Player'], recent_df, default=elo_a_hot)
        elo_b_hot = compute_live_hot_elo(pB['Player'], recent_df, default=elo_b_hot)

    # ── FATIGUE & L21 ──
    fatigue_a, fatigue_b = 0, 0
    matches_l21_a, matches_l21_b = 0, 0
    
    if recent_df is not None and not recent_df.empty and '_dt' in recent_df.columns:
        now_date = pd.Timestamp.now()
        cutoff_72h = now_date - pd.Timedelta(days=3)
        cutoff_21d = now_date - pd.Timedelta(days=21)
        
        valid_a = recent_df[recent_df['Player'].astype(str).str.strip().str.lower() == str(pA['Player']).strip().lower()]
        valid_b = recent_df[recent_df['Player'].astype(str).str.strip().str.lower() == str(pB['Player']).strip().lower()]
        
        for _, r in valid_a[valid_a['_dt'] >= cutoff_72h].iterrows():
            fatigue_a += get_estimated_minutes(r.get('Score', ''))
        for _, r in valid_b[valid_b['_dt'] >= cutoff_72h].iterrows():
            fatigue_b += get_estimated_minutes(r.get('Score', ''))
            
        matches_l21_a = len(valid_a[valid_a['_dt'] >= cutoff_21d])
        matches_l21_b = len(valid_b[valid_b['_dt'] >= cutoff_21d])

    fatigue_diff = fatigue_a - fatigue_b
    matches_l21_diff = matches_l21_a - matches_l21_b

    # ── ADVANCED MOMENTUM & STREAK ──
    mom_a, streak_a = calc_advanced_momentum(pA['Player'], recent_df)
    mom_b, streak_b = calc_advanced_momentum(pB['Player'], recent_df)
    
    # ── DECIDING SET TOUGHNESS ──
    deciding_pct_a = calc_deciding_set_pct(pA['Player'], recent_df)
    deciding_pct_b = calc_deciding_set_pct(pB['Player'], recent_df)

    def get_qoc(p_name, rdf):
        try:
            p_clean = str(p_name).strip().lower()
            pm = rdf.copy()
            pm['Player_Clean'] = pm['Player'].astype(str).str.strip().str.lower()
            pm = pm[pm['Player_Clean'] == p_clean]
            if pm.empty: return DEFAULT_RANK
            opps = pm['Opponent'].tolist()
            ranks = [rank_dict.get(_normalize(opp), DEFAULT_RANK) for opp in opps]
            return sum(ranks) / len(ranks) if ranks else DEFAULT_RANK
        except Exception:
            return DEFAULT_RANK

    qoc_a = get_qoc(pA['Player'], recent_df)
    qoc_b = get_qoc(pB['Player'], recent_df)

    step_up_a = max(0, qoc_a - rank_b)
    step_up_b = max(0, qoc_b - rank_a)

    spw_a_raw = get_stat(adv_a, 'SPW')
    rpw_a_raw = get_stat(adv_a, 'RPW')
    spw_b_raw = get_stat(adv_b, 'SPW')
    rpw_b_raw = get_stat(adv_b, 'RPW')

    spw_a_adj = spw_a_raw - (min(step_up_a, 400) / 100.0) * 0.5
    rpw_a_adj = rpw_a_raw - (min(step_up_a, 400) / 100.0) * 0.5
    spw_b_adj = spw_b_raw - (min(step_up_b, 400) / 100.0) * 0.5
    rpw_b_adj = rpw_b_raw - (min(step_up_b, 400) / 100.0) * 0.5

    markov_prob_a = markov_tennis_simulation(spw_a_adj, rpw_a_adj, spw_b_adj, rpw_b_adj)

    tier_warning = False
    if rank_a > 200 and rank_b > 200:
        if step_up_a > 600 or step_up_b > 600: tier_warning = True
    else:
        if step_up_a > 300 or step_up_b > 300: tier_warning = True
        
    ace_diff_w = np.clip(get_stat(adv_a, 'Ace%') - get_stat(adv_b, 'Ace%'), -8.0, 8.0)
    alt_flag = get_altitude_flag(tournament_name)

    features_dict = {
        'Vegas_Implied_Prob_A': vegas_prob_a, 
        'Markov_Prob_A': markov_prob_a / 100.0, 
        
        'Rank_Diff': np.clip((rank_b if rank_b < 1000 else 1000) - (rank_a if rank_a < 1000 else 1000), -300, 300),
        'Elo_Diff':      np.clip(elo_a_overall - elo_b_overall, -400, 400),
        'Elo_Surf_Diff': np.clip(elo_a_surf    - elo_b_surf,    -400, 400),
        'Elo_Hot_Diff':  np.clip(elo_a_hot     - elo_b_hot,     -400, 400),
        'Dom_Diff':      np.clip(pA['Avg_Dominance_Score'] - pB['Avg_Dominance_Score'], -30, 30), 
        'YTD_Diff':      np.clip(pA['YTD_Win_Rate'] - pB['YTD_Win_Rate'], -1.0, 1.0), 
        'Momentum_Diff': np.clip(mom_a - mom_b, -1.0, 1.0),
        'Streak_Diff':   np.clip(streak_a - streak_b, -15, 15), 
        
        'Fatigue_Diff':  np.clip(fatigue_diff, -300, 300),
        'Matches_L21_Diff': np.clip(matches_l21_diff, -15, 15),
        'Age_Diff':      np.clip(age_a - age_b, -20.0, 20.0),
        'Height_Diff':   np.clip(height_a - height_b, -20.0, 20.0),
        'True_Lefty_Adv': true_lefty_adv,
        'H2H_Diff':      np.clip(h2h_a - h2h_b, -5, 5), 
        
        'Alt_Serve_Adv': alt_flag * np.clip(ace_diff_w, -8.0, 8.0),
        
        'Hold_Diff':  np.clip(get_stat(adv_a, 'Hold%') - get_stat(adv_b, 'Hold%'), -12.0, 12.0),
        'Brk_Diff':   np.clip(get_stat(adv_a, 'Brk%') - get_stat(adv_b, 'Brk%'), -10.0, 10.0),
        'Ace_Diff':   ace_diff_w,
        '1stIn_Diff': np.clip(get_stat(adv_a, '1stIn%') - get_stat(adv_b, '1stIn%'), -15.0, 15.0),
        '1stW_Diff':  np.clip(get_stat(adv_a, '1st%W') - get_stat(adv_b, '1st%W'), -15.0, 15.0),
        '2ndW_Diff':  np.clip(get_stat(adv_a, '2nd%W') - get_stat(adv_b, '2nd%W'), -15.0, 15.0),
        'DF_Diff':    np.clip(get_stat(adv_a, 'DF%') - get_stat(adv_b, 'DF%'), -5.0, 5.0),
        
        'Clutch_Diff': np.clip(calc_clutch(adv_a) - calc_clutch(adv_b), -20.0, 20.0),
        'Deciding_Set_Win_Diff': np.clip(deciding_pct_a - deciding_pct_b, -1.0, 1.0),
        
        'SPW_Diff':  np.clip(get_stat(adv_a, 'SPW') - get_stat(adv_b, 'SPW'), -15.0, 15.0),
        'RPW_Diff':  np.clip(get_stat(adv_a, 'RPW') - get_stat(adv_b, 'RPW'), -15.0, 15.0),
        'TPW_Diff':  np.clip(get_stat(adv_a, 'TPW') - get_stat(adv_b, 'TPW'), -10.0, 10.0),
        'DR_Diff':   np.clip(get_stat(adv_a, 'DR') - get_stat(adv_b, 'DR'), -0.5, 0.5),
        
        'Win_Pct_Diff':  np.clip(get_stat(adv_a, 'Win%') - get_stat(adv_b, 'Win%'), -30.0, 30.0),
        'Set_Pct_Diff':  np.clip(get_stat(adv_a, 'Set%') - get_stat(adv_b, 'Set%'), -25.0, 25.0),
        'Game_Pct_Diff': np.clip(get_stat(adv_a, 'Game%') - get_stat(adv_b, 'Game%'), -15.0, 15.0),
        'TB_Pct_Diff':   np.clip(get_stat(adv_a, 'TB%') - get_stat(adv_b, 'TB%'), -20.0, 20.0),
    }

    features = pd.DataFrame([features_dict], columns=FEATURES)
    
    importances_dict = {}
    prob_a = 50.0
    prob_a_raw_pct = 50.0
    prob_a_cal_pct = 50.0
    blend_applied = False
    model_version = None
    train_cutoff = None

    try:
        if tour not in _ML_MODELS_CACHE:
            _ML_MODELS_CACHE[tour] = load_model_bundle(tour)

        bundle = _ML_MODELS_CACHE[tour]
        model = bundle['model']
        model_version = bundle.get('version')
        train_cutoff = bundle.get('train_cutoff')

        import feature_prep
        features_imputed = feature_prep.model_matrix(features, bundle)

        p_raw = float(model.predict_proba(features_imputed)[0][1])
        p_cal = float(apply_calibrator(p_raw, bundle.get('calibrator')))

        # Blend calibrated model prob with the vig-free market prob when enabled
        # and a sane market price exists. vegas_prob_a arrives as a 0-1 fraction.
        p_final = p_cal
        use_blend = load_strategy_config().get('use_market_blend', True)
        if use_blend and bundle.get('blend') is not None and vegas_prob_a is not None:
            try:
                mkt = float(vegas_prob_a)
                if 0.0 < mkt < 1.0:
                    p_final = float(apply_blend(p_cal, mkt, bundle['blend']))
                    blend_applied = True
            except (TypeError, ValueError):
                pass

        prob_a_raw_pct = p_raw * 100.0
        prob_a_cal_pct = p_cal * 100.0
        # Calibrator handles extremes; keep only a sanity clamp
        prob_a = max(min(p_final * 100.0, 99.0), 1.0)

        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            importances_dict = {feat: round(imp * 100, 1) for feat, imp in zip(features.columns, importances)}

    except Exception as e:
        print(f"Failed to load {tour} model: {e}")

    return {
        'ml_prediction': (round(prob_a, 1), round(100.0 - prob_a, 1)),
        'ml_prediction_raw': (round(prob_a_raw_pct, 1), round(100.0 - prob_a_raw_pct, 1)),
        'ml_prediction_calibrated': (round(prob_a_cal_pct, 1), round(100.0 - prob_a_cal_pct, 1)),
        'blend_applied': blend_applied,
        'model_version': model_version,
        'train_cutoff': train_cutoff,
        'h2h_played': True,
        'importances': importances_dict,
        'momentum_a': mom_a,
        'momentum_b': mom_b,
        'streak_a': streak_a,
        'streak_b': streak_b,
        'deciding_pct_a': deciding_pct_a,
        'deciding_pct_b': deciding_pct_b,
        'fatigue_a': fatigue_a,
        'fatigue_b': fatigue_b,
        'age_a': age_a,
        'age_b': age_b,
        'clutch_a': calc_clutch(adv_a),
        'clutch_b': calc_clutch(adv_b),
        'matches_l21_a': matches_l21_a,
        'matches_l21_b': matches_l21_b,
        'hot_elo_a': elo_a_hot,
        'hot_elo_b': elo_b_hot,
        'surf_elo_a': elo_a_surf,
        'surf_elo_b': elo_b_surf,
        'overall_elo_a': elo_a_overall,
        'overall_elo_b': elo_b_overall,
        'elo_source_a': src_a,
        'elo_source_b': src_b,
        'tier_warning': tier_warning,
        'is_altitude': alt_flag == 1
    }