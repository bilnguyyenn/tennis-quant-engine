import logging
# Suppress annoying Streamlit caching warnings when running as a background script
logging.getLogger("streamlit").setLevel(logging.ERROR)

import os
import time
import json
import traceback
import requests
import pandas as pd
import numpy as np
import joblib
import re
import unicodedata
import difflib
from datetime import datetime

# Import your existing engine components
from scraper import scrape_h2h_data, scrape_metadata, get_local_advanced_stats
from pipeline import engineer_features, calculate_ml_probabilities
from rankings import get_live_atp_rankings, get_player_rank
from surfaces import map_tournament_surface
from config import DEFAULT_RANK, DEFAULT_HEIGHT, DEFAULT_AGE, DEFAULT_ELO
from kalshi_client import KalshiApiClient

# ======================================================================
# ⚙️ BOT SETTINGS
# ======================================================================
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")  # export DISCORD_WEBHOOK_URL=... (never hardcode)
SCAN_INTERVAL_MINUTES = 15

# Fund Management
CURRENT_BANKROLL = 1003.85
BET_SIZING_STRATEGY = "QUARTER_KELLY" # Options: "FLAT", "QUARTER_KELLY", "HALF_KELLY", "FULL_KELLY"
BASE_BET_SIZE = 10.00                 # Only used if strategy is "FLAT"

# Strategy thresholds — single source of truth: strategy_config.json
import strategy as strat
from strategy import load_strategy_config
_STRAT_CFG = load_strategy_config()
MIN_CONFIDENCE = _STRAT_CFG["min_confidence"]
MIN_EDGE = _STRAT_CFG["min_edge"]
MAX_EDGE = _STRAT_CFG["max_edge"]
MIN_VEGAS_PROB = _STRAT_CFG["min_market_prob"]
MAX_VEGAS_PROB = _STRAT_CFG["max_market_prob"]

STRICT_DATA_MODE = True
# ======================================================================

PLAYER_ALIASES = {
    "coco gauff": "Cori Gauff",
    "stan wawrinka": "Stanislas Wawrinka",
    "paula badosa": "Paula Badosa Gibert",
    "victoria azarenka": "Viktoria Azarenka",
    "j.j. wolf": "J.j. Wolf",
    "jj wolf": "J.j. Wolf",
    "lesya tsurenko": "Lesia Tsurenko",
    "diego schwartzman": "Diego Sebastian Schwartzman",
    "daniel elahi galan": "Daniel Elahi Galan Riveros",
    "sasha zverev": "Alexander Zverev",
    "alex de minaur": "Alex De Minaur"
}

def apply_alias(name):
    if not name: return name
    return PLAYER_ALIASES.get(name.lower().strip(), name)

# --- STRICT DATA MODE HELPERS ---
def _normalize(name):
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', name.lower().strip())

_player_db_cache = {}

def is_player_valid(player_name, ta_set, rk_set, check_ta, check_rk):
    if player_name in _player_db_cache:
        return _player_db_cache[player_name]
        
    norm_name = _normalize(player_name)
    input_parts = set(norm_name.split())
    
    def check_db(db_set):
        if norm_name in db_set: 
            return True
        for db_name in db_set:
            db_parts = set(db_name.split())
            if input_parts.issubset(db_parts) or db_parts.issubset(input_parts):
                return True
        return False

    in_ta = check_db(ta_set) if check_ta else True
    in_rk = check_db(rk_set) if check_rk else True
    
    is_valid = in_ta and in_rk
    _player_db_cache[player_name] = is_valid
    return is_valid

# --- MATH HELPERS ---
def american_to_decimal(odds):
    if odds == 0: return 2.0
    if odds > 0: return (odds / 100.0) + 1.0
    return (100.0 / abs(odds)) + 1.0

def get_true_implied_probabilities(odds_a, odds_b):
    if odds_a == 0 or odds_b == 0: return 0.5, 0.5
    p_a = 1.0 / american_to_decimal(odds_a)
    p_b = 1.0 / american_to_decimal(odds_b)
    low, high = 0.0, 10.0
    for _ in range(50):
        k = (low + high) / 2.0
        if (p_a**k + p_b**k) > 1.0: low = k
        else: high = k
    return p_a**high, p_b**high

def cents_to_american_str(cents):
    try:
        c = float(str(cents).replace('¢', ''))
        if c <= 0 or c >= 100: return "N/A"
        if abs(c - 50.0) < 0.01: return "+100"
        if c > 50.0: return f"-{int(round((c / (100.0 - c)) * 100.0))}"
        else: return f"+{int(round(((100.0 - c) / c) * 100.0))}"
    except: return "N/A"

def generate_tt_slug(name):
    n = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    n = re.sub(r'[^a-zA-Z\s\-]', '', n).strip()
    n = re.sub(r'[\s\-]+', '-', n)
    return '-'.join(part.capitalize() for part in n.split('-') if part)

def _detect_tour_for_stats(player_name, rank_dict=None):
    try:
        gr = pd.read_csv("global_rankings.csv").dropna(subset=['Normalized_Name'])
        
        name_clean = ''.join(c for c in unicodedata.normalize('NFD', player_name) if unicodedata.category(c) != 'Mn')
        norm = re.sub(r'[^a-zA-Z\s]', '', name_clean).lower().strip()
        norm = ' '.join(norm.split()) # Fixes double spacing issues
        
        # 1. Try Exact Match
        exact_match = gr[gr['Normalized_Name'].str.lower().str.strip() == norm]
        if not exact_match.empty:
            return str(exact_match.iloc[0].get('Tour', 'ATP')).upper()
            
        # 2. Try Fuzzy Match (Catches missing initials, slight misspellings)
        import difflib
        db_names = gr['Normalized_Name'].astype(str).str.lower().str.strip().tolist()
        matches = difflib.get_close_matches(norm, db_names, n=1, cutoff=0.8)
        if matches:
            fuzzy_match = gr[gr['Normalized_Name'].str.lower().str.strip() == matches[0]]
            return str(fuzzy_match.iloc[0].get('Tour', 'ATP')).upper()
            
    except Exception:
        pass
        
    return 'ATP'

def load_physical_db():
    player_db = {}
    for p_file in ["data_full/atp_players.csv", "data_full/wta_players.csv"]:
        if os.path.exists(p_file):
            df = pd.read_csv(p_file, low_memory=False)
            for _, row in df.iterrows():
                fname, lname = str(row.get('name_first', '')), str(row.get('name_last', ''))
                name = f"{fname} {lname}".lower().strip()
                height = row.get('height', DEFAULT_HEIGHT)
                height = DEFAULT_HEIGHT if pd.isna(height) else height
                hand = row.get('hand', 'R')
                hand = 'R' if pd.isna(hand) or hand not in ['R', 'L', 'U'] else hand
                
                dob_raw = row.get('dob', np.nan)
                dob = None
                if pd.notna(dob_raw):
                    try:
                        dob_str = str(int(float(dob_raw)))
                        if len(dob_str) == 8:
                            dob = pd.to_datetime(dob_str, format='%Y%m%d')
                    except: pass
                
                player_db[name] = {'height': height, 'hand': hand, 'dob': dob}
    return player_db

def calculate_recommended_bet(ai_prob_pct, implied_prob, bankroll):
    p = ai_prob_pct / 100.0
    q = 1.0 - p
    
    if BET_SIZING_STRATEGY == "FLAT":
        return f"${BASE_BET_SIZE:.2f} (Flat)"
        
    actual_decimal_odds = 1.0 / (implied_prob * 1.02) # 2% Vig
    b = actual_decimal_odds - 1.0 
    
    kelly_pct = ((b * p) - q) / b
    if kelly_pct <= 0: return "$0.00 (PASS)"
        
    if BET_SIZING_STRATEGY == "QUARTER_KELLY":
        adj_kelly_pct = kelly_pct * 0.25
    elif BET_SIZING_STRATEGY == "HALF_KELLY":
        adj_kelly_pct = kelly_pct * 0.50
    elif BET_SIZING_STRATEGY == "FULL_KELLY":
        adj_kelly_pct = kelly_pct * 1.0
    else:
        return f"${BASE_BET_SIZE:.2f} (Flat)"
    
    # 10% Max cap (Matching app.py)
    adj_kelly_pct = min(adj_kelly_pct, 0.10)
    rec_bet = bankroll * adj_kelly_pct
    return f"${rec_bet:.2f} ({adj_kelly_pct*100:.2f}%)"

def format_tale_of_tape(stats):
    """Creates a clean, multiline string for the Discord embed to display advanced stats."""
    return (
        f"`Rank: {stats['Rank']:<4} | Elo: {int(stats['Elo']):<4} | YTD: {stats['YTD']:<5} | Age: {stats['Age']:.1f}`\n"
        f"`Hold: {stats['Hold']:<4.1f}% | Brk: {stats['Break']:<4.1f}% | Dom: {stats['Dom']:<4.2f} | Clt: {stats['Clutch']:+.1f}`\n"
        f"`Strk: {stats['Streak']:<+4d} | L21: {stats['L21']:<4} | 3rd: {stats['Deciding']:<4.1f}% | Min: {int(stats['Mins'])}m`"
    )

def send_discord_alert(match_data):
    if not DISCORD_WEBHOOK_URL or "PASTE_YOUR" in DISCORD_WEBHOOK_URL:
        print("⚠️ Discord Webhook not set! Skipping alert.")
        return

    fav_name = match_data['Pick']
    dog_name = match_data['Fade']
    
    embed = {
        "title": f"🚨 OPTIMIZED EDGE DETECTED: {fav_name} vs {dog_name}",
        "url": match_data['URL'],
        "color": 3066993, 
        "fields": [
            {"name": "👑 AI Pick", "value": f"**{fav_name}**", "inline": True},
            {"name": "🎯 Edge", "value": f"**+{match_data['Edge']:.1f}%**", "inline": True},
            {"name": "🎾 Surface", "value": match_data['Surface'], "inline": True},
            
            {"name": "🧠 AI True Prob", "value": f"{match_data['AI_Prob']:.1f}%", "inline": True},
            {"name": "🎰 True Implied (Vig-Free)", "value": f"{match_data['Vegas_Prob']:.1f}% (Kalshi: {match_data['Vegas_Odds']})", "inline": True},
            {"name": "💰 Recommended Bet", "value": f"**{match_data['Rec_Bet']}**", "inline": True},
            
            # --- NEW TALE OF THE TAPE SECTION ---
            {"name": f"🥊 Tale of the Tape: {fav_name}", "value": format_tale_of_tape(match_data['Stats_Pick']), "inline": False},
            {"name": f"🥊 Tale of the Tape: {dog_name}", "value": format_tale_of_tape(match_data['Stats_Fade']), "inline": False},
            
            {"name": "⏰ Match Starts", "value": match_data['Starts'], "inline": True},
            {"name": "🔗 Quick Links", "value": f"[Kalshi Market]({match_data['URL']}) • [TennisTonic H2H]({match_data['TT_URL']})", "inline": True}
        ],
        "footer": {"text": "Quant Tennis Engine • Auto-Scanner"}
    }
    
    payload = {"embeds": [embed]}
    try:
        requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=15)
        print(f"✉️ Sent Discord alert for {fav_name}!")
    except Exception as e:
        print(f"❌ Failed to send Discord alert: {e}")

def run_scanner():
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🚀 Waking up Auto-Scanner...")
    
    notified_file = "notified_matches.json"
    if os.path.exists(notified_file):
        with open(notified_file, 'r') as f:
            notified_tickers = json.load(f)
    else:
        notified_tickers = []

    print("📡 Fetching Kalshi Markets...")
    client = KalshiApiClient(timeout=20, max_retries=3)
    events_response = client.get_tennis_events(max_pages=20, verbose=False)
    if not events_response.success or not events_response.data:
        print("⚠️ No Kalshi events found.")
        return

    markets_response = client.extract_tennis_markets(events_response.data, min_price_cents=10, max_price_cents=90, verbose=False)
    if not markets_response.success or not markets_response.data:
        print("⚠️ No valid markets extracted.")
        return
        
    markets = markets_response.data
    rank_dict = get_live_atp_rankings()
    player_db = load_physical_db()
    
    # --- LOAD STRICT DATA DBs ---
    ta_players, ranked_players = set(), set()
    ta_exists = os.path.exists('ta_elo_ratings.csv')
    rk_exists = os.path.exists('global_rankings.csv')
    if STRICT_DATA_MODE:
        if ta_exists:
            ta_df = pd.read_csv('ta_elo_ratings.csv')
            ta_players = set(ta_df['Normalized_Name'].dropna().apply(_normalize))
        if rk_exists:
            rk_df = pd.read_csv('global_rankings.csv')
            ranked_players = set(rk_df['Normalized_Name'].dropna().apply(_normalize))
            
    summary_rows = [] 
    
    def build_stat_dict(name, rank, elo, wl, age, adv, clutch, streak, l21, deciding, mins):
        return {
            "Rank": rank if rank != DEFAULT_RANK else "UnRk",
            "Elo": elo, "YTD": wl, "Age": age, "Hold": adv.get('Hold%', 0), 
            "Break": adv.get('Brk%', 0), "Dom": adv.get('DR', 1.0), "Clutch": clutch, 
            "Streak": int(streak), "L21": int(l21), "Deciding": deciding * 100.0, "Mins": mins
        }
    
    for market in markets:
        ticker = market.ticker

        p1_name = apply_alias(market.player1.name)
        p2_name = apply_alias(market.player2.name)
        
        if STRICT_DATA_MODE:
            if not is_player_valid(p1_name, ta_players, ranked_players, ta_exists, rk_exists) or \
               not is_player_valid(p2_name, ta_players, ranked_players, ta_exists, rk_exists):
                continue

        yes_cents, no_cents = market.yes_price_cents, market.no_price_cents
        american_p1 = cents_to_american_str(yes_cents)
        american_p2 = cents_to_american_str(no_cents)
        p1_prob, p2_prob = get_true_implied_probabilities(int(american_p1.replace('+','')), int(american_p2.replace('+','')))
        
        if not ((MIN_VEGAS_PROB <= p1_prob <= MAX_VEGAS_PROB) or (MIN_VEGAS_PROB <= p2_prob <= MAX_VEGAS_PROB)):
            continue
            
        print(f"🔍 Analyzing: {p1_name} vs {p2_name}")
        p1_slug = generate_tt_slug(p1_name)
        p2_slug = generate_tt_slug(p2_name)
        
        tt_url_1 = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
        recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_1)
        active_url = tt_url_1
        
        if recent_df.empty and ytd_df.empty:
            tt_url_2 = f"https://tennistonic.com/head-to-head-compare/{p2_slug}-Vs-{p1_slug}/"
            recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_2)
            active_url = tt_url_2
            
        if recent_df.empty and ytd_df.empty:
            continue

        meta = scrape_metadata(active_url)
        predicted_surface = meta.get('surface')
        if not predicted_surface or predicted_surface not in ["Hard", "Clay", "Grass", "Indoor Hard"]:
            surface_guess = map_tournament_surface(meta.get('tourney_name', ''))
            predicted_surface = surface_guess if surface_guess in ["Hard", "Clay", "Grass", "Indoor Hard"] else "All Surfaces"
            
        stats_df = engineer_features(recent_df, ytd_df, scraped_p1, scraped_p2, rank_dict, predicted_surface)
        if len(stats_df) < 2: continue
        
        player_a, player_b = stats_df.iloc[0], stats_df.iloc[1]
        
        phys_a = player_db.get(player_a['Player'].lower().strip(), {'height': DEFAULT_HEIGHT, 'hand': 'R', 'dob': None})
        phys_b = player_db.get(player_b['Player'].lower().strip(), {'height': DEFAULT_HEIGHT, 'hand': 'R', 'dob': None})
        
        sim_a = difflib.SequenceMatcher(None, p1_name.lower(), player_a['Player'].lower()).ratio()
        sim_b = difflib.SequenceMatcher(None, p1_name.lower(), player_b['Player'].lower()).ratio()
        kalshi_p1_is_player_a = sim_a > sim_b
        
        url_a = p1_url if kalshi_p1_is_player_a else p2_url
        url_b = p2_url if kalshi_p1_is_player_a else p1_url
        
        adv_a = get_local_advanced_stats(player_a['Player'], predicted_surface, recent_df=recent_df, player_url=url_a)
        adv_b = get_local_advanced_stats(player_b['Player'], predicted_surface, recent_df=recent_df, player_url=url_b)
        
        if kalshi_p1_is_player_a:
            h2h_a, h2h_b = meta.get('h2h_1', 0), meta.get('h2h_2', 0)
        else: 
            h2h_a, h2h_b = meta.get('h2h_2', 0), meta.get('h2h_1', 0)
            
        p1_rank = get_player_rank(player_a['Player'], rank_dict, default=DEFAULT_RANK)
        p2_rank = get_player_rank(player_b['Player'], rank_dict, default=DEFAULT_RANK)
        
        if STRICT_DATA_MODE:
            if p1_rank == DEFAULT_RANK or p2_rank == DEFAULT_RANK: continue
            if 'COMPUTED' in adv_a.get('_source', '') or 'HARDCODED' in adv_a.get('_source', ''): continue
            if 'COMPUTED' in adv_b.get('_source', '') or 'HARDCODED' in adv_b.get('_source', ''): continue
            
        # 100% Foolproof Tour Routing via Kalshi Ticker
        ticker_str = market.ticker.upper()
        if "WTA" in ticker_str or "ITFW" in ticker_str:
            tour_detected = "WTA"
        else:
            tour_detected = "ATP"
        
        try:
            ml_results = calculate_ml_probabilities(
                stats_df, h2h_a, h2h_b, p1_rank, p2_rank, 
                phys_a, phys_b, adv_a, adv_b, vegas_prob_a=p1_prob if kalshi_p1_is_player_a else p2_prob, 
                recent_df=recent_df, ytd_df=ytd_df, target_surface=predicted_surface, rank_dict=rank_dict,
                tournament_name=meta.get('tourney_name', ''), tour=tour_detected
            )
            prob_a, prob_b = ml_results['ml_prediction']
            
            if STRICT_DATA_MODE:
                if ml_results.get('elo_source_a', 'Calc') != 'TA' or ml_results.get('elo_source_b', 'Calc') != 'TA':
                    continue
                    
            # Pull WL strings for display
            wl_a, wl_b = "0-0", "0-0"
            if not ytd_df.empty and 'Sum.' in ytd_df.columns:
                for _, r in ytd_df.iterrows():
                    if player_a['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_a = str(r.get('Sum.', '0-0'))
                    elif player_b['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_b = str(r.get('Sum.', '0-0'))
            if wl_a == "0-0" and pd.notna(stats_df.iloc[0]['YTD_Wins']): wl_a = f"{int(stats_df.iloc[0]['YTD_Wins'])}-{int(stats_df.iloc[0]['YTD_Losses'])}"
            if wl_b == "0-0" and pd.notna(stats_df.iloc[1]['YTD_Wins']): wl_b = f"{int(stats_df.iloc[1]['YTD_Wins'])}-{int(stats_df.iloc[1]['YTD_Losses'])}"
            
            implied_a = p1_prob if kalshi_p1_is_player_a else p2_prob
            implied_b = p2_prob if kalshi_p1_is_player_a else p1_prob
            
            # NET edges against each side's raw Kalshi ask — same gate as app/optimizer
            ask_a = (market.yes_ask_cents if kalshi_p1_is_player_a else market.no_ask_cents) or 0
            ask_b = (market.no_ask_cents if kalshi_p1_is_player_a else market.yes_ask_cents) or 0
            edge_a = strat.net_edge(prob_a / 100.0, ask_a / 100.0, _STRAT_CFG) if ask_a > 1 else (prob_a / 100.0) - implied_a
            edge_b = strat.net_edge(prob_b / 100.0, ask_b / 100.0, _STRAT_CFG) if ask_b > 1 else (prob_b / 100.0) - implied_b

            is_opt_a = (MIN_EDGE <= edge_a <= MAX_EDGE) and (MIN_VEGAS_PROB <= implied_a <= MAX_VEGAS_PROB) and (prob_a >= MIN_CONFIDENCE)
            is_opt_b = (MIN_EDGE <= edge_b <= MAX_EDGE) and (MIN_VEGAS_PROB <= implied_b <= MAX_VEGAS_PROB) and (prob_b >= MIN_CONFIDENCE)
            
            match_data = None
            
            if is_opt_a or (prob_a >= prob_b and not is_opt_b):
                fav, dog, fav_p, implied_fav = player_a['Player'], player_b['Player'], prob_a, implied_a * 100.0
                edge_fav = edge_a * 100.0
                vegas_odds = american_p1 if kalshi_p1_is_player_a else american_p2
                is_opt = is_opt_a
                
                stats_pick = build_stat_dict(player_a['Player'], p1_rank, ml_results.get('surf_elo_a', 1500), wl_a, ml_results.get('age_a', 25), adv_a, ml_results.get('clutch_a', 0), ml_results.get('streak_a', 0), ml_results.get('matches_l21_a', 0), ml_results.get('deciding_pct_a', 0.5), ml_results.get('fatigue_a', 0))
                stats_fade = build_stat_dict(player_b['Player'], p2_rank, ml_results.get('surf_elo_b', 1500), wl_b, ml_results.get('age_b', 25), adv_b, ml_results.get('clutch_b', 0), ml_results.get('streak_b', 0), ml_results.get('matches_l21_b', 0), ml_results.get('deciding_pct_b', 0.5), ml_results.get('fatigue_b', 0))
            else:
                fav, dog, fav_p, implied_fav = player_b['Player'], player_a['Player'], prob_b, implied_b * 100.0
                edge_fav = edge_b * 100.0
                vegas_odds = american_p2 if kalshi_p1_is_player_a else american_p1
                is_opt = is_opt_b
                
                stats_pick = build_stat_dict(player_b['Player'], p2_rank, ml_results.get('surf_elo_b', 1500), wl_b, ml_results.get('age_b', 25), adv_b, ml_results.get('clutch_b', 0), ml_results.get('streak_b', 0), ml_results.get('matches_l21_b', 0), ml_results.get('deciding_pct_b', 0.5), ml_results.get('fatigue_b', 0))
                stats_fade = build_stat_dict(player_a['Player'], p1_rank, ml_results.get('surf_elo_a', 1500), wl_a, ml_results.get('age_a', 25), adv_a, ml_results.get('clutch_a', 0), ml_results.get('streak_a', 0), ml_results.get('matches_l21_a', 0), ml_results.get('deciding_pct_a', 0.5), ml_results.get('fatigue_a', 0))
                
            rec_bet_str = calculate_recommended_bet(fav_p, implied_fav / 100.0, CURRENT_BANKROLL)
            
            if is_opt:
                action = f"✅ BET {rec_bet_str.split(' ')[0]}"
                match_data = {
                    'Pick': fav, 'Fade': dog, 'Edge': edge_fav, 'AI_Prob': fav_p, 
                    'Vegas_Prob': implied_fav, 'Vegas_Odds': vegas_odds, 'TT_URL': active_url, 
                    'Rec_Bet': rec_bet_str, 'Stats_Pick': stats_pick, 'Stats_Fade': stats_fade
                }
            else:
                action = "🛑 PASS"
                
            summary_rows.append({
                "Matchup (Left is Pick)": f"{fav} vs {dog}",
                "Odds": vegas_odds,
                "AI Win %": f"{fav_p:.1f}%",
                "Edge": f"{'+' if edge_fav > 0 else ''}{edge_fav:.1f}%",
                "Action": action
            })

            if match_data and ticker not in notified_tickers:
                match_data['Surface'] = predicted_surface
                match_data['URL'] = f"https://kalshi.com/markets/{market.event_title}"
                match_data['Starts'] = market.start_time.strftime("%b %d, %I:%M %p ET") if market.start_time else "TBD"
                
                send_discord_alert(match_data)
                
                notified_tickers.append(ticker)
                with open(notified_file, 'w') as f:
                    json.dump(notified_tickers, f)
                    
        except Exception as e:
            pass 

    if summary_rows:
        print("\n" + "="*90)
        print(f"📋 BULK SCAN SUMMARY BOARD ({len(summary_rows)} Matches Analyzed)")
        print("="*90)
        df_summary = pd.DataFrame(summary_rows)
        print(df_summary.to_string(index=False, justify='left'))
        print("="*90)
    else:
        print("\n⚠️ No matches survived the Strict Data Mode filter during this scan.")

    print(f"💤 Scan complete. Going to sleep for {SCAN_INTERVAL_MINUTES} minutes...")

if __name__ == "__main__":
    while True:
        try:
            run_scanner()
        except Exception as e:
            print(f"❌ CRITICAL BOT ERROR: {e}")
            traceback.print_exc()
            
        time.sleep(SCAN_INTERVAL_MINUTES * 60)
