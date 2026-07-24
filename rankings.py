import pandas as pd
import unicodedata
import re
import difflib
import streamlit as st
import os
import requests
from bs4 import BeautifulSoup
from datetime import datetime

def normalize_name(name):
    """Strips accents, punctuation, and standardizes spacing."""
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    name = re.sub(r'[^a-zA-Z\s]', '', name).lower().strip()
    return ' '.join(name.split())

@st.cache_data(ttl=3600, show_spinner=False)
def get_live_atp_rankings():
    """
    Reads the local CSV database with fallback to ATP API scrape.
    
    Primary: Load from local global_rankings.csv
    Fallback: If CSV is incomplete, scrape ATP official top 100
    """
    rank_dict = {}
    
    # ===== STEP 1: Try local CSV (primary source) =====
    if os.path.exists("global_rankings.csv"):
        try:
            df = pd.read_csv("global_rankings.csv")
            for _, row in df.iterrows():
                norm_name = row['Normalized_Name']
                rank = row['Rank']
                
                if pd.notna(norm_name) and pd.notna(rank):
                    rank_dict[norm_name] = int(rank)
                    
                    # Create a forward-facing version (First Middle Last) since TE uses (Last First Middle)
                    parts = norm_name.split()
                    if len(parts) >= 2:
                        first_last = f"{' '.join(parts[1:])} {parts[0]}"
                        rank_dict[first_last] = int(rank)
            
            if len(rank_dict) > 200:
                print(f"✅ Loaded {len(rank_dict)} players from global_rankings.csv")
                return rank_dict
            else:
                print(f"⚠️  Only {len(rank_dict)} players in CSV (incomplete). Adding ATP API backup...")
        
        except Exception as e:
            print(f"⚠️  Failed to read CSV: {e}")
    else:
        print("⚠️  global_rankings.csv not found. Using ATP API backup...")
    
    # ===== STEP 2: Fallback to ATP official API scrape =====
    atp_backup = scrape_atp_top_100()
    if atp_backup:
        rank_dict.update(atp_backup)
        print(f"✅ Augmented with {len(atp_backup)} players from ATP API (total: {len(rank_dict)})")
    
    if not rank_dict:
        print("❌ No ranking data available. Predictions will use default rank=1200")
    
    return rank_dict

def scrape_atp_top_100():
    """
    Emergency fallback: scrape ATP official top 100 players.
    
    This ensures we always have rankings for the most active players,
    even if global_rankings.csv is missing or incomplete.
    """
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        
        print("   📡 Fetching ATP top 100 from official rankings...")
        
        # Try ATP Rankings API (public, no auth needed)
        url = "https://www.atptour.com/en/rankings/singles"
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        rankings = {}
        
        # Find rankings table
        table = soup.find('table', {'class': re.compile(r'mega-table|rankings')})
        if not table:
            # Try alternate selectors
            table = soup.find('table')
        
        if not table:
            print("   ⚠️  Could not find ATP rankings table")
            return rankings
        
        rows = table.find_all('tr')[1:]  # Skip header
        
        for row in rows[:100]:  # Top 100
            cells = row.find_all(['td', 'th'])
            if len(cells) < 3:
                continue
            
            try:
                # Extract rank and player name
                rank_text = cells[0].text.strip()
                rank = int(re.search(r'\d+', rank_text).group())
                
                # Player name is usually in cells[1] or cells[2]
                player_text = cells[1].text.strip() if cells[1].text.strip() else cells[2].text.strip()
                player_name = normalize_name(player_text)
                
                if player_name and rank > 0:
                    rankings[player_name] = rank
                    # Also add forward-facing version
                    parts = player_name.split()
                    if len(parts) >= 2:
                        first_last = f"{' '.join(parts[1:])} {parts[0]}"
                        rankings[first_last] = rank
            
            except Exception:
                continue
        
        if rankings:
            print(f"   ✅ Scraped {len(rankings)} ATP rankings")
        
        return rankings
    
    except Exception as e:
        print(f"   ❌ ATP scrape failed: {str(e)[:60]}")
        return {}

def get_player_rank(player_name, rank_dict, default=1200):
    """
    Get player rank with improved matching logic.
    
    Matching priority:
    1. Exact normalized match
    2. Bidirectional subset matching (handles "Jaume Munar" vs "Jaume Antoni Munar Clar")
    3. Token-based fuzzy matching (ignores word order)
    4. Fuzzy matching on last name + first initial
    5. Fallback to default
    """
    if not player_name or not rank_dict: return default
    
    clean_input = player_name.split('\n')[0].strip()
    norm_name = normalize_name(clean_input)
    input_parts = set(norm_name.split())
    
    # 1. Exact Match
    if norm_name in rank_dict:
        print(f"[RANK MATCH] {player_name}: EXACT (rank={rank_dict[norm_name]})")
        return rank_dict[norm_name]
        
    # 2. BI-DIRECTIONAL Subset Theory (Fixes "Jaume Antoni Munar Clar" vs "Jaume Munar")
    if len(input_parts) >= 2:
        best_match = None
        best_overlap = 0
        
        for key_name, rank in rank_dict.items():
            key_parts = set(key_name.split())
            
            # Calculate overlap percentage
            if input_parts.issubset(key_parts):
                overlap = len(input_parts) / len(key_parts)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = (key_name, rank)
            elif key_parts.issubset(input_parts):
                overlap = len(key_parts) / len(input_parts)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = (key_name, rank)
        
        if best_match and best_overlap >= 0.6:  # Require at least 60% overlap
            print(f"[RANK MATCH] {player_name}: SUBSET (matched {best_match[0]}, overlap={best_overlap:.1%}, rank={best_match[1]})")
            return best_match[1]

    # 3. IMPROVED FUZZY MATCHING using SequenceMatcher
    db_names = list(rank_dict.keys())
    best_score = 0
    best_match = None
    
    for db_name in db_names:
        # Token-set ratio: compare sorted words (ignores order)
        ratio = difflib.SequenceMatcher(None, norm_name, db_name).ratio()
        if ratio > best_score:
            best_score = ratio
            best_match = (db_name, rank_dict[db_name])
    
    # Accept ONLY high-confidence fuzzy matches (0.85+) to avoid false positives
    if best_match and best_score >= 0.85:
        print(f"[RANK MATCH] {player_name}: FUZZY_HIGHCONF (matched {best_match[0]}, score={best_score:.1%}, rank={best_match[1]})")
        return best_match[1]
    
    # Medium-confidence fuzzy (0.75-0.85): Log to unknown for manual review instead of auto-using
    if best_match and best_score >= 0.75:
        print(f"[RANK MATCH] {player_name}: FUZZY_MEDIUMCONF (score={best_score:.1%}, could be {best_match[0]}) → Treating as unknown")
        # Fall through to unknown logging (don't return)
    
    # 4. Last Name + First Initial Match (for "J. Maneiro" -> "Jessica Bouzas Maneiro")
    parts_list = norm_name.split()
    if len(parts_list) == 2:  # Only do this for simple "First Last" inputs
        last_name = parts_list[-1]
        first_initial = parts_list[0][0] if parts_list[0] else ""
        
        for key_name, rank in rank_dict.items():
            key_parts = key_name.split()
            
            # Strict: Only match if the ACTUAL LAST WORD of key matches the last name
            if key_parts and key_parts[-1] == last_name:
                # Now check if any of the other parts start with first initial
                for k_part in key_parts[:-1]:
                    if k_part and k_part[0] == first_initial:
                        print(f"[RANK MATCH] {player_name}: INIT_MATCH (matched {key_name}, rank={rank})")
                        return rank

    # 5. REMOVED: Lenient 0.70 fallback (too risky - caused false positives)
    # All remaining cases treated as unknown
                    
    print(f"[RANK MATCH] {player_name}: USING_DEFAULT (rank={default})")
    # ===== NEW: Log players with default rank for later batch-update =====
    log_unknown_rank(player_name, default)
    return default


def log_unknown_rank(player_name, attempted_rank=1200):
    """
    Log players who couldn't be found in the ranking database (defaulted to 1200).
    
    This creates unknown_player_ranks.csv with frequency counts so you can batch-update
    the global_rankings.csv with missing players.
    
    Similar to log_unknown_tournament() but for player ranks.
    """
    if not player_name or len(str(player_name)) < 2:
        return
    
    log_file = "unknown_player_ranks.csv"
    
    try:
        # Load existing log or create new
        if os.path.exists(log_file):
            log_df = pd.read_csv(log_file)
        else:
            log_df = pd.DataFrame(columns=['Player_Name', 'Normalized_Name', 'First_Seen', 'Frequency'])
        
        # Normalize for comparison (case-insensitive)
        norm_player = normalize_name(player_name)
        player_lower = str(player_name).lower().strip()
        
        # Check if already logged
        existing = log_df[log_df['Normalized_Name'].str.lower() == norm_player.lower()]
        
        if not existing.empty:
            # Update frequency count
            idx = existing.index[0]
            log_df.at[idx, 'Frequency'] += 1
        else:
            # Add new entry
            new_row = pd.DataFrame({
                'Player_Name': [player_name],
                'Normalized_Name': [norm_player],
                'First_Seen': [datetime.now().strftime('%Y-%m-%d %H:%M')],
                'Frequency': [1]
            })
            log_df = pd.concat([log_df, new_row], ignore_index=True)
        
        # Sort by frequency (most common first) for easy review
        log_df = log_df.sort_values('Frequency', ascending=False).reset_index(drop=True)
        
        # Save updated log
        log_df.to_csv(log_file, index=False)
        
    except Exception as e:
        print(f"[RANK LOG ERROR] Failed to log unknown rank for {player_name}: {e}")