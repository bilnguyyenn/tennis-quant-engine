import pandas as pd
import os
import re
import unicodedata

# --- SACKMANN ELO MATH ---
def expected_elo(rating_a, rating_b):
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

def get_k_factor(matches_played):
    return 250.0 / ((matches_played + 5.0) ** 0.4)

def update_elo(winner_elo, loser_elo, winner_matches, loser_matches, multiplier):
    exp_w = expected_elo(winner_elo, loser_elo)
    
    # Apply the tournament weight to the K-Factor
    k_winner = get_k_factor(winner_matches) * multiplier
    k_loser = get_k_factor(loser_matches) * multiplier
    
    new_w = winner_elo + k_winner * (1.0 - exp_w)
    new_l = loser_elo  + k_loser * (0.0 - (1.0 - exp_w))
    return new_w, new_l

def normalize(name):
    name = ''.join(c for c in unicodedata.normalize('NFD', str(name)) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-zA-Z\s]', '', name).lower().strip()

def test_sackmann_elo():
    print("⏳ Loading ATP and Challenger matches (Excluding ITF to prevent Elo inflation)...")
    df_list = []
    
    for year in range(2010, 2027):
        # We only load Main Tour and Challengers/Qualifiers
        for file_type in ['atp_matches', 'atp_matches_qual_chall']:
            path = f"data_full/{file_type}_{year}.csv"
            if os.path.exists(path):
                try:
                    df_list.append(pd.read_csv(path, low_memory=False))
                except: pass
            
    df = pd.concat(df_list, ignore_index=True)
    df['tourney_date'] = pd.to_datetime(df['tourney_date'], format='%Y%m%d', errors='coerce')
    df = df.dropna(subset=['tourney_date']).sort_values(['tourney_date', 'match_num']).reset_index(drop=True)
    
    print(f"✅ Loaded {len(df):,} matches. Simulating timeline...")
    
    elo_dict = {}
    matches_dict = {}
    
    for _, row in df.iterrows():
        score = str(row.get('score', '')).upper()
        
        # 1. Skip Walkovers (No tennis was actually played)
        if 'W/O' in score or 'W/O' in str(row.get('winner_name', '')).upper():
            continue
            
        w = normalize(row['winner_name'])
        l = normalize(row['loser_name'])
        
        # 2. Determine Tournament Multiplier Weight
        level = str(row.get('tourney_level', 'A')).upper()
        if level == 'G':
            multiplier = 1.1  # Grand Slams
        elif level in ['M', 'A', 'F', 'D']:
            multiplier = 1.0  # Masters 1000, ATP 500/250, Tour Finals, Davis Cup
        elif level in ['C', 'Q']:
            multiplier = 0.5  # Challengers and Qualifiers
        else:
            continue # Skip any weird outlier tiers
            
        if w not in elo_dict:
            elo_dict[w] = 1500.0
            matches_dict[w] = 0
        if l not in elo_dict:
            elo_dict[l] = 1500.0
            matches_dict[l] = 0
            
        # Update Elo
        new_w, new_l = update_elo(elo_dict[w], elo_dict[l], matches_dict[w], matches_dict[l], multiplier)
        
        elo_dict[w] = new_w
        elo_dict[l] = new_l
        matches_dict[w] += 1
        matches_dict[l] += 1

    print("\n" + "="*70)
    print(f"{'Player':<25} | {'Our Calculated Elo':<20} | {'Official TA Elo':<15}")
    print("="*70)
    
    ta_df = pd.read_csv('ta_elo_ratings.csv')
    ta_atp = ta_df[ta_df['Tour'] == 'ATP'].head(15) 
    
    for _, row in ta_atp.iterrows():
        name = row['Player']
        norm_name = row['Normalized_Name']
        official_elo = row['Elo_Overall']
        
        calc_elo = elo_dict.get(norm_name, 1500.0)
        diff = calc_elo - official_elo
        diff_str = f"+{diff:.1f}" if diff > 0 else f"{diff:.1f}"
        
        print(f"{name:<25} | {calc_elo:<10.1f} ({diff_str:>5}) | {official_elo:<15.1f}")
        
    print("="*70)

if __name__ == "__main__":
    test_sackmann_elo()