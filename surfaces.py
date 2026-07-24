import re
import pandas as pd
import os

def load_surface_database():
    surface_map = {}
    if not os.path.exists("tournament_surfaces.csv"):
        return surface_map
    try:
        df = pd.read_csv("tournament_surfaces.csv", quotechar='"')
        for _, row in df.iterrows():
            keyword = str(row['Tournament_Keyword']).lower().strip()
            surface = str(row['Surface']).strip()
            if keyword and surface and keyword != 'nan':
                surface_map[keyword] = surface
    except Exception: pass
    return surface_map

def map_tournament_surface(t_name):
    if not t_name: return "Unknown"
    name = t_name.lower()
    
    # Strip out tier labels to make matching easier
    safe_name = re.sub(r'(?i)\b(challenger|chall\.|chall|ch|m15|w15|m25|w25|w50|w75|w100)\b', '', name).strip()
    
    # ==========================================
    # YOUR PERSONAL OVERRIDES (Highest Priority)
    # ==========================================
    custom_overrides = {
        # The Majors / Master 1000s
        'rome': 'Clay', 'madrid': 'Clay', 'miami': 'Hard', 'indian wells': 'Hard',
        'charleston': 'Clay', 'dubai': 'Hard', 'doha': 'Hard', 'melbourne': 'Hard',
        'paris': 'Clay', 'roland garros': 'Clay', 'wimbledon': 'Grass', 'us open': 'Hard',
        'flushing meadows': 'Hard', 'cincinnati': 'Hard', 'monte-carlo': 'Clay',
        'shanghai': 'Hard', 'beijing': 'Hard', 'canada': 'Hard', 'montreal': 'Hard',
        'toronto': 'Hard', 'auckland': 'Hard', 'brisbane': 'Hard', 'adelaide': 'Hard',
        'hobart': 'Hard', 'abu dhabi': 'Hard', 'linz': 'Indoor Hard', 'bogota': 'Clay',
        'austin': 'Hard', 'merida': 'Hard', 'cluj-napoca': 'Indoor Hard',
        
        # Billie Jean King Cup & Davis Cup
        'billie jean king': 'Hard', 'davis cup': 'Hard',
        
        # Common ITF/Challenger Hubs
        'sharm elsheikh': 'Hard', 'monastir': 'Hard', 'antalya': 'Clay',
        'santa margherita di pula': 'Clay', 'heraklion': 'Hard', 'hersonissos': 'Hard',
        'mauthausen': 'Clay', 'mexico city': 'Clay', 'rouen': 'Clay', 'stuttgart': 'Clay',
        'savannah': 'Clay', 'tallahassee': 'Clay', 'barletta': 'Clay', 'bordeaux': 'Clay',
        'santa cruz de la sierra': 'Clay', 'sao leopoldo': 'Clay', 'campinas': 'Clay',
        'punta del este': 'Clay', 'francavilla': 'Clay', 'istanbul': 'Hard'
    }
    
    for keyword, surface in custom_overrides.items():
        if keyword in safe_name:
            return surface
    
    db_surfaces = load_surface_database()
    
    # --- TWO-WAY BOUNDARY MATCHING (DYNAMIC) ---
    for keyword, surface in db_surfaces.items():
        if len(keyword) < 3: continue
        # Matches if DB keyword is inside input (e.g., 'rome' in 'rome open')
        # OR if input is inside DB keyword (e.g., 'rome' in 'rome masters')
        if keyword in safe_name or safe_name in keyword:
            return surface
            
    # --- SMART FALLBACKS ---
    if 'indoor' in name or 'i.hard' in name or 'carpet' in name: return "Indoor Hard"
    if 'clay' in name: return "Clay"
    if 'grass' in name: return "Grass"
    if 'hard' in name: return "Hard"
    
    log_unknown_tournament(t_name)
    return "Hard"


def log_unknown_tournament(tournament_name):
    if not tournament_name or len(str(tournament_name)) < 3: return
    log_file = "unknown_tournaments.csv"
    try:
        if os.path.exists(log_file): log_df = pd.read_csv(log_file)
        else: log_df = pd.DataFrame(columns=['Tournament', 'First_Seen', 'Frequency'])
        
        tournament_lower = str(tournament_name).lower().strip()
        existing = log_df[log_df['Tournament'].str.lower() == tournament_lower]
        
        if not existing.empty:
            log_df.at[existing.index[0], 'Frequency'] += 1
        else:
            new_row = pd.DataFrame({
                'Tournament': [tournament_name],
                'First_Seen': [pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')],
                'Frequency': [1]
            })
            log_df = pd.concat([log_df, new_row], ignore_index=True)
        
        log_df.sort_values('Frequency', ascending=False).reset_index(drop=True).to_csv(log_file, index=False)
    except Exception: pass