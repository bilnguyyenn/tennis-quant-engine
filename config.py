# config.py

# ── CENTRALIZED MACHINE LEARNING FEATURES ──
FEATURES = [
    # Mathematical Serve/Return Simulation
    'Markov_Prob_A',
    
    # The "Big 3" Baseline Metrics (True Skill)
    'Elo_Diff', 'Elo_Surf_Diff', 'Elo_Hot_Diff',
    
    # Current Form, Career Arc, & Physical
    'Dom_Diff', 'YTD_Diff', 'Momentum_Diff', 'Streak_Diff', # 📈 NEW: EMA Momentum & Win Streaks
    'Fatigue_Diff', 'Matches_L21_Diff', 'Age_Diff',  
    'Height_Diff', 'True_Lefty_Adv', 
    'H2H_Diff',
    
    # Environmental Physics
    'Alt_Serve_Adv',
    
    # Advanced Serve & Return Mechanics
    'Hold_Diff', 'Brk_Diff', 'Ace_Diff', '1stIn_Diff', '1stW_Diff', 
    '2ndW_Diff', 'DF_Diff',
    
    # Mental Game & Overall Point Dominance
    'Clutch_Diff', 'Deciding_Set_Win_Diff',          # 📈 NEW: 3rd/5th Set Toughness           
    'SPW_Diff', 'RPW_Diff', 'TPW_Diff', 'DR_Diff', 
    
    # Match Flow
    'Win_Pct_Diff', 'Set_Pct_Diff', 'Game_Pct_Diff', 'TB_Pct_Diff'
]

# ── GLOBAL DEFAULT VALUES ──
DEFAULT_RANK = 1200
DEFAULT_ELO = 1500.0
DEFAULT_HEIGHT = 185.0
DEFAULT_AGE = 25.0