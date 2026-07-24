"""
update_rankings.py — Fetch current ATP & WTA rankings.
Primary Engine: TennisExplorer (Reliable, deep ITF coverage up to rank 3000).
"""

import re
import time
import unicodedata
import pandas as pd
import requests
from bs4 import BeautifulSoup

def normalize_name(name: str) -> str:
    """Strip accents, punctuation, standardise spacing."""
    if not isinstance(name, str): return ""
    name = "".join(c for c in unicodedata.normalize("NFD", name) if unicodedata.category(c) != "Mn")
    name = re.sub(r"[^a-zA-Z\s]", "", name).lower().strip()
    return " ".join(name.split())

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def fetch_tennisexplorer_rankings(max_pages: int = 60) -> list[dict]:
    """
    Scrapes TennisExplorer for the top 3000 players per tour.
    Extremely reliable and catches almost all active ITF players.
    """
    player_data = []
    
    for tour in ["ATP", "WTA"]:
        print(f"📡 Sweeping {tour} Rankings from TennisExplorer...")
        base_url = "https://www.tennisexplorer.com/ranking/atp-men/" if tour == "ATP" else "https://www.tennisexplorer.com/ranking/wta-women/"
        
        for page in range(1, max_pages + 1):
            url = f"{base_url}?page={page}"
            try:
                res = requests.get(url, headers=HEADERS, timeout=15)
                if res.status_code != 200: break
                
                soup = BeautifulSoup(res.text, "html.parser")
                found = 0
                
                for row in soup.find_all("tr"):
                    name_td = row.find("td", class_="t-name")
                    if not name_td: continue
                    
                    a_tag = name_td.find("a")
                    if not a_tag: continue
                    
                    tds = row.find_all("td")
                    if not tds: continue
                    
                    rank_text = tds[0].text.strip().replace(".", "")
                    if rank_text.isdigit():
                        player_data.append({
                            "Tour": tour, 
                            "Rank": int(rank_text), 
                            "Original_Name": a_tag.text.strip(), 
                            "Normalized_Name": normalize_name(a_tag.text.strip())
                        })
                        found += 1
                        
                # Print progress every 10 pages
                if page % 10 == 0:
                    print(f"   ... scanned up to rank {page * 50}")
                    
                if found == 0: break
                time.sleep(0.2) # Fast, polite delay
                
            except Exception as e:
                print(f"   ⚠️  TE page {page} error: {e}")
                
    return player_data

def build_ranking_csv():
    print("\n" + "=" * 60)
    print("🏆  Updating ATP + WTA Rankings (Deep ITF Sweep)")
    print("=" * 60 + "\n")
    
    all_players = fetch_tennisexplorer_rankings(max_pages=60)

    if not all_players:
        print("❌  Scraper failed to pull ranking data.")
        return

    df = pd.DataFrame(all_players)
    
    # Drop duplicates just in case of weird overlaps
    df = df.drop_duplicates(subset=["Normalized_Name"])
    df = df.sort_values(["Tour", "Rank"]).reset_index(drop=True)
    
    df.to_csv("global_rankings.csv", index=False)

    print(f"\n✅  Successfully Saved {len(df)} players to global_rankings.csv")
    print(f"   ATP: {(df['Tour'] == 'ATP').sum()}  |  WTA: {(df['Tour'] == 'WTA').sum()}")

if __name__ == "__main__":
    build_ranking_csv()