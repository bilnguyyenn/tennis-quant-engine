import os
from bs4 import BeautifulSoup
import pandas as pd
import re
import unicodedata

def normalize_name(name: str) -> str:
    if not isinstance(name, str): return ""
    name = "".join(c for c in unicodedata.normalize("NFD", name) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zA-Z\s]", "", name).lower().strip()

def fetch_ta_elo_local():
    files = {
        "ATP": "atp_elo_ratings.html",
        "WTA": "wta_elo_ratings.html"
    }
    data = []
    print("="*60)
    print("🎾 Parsing Official Tennis Abstract Elos (Local HTML Bypass)")
    print("="*60)

    for tour, filepath in files.items():
        print(f"📂 Looking for {filepath}...")
        
        if not os.path.exists(filepath):
            print(f"❌ Could not find '{filepath}'. Did you save it to this folder?")
            continue

        try:
            # Open the local HTML file instead of requesting it from the internet
            with open(filepath, "r", encoding="utf-8") as f:
                soup = BeautifulSoup(f, "html.parser")
            
            table = soup.find("table", id="reportable")
            
            if not table:
                print(f"❌ Could not find Elo table in {filepath}. Make sure you saved the fully loaded page.")
                continue

            tbody = table.find("tbody")
            for row in tbody.find_all("tr"):
                cols = row.find_all("td")
                if len(cols) < 11: continue

                # Player name is in the second column
                player = cols[1].text.strip().replace("\xa0", " ")

                try:
                    overall = float(cols[3].text)
                    helo = float(cols[6].text)
                    celo = float(cols[8].text)
                    gelo = float(cols[10].text)

                    data.append({
                        "Player": player,
                        "Normalized_Name": normalize_name(player),
                        "Tour": tour,
                        "Elo_Overall": overall,
                        "Elo_Hard": helo,
                        "Elo_Clay": celo,
                        "Elo_Grass": gelo,
                        "Source": "TA"
                    })
                except ValueError:
                    continue
                    
            print(f"✅ Parsed {tour} Elos successfully.")
        except Exception as e:
            print(f"❌ Error parsing {tour}: {e}")

    if data:
        df = pd.DataFrame(data)
        df.to_csv("ta_elo_ratings.csv", index=False)
        print(f"\n💾 Saved {len(df)} Official TA Elos to 'ta_elo_ratings.csv'.")
    else:
        print("\n⚠️ No data found.")

if __name__ == "__main__":
    fetch_ta_elo_local()