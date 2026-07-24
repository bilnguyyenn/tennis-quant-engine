import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

def clean_tournament_name(t_name):
    """Aggressively strips out tier prefixes, countries, and sponsor junk."""
    name = re.sub(r'\(.*?\)', '', t_name) # Removes "(Italy)"
    # Strip ITF tier labels
    name = re.sub(r'(?i)\b[mw]\d+\b', '', name) # Removes M15, W75, W100, etc.
    # Strip tournament class labels
    name = re.sub(r'(?i)\b(challenger|chall\.|chall|ch|masters|open|classic|championships|cup)\b', '', name)
    name = re.sub(r'(?i)\b(ITF|ATP|WTA|UTR Pro)\b', '', name)
    
    # Remove hyphens and anything after them
    name = name.split('-')[0]
    # Remove any non-alphanumeric characters (except spaces)
    name = re.sub(r'[^a-zA-Z0-9\s]', '', name)
    
    return ' '.join(name.split()).strip().lower()

def build_surface_csv():
    headers = {'User-Agent': 'Mozilla/5.0'}
    tournaments = []
    base_urls = ["https://www.tennisexplorer.com/calendar/atp-men/", "https://www.tennisexplorer.com/calendar/wta-women/"]
    years_to_scrape = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

    print("📡 Initializing Multi-Year Target-Locked Scraper...")

    for base_url in base_urls:
        for year in years_to_scrape:
            url = f"{base_url}{year}/"
            print(f"-> Scraping {url}...")
            try:
                res = requests.get(url, headers=headers, timeout=20)
                if res.status_code != 200: continue
                    
                soup = BeautifulSoup(res.text, 'html.parser')
                rows = soup.find_all('tr')
                found_this_page = 0
                
                for row in rows:
                    surface = "Unknown"
                    span = row.find('span', title=True)
                    if span:
                        title_text = span['title'].lower()
                        if 'hard' in title_text and 'indoor' not in title_text: surface = "Hard"
                        elif 'clay' in title_text: surface = "Clay"
                        elif 'grass' in title_text: surface = "Grass"
                        elif 'indoor' in title_text or 'carpet' in title_text: surface = "Indoor Hard"
                    
                    raw_name = ""
                    a_tag = row.find('a')
                    strong_tag = row.find('strong')
                    if a_tag: raw_name = a_tag.text.strip()
                    elif strong_tag: raw_name = strong_tag.text.strip()
                        
                    if surface != "Unknown" and len(raw_name) > 2:
                        clean_name = clean_tournament_name(raw_name)
                        if len(clean_name) > 2:  # Don't save empty/tiny names
                            tournaments.append({'Tournament_Keyword': clean_name, 'Surface': surface})
                            found_this_page += 1
                                
                print(f"   ✅ Found {found_this_page} tournaments.")
                time.sleep(1)
                
            except Exception as e:
                print(f"   ⚠️ Error: {e}")

    df = pd.DataFrame(tournaments)
    if not df.empty:
        df = df.drop_duplicates(subset=['Tournament_Keyword'])
        df = df.sort_values(by='Tournament_Keyword').reset_index(drop=True)
        df.to_csv("tournament_surfaces.csv", index=False)
        print(f"🏆 Success! Saved {len(df)} unique city surfaces to 'tournament_surfaces.csv'.")

if __name__ == "__main__":
    build_surface_csv()