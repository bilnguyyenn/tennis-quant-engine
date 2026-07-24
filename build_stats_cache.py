"""
build_stats_cache.py — Build a comprehensive serve/return stats cache for all active players.

Improvements over the original:
- PRIMARY source: Tennis Abstract (Jeff Sackmann) — clean HTML, no JS, reliable
- SECONDARY: TennisTonic (kept as fallback for players TA can't find)
- Per-surface stats fetched in one pass instead of separate requests
- Caches result in advanced_player_stats.csv (same format as before)

Run once per week:
    python3 build_stats_cache.py

Crontab (Sunday 2 AM):
    0 2 * * 0 cd /path/to/project && python3 build_stats_cache.py >> build_stats_cache.log 2>&1
"""

import os
import re
import time
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from scraper import (
    scrape_tennis_abstract_stats,
    extract_advanced_stats_from_profile,
    normalize_name,
)


# ── Tennis Abstract surface param mapping ─────────────────────────────────────
TA_SURFACES = {
    "All":   "all",
    "Hard":  "hard",
    "Clay":  "clay",
    "Grass": "grass",
}


def _ta_player_slug(name: str) -> str:
    return "".join(p.capitalize() for p in name.strip().split())


def scrape_all_surfaces_from_ta(player_name: str) -> list[dict]:
    """
    Fetch stats for a single player across all surfaces from Tennis Abstract.
    Returns a list of dicts (one per surface that has data), ready for the CSV.
    """
    slug = _ta_player_slug(player_name)
    results = []

    # Try ATP endpoint first, then WTA
    for base_url in [
        f"http://www.tennisabstract.com/cgi-bin/player-classic.cgi?p={slug}",
        f"http://www.tennisabstract.com/cgi-bin/wplayer-classic.cgi?p={slug}",
    ]:
        try:
            r = requests.get(
                base_url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=14,
            )
            if r.status_code != 200 or "player not found" in r.text.lower():
                continue

            soup = BeautifulSoup(r.text, "html.parser")

            # ── Parse per-surface stat blocks ──────────────────────────────
            # TA classic layout: one stats table with surface rows labelled
            # hard/clay/grass/overall, or separate summary sections per surface.
            # We extract all surface rows in one HTML pass.
            surface_stats: dict[str, dict] = {s: {} for s in TA_SURFACES}

            for table in soup.find_all("table"):
                text = table.get_text(" ").lower()
                if not any(k in text for k in ["ace", "hold", "1stin", "brk", "1st%"]):
                    continue

                rows = table.find_all("tr")
                for row in rows:
                    # Identify surface from row class or first-cell label
                    row_class = " ".join(row.get("class", [])).lower()
                    first_td = row.find(["td", "th"])
                    first_label = first_td.get_text(strip=True).lower() if first_td else ""

                    detected_surf = "All"
                    if "clay" in row_class or first_label == "clay":
                        detected_surf = "Clay"
                    elif "grass" in row_class or first_label == "grass":
                        detected_surf = "Grass"
                    elif "hard" in row_class or first_label in ("hard", "outdoor hard"):
                        detected_surf = "Hard"
                    elif "ihard" in row_class or "indoor" in row_class or first_label in ("indoor hard", "i.hard"):
                        detected_surf = "Hard"  # merge indoor hard into Hard bucket
                    elif any(x in row_class for x in ["overall", "all", "total"]) or first_label in ("overall", "total", "all"):
                        detected_surf = "All"

                    # Parse stat cells
                    cells = row.find_all(["td", "th"])
                    for i, cell in enumerate(cells[1:], 1):
                        if i >= len(cells):
                            break
                        header_cell = rows[0].find_all(["td", "th"])[i] if rows else None
                        col_label = (header_cell.get_text(strip=True).lower() if header_cell else "")

                        val_text = cell.get_text(strip=True).replace("%", "")
                        num = re.search(r"(\d+\.?\d*)", val_text)
                        if not num:
                            continue
                        val = float(num.group(1))

                        if re.search(r"\bace\b", col_label):
                            surface_stats[detected_surf]["Ace%"] = val
                        elif re.search(r"\bhold\b", col_label):
                            surface_stats[detected_surf]["Hold%"] = val
                        elif re.search(r"\bbrk\b|\bbreak\b", col_label):
                            surface_stats[detected_surf]["Brk%"] = val
                        elif re.search(r"1st\s*in", col_label):
                            surface_stats[detected_surf]["1stIn%"] = val
                        elif re.search(r"1st%|1stwon|1st won", col_label):
                            surface_stats[detected_surf]["1st%W"] = val
                        elif re.search(r"2nd%|2ndwon|2nd won|2nd\s*w", col_label):
                            surface_stats[detected_surf]["2nd%W"] = val
                        elif re.search(r"bp\s*save|bpsave|bp%|break.*save|saved", col_label):
                            surface_stats[detected_surf]["BPSave%"] = val
                        elif re.search(r"\bdf\b|double\s*fault", col_label):
                            surface_stats[detected_surf]["DF%"] = val

            # Build output rows for surfaces that have at least 3 stats
            for surf_name, stats in surface_stats.items():
                if len(stats) >= 3:
                    row_dict = {
                        "Player":    player_name,
                        "Surface":   surf_name,
                        "Hold%":     round(stats.get("Hold%",   75.0), 1),
                        "Brk%":      round(stats.get("Brk%",    20.0), 1),
                        "Ace%":      round(stats.get("Ace%",     5.0), 1),
                        "1stIn%":    round(stats.get("1stIn%",  60.0), 1),
                        "1st%W":     round(stats.get("1st%W",   65.0), 1),
                        "2nd%W":     round(stats.get("2nd%W",   50.0), 1),
                        "BPSave%":   round(stats.get("BPSave%", 60.0), 1),
                        "DF%":       round(stats.get("DF%",      4.0), 2),
                        "Momentum":  0.5,
                    }
                    results.append(row_dict)

            if results:
                break  # Got good data from this URL

        except Exception as e:
            print(f"  ⚠️  TA error for {player_name}: {str(e)[:60]}")

    # If TA gave nothing, fall back to the scraper's single-surface call
    if not results:
        for surface in ["All", "Hard", "Clay", "Grass"]:
            stats = scrape_tennis_abstract_stats(player_name, surface=surface)
            if stats:
                row_dict = {
                    "Player":   player_name,
                    "Surface":  surface,
                    "Hold%":    round(stats.get("Hold%",   75.0), 1),
                    "Brk%":     round(stats.get("Brk%",    20.0), 1),
                    "Ace%":     round(stats.get("Ace%",     5.0), 1),
                    "1stIn%":   round(stats.get("1stIn%",  60.0), 1),
                    "1st%W":    round(stats.get("1st%W",   65.0), 1),
                    "2nd%W":    round(stats.get("2nd%W",   50.0), 1),
                    "BPSave%":  round(stats.get("BPSave%", 60.0), 1),
                    "DF%":      round(stats.get("DF%",      4.0), 2),
                    "Momentum": 0.5,
                }
                results.append(row_dict)

    return results


def scrape_player_profile_url(player_name: str) -> str | None:
    """Find TennisTonic profile URL (kept as fallback)."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        slug = player_name.lower().replace(" ", "-").replace(".", "")
        profile_url = f"https://tennistonic.com/stats-players/{slug}/"
        r = requests.get(profile_url, headers=headers, timeout=10)
        if r.status_code == 200:
            return profile_url
    except Exception:
        pass
    return None


def build_comprehensive_stats_cache():
    print("=" * 80)
    print("🏗️  BUILDING COMPREHENSIVE STATS CACHE (Tennis Abstract primary)")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    if not os.path.exists("global_rankings.csv"):
        print("❌ ERROR: global_rankings.csv not found!")
        print("   Run update_rankings.py first.")
        return None

    rankings_df = pd.read_csv("global_rankings.csv")
    print(f"📡 Processing {len(rankings_df)} players from global_rankings.csv\n")

    all_stats: list[dict] = []
    successful = failed = skipped = 0

    for idx, row in rankings_df.iterrows():
        player_name = row["Original_Name"]
        player_rank = row["Rank"]

        progress = f"[{idx+1}/{len(rankings_df)}]"
        print(f"{progress} {player_name} (#{player_rank})...", end=" ", flush=True)

        try:
            # ── Step 1: Try Tennis Abstract (fast, clean) ──────────────────
            rows = scrape_all_surfaces_from_ta(player_name)

            if rows:
                for r_dict in rows:
                    r_dict["Rank"]         = player_rank
                    r_dict["Last_Updated"] = datetime.now().strftime("%Y-%m-%d")
                    r_dict["Source"]       = "TennisAbstract"
                all_stats.extend(rows)
                print(f"✅ TA ({len(rows)} surfaces)")
                successful += 1

            else:
                # ── Step 2: TennisTonic fallback ───────────────────────────
                profile_url = scrape_player_profile_url(player_name)
                if profile_url:
                    stats = extract_advanced_stats_from_profile(profile_url, player_name)
                    if stats:
                        stats.update({
                            "Player":       player_name,
                            "Surface":      "All",
                            "Momentum":     0.5,
                            "Rank":         player_rank,
                            "Last_Updated": datetime.now().strftime("%Y-%m-%d"),
                            "Source":       "TennisTonic",
                            # TennisTonic doesn't expose these — use league-average defaults
                            # so the column exists and inference can fall back gracefully
                            "2nd%W":    stats.get("2nd%W",   50.0),
                            "BPSave%":  stats.get("BPSave%", 60.0),
                            "DF%":      stats.get("DF%",      4.0),
                        })
                        all_stats.append(stats)
                        print("✅ TonisTonic fallback")
                        successful += 1
                    else:
                        print("⚠️  No stats found")
                        skipped += 1
                else:
                    print("❌ Not found")
                    failed += 1

        except Exception as e:
            print(f"❌ Error: {str(e)[:40]}")
            failed += 1

        # Rate limit: ~1 req/sec averaged across players
        if (idx + 1) % 30 == 0:
            print(f"\n   [Pausing 5s...]\n")
            time.sleep(5)
        else:
            time.sleep(1.0)

    # ── Save ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"📊  Results: ✅ {successful}  ⚠️ {skipped}  ❌ {failed}")
    print(f"{'='*80}\n")

    if all_stats:
        df = pd.DataFrame(all_stats)
        output_file = "advanced_player_stats_comprehensive.csv"
        df.to_csv(output_file, index=False)
        print(f"💾 Saved {len(df)} rows to {output_file}")
        print(f"   Surfaces: {df['Surface'].value_counts().to_dict()}")
        print(f"\n📋 Sample:\n{df.head(5).to_string()}\n")
        return df

    print("⚠️  No stats collected. Check internet connection.")
    return None


def merge_with_existing():
    """Merge new comprehensive cache with existing CSV, keeping old data for missing players."""
    print("\n" + "=" * 80)
    print("🔄  MERGING WITH EXISTING STATS")
    print("=" * 80)

    if not os.path.exists("advanced_player_stats_comprehensive.csv"):
        print("❌ Comprehensive file not found. Run build first.")
        return

    new_df = pd.read_csv("advanced_player_stats_comprehensive.csv")

    if not os.path.exists("advanced_player_stats.csv"):
        print("ℹ️  No existing CSV — using new data as base.")
        new_df.to_csv("advanced_player_stats.csv", index=False)
        return

    old_df = pd.read_csv("advanced_player_stats.csv")
    new_players = set(normalize_name(p) for p in new_df["Player"].values)
    old_players = set(normalize_name(p) for p in old_df["Player"].values)
    missing = old_players - new_players

    merged = new_df.copy()
    if missing:
        print(f"⚠️  {len(missing)} players only in old CSV — keeping them")
        for p in missing:
            old_rows = old_df[old_df["Player"].apply(lambda x: normalize_name(x) == p)]
            if not old_rows.empty:
                merged = pd.concat([merged, old_rows], ignore_index=True)

    merged.to_csv("advanced_player_stats.csv", index=False)
    print(f"✅ Merged {len(merged)} rows into advanced_player_stats.csv")


if __name__ == "__main__":
    result_df = build_comprehensive_stats_cache()

    if result_df is not None and len(result_df) > 50:
        print("=" * 80)
        ans = input("Merge into advanced_player_stats.csv? (y/n): ").strip().lower()
        if ans == "y":
            merge_with_existing()
        else:
            print("⏭️  Skipped. Rename manually:")
            print("   advanced_player_stats_comprehensive.csv → advanced_player_stats.csv")
    else:
        print("⚠️  Not enough data to merge. Check connection and try again.")