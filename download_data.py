"""Download licensed ATP/WTA match data from a Sackmann-compatible source.

Jeff Sackmann's original repositories are the canonical source, but callers
may point to an authorized mirror with TENNIS_ATP_BASE_URL and
TENNIS_WTA_BASE_URL (or the equivalent CLI flags). The downloader validates
both sources before writing anything, so a dead upstream cannot silently
produce a partial training set.
"""

import os
import time
import argparse
import requests
from datetime import datetime
from urllib.parse import urlparse

DEFAULT_ATP_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"
DEFAULT_WTA_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master"
ATP_BASE = os.environ.get("TENNIS_ATP_BASE_URL", DEFAULT_ATP_BASE).rstrip("/")
WTA_BASE = os.environ.get("TENNIS_WTA_BASE_URL", DEFAULT_WTA_BASE).rstrip("/")

CURRENT_YEAR = datetime.now().year

def _validate_source(base_url: str, probe_file: str, label: str) -> str:
    """Validate an HTTPS source before the first local file is changed."""
    base_url = str(base_url or "").strip().rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RuntimeError(f"{label} source must be an HTTPS URL without embedded credentials")

    probe_url = f"{base_url}/{probe_file}"
    try:
        with requests.get(
            probe_url,
            headers={"User-Agent": "tennis-quant-engine/1.0", "Range": "bytes=0-0"},
            timeout=20,
            stream=True,
        ) as response:
            if response.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {response.status_code}")
    except (requests.RequestException, RuntimeError) as exc:
        raise RuntimeError(
            f"{label} data source is unavailable ({probe_url}: {exc}). "
            f"Set TENNIS_{label}_BASE_URL or --{label.lower()}-base to an authorized, "
            "Sackmann-compatible mirror. See DATA_SOURCES.md."
        ) from exc
    return base_url

def download_file(url: str, dest_path: str, overwrite: bool = False) -> bool:
    if os.path.exists(dest_path) and not overwrite:
        print(f"   ⏭  Already exists: {os.path.basename(dest_path)}")
        return True

    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code == 404:
            return False  # Year/Tier doesn't exist yet — silently skip
        r.raise_for_status()

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "wb") as f:
            f.write(r.content)

        rows = r.text.count("\n")
        print(f"   ✅ {os.path.basename(dest_path)}  ({rows:,} rows, {len(r.content)/1024:.0f} KB)")
        return True

    except Exception as e:
        print(f"   ❌ {os.path.basename(dest_path)}: {e}")
        return False


def download_match_data(
    start_year: int = 2005,
    end_year: int = None,
    update_only: bool = False,
    atp_base: str = ATP_BASE,
    wta_base: str = WTA_BASE,
) -> None:
    if end_year is None:
        end_year = CURRENT_YEAR

    atp_base = _validate_source(atp_base, "atp_players.csv", "ATP")
    wta_base = _validate_source(wta_base, "wta_players.csv", "WTA")
    player_files = [
        (f"{atp_base}/atp_players.csv", "data_full/atp_players.csv"),
        (f"{wta_base}/wta_players.csv", "data_full/wta_players.csv"),
    ]

    os.makedirs("data_full", exist_ok=True)
    print(f"\n{'='*60}")
    print(f"🎾  Downloading Deep ATP/WTA/Challenger/ITF data  {start_year}–{end_year}")
    print(f"{'='*60}\n")

    files_ok = 0

    for year in range(start_year, end_year + 1):
        print(f"── {year} ──────────────────────────────────────────────")
        
        # Define all the file variants we want to pull per year
        targets = [
            (f"{atp_base}/atp_matches_{year}.csv", f"data_full/atp_matches_{year}.csv"),
            (f"{atp_base}/atp_matches_qual_chall_{year}.csv", f"data_full/atp_matches_qual_chall_{year}.csv"),
            (f"{atp_base}/atp_matches_futures_{year}.csv", f"data_full/atp_matches_futures_{year}.csv"),
            (f"{wta_base}/wta_matches_{year}.csv", f"data_full/wta_matches_{year}.csv"),
            (f"{wta_base}/wta_matches_qual_itf_{year}.csv", f"data_full/wta_matches_qual_itf_{year}.csv")
        ]
        
        for url, dest in targets:
            if update_only and year < CURRENT_YEAR and os.path.exists(dest):
                continue
                
            if download_file(url, dest, overwrite=(year == CURRENT_YEAR)):
                files_ok += 1
                
            time.sleep(0.3)  # Polite delay

    print(f"\n── Player reference files ──────────────────────────────")
    for url, dest in player_files:
        download_file(url, dest, overwrite=True)
        time.sleep(0.3)

    print(f"\n{'='*60}")
    print(f"✅  Done. Successfully downloaded/verified {files_ok} files.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download licensed Sackmann-compatible tennis match CSVs")
    parser.add_argument("--start", type=int, default=2005, help="First year to download (default: 2005)")
    parser.add_argument("--end",   type=int, default=None,  help="Last year to download (default: current year)")
    parser.add_argument("--update", action="store_true",    help="Only download current year (update mode)")
    parser.add_argument("--atp-base", default=ATP_BASE, help="HTTPS base URL containing ATP CSV files")
    parser.add_argument("--wta-base", default=WTA_BASE, help="HTTPS base URL containing WTA CSV files")
    args = parser.parse_args()

    try:
        download_match_data(
            start_year=args.start,
            end_year=args.end,
            update_only=args.update,
            atp_base=args.atp_base,
            wta_base=args.wta_base,
        )
    except RuntimeError as exc:
        parser.error(str(exc))
