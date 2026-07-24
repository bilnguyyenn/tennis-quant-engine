import re
import os
import difflib
import unicodedata
import json
import ast
from datetime import datetime
import threading
from urllib.parse import urlparse

# --- DUAL SESSION ARCHITECTURE ---
import requests as std_requests
from requests.adapters import HTTPAdapter
from curl_cffi import requests as curl_requests
from bs4 import BeautifulSoup
import pandas as pd
import streamlit as st  

_CURRENT_YEAR = str(datetime.now().year)
_PREV_YEAR    = str(datetime.now().year - 1)

# 1. Standard Requests (For Tennis Abstract's older servers)
TA_SESSION = std_requests.Session()
adapter = HTTPAdapter(pool_connections=30, pool_maxsize=30)
TA_SESSION.mount('http://', adapter)
TA_SESSION.mount('https://', adapter)
TA_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})

# 2. Curl_CFFI (For bypassing TennisTonic's Cloudflare)
TT_SESSION = curl_requests.Session(impersonate="chrome120")

_CSV_LOCK = threading.Lock()  # Prevents thread collisions when saving surfaces

# ── DISK CACHE LAYER ─────────────────────────────────────────────────────────
# st.cache_data above the scrapers is memory-only and dies with the process;
# this layer persists scrape results on disk so app restarts and the discord
# bot share them. Failed scrapes are never cached (should_cache gate).
_SCRAPE_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.scrape_cache')
SCRAPE_DISK_TTL = 3 * 3600  # 3h: recent-form data goes stale once new matches finish


def _cache_pack(value):
    """Convert supported scraper results to JSON-safe tagged values."""
    if isinstance(value, pd.DataFrame):
        return {"__cache_type__": "dataframe", "value": value.to_json(orient="split", date_format="iso")}
    if isinstance(value, tuple):
        return {"__cache_type__": "tuple", "value": [_cache_pack(v) for v in value]}
    if isinstance(value, list):
        return [_cache_pack(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _cache_pack(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Unsupported cache value: {type(value).__name__}")


def _cache_unpack(value):
    """Restore values created by _cache_pack without executable deserialization."""
    if isinstance(value, dict) and value.get("__cache_type__") == "dataframe":
        from io import StringIO
        return pd.read_json(StringIO(value["value"]), orient="split")
    if isinstance(value, dict) and value.get("__cache_type__") == "tuple":
        return tuple(_cache_unpack(v) for v in value["value"])
    if isinstance(value, list):
        return [_cache_unpack(v) for v in value]
    if isinstance(value, dict):
        return {k: _cache_unpack(v) for k, v in value.items()}
    return value


def _disk_cached(should_cache):
    import hashlib
    import time as _time

    def deco(fn):
        def wrapper(url, *args, **kwargs):
            path = None
            try:
                os.makedirs(_SCRAPE_CACHE_DIR, exist_ok=True)
                os.chmod(_SCRAPE_CACHE_DIR, 0o700)
                key = hashlib.sha256(f"{fn.__name__}|{url}".encode()).hexdigest()
                path = os.path.join(_SCRAPE_CACHE_DIR, key + '.json')
                if os.path.exists(path) and _time.time() - os.path.getmtime(path) < SCRAPE_DISK_TTL:
                    with open(path, encoding="utf-8") as f:
                        return _cache_unpack(json.load(f))
            except Exception:
                pass
            result = fn(url, *args, **kwargs)
            try:
                if path and should_cache(result):
                    temp_path = path + ".tmp"
                    with open(temp_path, "w", encoding="utf-8") as f:
                        json.dump(_cache_pack(result), f, separators=(",", ":"))
                    os.chmod(temp_path, 0o600)
                    os.replace(temp_path, path)
            except Exception:
                pass
            return result
        wrapper.__name__ = fn.__name__
        wrapper.__qualname__ = fn.__qualname__
        return wrapper
    return deco


def _prune_scrape_cache(max_age_s=86400):
    """Drop cache files older than a day so the dir doesn't grow unbounded."""
    import time as _time
    try:
        for f in os.listdir(_SCRAPE_CACHE_DIR):
            p = os.path.join(_SCRAPE_CACHE_DIR, f)
            if _time.time() - os.path.getmtime(p) > max_age_s:
                os.remove(p)
    except Exception:
        pass


_prune_scrape_cache()
# ─────────────────────────────────────────────────────────────────────────────

# ── GLOBAL IN-MEMORY CACHES ──
_RANKINGS_CACHE = None
_ADV_STATS_CACHE = None
_TOUR_URL_SURF_CACHE = {} 

_TENNISTONIC_HOSTS = {"tennistonic.com", "www.tennistonic.com"}


def validate_tennistonic_url(url: str) -> str:
    """Return a fetchable TennisTonic URL or raise ValueError.

    Keeping this allowlist beside the HTTP client prevents SSRF even if a
    future UI or script forgets to validate user input first.
    """
    candidate = str(url or "").strip()
    try:
        parsed = urlparse(candidate)
    except ValueError as exc:
        raise ValueError("Invalid TennisTonic URL") from exc
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or host not in _TENNISTONIC_HOSTS:
        raise ValueError("Only https://tennistonic.com URLs are allowed")
    if parsed.username or parsed.password:
        raise ValueError("Credentials are not allowed in URLs")
    return candidate

def normalize_name(name: str) -> str:
    if not isinstance(name, str): return ""
    name = "".join(c for c in unicodedata.normalize("NFD", name) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zA-Z\s]", "", name).lower().strip()

def _infer_tour(player_name: str) -> str | None:
    global _RANKINGS_CACHE
    try:
        if _RANKINGS_CACHE is None:
            csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "global_rankings.csv")
            if not os.path.exists(csv_path): return None
            _RANKINGS_CACHE = pd.read_csv(csv_path, usecols=["Normalized_Name", "Tour"])
            
        norm = normalize_name(player_name)
        row = _RANKINGS_CACHE[_RANKINGS_CACHE["Normalized_Name"] == norm]
        if not row.empty: return str(row.iloc[0]["Tour"]).upper()
        matches = difflib.get_close_matches(norm, _RANKINGS_CACHE["Normalized_Name"].tolist(), n=1, cutoff=0.85)
        if matches: return str(_RANKINGS_CACHE[_RANKINGS_CACHE["Normalized_Name"] == matches[0]].iloc[0]["Tour"]).upper()
    except Exception: pass
    return None

def _get_ta_slugs(player_name: str) -> list[str]:
    parts = player_name.strip().split()
    safe_parts = [re.sub(r'[^a-zA-Z]', '', p).capitalize() for p in parts if p]
    if not safe_parts: return []
    
    slugs = []
    slugs.append("".join(safe_parts))
    
    if len(safe_parts) >= 3:
        slugs.append(safe_parts[0] + safe_parts[-1])
        slugs.append(safe_parts[0] + safe_parts[1] + safe_parts[-1])
        slugs.append(safe_parts[0] + "".join(safe_parts[-2:]))
        
    slugs.append("".join(reversed(safe_parts)))
    return list(dict.fromkeys(slugs))


def _parse_ta_stats_table(soup, surface: str) -> dict | None:
    target_surf = surface.lower() if surface != 'All Surfaces' else 'all'
    
    tables_to_check = ['last52-splits', 'career-splits', 'last52-splits-chall', 'career-splits-chall', 'itf-career-splits']
    best_result = None
    
    for tid in tables_to_check:
        table = soup.find('table', {'id': tid})
        if not table: continue
        rows = table.find_all('tr')
        if len(rows) < 2: continue

        headers = [th.text.strip().lower() for th in rows[0].find_all(['th', 'td'])]
        def ci(name): return headers.index(name) if name in headers else None

        split_i = ci('split') or 0
        m_i = ci('m'); win_i = ci('win%'); set_i = ci('set%'); gm_i = ci('game%')
        tb_i = ci('tb%'); ms_i = ci('ms'); hld_i = ci('hld%'); brk_i = ci('brk%')
        ace_i = ci('a%'); df_i = ci('df%'); fin_i = ci('1stin'); fw_i = ci('1st%')
        sw_i = ci('2nd%'); spw_i = ci('spw'); rpw_i = ci('rpw'); tpw_i = ci('tpw'); dr_i = ci('dr')

        for row in rows[1:]:
            cells = row.find_all(['td', 'th'])
            if not cells: continue
            row_label = cells[split_i].text.strip().lower() if split_i < len(cells) else ''
            
            if target_surf == 'all':
                if row_label not in ('career', 'total', 'overall'): continue
            else:
                if not row_label.startswith(target_surf[:4]): continue

            def _v(idx):
                if idx is not None and idx < len(cells):
                    txt = cells[idx].text.strip().replace('%', '')
                    if not txt or txt == '-': return None
                    try: return float(txt)
                    except Exception: pass
                return None
                
            result = {}
            v_m = _v(m_i)
            if v_m is not None: result['Matches'] = v_m
            
            v_hld = _v(hld_i); v_brk = _v(brk_i); v_ace = _v(ace_i)
            v_fin = _v(fin_i); v_fw  = _v(fw_i);  v_sw  = _v(sw_i); v_df = _v(df_i)
            v_win = _v(win_i); v_set = _v(set_i); v_gm = _v(gm_i)
            v_tb = _v(tb_i); v_ms = _v(ms_i); v_spw = _v(spw_i); v_rpw = _v(rpw_i)
            v_tpw = _v(tpw_i); v_dr = _v(dr_i)

            if v_hld is not None: result['Hold%'] = v_hld
            if v_brk is not None: result['Brk%'] = v_brk
            if v_ace is not None: result['Ace%'] = v_ace
            if v_fin is not None: result['1stIn%'] = v_fin
            if v_fw  is not None: result['1st%W'] = v_fw
            if v_sw  is not None: result['2nd%W'] = v_sw
            if v_df  is not None: result['DF%'] = v_df
            if v_win is not None: result['Win%'] = v_win
            if v_set is not None: result['Set%'] = v_set
            if v_gm  is not None: result['Game%'] = v_gm
            if v_tb  is not None: result['TB%'] = v_tb
            if v_ms  is not None: result['MS'] = v_ms
            if v_spw is not None: result['SPW'] = v_spw
            if v_rpw is not None: result['RPW'] = v_rpw
            if v_tpw is not None: result['TPW'] = v_tpw
            if v_dr  is not None: result['DR'] = v_dr
            
            if len(result) >= 3 and 'SPW' in result and 'DR' in result:
                if result.get('Matches', 0) >= 10:
                    return result
                elif best_result is None:
                    best_result = result
            
    return best_result

def _parse_ta_matchmx_directly(js_text: str, surface: str) -> dict | None:
    mm_match = re.search(r'(?:var\s+)?matchmx(?:_dubs)?\s*=\s*(\[[\s\S]*?\]);', js_text)
    mh_match = re.search(r'(?:var\s+)?matchhead(?:_dubs)?\s*=\s*(\[[\s\S]*?\]);', js_text)
    if not mm_match or not mh_match: return None
        
    try: headers = json.loads(mh_match.group(1).replace("'", '"'))
    except Exception: return None
    try: rows = json.loads(mm_match.group(1))
    except Exception: return None

    def gi(name, alt=None): 
        if name in headers: return headers.index(name)
        if alt and alt in headers: return headers.index(alt)
        return -1
        
    i_surf = gi('surf')
    i_aces, i_dfs, i_svpt = gi('aces'), gi('dfs'), gi('svpt')
    i_1stin, i_1stwon, i_2ndwon = gi('1stIn'), gi('1stWon'), gi('2ndWon')
    i_svgms, i_bpsaved, i_bpfaced = gi('SvGms'), gi('bpSaved'), gi('bpFaced')
    
    i_osvgms, i_obpsaved, i_obpfaced = gi('oSvGms'), gi('obpSaved'), gi('obpFaced')
    i_osvpt = gi('oSvPt', 'opts')
    i_o1stwon = gi('o1stWon', 'ofwon')
    i_o2ndwon = gi('o2ndWon', 'oswon')

    if i_svpt == -1 or i_svgms == -1: return None

    t_svpt = t_aces = t_dfs = t_1stin = t_1stwon = t_2ndwon = t_svgms = t_bpsaved = t_bpfaced = 0
    t_osvgms = t_obpsaved = t_obpfaced = t_osvpt = t_o1stwon = t_o2ndwon = n = 0
    target_surf = surface.lower()
    
    for row in rows:
        if len(row) <= max(i_bpfaced, i_obpfaced): continue
        row_surf = str(row[i_surf]).strip().lower() if i_surf != -1 else ""
        if target_surf != 'all' and not row_surf.startswith(target_surf[:4]): continue

        try:
            svpt = int(row[i_svpt]) if str(row[i_svpt]).lstrip('-').isdigit() else 0
            if svpt <= 0: continue
            svgms = int(row[i_svgms]) if str(row[i_svgms]).lstrip('-').isdigit() else 0
            if svgms <= 0: continue
            
            t_svpt += svpt; t_svgms += svgms
            t_aces += int(row[i_aces]) if i_aces != -1 and str(row[i_aces]).lstrip('-').isdigit() else 0
            t_dfs += int(row[i_dfs]) if i_dfs != -1 and str(row[i_dfs]).lstrip('-').isdigit() else 0
            t_1stin += int(row[i_1stin]) if i_1stin != -1 and str(row[i_1stwon]).lstrip('-').isdigit() else 0
            t_1stwon += int(row[i_1stwon]) if i_1stwon != -1 and str(row[i_1stwon]).lstrip('-').isdigit() else 0
            t_2ndwon += int(row[i_2ndwon]) if i_2ndwon != -1 and str(row[i_2ndwon]).lstrip('-').isdigit() else 0
            
            if i_osvgms != -1 and str(row[i_osvgms]).lstrip('-').isdigit():
                t_osvgms += int(row[i_osvgms])
                t_obpsaved += int(row[i_obpsaved]) if i_obpsaved != -1 and str(row[i_obpsaved]).lstrip('-').isdigit() else 0
                t_obpfaced += int(row[i_obpfaced]) if i_obpfaced != -1 and str(row[i_obpfaced]).lstrip('-').isdigit() else 0
            
            if i_osvpt != -1 and str(row[i_osvpt]).lstrip('-').isdigit():
                t_osvpt += int(row[i_osvpt])
                t_o1stwon += int(row[i_o1stwon]) if i_o1stwon != -1 and str(row[i_o1stwon]).lstrip('-').isdigit() else 0
                t_o2ndwon += int(row[i_o2ndwon]) if i_o2ndwon != -1 and str(row[i_o2ndwon]).lstrip('-').isdigit() else 0
                
            n += 1
        except Exception: pass
        
    if n < 5 or t_svpt == 0 or t_svgms == 0: return None
    
    hld_pct = t_svgms / (t_svgms + (t_bpfaced - t_bpsaved)) * 100 if t_svgms > 0 else 75.0
    brk_pct = (t_obpfaced - t_obpsaved) / t_osvgms * 100 if t_osvgms > 0 else 20.0
    ace_pct = (t_aces / t_svpt) * 100
    fstin_pct = (t_1stin / t_svpt) * 100
    fstw_pct = (t_1stwon / t_1stin) * 100 if t_1stin > 0 else 65.0
    sndw_pct = (t_2ndwon / (t_svpt - t_1stin)) * 100 if (t_svpt - t_1stin) > 0 else 50.0
    df_pct = (t_dfs / t_svpt) * 100
    
    spw = t_1stwon + t_2ndwon
    spw_pct = (spw / t_svpt) * 100 if t_svpt > 0 else 60.0
    
    if t_osvpt > 0:
        rpw = t_osvpt - (t_o1stwon + t_o2ndwon)
        rpw_pct = (rpw / t_osvpt) * 100
        tpw_pct = ((spw + rpw) / (t_svpt + t_osvpt)) * 100
    else:
        rpw_pct = 25.0 + (brk_pct * 0.6)
        tpw_pct = (spw_pct + rpw_pct) / 2.0
        
    spl_pct = 100.0 - spw_pct
    dr = (rpw_pct / spl_pct) if spl_pct > 0 else 1.0
    
    return {
        "Hold%": round(hld_pct, 1),
        "Brk%": round(brk_pct, 1),
        "Ace%": round(ace_pct, 1),
        "1stIn%": round(fstin_pct, 1),
        "1st%W": round(fstw_pct, 1),
        "2nd%W": round(sndw_pct, 1),
        "DF%": round(df_pct, 2),
        "SPW": round(spw_pct, 1),
        "RPW": round(rpw_pct, 1),
        "TPW": round(tpw_pct, 1),
        "DR": round(dr, 2)
    }

def scrape_tennis_abstract_stats(player_name: str, surface: str = "all") -> dict | None:
    surface_map = {"Hard": "hard", "Clay": "clay", "Grass": "grass", "Indoor Hard": "hard", "All": "all", "all": "all"}
    surf_param = surface_map.get(surface, "all")

    _tour = _infer_tour(player_name)
    slugs = _get_ta_slugs(player_name)
    
    _cgi_urls = []

    for slug in slugs:
        if _tour == "WTA":
            _cgi_urls.extend([f"https://www.tennisabstract.com/cgi-bin/wplayer.cgi?p={slug}", f"https://www.tennisabstract.com/cgi-bin/player.cgi?p={slug}"])
        else:
            _cgi_urls.extend([f"https://www.tennisabstract.com/cgi-bin/player.cgi?p={slug}", f"https://www.tennisabstract.com/cgi-bin/wplayer.cgi?p={slug}"])

    for cgi_url in _cgi_urls:
        try:
            # 🎯 TA_SESSION (Standard Requests) used here for Tennis Abstract
            cgi_r = TA_SESSION.get(cgi_url, timeout=8)
            if cgi_r.status_code == 200 and len(cgi_r.text) > 500 and "player not found" not in cgi_r.text.lower():
                soup = BeautifulSoup(cgi_r.text, "html.parser")
                stats = _parse_ta_stats_table(soup, surf_param)
                if stats and len(stats) >= 3:
                    return stats
                    
                stats = _parse_ta_matchmx_directly(cgi_r.text, surf_param)
                if stats and len(stats) >= 3:
                    return stats
        except Exception: pass

    return None

def _fetch_surface_from_tt_url(url: str):
    if not url: return None
    try:
        url = validate_tennistonic_url(url)
    except ValueError:
        return None
    if url in _TOUR_URL_SURF_CACHE: return _TOUR_URL_SURF_CACHE[url]
    try:
        # 🎯 TT_SESSION (curl_cffi) used here for TennisTonic Cloudflare
        res = TT_SESSION.get(url, timeout=10)
        soup = BeautifulSoup(res.text, "html.parser")
        surface = None
        
        header = soup.find("div", class_="page-heading")
        if header:
            cands = header.find_all(class_=re.compile(r'grass_text|surface[1-6]'))
            for c in cands:
                txt = c.text.strip().lower()
                if "indoor" in txt or "i.hard" in txt or "carpet" in txt: surface = "Indoor Hard"
                elif "hard" in txt: surface = "Hard"
                elif "clay" in txt: surface = "Clay"
                elif "grass" in txt: surface = "Grass"
                if surface: break
                
        if not surface:
            for c in soup.find_all(["div", "span"], class_=re.compile(r'grass_text|surface[1-6]'), limit=3):
                txt = c.text.strip().lower()
                if len(txt) > 20: continue
                if "indoor" in txt or "i.hard" in txt or "carpet" in txt: surface = "Indoor Hard"
                elif "hard" in txt: surface = "Hard"
                elif "clay" in txt: surface = "Clay"
                elif "grass" in txt: surface = "Grass"
                if surface: break
                
        _TOUR_URL_SURF_CACHE[url] = surface
        return surface
    except:
        return None

def scrape_ta_recent_matches(player_name: str, max_matches: int = 25, tour: str = None) -> pd.DataFrame:
    MM_DATE, MM_TOURNEY, MM_SURFACE = 0, 1, 2
    MM_WL, MM_SCORE, MM_OPP = 4, 9, 11
    _TA_SURF_MAP = {"hard": "Hard", "clay": "Clay", "grass": "Grass", "indoor hard": "Indoor Hard", "carpet": "Indoor Hard", "i.hard": "Indoor Hard"}

    if tour is None: tour = _infer_tour(player_name)
    slugs = _get_ta_slugs(player_name)
    
    _cgi_urls = []
    for slug in slugs:
        if tour == "WTA": 
            _cgi_urls.extend([f"https://www.tennisabstract.com/cgi-bin/wplayer.cgi?p={slug}", f"https://www.tennisabstract.com/cgi-bin/player.cgi?p={slug}"])
        else: 
            _cgi_urls.extend([f"https://www.tennisabstract.com/cgi-bin/player.cgi?p={slug}", f"https://www.tennisabstract.com/cgi-bin/wplayer.cgi?p={slug}"])

    matches = []
        
    for cgi_url in _cgi_urls:
        try:
            # 🎯 TA_SESSION (Standard Requests) used here for Tennis Abstract
            r = TA_SESSION.get(cgi_url, timeout=12)
            if r.status_code == 200 and len(r.text) > 500:
                mm_match = re.search(r'(?:var\s+)?matchmx\s*=\s*(\[[\s\S]*?\]);', r.text, re.S)
                if mm_match:
                    try: rows = json.loads(mm_match.group(1))
                    except Exception:
                        try: rows = ast.literal_eval(mm_match.group(1))
                        except Exception: rows = []
                        
                    for row in rows[:max_matches]:
                        if not isinstance(row, list) or len(row) <= MM_OPP: continue
                        try:
                            date_raw = str(row[MM_DATE]).strip()
                            if re.match(r'^\d{8}$', date_raw): date_raw = f"{date_raw[6:8]} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(date_raw[4:6])-1]} {date_raw[2:4]}"
                            surface = _TA_SURF_MAP.get(str(row[MM_SURFACE]).strip().lower(), "Hard")
                            opponent = str(row[MM_OPP]).strip()
                            if not opponent or opponent in ("-", ""): continue

                            matches.append({
                                "Player": player_name, "Tournament": str(row[MM_TOURNEY]).strip(),
                                "Opponent": opponent, "Result": "W" if str(row[MM_WL]).strip().upper().startswith("W") else "L",
                                "Score": " ".join(re.findall(r"\d+-\d+", str(row[MM_SCORE]).strip())) or "0-0",
                                "Date": date_raw, "Surface": surface,
                            })
                        except Exception: continue
                if matches:
                    df = pd.DataFrame(matches)
                    if "Surface" not in df.columns: df["Surface"] = None
                    return df
        except Exception: pass
        
    return pd.DataFrame(columns=["Player", "Tournament", "Opponent", "Result", "Score", "Date", "Surface"])

def extract_ytd_from_html(html, p_name):
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        headers = [h.text.strip().lower() for h in table.find_all(["th", "td"])]
        if any(x in headers for x in ["w/l", "sum.", "total", "sum", "hard", "clay"]):
            stat_dict = {"Player": p_name, "Year": "Total", "Career_Sum": "N/A"}
            found_ytd = False
            for row in table.find_all("tr"):
                cell_texts = [c.text.strip() for c in row.find_all(["td", "th"])]
                if not cell_texts: continue
                first_cell = cell_texts[0].lower()
                limit = min(len(headers), len(cell_texts))
                if first_cell in ["total", "sum.", "career"]:
                    for i in range(limit):
                        if any(x in headers[i] for x in ["w/l", "sum", "total"]): stat_dict["Career_Sum"] = cell_texts[i]
                if first_cell in ["ytd", _CURRENT_YEAR, _PREV_YEAR] and not found_ytd:
                    found_ytd = True
                    for i in range(limit):
                        col_name = headers[i]
                        val = cell_texts[i]
                        if any(x in col_name for x in ["w/l", "sum", "total"]): stat_dict["Sum."] = val
                        elif "hard" in col_name and "i.hard" not in col_name and "indoor" not in col_name: stat_dict["Hard"] = val
                        elif "clay" in col_name: stat_dict["Clay"] = val
                        elif "grass" in col_name: stat_dict["Grass"] = val
                        elif "i.hard" in col_name or "indoor" in col_name: stat_dict["I.hard"] = val
            if "Sum." in stat_dict or stat_dict["Career_Sum"] != "N/A":
                if "Sum." not in stat_dict: stat_dict["Sum."] = stat_dict["Career_Sum"]
                return stat_dict
    return None

@st.cache_data(ttl=43200, show_spinner=False)
@_disk_cached(lambda r: isinstance(r, tuple) and len(r) == 6 and not r[0].empty)
def scrape_h2h_data(url):
    try:
        url = validate_tennistonic_url(url)
        # 🎯 TT_SESSION (curl_cffi) used here for TennisTonic Cloudflare
        response = TT_SESSION.get(url, timeout=15)
        soup = BeautifulSoup(response.text, "html.parser")
        parts = url.strip("/").split("/")[-1]
        
        # Fixing the tilde alias for TT processing
        p1_name = parts.split("-Vs-")[0].replace("-", " ").replace("~", "-").replace("%20", " ")
        p2_name = parts.split("-Vs-")[1].replace("-", " ").replace("~", "-").replace("%20", " ")
        
        scraped_matches = []

        # --- PRIMARY RECENT MATCHES: Tennis Abstract ---
        ta_p1 = scrape_ta_recent_matches(p1_name, tour=_infer_tour(p1_name))
        ta_p2 = scrape_ta_recent_matches(p2_name, tour=_infer_tour(p2_name))
        recent_df = pd.concat([ta_p1, ta_p2], ignore_index=True)

        # --- FALLBACK: Scrape TennisTonic ---
        if recent_df.empty or len(recent_df) < 2:
            def extract_matches(container, player_name):
                if not container: return
                blacklist = {player_name.lower()}
                for m in container.find_all(["div", "li", "ul"], class_=re.compile(r"scoreRowss|match_row|row_score", re.I)):
                    opp_node = m.find("div", class_=re.compile(r"name_desktop_view|player_name", re.I)) or m.find("a", href=re.compile(r"/stats-players/"))
                    if opp_node:
                        for chunk in opp_node.text.lower().split("\n"):
                            if len(chunk.strip()) > 3: blacklist.add(chunk.strip())
                            
                current_tournament = "Unknown Event"
                current_surface = None
                
                for node in container.find_all(["div", "li", "ul"], class_=re.compile(r"tour_head|country_1|scoreRowss|match_row|row_score", re.I)):
                    c_str = " ".join(node.get("class", [])).lower()
                    
                    if "tour_head" in c_str or "country_1" in c_str:
                        a_tag = node.find("a")
                        if a_tag and "stats-players" not in a_tag.get("href", ""):
                            candidate = a_tag.text.strip().split("\n")[0].strip()
                            if 2 < len(candidate) < 80 and not any(x in candidate.lower() for x in ["loss", "win"]) and not any(bad in candidate.lower() or candidate.lower() in bad for bad in blacklist):
                                current_tournament = candidate
                                tour_url = a_tag["href"]
                                if not tour_url.startswith("http"): tour_url = "https://tennistonic.com" + tour_url
                                
                                current_surface = _fetch_surface_from_tt_url(tour_url)
                                if current_surface:
                                    _update_dynamic_surfaces(current_tournament, current_surface)
                                    
                        else:
                            candidate = node.get_text(separator=" ").strip().split("\n")[0].strip()
                            if 2 < len(candidate) < 80 and not any(x in candidate.lower() for x in ["loss", "win"]) and not any(bad in candidate.lower() or candidate.lower() in bad for bad in blacklist):
                                current_tournament = candidate
                                current_surface = None

                    elif "scorerowss" in c_str or "match_row" in c_str or "row_score" in c_str:
                        try:
                            opp_node = node.find("div", class_=re.compile(r"name_desktop_view|player_name", re.I)) or node.find("a", href=re.compile(r"/stats-players/"))
                            if not opp_node: continue
                            sets = re.findall(r"\d-\d", node.text)
                            date_match = re.search(r"(\d{4}-\d{2}-\d{2}|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{2,4}|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{1,2}/\d{4})", node.get_text(" "), re.I)
                            
                            scraped_matches.append({
                                "Player": player_name, 
                                "Tournament": current_tournament, 
                                "Opponent": opp_node.text.strip().split("\n")[0].strip(), 
                                "Result": "L" if "Loss" in node.text else "W", 
                                "Score": " ".join(sets) if sets else "", 
                                "Date": date_match.group(1) if date_match else "",
                                "Surface": current_surface 
                            })
                        except Exception: continue

            generic = soup.find_all("div", class_=re.compile(r"play_prev_tour_inner"))
            extract_matches(soup.find("div", class_="play_prev_tour_inner_left") or (generic[0] if len(generic) >= 2 else None), p1_name)
            extract_matches(soup.find("div", class_="play_prev_tour_inner_right") or (generic[1] if len(generic) >= 2 else None), p2_name)
            
            recent_df = pd.DataFrame(scraped_matches)
            if recent_df.empty: recent_df = pd.DataFrame(columns=["Player", "Tournament", "Opponent", "Result", "Score", "Date", "Surface"])
            elif "Tournament" not in recent_df.columns: recent_df["Tournament"] = "Unknown"
            if "Date" not in recent_df.columns: recent_df["Date"] = ""

        p1_url = p2_url = None
        for link in soup.find_all("a", href=re.compile(r"/stats-players/")):
            if parts.split("-Vs-")[0].lower() in link["href"].lower(): p1_url = link["href"]
            if parts.split("-Vs-")[1].lower() in link["href"].lower(): p2_url = link["href"]
        if p1_url and not p1_url.startswith("http"): p1_url = f"https://tennistonic.com{p1_url}"
        if p2_url and not p2_url.startswith("http"): p2_url = f"https://tennistonic.com{p2_url}"

        # 🎯 TT_SESSION (curl_cffi) used here for TennisTonic Cloudflare
        ytd_list = [d for d in [extract_ytd_from_html(TT_SESSION.get(u, timeout=10).text, n) if u else None for u, n in [(p1_url, p1_name), (p2_url, p2_name)]] if d]

        if len(ytd_list) < 2:
            for table in soup.find_all("table"):
                if len(table.find_all("th")) == 3:
                    h_texts = [h.text.strip().lower() for h in table.find_all("th")]
                    if any("stat" in h for h in h_texts) or (p1_name.lower() in h_texts[1:] or p2_name.lower() in h_texts[1:]):
                        fb1, fb2 = {"Player": p1_name, "Year": "Total", "Career_Sum": "N/A"}, {"Player": p2_name, "Year": "Total", "Career_Sum": "N/A"}
                        for row in table.find_all("tr"):
                            cells = row.find_all(["td", "th"])
                            if len(cells) == 3:
                                stat, v1, v2 = cells[0].text.strip().lower(), cells[1].text.strip(), cells[2].text.strip()
                                if stat in ["total", "sum.", "career"]: fb1["Career_Sum"], fb2["Career_Sum"] = v1, v2
                                elif any(x in stat for x in ["ytd", "w/l", "sum", _CURRENT_YEAR, _PREV_YEAR]): fb1["Sum."], fb2["Sum."] = v1, v2
                                elif "hard" in stat and "i.hard" not in stat: fb1["Hard"], fb2["Hard"] = v1, v2
                                elif "clay" in stat: fb1["Clay"], fb2["Clay"] = v1, v2
                                elif "grass" in stat: fb1["Grass"], fb2["Grass"] = v1, v2
                                elif "i.hard" in stat or "indoor" in stat: fb1["I.hard"], fb2["I.hard"] = v1, v2
                        if "Sum." in fb1:
                            if not any(d['Player'] == p1_name for d in ytd_list): ytd_list.append(fb1)
                            if not any(d['Player'] == p2_name for d in ytd_list): ytd_list.append(fb2)
                            break

        return recent_df, pd.DataFrame(ytd_list), p1_name, p2_name, p1_url, p2_url
    except Exception:
        return (pd.DataFrame(columns=["Player", "Tournament", "Opponent", "Result", "Score", "Surface"]), pd.DataFrame(), "Player A", "Player B", None, None)

def _update_dynamic_surfaces(tourney_name, surface):
    if not tourney_name or not surface: return
    try:
        file_path = "dynamic_surfaces.csv"
        clean_name = re.sub(r'(?i)\b(challenger|chall\.|chall|ch|m15|w15|m25|w25|w50|w75|w100)\b', '', tourney_name).strip().lower()
        
        with _CSV_LOCK:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
            else:
                df = pd.DataFrame(columns=["Tournament", "Surface"])
            
            if clean_name not in df["Tournament"].values:
                new_row = pd.DataFrame([{"Tournament": clean_name, "Surface": surface}])
                df = pd.concat([df, new_row], ignore_index=True)
                df.to_csv(file_path, index=False)
    except Exception:
        pass

@st.cache_data(ttl=43200, show_spinner=False)
@_disk_cached(lambda d: isinstance(d, dict) and bool(d.get('tourney_name') or d.get('h2h_1', 0) or d.get('h2h_2', 0) or d.get('surface')))
def scrape_metadata(url):
    debug_info = {"url_scraped": url, "h2h_1": 0, "h2h_2": 0, "tourney_name": "", "surface": None}
    try:
        url = validate_tennistonic_url(url)
        # 🎯 TT_SESSION (curl_cffi) used here for TennisTonic Cloudflare
        soup = BeautifulSoup(TT_SESSION.get(url, timeout=10).text, "html.parser")
        
        score_div = soup.find("div", class_="score")
        if score_div and score_div.find("p") and ":" in score_div.find("p").text.strip():
            parts = score_div.find("p").text.strip().split(":")
            try: 
                debug_info["h2h_1"] = int(parts[0].strip())
                debug_info["h2h_2"] = int(parts[1].strip())
            except Exception: pass
            
        is_h2h_page = "-vs-" in url.lower() or "head-to-head" in url.lower()
        
        if is_h2h_page:
            debug_info["page_type"] = "H2H Page"
            
            tourney_header = soup.find("div", class_="play_ground_text")
            if tourney_header and tourney_header.find("h2"):
                raw_text = tourney_header.find("h2").text.replace("Next playing in", "").strip()
                debug_info["tourney_name"] = raw_text.split("|")[0].strip()
                
            tourney_link_tag = soup.find("a", class_="next_play_link")
            if tourney_link_tag and "href" in tourney_link_tag.attrs:
                tour_url = tourney_link_tag["href"]
                if not tour_url.startswith("http"):
                    tour_url = "https://tennistonic.com" + tour_url
                debug_info["tournament_url"] = tour_url
                
                debug_info["surface"] = _fetch_surface_from_tt_url(tour_url)
                
        else:
            debug_info["page_type"] = "Tournament Page"
            
            header_div = soup.find("div", class_="page-heading")
            if header_div and header_div.find("h1"):
                debug_info["tourney_name"] = header_div.find("h1").text.strip()
                
                surf_candidates = header_div.find_all(class_=re.compile(r'grass_text|surface[1-6]'))
                for candidate in surf_candidates:
                    txt = candidate.text.strip().lower()
                    if not txt: continue
                    if "indoor" in txt or "i.hard" in txt or "carpet" in txt: debug_info["surface"] = "Indoor Hard"
                    elif "hard" in txt: debug_info["surface"] = "Hard"
                    elif "clay" in txt: debug_info["surface"] = "Clay"
                    elif "grass" in txt: debug_info["surface"] = "Grass"
                    if debug_info["surface"]: break

        if not debug_info["surface"]:
            for candidate in soup.find_all(["div", "span"], class_=re.compile(r'grass_text|surface[1-6]'), limit=3):
                txt = candidate.text.strip().lower()
                if len(txt) > 20: continue 
                if "indoor" in txt or "i.hard" in txt or "carpet" in txt: debug_info["surface"] = "Indoor Hard"
                elif "hard" in txt: debug_info["surface"] = "Hard"
                elif "clay" in txt: debug_info["surface"] = "Clay"
                elif "grass" in txt: debug_info["surface"] = "Grass"
                if debug_info["surface"]: break

        if debug_info["tourney_name"] and debug_info["surface"]:
            _update_dynamic_surfaces(debug_info["tourney_name"], debug_info["surface"])
                        
        return debug_info
        
    except Exception as e: 
        debug_info["error"] = str(e)
        return debug_info

def compute_stats_from_recent_matches(player_name, recent_df, tour=None):
    player_matches = recent_df[recent_df["Player"] == player_name].copy()
    if len(player_matches) < 5: return None
    games_won = games_lost = wins = 0
    for _, row in player_matches.iterrows():
        score = re.sub(r"[A-Za-z]", "", str(row.get("Score", ""))).strip()
        res = str(row.get("Result", ""))
        if res == "W": wins += 1
        sets = re.findall(r"(\d+)-(\d+)", score)
        if sets:
            side_a, side_b = sum(int(s[0]) for s in sets), sum(int(s[1]) for s in sets)
            if res == "W": games_won += max(side_a, side_b); games_lost += min(side_a, side_b)
            else: games_won += min(side_a, side_b); games_lost += max(side_a, side_b)

    if games_won + games_lost == 0: return None
    shrunk = 0.50 + (((games_won / (games_won + games_lost)) - 0.50) * 0.40)
    
    if tour == "WTA":
        hold_est, brk_est = max(52.0, min(45.0 + shrunk * 48.0, 75.0)), max(18.0, min(-5.0 + shrunk * 58.0, 40.0))
        ace_est, first_in = max(0.5, (hold_est - 55.0) * 0.15), max(52.0, min(56.0 + (brk_est - 20.0) * 0.15, 67.0))
    else:
        hold_est, brk_est = max(65.0, min(50.0 + shrunk * 56.0, 81.0)), max(10.0, min(-8.0 + shrunk * 60.0, 26.0))
        ace_est, first_in = max(1.0, (hold_est - 65.0) * 0.35), max(52.0, min(58.0 + (brk_est - 15.0) * 0.20, 68.0))

    first_w = max(50.0, min(hold_est - 8.0, 78.0))
    snd_w = 45.0 + (hold_est - 50.0) * 0.3
    df_est = max(1.0, 7.0 - (hold_est * 0.05))
    spw_est = 50.0 + (hold_est - 50.0) * 0.5
    rpw_est = 25.0 + (brk_est * 0.6)
    tpw_est = (spw_est + rpw_est) / 2.0
    dr_est = rpw_est / (100.0 - spw_est) if spw_est < 100 else 1.0

    return {
        "Hold%": round(hold_est, 1), "Brk%": round(brk_est, 1), "Ace%": round(ace_est, 1), 
        "1stIn%": round(first_in, 1), "1st%W": round(first_w, 1), "2nd%W": round(snd_w, 1),
        "DF%": round(df_est, 2), "SPW": round(spw_est, 1), "RPW": round(rpw_est, 1), 
        "TPW": round(tpw_est, 1), "DR": round(dr_est, 2), "Momentum": round(wins / len(player_matches), 2)
    }

def get_local_advanced_stats(player_name: str, surface_filter: str = "Hard", recent_df=None, player_url: str = None, tour: str = None) -> dict:
    global _ADV_STATS_CACHE
    
    if _ADV_STATS_CACHE is None:
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "advanced_player_stats.csv")
        if os.path.exists(csv_path):
            _ADV_STATS_CACHE = pd.read_csv(csv_path)
            
    if _ADV_STATS_CACHE is not None:
        norm_input = normalize_name(player_name)
        for surf in [surface_filter, "All"]:
            df_surf = _ADV_STATS_CACHE[_ADV_STATS_CACHE["Surface"] == surf].copy()
            df_surf["Norm"] = df_surf["Player"].apply(normalize_name)
            db_names = df_surf["Norm"].tolist()
            best_match = norm_input if norm_input in db_names else (difflib.get_close_matches(norm_input, db_names, n=1, cutoff=0.85)[0] if difflib.get_close_matches(norm_input, db_names, n=1, cutoff=0.85) else None)
            if best_match:
                res = df_surf[df_surf["Norm"] == best_match].iloc[0].to_dict()
                res["_source"] = f"LOCAL_DB_({surface_filter})"
                return res

    ta_stats = scrape_tennis_abstract_stats(player_name, surface=surface_filter)
    if ta_stats:
        ta_stats.setdefault("Momentum", 0.5)
        ta_stats["_source"] = f"TENNIS_ABSTRACT_({surface_filter})"
        return ta_stats

    if recent_df is not None and not recent_df.empty:
        computed = compute_stats_from_recent_matches(player_name, recent_df, tour=tour)
        if computed:
            computed["_source"] = "COMPUTED_FROM_RECENT"
            return computed

    return {"Hold%": 75.0, "Brk%": 20.0, "Ace%": 5.0, "1stIn%": 60.0, "1st%W": 65.0, "2nd%W": 50.0, "DF%": 4.0, "SPW": 65.0, "RPW": 35.0, "TPW": 50.0, "DR": 1.0, "Matches": 0, "Win%": 50.0, "Set%": 50.0, "Game%": 50.0, "TB%": 50.0, "MS": 0, "Momentum": 0.5, "_source": "HARDCODED_DEFAULT"}
