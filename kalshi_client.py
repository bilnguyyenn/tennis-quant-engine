"""
Kalshi API client for tennis prediction engine.
Based on TraderBot architecture: structured error handling, retry logic, and type validation.
"""

import requests
import time
import re
import json
import logging
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

logger = logging.getLogger(__name__)

# ============ CUSTOM EXCEPTIONS ============
class KalshiApiError(Exception): pass
class KalshiRateLimitError(KalshiApiError): pass
class KalshiAuthenticationError(KalshiApiError): pass
class KalshiNetworkError(KalshiApiError): pass

# ============ DATA MODELS ============
@dataclass
class TennisPlayer:
    name: str
    normalized_name: str
    def __post_init__(self):
        self.normalized_name = re.sub(r'\s+', ' ', self.name.lower().strip())

@dataclass
class TennisMarket:
    ticker: str
    title: str
    event_title: str
    player1: TennisPlayer
    player2: TennisPlayer
    yes_price_cents: float   # display price: raw ask + KALSHI_UI_FEE_CENTS (matches website)
    no_price_cents: float    # display price: raw ask + KALSHI_UI_FEE_CENTS (matches website)
    market_type: str
    created_at: Optional[datetime] = None
    start_time: Optional[datetime] = None
    # Raw exchange prices (no UI fee) — use these for money math (cost, ledger, maker limits)
    yes_ask_cents: float = 0.0
    yes_bid_cents: float = 0.0
    no_ask_cents: float = 0.0
    no_bid_cents: float = 0.0
    
    def get_implied_probabilities(self) -> Tuple[float, float]:
        total = self.yes_price_cents + self.no_price_cents
        if total <= 0: return 0.5, 0.5
        return self.yes_price_cents / total, self.no_price_cents / total
    
    def is_liquid(self, min_price_cents: int = 10, max_price_cents: int = 90) -> bool:
        return min_price_cents <= self.yes_price_cents <= max_price_cents and \
               min_price_cents <= self.no_price_cents <= max_price_cents

# ============ MAIN API CLIENT ============
@dataclass
class KalshiApiResponse:
    success: bool
    data: Any = None
    error: Optional[str] = None
    logs: List[str] = None
    def __post_init__(self):
        if self.logs is None: self.logs = []

class KalshiApiClient:
    # STRICT FILTER: Only pull explicit Match Winner markets to prevent "Set/Game" props from flipping odds
    TENNIS_SERIES_TICKERS = [
        "KXATPMATCH", "KXWTAMATCH", "KXITFMATCH", "KXITFWMATCH",
        "KXATPCHALLENGERMATCH", "KXWTACHALLENGERMATCH",   # ATP/WTA Challenger tour
    ]
    
    # Kalshi bakes a ~1.75 cent fee into their UI Ask prices. We add this so our odds perfectly match the website.
    KALSHI_UI_FEE_CENTS = 1.75
    
    def __init__(self, timeout: int = 20, max_retries: int = 3, base_delay: float = 1.0, min_odds_cents: int = 10, max_odds_cents: int = 90):
        self.base_url = "https://external-api.kalshi.com/trade-api/v2"
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.min_odds_cents = min_odds_cents
        self.max_odds_cents = max_odds_cents
        self.session = requests.Session()

    def _make_request(self, method: str, endpoint: str, params: Optional[Dict] = None) -> Tuple[Optional[Dict], Optional[str]]:
        url = f"{self.base_url}/{endpoint}"
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                response = self.session.request(method, url, params=params, timeout=self.timeout, headers={"User-Agent": "TennisH2H-Bot/1.0"})
                if response.status_code == 429:
                    if attempt < self.max_retries - 1:
                        time.sleep(self.base_delay * (2 ** attempt))
                        continue
                    raise KalshiRateLimitError(f"Rate limit exceeded after {self.max_retries} attempts")
                if response.status_code in (401, 403):
                    raise KalshiAuthenticationError(f"Auth failed: HTTP {response.status_code}")
                if response.status_code >= 500:
                    if attempt < self.max_retries - 1:
                        time.sleep(self.base_delay * (2 ** attempt))
                        continue
                    raise KalshiNetworkError(f"Server error: HTTP {response.status_code}")
                
                response.raise_for_status()
                return response.json(), None
                
            except (KalshiRateLimitError, KalshiAuthenticationError):
                raise
            except requests.exceptions.RequestException as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.base_delay * (2 ** attempt))
                    continue
                break
        
        return None, f"Failed after {self.max_retries} attempts. Last error: {str(last_exception)}"

    def get_tennis_events(self, max_pages: int = 200, verbose: bool = True) -> KalshiApiResponse:
        markets, logs, seen_tickers = [], [], set()
        logs.append("📡 Querying /markets endpoint strictly for Match Winner series...")

        raw_sample_dumped = False

        for series in self.TENNIS_SERIES_TICKERS:
            cursor, pages, series_count = None, 0, 0
            while pages < max_pages:
                params = {"limit": 200, "status": "open", "series_ticker": series}
                if cursor: params["cursor"] = cursor

                data, error = self._make_request("GET", "markets", params=params)
                if error: break
                batch = data.get("markets", [])
                if not batch: break
                
                # DEEP DEBUG: Dump the exact JSON payload of the very first market we see
                if not raw_sample_dumped and len(batch) > 0:
                    logs.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                    logs.append("🔍 DEEP DEBUG: RAW API JSON SAMPLE")
                    logs.append(json.dumps(batch[0], indent=2))
                    logs.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                    raw_sample_dumped = True

                for m in batch:
                    t = m.get("ticker", "")
                    if t and t not in seen_tickers:
                        seen_tickers.add(t)
                        markets.append(m)
                        series_count += 1
                        
                cursor = data.get("cursor")
                if not cursor: break
                pages += 1

            if series_count: logs.append(f"  ✅ {series}: {series_count} match markets")
            time.sleep(0.3)

        logs.append(f"✅ Sweep complete. Fetched {len(markets)} unique match-winner markets.")
        return KalshiApiResponse(success=True, data=markets, logs=logs)

    def extract_tennis_markets(
        self,
        events_data: List[Dict],
        min_price_cents: Optional[int] = None,
        max_price_cents: Optional[int] = None,
        verbose: bool = True,
    ) -> KalshiApiResponse:
        markets, logs = [], []
        min_price = min_price_cents if min_price_cents is not None else self.min_odds_cents
        max_price = max_price_cents if max_price_cents is not None else self.max_odds_cents

        skipped_reasons = {
            'not_binary': 0, 'junk_keyword': 0, 'invalid_odds': 0,
            'ghost_market_no_liquidity': 0, 'no_players': 0
        }
        
        skipped_names = {k: [] for k in skipped_reasons.keys()}

        junk_keywords = ["over", "under", "gdp", "election", "temperature",
                         "nominee", "oscars", "points", "total", "spread",
                         "grand slam", "grandslam", "ranking", "ranked", "retire",
                         "number of", "how many", "sets won", "games won",
                         "win a set", "first set", "2nd set", "3rd set", 
                         "tiebreak", "exactly"]

        def get_exact_cents(m_dict: Dict, key: str) -> float:
            val_d = m_dict.get(f"{key}_dollars")
            if val_d is not None: return float(val_d) * 100.0
            val = m_dict.get(key)
            if val is not None: return float(val)
            return 0.0

        def parse_start_time(m_dict: Dict, event_ticker: str) -> Optional[datetime]:
            raw_exp = m_dict.get('expected_expiration_time')
            if raw_exp:
                try:
                    dt = datetime.fromisoformat(raw_exp.replace('Z', '+00:00'))
                    return dt - timedelta(hours=3) 
                except Exception: pass
            return None

        # SMART FALLBACK: If Kalshi breaks the player names (e.g. Yes = de Minaur, No = de Minaur)
        # We manually rebuild the player list by parsing the title.
        def resolve_broken_names(title_str, p1, p2):
            if p1 and p2 and p1.lower() != p2.lower():
                return p1, p2
                
            vs_match = re.search(r'(?:the\s+)?([A-Za-z\s\-\']+?)\s+vs\.?\s+([A-Za-z\s\-\']+?)(?:[:\s]|professional)', title_str, re.IGNORECASE)
            if vs_match:
                n1 = vs_match.group(1).strip()
                n2 = vs_match.group(2).strip()
                if n1.lower().startswith('win '): n1 = n1[4:].strip()
                if n1.lower().startswith('the '): n1 = n1[4:].strip()
                
                if p1:
                    if n1.lower() in p1.lower() or p1.lower() in n1.lower(): p2 = n2
                    else: p2 = n1
                elif p2:
                    if n1.lower() in p2.lower() or p2.lower() in n1.lower(): p1 = n2
                    else: p1 = n1
                else:
                    p1, p2 = n1, n2
            return p1, p2

        event_buckets: Dict[str, List[Dict]] = {}
        for market in events_data:
            if market.get('market_type') != 'binary':
                skipped_reasons['not_binary'] += 1
                if len(skipped_names['not_binary']) < 5: skipped_names['not_binary'].append(market.get('title', 'Unknown'))
                continue
                
            title = market.get('title', '').lower()
            
            # FIXED: \b ensures we only match whole words (fixes the "Wunderlich" bug)
            if any(re.search(rf'\b{re.escape(word)}\b', title) for word in junk_keywords):
                skipped_reasons['junk_keyword'] += 1
                if len(skipped_names['junk_keyword']) < 5: skipped_names['junk_keyword'].append(market.get('title', 'Unknown'))
                continue

            et = market.get('event_ticker', '')
            if not et: continue
            event_buckets.setdefault(et, []).append(market)

        seen_matchups = set()

        for event_ticker, bucket in event_buckets.items():
            if len(bucket) == 2:
                # ==========================================
                # LEGACY V1 DUAL-MARKET BUCKET
                # ==========================================
                m1, m2 = bucket[0], bucket[1]
                
                def get_full_name(m):
                    t = m.get('title', '')
                    match = re.match(r'Will (.+?) win', t, re.IGNORECASE)
                    if match and ' set' not in t.lower(): return match.group(1).strip()
                    return m.get('yes_sub_title', '').strip()
                    
                p1_name = get_full_name(m1)
                p2_name = get_full_name(m2)
                p1_name, p2_name = resolve_broken_names(m1.get('title', ''), p1_name, p2_name)
                
                p1_bid, p1_ask = get_exact_cents(m1, 'yes_bid'), get_exact_cents(m1, 'yes_ask')
                if p1_ask == 0 and get_exact_cents(m1, 'no_bid') > 0: p1_ask = 100.0 - get_exact_cents(m1, 'no_bid')
                p2_bid, p2_ask = get_exact_cents(m2, 'yes_bid'), get_exact_cents(m2, 'yes_ask')
                if p2_ask == 0 and get_exact_cents(m2, 'no_bid') > 0: p2_ask = 100.0 - get_exact_cents(m2, 'no_bid')
                
                p1_price = min(99.0, p1_ask + self.KALSHI_UI_FEE_CENTS) if p1_ask > 0 else (min(99.0, p1_bid + self.KALSHI_UI_FEE_CENTS) if p1_bid > 0 else 50.0)
                p2_price = min(99.0, p2_ask + self.KALSHI_UI_FEE_CENTS) if p2_ask > 0 else (min(99.0, p2_bid + self.KALSHI_UI_FEE_CENTS) if p2_bid > 0 else 50.0)
                
                market_to_use = m1

            elif len(bucket) == 1:
                # ==========================================
                # NEW V2 SINGLE MARKET
                # ==========================================
                m1 = bucket[0]
                p1_name = m1.get('yes_sub_title', '').strip() or m1.get('yes_title', '').strip()
                p2_name = m1.get('no_sub_title', '').strip() or m1.get('no_title', '').strip()
                
                if not p1_name or not p2_name:
                    outcomes = m1.get('outcomes', [])
                    if len(outcomes) >= 2:
                        p1_name, p2_name = outcomes[0].strip(), outcomes[1].strip()
                        
                # Fix Kalshi Name Glitches
                p1_name, p2_name = resolve_broken_names(m1.get('title', ''), p1_name, p2_name)
                        
                p1_bid, p1_ask = get_exact_cents(m1, 'yes_bid'), get_exact_cents(m1, 'yes_ask')
                p2_bid, p2_ask = get_exact_cents(m1, 'no_bid'), get_exact_cents(m1, 'no_ask')
                
                if p1_ask == 0 and p2_bid > 0: p1_ask = 100.0 - p2_bid
                if p2_ask == 0 and p1_bid > 0: p2_ask = 100.0 - p1_bid
                if p1_bid == 0 and p2_ask > 0: p1_bid = 100.0 - p2_ask
                if p2_bid == 0 and p1_ask > 0: p2_bid = 100.0 - p1_ask
                
                # Apply Kalshi's UI Taker Fee exactly so odds match perfectly
                p1_price = min(99.0, p1_ask + self.KALSHI_UI_FEE_CENTS) if p1_ask > 0 else (min(99.0, p1_bid + self.KALSHI_UI_FEE_CENTS) if p1_bid > 0 else 50.0)
                p2_price = min(99.0, p2_ask + self.KALSHI_UI_FEE_CENTS) if p2_ask > 0 else (min(99.0, p2_bid + self.KALSHI_UI_FEE_CENTS) if p2_bid > 0 else 50.0)
                
                market_to_use = m1

            else:
                continue 

            if not p1_name or not p2_name:
                skipped_reasons['no_players'] += 1
                if len(skipped_names['no_players']) < 5: skipped_names['no_players'].append(market_to_use.get('title', 'Unknown'))
                continue

            if p1_price <= 0 or p2_price <= 0:
                skipped_reasons['ghost_market_no_liquidity'] += 1
                if len(skipped_names['ghost_market_no_liquidity']) < 5: skipped_names['ghost_market_no_liquidity'].append(f"{p1_name} vs {p2_name}")
                continue

            if not (min_price <= p1_price <= max_price and min_price <= p2_price <= max_price):
                skipped_reasons['invalid_odds'] += 1
                if len(skipped_names['invalid_odds']) < 5: 
                    skipped_names['invalid_odds'].append(f"{p1_name} ({p1_price}¢) vs {p2_name} ({p2_price}¢)")
                continue
                
            dedup_key = tuple(sorted([p1_name.lower(), p2_name.lower()]))
            if dedup_key in seen_matchups: continue
            seen_matchups.add(dedup_key)

            try:
                start_dt = parse_start_time(market_to_use, event_ticker)
                market_obj = TennisMarket(
                    ticker=market_to_use.get('ticker', ''),
                    title=market_to_use.get('title', ''),
                    event_title=event_ticker,
                    player1=TennisPlayer(name=p1_name, normalized_name=""),
                    player2=TennisPlayer(name=p2_name, normalized_name=""),
                    yes_price_cents=p1_price,
                    no_price_cents=p2_price,
                    market_type='binary',
                    start_time=start_dt,
                    yes_ask_cents=p1_ask,
                    yes_bid_cents=p1_bid,
                    no_ask_cents=p2_ask,
                    no_bid_cents=p2_bid,
                )
                markets.append(market_obj)
                
                if len(markets) <= 3:
                    logs.append(f"🔍 DEEP DEBUG: PARSED MARKET #{len(markets)}")
                    logs.append(f"   => Title: {market_to_use.get('title', '')}")
                    logs.append(f"   => P1: {p1_name} | Ask: {p1_ask}¢ | UI Fee: {self.KALSHI_UI_FEE_CENTS}¢ -> Mapped Price: {p1_price}¢")
                    logs.append(f"   => P2: {p2_name} | Ask: {p2_ask}¢ | UI Fee: {self.KALSHI_UI_FEE_CENTS}¢ -> Mapped Price: {p2_price}¢")
                    logs.append("─" * 40)
                    
            except Exception as e:
                logs.append(f"❌ Error creating market object for {event_ticker}: {e}")
                continue

        logs.append(f"✅ Extracted {len(markets)} valid live H2H matchups")
        for reason, count in skipped_reasons.items():
            if count > 0:
                examples = ", ".join(skipped_names[reason])
                logs.append(f"  ⊘ Skipped {count} due to '{reason}' (e.g., {examples})")

        return KalshiApiResponse(success=True, data=markets, logs=logs)

    def get_player_odds(self, player_name: str, markets: List[TennisMarket], as_player1: bool = True) -> List[Tuple[TennisMarket, float]]:
        norm_player = player_name.lower().strip()
        results = []
        for market in markets:
            player = market.player1 if as_player1 else market.player2
            if norm_player in player.name.lower():
                odds_decimal = market.yes_price_cents / 100 if as_player1 else market.no_price_cents / 100
                results.append((market, odds_decimal))
        return results