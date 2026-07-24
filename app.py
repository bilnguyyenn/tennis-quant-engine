import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import streamlit as st
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)

import numpy as np
import requests
import os
import re
import difflib
import time
import json
import traceback
import random
import urllib.parse
import unicodedata
import datetime

from scraper import scrape_h2h_data, scrape_metadata, get_local_advanced_stats
from pipeline import engineer_features, calculate_ml_probabilities
from rankings import get_live_atp_rankings, get_player_rank
from surfaces import map_tournament_surface
from config import FEATURES, DEFAULT_RANK, DEFAULT_HEIGHT, DEFAULT_ELO, DEFAULT_AGE

# ======================================================================
# ⚙️ STRATEGY PARAMETERS — single source of truth: strategy_config.json
# (written by optimize_strategy.py; do NOT hardcode values here)
# ======================================================================
import strategy as strat
from kalshi_client import KalshiApiClient
STRAT_CFG = strat.load_strategy_config()
MIN_CONFIDENCE = STRAT_CFG["min_confidence"]
MIN_EDGE = STRAT_CFG["min_edge"]
MAX_EDGE = STRAT_CFG["max_edge"]
MIN_VEGAS_PROB = STRAT_CFG["min_market_prob"]
MAX_VEGAS_PROB = STRAT_CFG["max_market_prob"]
# ======================================================================


_KALSHI_HOSTS = {"kalshi.com", "www.kalshi.com"}
_TENNISTONIC_HOSTS = {"tennistonic.com", "www.tennistonic.com"}


def _url_host(url):
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except ValueError:
        return ""
    if parsed.scheme != "https" or parsed.username or parsed.password:
        return ""
    return (parsed.hostname or "").lower().rstrip(".")


def _is_kalshi_url(url):
    return _url_host(url) in _KALSHI_HOSTS


def _is_tennistonic_url(url):
    return _url_host(url) in _TENNISTONIC_HOSTS


def _kalshi_ticker_from_url(url):
    parsed = urllib.parse.urlparse(str(url or "").strip())
    query_ticker = urllib.parse.parse_qs(parsed.query).get("op_market_ticker", [""])[0]
    return (query_ticker or parsed.path.strip("/").split("/")[-1]).strip()


def odds_to_raw_ask(odds):
    """American odds (derived from Kalshi's UI-fee-inflated cents) → raw ask (0-1)."""
    if odds == 0:
        disp = 0.5
    elif odds < 0:
        disp = abs(odds) / (abs(odds) + 100.0)
    else:
        disp = 100.0 / (odds + 100.0)
    return max(disp - KalshiApiClient.KALSHI_UI_FEE_CENTS / 100.0, 0.01)


def _diag(label, exc):
    """Record a swallowed exception so it surfaces in the Diagnostics expander
    instead of vanishing. Returns None so callers can `return _diag(...)`."""
    import traceback
    msg = f"{label}: {type(exc).__name__}: {exc}"
    log = st.session_state.setdefault('_diagnostics', [])
    # keep the most recent 20, no duplicates of the same label+message
    if msg not in log:
        log.append(msg)
        del log[:-20]
    return None


def render_diagnostics():
    """Collapsed panel listing recently swallowed errors (empty = nothing logged)."""
    log = st.session_state.get('_diagnostics', [])
    if not log:
        return
    with st.expander(f"⚠️ Diagnostics ({len(log)})", expanded=False):
        st.caption("Errors the app handled silently this session — usually safe to ignore, "
                   "but useful when something (Kalshi sync, ledger) isn't behaving.")
        for m in reversed(log):
            st.text(m)
        if st.button("Clear diagnostics", key="clear_diag"):
            st.session_state['_diagnostics'] = []
            st.rerun()


def app_gates(p_model_pct, p_market, ask_price=None, odds=None, tour=None):
    """Per-gate booleans, same math as strat.qualifies(ask_price=...).

    edge is the NET edge: model prob − all-in execution cost (fees+slippage per
    entry_mode) when an ask is known; raw p−market otherwise. Every gate site
    in the app must go through here so it can't drift from the optimizer.
    Pass `tour` (ATP/WTA/ITF-M/ITF-W) to apply that tier's threshold overrides.
    """
    cfg = strat.tier_config(tour, STRAT_CFG) if tour else STRAT_CFG
    if ask_price is None and odds is not None:
        ask_price = odds_to_raw_ask(odds)
    if ask_price is not None and ask_price > 0:
        edge = strat.net_edge(p_model_pct / 100.0, ask_price, cfg)
    else:
        edge = (p_model_pct / 100.0) - p_market
    g = {
        'edge': edge,
        'edge_ok': cfg['min_edge'] <= edge <= cfg['max_edge'],
        'band_ok': cfg['min_market_prob'] <= p_market <= cfg['max_market_prob'],
        'conf_ok': p_model_pct >= cfg['min_confidence'],
    }
    g['ok'] = g['edge_ok'] and g['band_ok'] and g['conf_ok']
    return g

# ======================================================================
# 🎭 PLAYER NAME ALIAS DICTIONARY (Kalshi -> TennisTonic)
# ======================================================================
PLAYER_ALIASES = {
    "coco gauff": "Cori Gauff",
    "stan wawrinka": "Stanislas Wawrinka",
    "paula badosa": "Paula Badosa Gibert",
    "victoria azarenka": "Viktoria Azarenka",
    "j.j. wolf": "J.j. Wolf",
    "jj wolf": "J.j. Wolf",
    "lesya tsurenko": "Lesia Tsurenko",
    "diego schwartzman": "Diego Sebastian Schwartzman",
    "daniel elahi galan": "Daniel Elahi Galan Riveros",
    "sasha zverev": "Alexander Zverev",
    "alex de minaur": "Alex De Minaur"
}

def apply_alias(name):
    if not name: return name
    clean = name.lower().strip()
    return PLAYER_ALIASES.get(clean, name)
# ======================================================================

# --- ROBUST URL SLUG GENERATOR ---
# --- ROBUST URL SLUG GENERATOR ---
def generate_tt_slug(name):
    n = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    # Keep apostrophes — TennisTonic's slugs preserve them (D'Agostino, O'Connell);
    # stripping them produced "Dagostino" and 404'd the deep scan even though the
    # plain H2H link worked.
    n = re.sub(r"[^a-zA-Z\s\-']", '', n).strip()

    # Convert true hyphens to ~ for TennisTonic
    n = n.replace('-', '~')
    # Convert spaces to hyphens
    n = re.sub(r'\s+', '-', n)

    # Capitalize parts separated by -, ~, and ' (split on ' too so the letter after
    # an apostrophe is capitalized, not lowercased by str.capitalize() → D'Agostino).
    parts = re.split(r"([\-~'])", n)
    return ''.join(p.capitalize() if p not in ('-', '~', "'") else p for p in parts)

def _detect_tour_for_stats(player_name, rank_dict=None):
    try:
        gr = pd.read_csv("global_rankings.csv").dropna(subset=['Normalized_Name'])
        
        name_clean = ''.join(c for c in unicodedata.normalize('NFD', player_name) if unicodedata.category(c) != 'Mn')
        norm = re.sub(r'[^a-zA-Z\s]', '', name_clean).lower().strip()
        norm = ' '.join(norm.split()) # Fixes double spacing issues
        
        # 1. Try Exact Match
        exact_match = gr[gr['Normalized_Name'].str.lower().str.strip() == norm]
        if not exact_match.empty:
            return str(exact_match.iloc[0].get('Tour', 'ATP')).upper()
            
        # 2. Try Fuzzy Match (Catches missing initials, slight misspellings)
        import difflib
        db_names = gr['Normalized_Name'].astype(str).str.lower().str.strip().tolist()
        matches = difflib.get_close_matches(norm, db_names, n=1, cutoff=0.8)
        if matches:
            fuzzy_match = gr[gr['Normalized_Name'].str.lower().str.strip() == matches[0]]
            return str(fuzzy_match.iloc[0].get('Tour', 'ATP')).upper()
            
    except Exception:
        pass
        
    return 'ATP'

def american_to_decimal(odds):
    if odds == 0: return 2.0
    if odds > 0: return (odds / 100.0) + 1.0
    return (100.0 / abs(odds)) + 1.0

def get_sharp_prob(name_a, name_b):
    """Sharp-book vig-free P(name_a wins): Pinnacle direct (no quota, covers ITF)
    first, then The Odds API. Returns (prob_a, book) or (None, None)."""
    try:
        import pinnacle_odds
        p, book = pinnacle_odds.lookup_sharp_prob(name_a, name_b)
        if p is not None:
            return p, book
    except Exception as _e:
        _diag("Pinnacle sharp lookup", _e)
    try:
        import live_odds
        if live_odds.is_enabled():
            return live_odds.lookup_sharp_prob(name_a, name_b)
    except Exception as _e:
        _diag("Odds API sharp lookup", _e)
    return None, None


def get_blend_market_prob(name_a, name_b, kalshi_true_prob_a):
    """Market prob fed to the model blend: live sharp-book price (Pinnacle, else
    Odds API) when it matches, else Kalshi's own vig-free price.
    Returns (prob_a, sharp_book_or_None)."""
    sharp_p, book = get_sharp_prob(name_a, name_b)
    if sharp_p is not None:
        return sharp_p, book
    return kalshi_true_prob_a, None

# 📈 INSTITUTIONAL VIG REMOVAL (POWER METHOD) — math lives in strategy.py
def get_true_implied_probabilities(odds_a, odds_b):
    if odds_a == 0 or odds_b == 0: return 0.5, 0.5
    p_a = 1.0 / american_to_decimal(odds_a)
    p_b = 1.0 / american_to_decimal(odds_b)
    return strat.remove_vig_power(p_a, p_b)

def cents_to_american_str(cents):
    try:
        c = float(str(cents).replace('¢', ''))
        if c <= 0 or c >= 100: return "N/A"
        if abs(c - 50.0) < 0.01: return "+100"
        
        if c > 50.0:
            val = (c / (100.0 - c)) * 100.0
            return f"-{int(round(val))}"
        else:
            val = ((100.0 - c) / c) * 100.0
            return f"+{int(round(val))}"
    except Exception:
        return "N/A"

def prob_to_american_str(prob_pct):
    """Converts a percentage (0-100) into American Odds format."""
    if pd.isna(prob_pct) or prob_pct <= 0 or prob_pct >= 100: return "N/A"
    if prob_pct > 50.0:
        val = (prob_pct / (100.0 - prob_pct)) * 100.0
        return f"-{int(round(val))}"
    elif prob_pct < 50.0:
        val = ((100.0 - prob_pct) / prob_pct) * 100.0
        return f"+{int(round(val))}"
    else:
        return "+100"

def kalshi_market_url(ticker):
    """Working Kalshi deep link from a full market ticker.

    Kalshi routes as /markets/<series>/<slug>/<event>?op_market_ticker=<MARKET>.
    e.g. KXATPMATCH-26JUN14PINSHA-SHA →
    .../markets/kxatpmatch/atp-tennis-match/kxatpmatch-26jun14pinsha?op_market_ticker=KXATPMATCH-26JUN14PINSHA-SHA
    (the slug segment is cosmetic; the route just needs 3 segments + the ticker.)
    """
    t = str(ticker or "").strip().upper()
    if not t or "-" not in t:
        return "https://kalshi.com/markets"
    parts = t.split("-")
    series = parts[0]
    event = "-".join(parts[:-1]) if len(parts) > 2 else t
    slug = {"KXATPMATCH": "atp-tennis-match", "KXWTAMATCH": "wta-tennis-match",
            "KXITFMATCH": "itf-tennis-match", "KXITFWMATCH": "itf-tennis-match"}.get(series, "tennis-match")
    return f"https://kalshi.com/markets/{series.lower()}/{slug}/{event.lower()}?op_market_ticker={t}"

def sofascore_url(p1, p2):
    """Find-this-match-on-SofaScore link. SofaScore's /search?q= URL 404s, so use a
    Google search that lands on the right SofaScore match page."""
    return f"https://www.google.com/search?q={urllib.parse.quote_plus(f'{p1} {p2} sofascore tennis')}"

def tennistonic_url(p1, p2):
    """TennisTonic head-to-head compare page, e.g. .../head-to-head-compare/Carlos-Alcaraz-Vs-Jannik-Sinner/"""
    a = str(p1).strip().replace(' ', '-')
    b = str(p2).strip().replace(' ', '-')
    return f"https://tennistonic.com/head-to-head-compare/{a}-Vs-{b}/"


def _render_manual_add_bet(bl):
    """Form to add a bet placed outside the app (e.g. you forgot to log it).

    Builds the Matchup so the FIRST name is always the YES-side player (the ledger's
    settle/CLV logic relies on that — see bet_ledger), regardless of which contract
    you bought. Pasting the real Kalshi ticker lets auto-settle + CLV work; without
    it you just set the Result by hand later.
    """
    with st.expander("➕ Add a bet placed outside the app", expanded=False):
        st.caption("Forgot to log a bet you made directly on Kalshi? Add it here so it's tracked "
                   "(auto-settle, CLV, betslip) alongside the rest.")
        # Plain widgets (not st.form) so the shares calc updates live as you type the
        # price/stake — a form would batch the inputs and only update on submit.
        _c1, _c2 = st.columns(2)
        m_pick = _c1.text_input("Player you bet on (to win)", placeholder="e.g. Ben Shelton", key="mab_pick")
        m_opp = _c2.text_input("Opponent", placeholder="e.g. Nick Kyrgios", key="mab_opp")
        _c3, _c4, _c5 = st.columns(3)
        m_side = _c3.radio("Contract bought", ["YES", "NO"], horizontal=True, key="mab_side",
                           help="The Kalshi contract you actually bought. Backing the favorite is often NO.")
        m_px = _c4.number_input("Buy price ¢", min_value=1.0, max_value=99.0, value=50.0, step=0.1,
                                format="%.1f", key="mab_px")
        m_stake = _c5.number_input("Stake $", min_value=0.01, value=50.0, step=1.0, key="mab_stake")

        # ── 📦 live shares calc (matches the Edge Finder's "to stake $X" line) ──
        _mshares = m_stake / (m_px / 100.0)
        _mnear = " · ".join(f"{c:.0f}¢→**{m_stake/(c/100.0):.2f}**"
                            for c in (m_px - 1, m_px, m_px + 1) if 1 < c < 99)
        st.markdown(f"📦 To stake **${m_stake:.2f}** at **{m_px:.0f}¢**: buy **{_mshares:.2f} shares**. "
                    f"Shares at nearby prices: {_mnear}")

        _c6, _c7 = st.columns(2)
        m_ticker = _c6.text_input("Kalshi ticker (optional)",
                                  placeholder="KXATPMATCH-26JUN14SHEKYR-SHE", key="mab_ticker",
                                  help="Lets auto-settle + CLV grade it automatically. Leave blank to "
                                       "set the result by hand.")
        m_fair = _c7.number_input("Sharp/fair % for your pick (optional, 0 = skip)",
                                  min_value=0.0, max_value=100.0, value=0.0, step=1.0, key="mab_fair",
                                  help="Your fair win-prob for this pick — only used for edge/CLV stats.")
        m_mode = st.radio("Entry mode", ["taker", "maker"], horizontal=True, key="mab_mode")
        if st.button("➕ Add to ledger", key="mab_submit"):
            if not m_pick.strip() or not m_opp.strip():
                st.error("Enter both players.")
                return
            try:
                # First name in Matchup must be the YES-side player.
                matchup = (f"{m_pick} vs {m_opp}" if m_side == "YES"
                           else f"{m_opp} vs {m_pick}")
                ticker = m_ticker.strip() or f"MANUAL-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
                fair = (m_fair / 100.0) if m_fair > 0 else None
                bl.log_bet(
                    ticker=ticker, matchup=matchup, pick=m_pick.strip(),
                    model_prob_pct=(m_fair if m_fair > 0 else m_px),
                    market_prob=m_px / 100.0, price_cents=m_px,
                    stake=m_stake, sharp_prob=fair, entry_mode=m_mode)
                st.success(f"✅ Added **{m_pick.strip()}** (buy {m_side} @ {m_px:.0f}¢, ${m_stake:.0f}) to your "
                           f"ledger.{'' if m_ticker.strip() else ' No ticker → set the Result manually after the match.'}")
                # clear the per-bet fields (mimics the old form's clear_on_submit)
                for _k in ('mab_pick', 'mab_opp', 'mab_ticker', 'mab_fair'):
                    st.session_state.pop(_k, None)
                st.rerun()
            except Exception as _e:
                _diag("Manual add bet", _e)
                st.error(f"Couldn't add: {_e}")


def _bet_links_md(row):
    """Markdown 'Kalshi · TennisTonic · SofaScore' link line for a ledger row."""
    _tk = str(row.get('Ticker', '') or '')
    _p1, _p2 = ([_p.strip() for _p in str(row.get('Matchup', '') or '').split(' vs ')] + ['', ''])[:2]
    _links = []
    if _tk and not _tk.startswith('MANUAL'):
        _links.append(f"[Open on Kalshi]({kalshi_market_url(_tk)})")
    if _p1 and _p2:
        _links.append(f"[TennisTonic H2H]({tennistonic_url(_p1, _p2)})")
        _links.append(f"[SofaScore]({sofascore_url(_p1, _p2)})")
    return ("🔗 " + " · ".join(_links)) if _links \
        else "No Kalshi ticker (manual bet) and/or missing player names."


def _render_ledger_tools(bl, key_prefix, show_links=True):
    """Newest-first dropdowns for a ledger: (optionally) open links for a bet, and
    multi-select bets to delete. Shared by both ledger expanders. Deletion writes a
    timestamped backup first, then re-saves the ledger without the chosen rows. Labels
    carry each bet's original row index so the selection maps back to the right rows.
    """
    _lf = bl.load_ledger().reset_index(drop=True)
    if _lf.empty:
        return
    _disp = _lf.sort_values('Timestamp', ascending=False, na_position='last')
    _opts = [f"{i}: {str(r.get('Timestamp', ''))[5:10]} "
             f"{str(r.get('Matchup') or r.get('Pick') or '')[:34]} ({r.get('Result', '')})"
             for i, r in _disp.iterrows()]

    if show_links:
        st.caption("🔗 Click a bet below to open its Kalshi · TennisTonic · SofaScore pages")
        _dv = _disp.reset_index(drop=True)
        _lcols = [c for c in ['Timestamp', 'Matchup', 'Pick', 'Result'] if c in _dv.columns]
        _lsel = st.dataframe(_dv[_lcols], use_container_width=True, hide_index=True,
                             on_select="rerun", selection_mode="single-row",
                             key=f"{key_prefix}_links_df")
        _lrows = _lsel.selection.rows if (_lsel and _lsel.selection) else []
        if _lrows:
            st.markdown(_bet_links_md(_dv.iloc[_lrows[0]]))

    _rm = st.multiselect("🗑️ Remove bets (newest first)", _opts, key=f"{key_prefix}_rm")
    if _rm and st.button(f"🗑️ Remove {len(_rm)} bet(s)", key=f"{key_prefix}_rm_btn"):
        _idx = [int(s.split(':', 1)[0]) for s in _rm]
        _fresh = bl.load_ledger().reset_index(drop=True)
        _bk = os.path.join(os.path.dirname(bl.LEDGER_PATH),
                           f"bets_ledger.backup-{datetime.datetime.now():%Y%m%d-%H%M%S}.csv")
        _fresh.to_csv(_bk, index=False)
        _trim = _fresh.drop(index=[i for i in _idx if i in _fresh.index])
        bl.save_ledger(_trim)
        st.success(f"Removed {len(_idx)} bet(s). Backup saved: {os.path.basename(_bk)}")
        st.rerun()


def render_bet_ledger_panel(kp):
    """Render the full Bet Ledger + Betslip export UI (realized P/L, CLV, auto-settle,
    fill import, editable table, links/remove tools, shareable PNG). Shared by tab 3
    and tab 4 — `kp` is a unique key prefix so the two instances don't collide."""
    import bet_ledger
    # Auto-settle once per app session so results/CLV are captured promptly
    if not st.session_state.get('_auto_settled'):
        st.session_state['_auto_settled'] = True
        try:
            if (bet_ledger.load_ledger()['Result'] == 'PENDING').any():
                with st.spinner("Auto-settling pending bets..."):
                    _, _rep = bet_ledger.auto_settle()
                for _l in _rep:
                    st.caption(_l)
        except Exception as _e:
            _diag("Ledger auto-settle", _e)
    ledger_df = bet_ledger.load_ledger()

    # Risk caps: warn when activity breaches strategy_config limits
    try:
        _pend = ledger_df[ledger_df['Result'] == 'PENDING']
        _open_stake = pd.to_numeric(_pend['Stake'], errors='coerce').sum()
        _today = pd.Timestamp.now().strftime('%Y-%m-%d')
        _bets_today = int(ledger_df['Timestamp'].astype(str).str.startswith(_today).sum())
        if _open_stake > current_bankroll * STRAT_CFG.get('max_open_exposure_pct', 0.15):
            st.error(f"🛑 Open exposure ${_open_stake:.0f} exceeds "
                     f"{STRAT_CFG.get('max_open_exposure_pct', 0.15)*100:.0f}% of bankroll — stop adding bets.")
        if _bets_today >= STRAT_CFG.get('max_bets_per_day', 6):
            st.warning(f"⚠️ {_bets_today} bets logged today (cap: {STRAT_CFG.get('max_bets_per_day', 6)}). "
                       f"Same-day bets compound correlated risk.")
    except Exception:
        pass
    if ledger_df.empty:
        st.info("No bets logged yet. Clicking **💰 Betted** on any market logs it here automatically.")
        return
    n_pending_now = int((ledger_df['Result'] == 'PENDING').sum())
    if st.button(f"🌊 Check Steam ({n_pending_now} pending)", key=f"{kp}_check_steam",
                 disabled=(n_pending_now == 0), use_container_width=True,
                 help="Compare current sharp lines vs your entry prices. "
                      "Line moved toward your pick = you beat the market."):
        with st.spinner("Fetching sharp lines..."):
            for _l in bet_ledger.check_steam():
                st.caption(_l)
    if st.button(f"🔄 Auto-Settle via Kalshi ({n_pending_now} pending)", key=f"{kp}_auto_settle",
                 disabled=(n_pending_now == 0), use_container_width=True):
        with st.spinner("Checking market results on Kalshi..."):
            ledger_df, settle_report = bet_ledger.auto_settle()
        for line in settle_report:
            st.caption(line)
    try:
        import kalshi_auth as _ka2
        if _ka2.is_configured():
            if st.button("📥 Import real fills from Kalshi", key=f"{kp}_import_fills", use_container_width=True,
                         help="Pulls your actual fill prices (read-only) — confirms maker fills and "
                              "measures real slippage vs the logged ask."):
                with st.spinner("Fetching fills..."):
                    ledger_df, _fill_rep = bet_ledger.import_fills()
                for _l in _fill_rep:
                    st.caption(_l)
    except Exception as _e:
        _diag("Kalshi fill import", _e)
    ledger_df, summ = bet_ledger.settle_and_summarize(ledger_df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Settled P/L", f"${summ['pnl']:+.2f}", f"{summ['yield_pct']:+.1f}% yield")
    m2.metric("Record", f"{summ['wins']}-{summ['n_settled']-summ['wins']}", f"{summ['n_pending']} pending")
    if summ['avg_clv_cents'] is not None:
        m3.metric("Avg CLV", f"{summ['avg_clv_cents']:+.1f}¢", f"on {summ['n_clv']} bets",
                  help="Closing Line Value: closing (or sharp) prob minus your entry price. "
                       "Sustained positive CLV is the best predictor of long-run profit.")
    else:
        m3.metric("Avg CLV", "—", help="Fill the Close_Prob column (closing price in ¢) to track CLV.")
    m4.metric("Total Bets", summ['n_total'],
              f"{summ.get('n_nofill', 0)} no-fills" if summ.get('n_nofill') else None)

    # Maker execution diagnostics: is the fee saving worth the missed fills?
    if summ.get('fill_rate') is not None or summ.get('yield_by_mode'):
        _bits = []
        if summ.get('fill_rate') is not None:
            _bits.append(f"maker fill rate **{summ['fill_rate']*100:.0f}%**")
        if summ.get('avg_fill_vs_ask_cents') is not None:
            _bits.append(f"avg fill vs ask **{summ['avg_fill_vs_ask_cents']:+.1f}¢** (negative = you saved money)")
        for _mode, _ys in (summ.get('yield_by_mode') or {}).items():
            _bits.append(f"{_mode}: {_ys['n']} bets, {_ys['yield_pct']:+.1f}% yield")
        st.caption("🧾 Execution: " + " · ".join(_bits))

    # Per-venue P/L split — only shown once you've bet on more than one platform.
    if summ.get('n_platforms', 1) > 1 and summ.get('yield_by_platform'):
        _icons = {'kalshi': '🟣', 'polymarket': '🔵'}
        _vbits = [f"{_icons.get(_v, '•')} {_v}: {_ys['n']} bets, ${_ys['pnl']:+.2f} ({_ys['yield_pct']:+.1f}% yield)"
                  for _v, _ys in summ['yield_by_platform'].items()]
        st.caption("🏦 By venue: " + " · ".join(_vbits))

    st.caption("Edit **Result** (WIN/LOSS), **Price_Cents** (raw ask ¢), **Fill_Status** + **Fill_Price_Cents** "
               "(confirm maker fills here; NOFILL excludes the bet from yield), **Stake**, **Pick**, and "
               "**Close_Prob** (market price in ¢ just before match start), then click Save. PnL fills in automatically.")
    # Front-load the columns that matter at a glance (Platform/venue among them).
    _front = ['Timestamp', 'Platform', 'Matchup', 'Pick', 'Result', 'PnL', 'Price_Cents', 'Stake']
    _col_order = ([c for c in _front if c in ledger_df.columns]
                  + [c for c in ledger_df.columns if c not in _front])
    edited = st.data_editor(
        ledger_df, num_rows="dynamic", use_container_width=True, key=f"{kp}_ledger_editor",
        column_order=_col_order,
        column_config={
            "Platform": st.column_config.SelectboxColumn("Venue", options=["kalshi", "polymarket"]),
            "Result": st.column_config.SelectboxColumn(options=["PENDING", "WIN", "LOSS", "VOID", "NOFILL"]),
            "Fill_Status": st.column_config.SelectboxColumn(options=["FILLED", "PARTIAL", "UNFILLED", "NOFILL"]),
        },
    )
    if st.button("💾 Save Ledger", key=f"{kp}_save_ledger"):
        # NOFILL fills through to Result so unfilled makers leave the yield calc
        _nf = (edited['Fill_Status'] == 'NOFILL') & (edited['Result'] == 'PENDING')
        edited.loc[_nf, 'Result'] = 'NOFILL'
        edited.loc[_nf, 'PnL'] = 0.0
        edited, _ = bet_ledger.settle_and_summarize(edited)
        bet_ledger.save_ledger(edited)
        st.success("Ledger saved.")
        st.rerun()

    # ── 🔗 links + 🗑️ remove tools (the editable table can't row-click) ──
    _render_ledger_tools(bet_ledger, f"{kp}_led")

    # ── 🎟️ Shareable betslip card (PNG for Discord) ──
    st.divider()
    st.markdown("**🎟️ Export Betslip Card** — a polished image you can drop into Discord")
    _led = ledger_df.reset_index(drop=True)
    _bc1, _bc2 = st.columns([2, 1])
    with _bc1:
        _preset = st.selectbox(
            "Which bets?",
            ["All", "Settled (W/L)", "Wins only", "Pending", "Today", "Yesterday", "Pick manually"],
            key=f"{kp}_bs_preset")
    with _bc2:
        _unit = st.number_input("Unit size $ (0 = show $)", min_value=0.0, value=0.0,
                                step=5.0, key=f"{kp}_bs_unit",
                                help="Set your unit size to display stakes as units (e.g. 1.5u) instead of dollars.")
    _title = st.text_input("Card title", value="Tennis Betslip", key=f"{kp}_bs_title")

    if _preset == "Pick manually":
        # Show newest bets first (Timestamp descending). Keep each row's
        # ORIGINAL index in the label so selection still maps to the right
        # rows; only the display order changes.
        _led_disp = _led.sort_values('Timestamp', ascending=False, na_position='last')
        _opts = [f"{i}: {str(r.get('Timestamp',''))[5:10]} {str(r.get('Pick',''))[:24]} "
                 f"({str(r.get('Result',''))})" for i, r in _led_disp.iterrows()]
        _picked = st.multiselect("Select bets to include", _opts, key=f"{kp}_bs_multi")
        _idx = [int(s.split(':', 1)[0]) for s in _picked]
        _sel = _led.loc[_led.index.isin(_idx)]
    elif _preset == "Settled (W/L)":
        _sel = _led[_led['Result'].isin(['WIN', 'LOSS'])]
    elif _preset == "Wins only":
        _sel = _led[_led['Result'] == 'WIN']
    elif _preset == "Pending":
        _sel = _led[_led['Result'] == 'PENDING']
    elif _preset == "Today":
        _t = pd.Timestamp.now().strftime('%Y-%m-%d')
        _sel = _led[_led['Timestamp'].astype(str).str.startswith(_t)]
    elif _preset == "Yesterday":
        _y = (pd.Timestamp.now() - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        _sel = _led[_led['Timestamp'].astype(str).str.startswith(_y)]
    else:
        _sel = _led

    _png_key = f"{kp}_betslip_png"
    if st.button("🎟️ Generate Betslip", key=f"{kp}_gen_betslip", use_container_width=True):
        if _sel.empty:
            st.warning("No bets match that selection.")
        else:
            import io
            from types import SimpleNamespace
            import betslip_export as _bs
            _args = SimpleNamespace(title=_title.strip() or "Tennis Betslip",
                                    unit=(_unit or None))
            _stats = _bs.summarize(_sel)
            _buf = io.BytesIO()
            _bs.render(_sel, _stats, _args).save(_buf, format="PNG")
            st.session_state[_png_key] = _buf.getvalue()
    if st.session_state.get(_png_key):
        st.image(st.session_state[_png_key], use_container_width=True)
        st.download_button("⬇️ Download PNG", st.session_state[_png_key],
                           file_name="betslip.png", mime="image/png", key=f"{kp}_dl_betslip")
        st.caption("Right-click the image → Copy Image, or download and drag into Discord.")


def calculate_recommended_bet(ai_prob, odds, implied_prob, bankroll, strat_type, k_frac, base_unit, ask_cents=None):
    # ask_cents = RAW exchange ask (no UI fee). The displayed odds already include
    # Kalshi's ~1.75¢ UI fee, so pricing off them AND adding the 7% fee double-counts.
    if ask_cents and ask_cents > 0:
        raw_cents = ask_cents / 100.0
    else:
        if odds < 0: disp = abs(odds) / (abs(odds) + 100.0)
        else: disp = 100.0 / (odds + 100.0)
        raw_cents = max(disp - KalshiApiClient.KALSHI_UI_FEE_CENTS / 100.0, 0.01)

    if not strat.qualifies(ai_prob, implied_prob, STRAT_CFG, ask_price=raw_cents):
        return 0.0, 0.0, "0 Units (PASS)"

    true_cost_per_share = strat.effective_cost(
        raw_cents, STRAT_CFG["fee_rate"], STRAT_CFG.get("slippage_cents", 0),
        STRAT_CFG.get("entry_mode", "taker"))

    if strat_type == "Flat / Unit Betting":
        rec_bet = base_unit
        adj_kelly_pct = (base_unit / bankroll)
    else:
        kelly_pct = strat.kelly_fraction(ai_prob / 100.0, true_cost_per_share)
        if kelly_pct <= 0:
            # Qualifies on edge/confidence but the model's own stated edge is
            # smaller than execution costs — the validated strategy flat-stakes these.
            flat_suggestion = max(round(bankroll * 0.015, 2), 1.0)
            return 0.0, 0.0, (f"⚠️ **Qualifies, but Kelly sizes $0** (stated edge < fees). "
                              f"Strategy is flat-stake: suggest **${flat_suggestion:.2f}** (1.5% bankroll)"
                              + (" — or switch Entry Mode to Maker." if STRAT_CFG.get("entry_mode", "taker") == "taker" else ""))

        adj_kelly_pct = min(kelly_pct * k_frac, STRAT_CFG["kelly_cap"])
        rec_bet = bankroll * adj_kelly_pct

    # CLV evidence gate: stakes above ~2% bankroll require proven positive CLV
    # (disabled when clv_gate_enabled is False in strategy_config.json)
    gate_note = ""
    gate_status, _ = st.session_state.get('_scaling_gate', ('HOLD', None))
    if STRAT_CFG.get("clv_gate_enabled", True) and gate_status != 'SCALE_OK' and rec_bet > bankroll * 0.02:
        rec_bet = max(round(bankroll * 0.015, 2), 1.0)
        adj_kelly_pct = rec_bet / bankroll
        gate_note = f"  \n🔒 Capped at 1.5% of bankroll — CLV gate is {gate_status} (see sidebar)."

    def get_shares(target_dollar, p_cents):
        pc = p_cents / 100.0
        if STRAT_CFG.get("entry_mode", "taker") == "maker":
            return target_dollar / pc
        return target_dollar / (pc + strat.kalshi_fee(pc, STRAT_CFG["fee_rate"]))

    price_c = int(round(raw_cents * 100))
    shares_taker = get_shares(rec_bet, price_c)
    shares_m1 = get_shares(rec_bet, price_c - 1)
    shares_m2 = get_shares(rec_bet, price_c - 2)

    # Double space + \n renders standard line breaks inside Streamlit markdown
    ans_str = f"**${rec_bet:.2f}**  \n↳ at {price_c}¢: **{shares_taker:.2f}** shares  \n↳ at {price_c-1}¢: **{shares_m1:.2f}** shares  \n↳ at {price_c-2}¢: **{shares_m2:.2f}** shares" + gate_note

    return adj_kelly_pct * 100, rec_bet, ans_str

st.set_page_config(page_title="Quant Tennis Engine", page_icon="🎾", layout="wide")

@st.cache_data
def load_physical_db():
    player_db = {}
    for p_file in ["data_full/atp_players.csv", "data_full/wta_players.csv"]:
        if os.path.exists(p_file):
            df = pd.read_csv(p_file, low_memory=False)
            for _, row in df.iterrows():
                fname, lname = str(row.get('name_first', '')), str(row.get('name_last', ''))
                name = f"{fname} {lname}".lower().strip()
                height = row.get('height', DEFAULT_HEIGHT)
                height = DEFAULT_HEIGHT if pd.isna(height) else height
                hand = row.get('hand', 'R')
                hand = 'R' if pd.isna(hand) or hand not in ['R', 'L', 'U'] else hand
                
                dob_raw = row.get('dob', np.nan)
                dob = None
                if pd.notna(dob_raw):
                    try:
                        dob_str = str(int(float(dob_raw)))
                        if len(dob_str) == 8:
                            dob = pd.to_datetime(dob_str, format='%Y%m%d')
                    except: pass
                
                player_db[name] = {'height': height, 'hand': hand, 'dob': dob}
    return player_db

player_db = load_physical_db()

@st.cache_data
def load_historical_odds_db():
    if os.path.exists("historical_data.csv"):
        df = pd.read_csv("historical_data.csv", usecols=['Player_A', 'Player_B', 'Vegas_Implied_Prob_A', 'Player_A_Won'])
        return df
    return pd.DataFrame()

def get_historical_odds_performance(player_name, current_prob, hist_df):
    if hist_df.empty or current_prob is None or pd.isna(current_prob): 
        return None, 0
        
    if 0.40 <= current_prob <= 0.60:
        tolerance = 0.03
    else:
        tolerance = 0.05
    
    p_clean = player_name.lower().strip()
    
    df_a = hist_df[hist_df['Player_A'].str.lower() == p_clean]
    a_matches = df_a[(df_a['Vegas_Implied_Prob_A'] >= current_prob - tolerance) & 
                     (df_a['Vegas_Implied_Prob_A'] <= current_prob + tolerance)]
    a_wins = a_matches['Player_A_Won'].sum()
    
    df_b = hist_df[hist_df['Player_B'].str.lower() == p_clean]
    b_matches = df_b[((1.0 - df_b['Vegas_Implied_Prob_A']) >= current_prob - tolerance) & 
                     ((1.0 - df_b['Vegas_Implied_Prob_A']) <= current_prob + tolerance)]
    b_wins = len(b_matches) - b_matches['Player_A_Won'].sum()
    
    total_matches = len(a_matches) + len(b_matches)
    
    if total_matches < 5: 
        return None, total_matches
        
    actual_win_rate = (a_wins + b_wins) / total_matches
    return actual_win_rate * 100.0, total_matches

def get_physical_traits(player_name, player_db):
    default = {'height': DEFAULT_HEIGHT, 'hand': 'R', 'dob': None}
    if not player_name: return default
    name = player_name.lower().strip()
    if name in player_db: return player_db[name]
    input_parts = name.split()
    input_set = set(input_parts)
    if len(input_set) >= 2:
        for db_name, traits in player_db.items():
            db_set = set(db_name.split())
            if input_set.issubset(db_set) or db_set.issubset(input_set): return traits
    if len(input_parts) >= 2:
        last_name = input_parts[-1]
        first_initial = input_parts[0][0]
        for db_name, traits in player_db.items():
            db_parts = db_name.split()
            if last_name in db_parts:
                for part in db_parts:
                    if part != last_name and part[0] == first_initial: return traits
    matches = difflib.get_close_matches(name, player_db.keys(), n=1, cutoff=0.75)
    if matches: return player_db[matches[0]]
    return default

def fmt_pct(val): return f"{val:.1f}%" if pd.notna(val) else "N/A"
def fmt_val(val): return f"{val:.2f}" if pd.notna(val) else "N/A"
def fmt_clutch(val): return f"{'+' if val>0 else ''}{val:.1f}" if pd.notna(val) else "N/A"

# ── TALE OF THE TAPE (single implementation for all three analysis views) ──
def _render_tape_side(s):
    st.info(f"**{s['name']}**")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rank", s['rank'] if s['rank'] != DEFAULT_RANK else "UnRk")
    m2.metric(f"Elo ({s['src']})", f"{int(s['surf_elo'])}", f"All: {int(s['overall_elo'])}", delta_color="off")
    m3.metric("YTD", s['wl'])
    m4.metric("Age", f"{s['age']:.1f}")
    m5.metric("Height", f"{int(s['height'])} cm")

    st.caption(f"📡 **Source:** `{str(s['adv'].get('_source', 'FALLBACK_DEFAULT')).replace('_', ' ')}`")
    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Hold %", fmt_pct(s['adv'].get('Hold%')))
    t2.metric("Break %", fmt_pct(s['adv'].get('Brk%')))
    t3.metric("Clutch", fmt_clutch(s['clutch']))
    t4.metric("Dom Ratio", fmt_val(s['adv'].get('DR')))
    t5.metric("Momentum", fmt_val(s['adv'].get('Momentum')))

    st.caption("🩺 **Workload, Mental & Style**")
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("L3 Mins", f"{int(s['fatigue'])}m")
    f2.metric("L21 Match", f"{int(s['l21'])}")
    streak = int(s['streak'])
    f3.metric("Streak", f"{'+' if streak > 0 else ''}{streak}")
    f4.metric("3rd/5th Set %", fmt_pct(s['deciding'] * 100))
    f5.metric("Style", "Lefty" if s['hand'] == 'L' else "Righty")

def tape_side_from_ml(suffix, name, rank, wl, phys, adv, ml_results):
    """Build a tape-side dict from live inference results (Tab 1 / deep scan)."""
    return {
        'name': name, 'rank': rank, 'wl': wl, 'adv': adv,
        'age': ml_results.get(f'age_{suffix}', DEFAULT_AGE),
        'height': phys['height'], 'hand': phys['hand'],
        'clutch': ml_results.get(f'clutch_{suffix}'),
        'fatigue': ml_results.get(f'fatigue_{suffix}', 0),
        'l21': ml_results.get(f'matches_l21_{suffix}', 0),
        'streak': ml_results.get(f'streak_{suffix}', 0),
        'deciding': ml_results.get(f'deciding_pct_{suffix}', 0.5),
        'surf_elo': ml_results.get(f'surf_elo_{suffix}', DEFAULT_ELO),
        'overall_elo': ml_results.get(f'overall_elo_{suffix}', DEFAULT_ELO),
        'src': ml_results.get(f'elo_source_{suffix}', 'Calc'),
    }

def tape_side_from_edge(suffix, name, edge):
    """Build a tape-side dict from a stored auto-scanner edge record."""
    return {
        'name': name, 'rank': edge[f'rank_{suffix}'], 'wl': edge[f'wl_{suffix}'], 'adv': edge[f'adv_{suffix}'],
        'age': edge.get(f'age_{suffix}', DEFAULT_AGE),
        'height': edge[f'phys_{suffix}']['height'], 'hand': edge[f'phys_{suffix}']['hand'],
        'clutch': edge.get(f'clutch_{suffix}'),
        'fatigue': edge.get(f'fatigue_{suffix}', 0),
        'l21': edge.get(f'matches_l21_{suffix}', 0),
        'streak': edge.get(f'streak_{suffix}', 0),
        'deciding': edge.get(f'deciding_pct_{suffix}', 0.5),
        'surf_elo': edge[f'surf_elo_{suffix}'],
        'overall_elo': edge[f'overall_elo_{suffix}'],
        'src': edge[f'src_{suffix}'],
    }

def render_tale_of_the_tape(surf_str, side_a, side_b):
    st.markdown(f"### 🥊 Tale of the Tape (Surface: {surf_str})")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        _render_tape_side(side_a)
    with col_t2:
        _render_tape_side(side_b)

st.markdown("""
    <style>
    .edge-positive { color: #00FF00; font-weight: bold; font-size: 1.2rem; }
    .edge-negative { color: #FF0000; font-weight: bold; font-size: 1.2rem; }
    </style>
""", unsafe_allow_html=True)

st.title("🎾 Quant Tennis Alpha Engine (Institutional V13)")
st.markdown(f"Dual-Brain ATP/WTA Ensemble • Power Method Vig Removal • Deciding Set & Streak Modifiers")
st.divider()

STATUS_FILE = "kalshi_statuses.json"

def load_statuses():
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, 'r') as f: return json.load(f)
        except Exception: pass
    return {}

def save_status(ticker, status):
    st.session_state['match_status'][ticker] = status
    try:
        with open(STATUS_FILE, 'w') as f: json.dump(st.session_state['match_status'], f)
    except Exception: pass

if 'last_url' not in st.session_state: st.session_state['last_url'] = ''
if 'meta' not in st.session_state: st.session_state['meta'] = {'h2h_1': 0, 'h2h_2': 0, 'tourney_name': '', 'surface': None}
if 'kalshi_markets' not in st.session_state: st.session_state['kalshi_markets'] = []
if 'match_status' not in st.session_state: st.session_state['match_status'] = load_statuses()
if 'auto_scan_edges' not in st.session_state: st.session_state['auto_scan_edges'] = []
if 'auto_scan_run' not in st.session_state: st.session_state['auto_scan_run'] = False

USER_SETTINGS_FILE = "user_settings.json"

def load_user_settings():
    if os.path.exists(USER_SETTINGS_FILE):
        try:
            with open(USER_SETTINGS_FILE, 'r') as f: return json.load(f)
        except Exception: pass
    return {"bankroll": 1000.0, "strat": "Kelly Criterion (Dynamic)", "kelly": "Quarter Kelly (Conservative)", "unit": 10.0, "strict": True}

def save_user_settings():
    settings = {
        "bankroll": st.session_state.get('ui_bankroll', 1000.0),
        "strat": st.session_state.get('ui_strat', "Kelly Criterion (Dynamic)"),
        "kelly": st.session_state.get('ui_kelly', "Quarter Kelly (Conservative)"),
        "unit": st.session_state.get('ui_unit', 10.0),
        "strict": st.session_state.get('ui_strict', True)
    }
    try:
        with open(USER_SETTINGS_FILE, 'w') as f: json.dump(settings, f)
    except Exception: pass

user_prefs = load_user_settings()

with st.sidebar:
    st.header("🧠 Optimized Strategy Parameters")

    min_vegas_odds = prob_to_american_str(MIN_VEGAS_PROB * 100)
    max_vegas_odds = prob_to_american_str(MAX_VEGAS_PROB * 100)

    st.markdown(f"""
    **Target Zone (strategy_config.json):**
    - **Min AI Confidence:** {MIN_CONFIDENCE:.1f}%
    - **Min Edge Required:** +{MIN_EDGE*100:.1f}%
    - **Max Edge (Trap Cap):** +{MAX_EDGE*100:.1f}%
    - **Vegas Odds Zone:** {MIN_VEGAS_PROB*100:.1f}% to {MAX_VEGAS_PROB*100:.1f}%
    *(Implied Odds: approx {min_vegas_odds} to {max_vegas_odds})*
    """)
    _prov = STRAT_CFG.get('provenance', {})
    _meta_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'metadata.json')
    _train_cutoff = None
    if os.path.exists(_meta_path):
        try:
            with open(_meta_path) as _mf:
                _train_cutoff = list(json.load(_mf).values())[0].get('train_cutoff')
        except Exception:
            pass
    st.caption(
        f"🌡️ Model: {'calibrated + market blend' if STRAT_CFG.get('use_market_blend') else 'calibrated (blend OFF)'}"
        + (f" · trained < {_train_cutoff}" if _train_cutoff else " · ⚠️ legacy model (retrain for calibration)")
        + (f" · params validated {str(_prov.get('optimized_at'))[:10]}" if _prov.get('optimized_at') else " · params not yet walk-forward validated")
    )
    st.divider()
    
    st.header("💼 Fund Management")
    # Widget-keyed session state can only be set BEFORE the widget is drawn, so a
    # balance synced on the previous run is applied here, not in the button handler.
    if '_synced_bankroll' in st.session_state:
        st.session_state['ui_bankroll'] = max(10.0, float(st.session_state.pop('_synced_bankroll')))
        save_user_settings()
        st.success(f"Bankroll synced: ${st.session_state['ui_bankroll']:.2f}")
    current_bankroll = st.number_input("Current Bankroll ($)", min_value=10.0, value=float(user_prefs['bankroll']), step=10.0, key='ui_bankroll', on_change=save_user_settings)
    try:
        import kalshi_auth as _ka
        if _ka.is_configured():
            if st.button("🔄 Sync bankroll from Kalshi", use_container_width=True,
                         help="Reads your real account balance via the authenticated API (read-only)."):
                _bal = _ka.get_balance()
                if _bal is not None:
                    st.session_state['_synced_bankroll'] = float(_bal)
                    st.rerun()
                else:
                    st.warning("Balance fetch failed — check the API key/private key.")
        else:
            st.caption("🔑 Paste your API key id into `kalshi_credentials.json` (with the key file as "
                       "`kalshi_private_key.txt`) or set the `KALSHI_API_KEY_ID`/`KALSHI_PRIVATE_KEY_PATH` "
                       "env vars to enable bankroll sync and real fill-price import (read-only API).")
    except Exception as _e:
        _diag("Kalshi bankroll sync", _e)

    strat_opts = ["Flat / Unit Betting", "Kelly Criterion (Dynamic)"]
    bet_sizing_strat = st.radio("Bet Sizing Strategy", strat_opts, index=strat_opts.index(user_prefs['strat']) if user_prefs['strat'] in strat_opts else 1, key='ui_strat', on_change=save_user_settings)
    
    if "Flat" in bet_sizing_strat:
        base_unit_size = st.number_input("Base Unit Size ($)", min_value=1.0, value=float(user_prefs['unit']), step=1.0, key='ui_unit', on_change=save_user_settings)
        k_frac = None
    else:
        k_opts = ["Quarter Kelly (Conservative)", "Half Kelly (Standard)", "Full Kelly (Aggressive)"]
        kelly_strat = st.radio("Kelly Multiplier", k_opts, index=k_opts.index(user_prefs['kelly']) if user_prefs['kelly'] in k_opts else 0, key='ui_kelly', on_change=save_user_settings)
        k_frac = 0.25 if "Quarter" in kelly_strat else (0.5 if "Half" in kelly_strat else 1.0)
        base_unit_size = None

    # ── CLV evidence gate (ROADMAP Phase 3): stakes scale only on proven CLV ──
    if '_scaling_gate' not in st.session_state:
        try:
            import bet_ledger as _bl
            st.session_state['_scaling_gate'] = _bl.scaling_gate()
        except Exception:
            st.session_state['_scaling_gate'] = ('HOLD', 'ledger unavailable')
    _gate_status, _gate_reason = st.session_state['_scaling_gate']
    _gate_enforced = STRAT_CFG.get("clv_gate_enabled", True)
    # The STOP/HOLD/SCALE banner always shows the real CLV verdict; enforcement
    # (the 1.5% stake cap) is what clv_gate_enabled toggles.
    if _gate_status == 'STOP':
        st.error(f"🛑 **CLV gate: STOP** — {_gate_reason}")
    elif _gate_status == 'SCALE_OK':
        st.success(f"✅ **CLV gate: SCALE OK** — {_gate_reason}")
    else:
        st.info(f"⏳ **CLV gate: HOLD** — {_gate_reason}")
    if not _gate_enforced and _gate_status != 'SCALE_OK':
        st.caption("🔓 Stake cap disabled (clv_gate_enabled=false) — sizing is uncapped; "
                   "the status above is informational only.")
    _flat_cap_now = max(round(current_bankroll * 0.015, 2), 1.0)
    if _gate_enforced and _gate_status != 'SCALE_OK':
        if "Flat" in bet_sizing_strat and base_unit_size and base_unit_size > current_bankroll * 0.02:
            st.warning(f"⚠️ Unit ${base_unit_size:.0f} is >2% of bankroll without a proven CLV edge — "
                       f"recommendations are capped at ${_flat_cap_now:.2f} (1.5%) until the gate passes.")

    st.divider()
    
    st.header("🛡️ Risk Management")
    strict_data_mode = st.checkbox("Strict Data Mode", value=bool(user_prefs['strict']), key='ui_strict', on_change=save_user_settings, help="Auto-rejects matches from the bulk scanner if players are severely unmatched or lacking core institutional stats.")

    def _toggle_allow_itf():
        c = strat.load_strategy_config(force_reload=True)
        c['allow_itf'] = bool(st.session_state.get('ui_allow_itf'))
        strat.save_strategy_config(c)
    st.checkbox("Include ITF markets", value=bool(STRAT_CFG.get('allow_itf', False)),
                key='ui_allow_itf', on_change=_toggle_allow_itf,
                help="OFF = bet ATP/WTA only (the main models). ON = also scan ITF (W/M 15-100) "
                     "markets, priced off ITF-Elo via the divergence tracker. Read by both the app "
                     "and divergence_tracker.py.")
    st.divider()

    st.header("⚡ Execution")
    _entry_opts = ["Maker (resting limit — no fee)", "Taker (market order — fee + slippage)"]
    _entry_idx = 0 if STRAT_CFG.get("entry_mode", "taker") == "maker" else 1
    _entry_choice = st.radio("Order Entry Mode", _entry_opts, index=_entry_idx, key='ui_entry',
                             help="Maker: rest a limit order at the quoted price — Kalshi charges no fee, "
                                  "roughly doubling net yield on small edges, at the risk of not getting filled. "
                                  "Taker: instant fill, pays the 7% fee formula + slippage.")
    _new_entry_mode = "maker" if "Maker" in _entry_choice else "taker"
    if _new_entry_mode != STRAT_CFG.get("entry_mode", "taker"):
        _cfg_upd = dict(strat.load_strategy_config(force_reload=True))
        _cfg_upd["entry_mode"] = _new_entry_mode
        strat.save_strategy_config(_cfg_upd)
        STRAT_CFG = strat.load_strategy_config(force_reload=True)

    _key_now = STRAT_CFG.get("odds_api_key") or ""
    _key_in = st.text_input("The Odds API Key (sharp lines)", value=_key_now, type="password",
                            help="Free key at the-odds-api.com (~500 req/mo). When set, single-match and deep "
                                 "analysis blend against live sharp-book prices instead of Kalshi's own price — "
                                 "this is how the backtested strategy actually works.")
    if _key_in != _key_now:
        _cfg_upd = dict(strat.load_strategy_config(force_reload=True))
        _cfg_upd["odds_api_key"] = _key_in or None
        strat.save_strategy_config(_cfg_upd)
        STRAT_CFG = strat.load_strategy_config(force_reload=True)
        st.success("Sharp-line feed " + ("enabled ✅" if _key_in else "disabled"))
    elif not _key_now:
        st.caption("📡 Sharp-line feed OFF — blending against Kalshi's own price.")

    # Data freshness: warn when local Elo/stats lag behind
    @st.cache_data(ttl=3600)
    def _dataset_max_date():
        return pd.to_datetime(pd.read_csv("historical_data.csv", usecols=['Match_Date'])['Match_Date']).max()
    try:
        _hist_max = _dataset_max_date()
        _age_days = (pd.Timestamp.now() - _hist_max).days
        if _age_days > 14:
            st.error(f"🗓️ Dataset ends {_hist_max.date()} ({_age_days}d old). Update data_full/ + data/, "
                     f"then re-run build_dataset.py → train_model_v3.py → optimize_strategy.py.")
        elif _age_days > 7:
            st.warning(f"🗓️ Dataset ends {_hist_max.date()} ({_age_days}d old) — Elo/form are getting stale.")
        else:
            st.caption(f"🗓️ Dataset fresh through {_hist_max.date()}.")
    except Exception as _e:
        _diag("Dataset freshness check", _e)
    st.divider()
    render_diagnostics()

def render_deep_scan_analysis(p1_name, p2_name, tt_url_1, tt_url_2, market_ticker,
                              odds_a_int, odds_b_int, h2h_1, h2h_2, rank_1, rank_2,
                              surface_override, current_bankroll, bet_sizing_strat,
                              k_frac, base_unit_size):
    """Scrape TennisTonic + engineer features + run the ensemble + render the full
    model view (tale of the tape, edge cards, flow matrix, feature weights) for one
    matchup. Shared by the Deep Scan Analyzer and the Edge Finder so the logic can't
    drift. Writes directly to the Streamlit page; returns nothing."""
    debug_logs = []
    try:
        debug_logs.append(f"📡 Initiating Scan: {p1_name} vs {p2_name}")
        with st.spinner(f"Executing Deep Scan on {p1_name} vs {p2_name}..."):
            st.write("📡 Fetching live ATP/WTA rankings...")
            rank_dict = get_live_atp_rankings()

            st.write("🕵️‍♂️ Scraping TennisTonic for historical data (Format A)...")
            st.markdown(f"🔗 [`{tt_url_1}`]({tt_url_1})")
            debug_logs.append(f"🔗 Requesting: {tt_url_1}")
            recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_1)
            active_url = tt_url_1

            if recent_df.empty and ytd_df.empty:
                st.write("🔄 Format A failed. Reversing names to match TennisTonic database (Format B)...")
                st.markdown(f"🔗 [`{tt_url_2}`]({tt_url_2})")
                debug_logs.append("⚠️ Format A returned empty. Reversing names.")
                debug_logs.append(f"🔗 Requesting: {tt_url_2}")
                recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_2)
                active_url = tt_url_2

            if recent_df.empty and ytd_df.empty:
                st.error(f"❌ TennisTonic returned no data for {p1_name} vs {p2_name}.")
                st.info("The match may be too minor to have data, or the spelling on Kalshi is fundamentally different than TennisTonic.")
                debug_logs.append("❌ FATAL: Both URL formats returned empty dataframes.")
            else:
                debug_logs.append(f"✅ Data extracted successfully from {active_url}")
                meta = scrape_metadata(active_url)

                st.write("⚙️ Mapping physical physics and engineering features...")
                predicted_surface = meta.get('surface')
                if not predicted_surface or predicted_surface not in ["Hard", "Clay", "Grass", "Indoor Hard"]:
                    surface_guess = map_tournament_surface(meta.get('tourney_name', ''))
                    predicted_surface = surface_guess if surface_guess in ["Hard", "Clay", "Grass", "Indoor Hard"] else "All Surfaces"

                if surface_override != "Auto-Detect":
                    predicted_surface = surface_override
                    st.info(f"🎾 Surface manually set to: **{predicted_surface}**")
                elif meta.get('surface'):
                    st.info(f"🎾 Surface auto-detected from TennisTonic: **{predicted_surface}**")
                else:
                    st.info(f"🎾 Surface guessed from Tournament Name: **{predicted_surface}**")

                stats_df = engineer_features(recent_df, ytd_df, scraped_p1, scraped_p2, rank_dict, predicted_surface)

                if len(stats_df) >= 2:
                    st.write("🧠 Running Ensemble Inference...")
                    player_a, player_b = stats_df.iloc[0], stats_df.iloc[1]

                    phys_a = get_physical_traits(player_a['Player'], player_db)
                    phys_b = get_physical_traits(player_b['Player'], player_db)

                    p1_name_clean = p1_name.lower().strip()
                    player_a_clean = player_a['Player'].lower().strip()
                    sim_a = difflib.SequenceMatcher(None, p1_name_clean, player_a_clean).ratio()
                    sim_b = difflib.SequenceMatcher(None, p1_name_clean, player_b['Player'].lower().strip()).ratio()
                    kalshi_p1_is_player_a = sim_a > sim_b

                    url_a = p1_url if kalshi_p1_is_player_a else p2_url
                    url_b = p2_url if kalshi_p1_is_player_a else p1_url

                    ticker_str = market_ticker.upper()
                    tour_detected = "WTA" if ("WTA" in ticker_str or "ITFW" in ticker_str) else "ATP"

                    adv_a = get_local_advanced_stats(player_a['Player'], predicted_surface, recent_df=recent_df, player_url=url_a, tour=tour_detected)
                    adv_b = get_local_advanced_stats(player_b['Player'], predicted_surface, recent_df=recent_df, player_url=url_b, tour=tour_detected)

                    if kalshi_p1_is_player_a:
                        mapped_h2h_a, mapped_h2h_b = h2h_1, h2h_2
                        mapped_rank_a, mapped_rank_b = rank_1, rank_2
                        mapped_odds_a, mapped_odds_b = odds_a_int, odds_b_int
                    else:
                        mapped_h2h_a, mapped_h2h_b = h2h_2, h2h_1
                        mapped_rank_a, mapped_rank_b = rank_2, rank_1
                        mapped_odds_a, mapped_odds_b = odds_b_int, odds_a_int

                    p1_rank = mapped_rank_a if mapped_rank_a > 0 else get_player_rank(player_a['Player'], rank_dict, default=DEFAULT_RANK)
                    p2_rank = mapped_rank_b if mapped_rank_b > 0 else get_player_rank(player_b['Player'], rank_dict, default=DEFAULT_RANK)

                    true_prob_a, true_prob_b = get_true_implied_probabilities(mapped_odds_a, mapped_odds_b)
                    blend_prob_a, sharp_book = get_blend_market_prob(player_a['Player'], player_b['Player'], true_prob_a)
                    if sharp_book:
                        st.caption(f"📡 Sharp line ({sharp_book}): {blend_prob_a*100:.1f}% vs Kalshi {true_prob_a*100:.1f}% "
                                   f"(divergence {abs(blend_prob_a-true_prob_a)*100:.1f}%) — blend uses the sharp price")

                    ml_results = calculate_ml_probabilities(
                        stats_df, mapped_h2h_a, mapped_h2h_b, p1_rank, p2_rank,
                        phys_a, phys_b, adv_a, adv_b, vegas_prob_a=blend_prob_a,
                        recent_df=recent_df, ytd_df=ytd_df, target_surface=predicted_surface, rank_dict=rank_dict,
                        tournament_name=meta.get('tourney_name', ''),
                        tour=tour_detected
                    )
                    prob_a, prob_b = ml_results['ml_prediction']

                    if ml_results.get('tier_warning'):
                        st.warning("⚠️ **Tier Mismatch Detected:** One player's stats are likely inflated by lower-tier (ITF) competition. Proceed with caution.")

                    adv_a['Momentum'] = ml_results.get('momentum_a', adv_a.get('Momentum', 0.5))
                    adv_b['Momentum'] = ml_results.get('momentum_b', adv_b.get('Momentum', 0.5))

                    wl_a, wl_b = "N/A", "N/A"
                    if not ytd_df.empty and 'Sum.' in ytd_df.columns:
                        for _, r in ytd_df.iterrows():
                            if player_a['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_a = str(r.get('Sum.', 'N/A'))
                            elif player_b['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_b = str(r.get('Sum.', 'N/A'))
                    if wl_a == "N/A" and pd.notna(stats_df.iloc[0]['YTD_Wins']): wl_a = f"{int(stats_df.iloc[0]['YTD_Wins'])}-{int(stats_df.iloc[0]['YTD_Losses'])}"
                    if wl_b == "N/A" and pd.notna(stats_df.iloc[1]['YTD_Wins']): wl_b = f"{int(stats_df.iloc[1]['YTD_Wins'])}-{int(stats_df.iloc[1]['YTD_Losses'])}"

                    implied_a, implied_b = true_prob_a, true_prob_b
                    if prob_a >= prob_b:
                        fav, dog, fav_p, dog_p, fav_o, dog_o = player_a, player_b, prob_a, prob_b, mapped_odds_a, mapped_odds_b
                        implied_fav, implied_dog = implied_a * 100.0, implied_b * 100.0
                    else:
                        fav, dog, fav_p, dog_p, fav_o, dog_o = player_b, player_a, prob_b, prob_a, mapped_odds_b, mapped_odds_a
                        implied_fav, implied_dog = implied_b * 100.0, implied_a * 100.0

                    st.success(f"Inference Complete. PURE INDEPENDENT Edge calculated for **{predicted_surface}**.")
                    _raw_p = ml_results.get('ml_prediction_raw', (None,))[0]
                    _cal_p = ml_results.get('ml_prediction_calibrated', (None,))[0]
                    if _raw_p is not None and _cal_p is not None:
                        _chain = f"🌡️ Player A prob: raw {_raw_p:.1f}% → calibrated {_cal_p:.1f}%"
                        if ml_results.get('blend_applied'):
                            _chain += f" → blended w/ market {ml_results['ml_prediction'][0]:.1f}%"
                        st.caption(_chain)
                    if ytd_df.empty: st.warning("⚠️ Live YTD Win/Loss stats could not be scraped from TennisTonic. The AI safely fell back to internal historical win logs.")

                    st.markdown(f"<h1 style='text-align: center; margin-bottom: 0;'>⚔️ {fav['Player']} <span style='color: #888; font-size: 0.6em;'>vs</span> {dog['Player']}</h1>", unsafe_allow_html=True)
                    st.markdown("<p style='text-align: center; color: #888; margin-top: 0;'><em>AI Pick on the left</em></p>", unsafe_allow_html=True)
                    st.divider()

                    surf_str = predicted_surface + (" 🏔️ (High Altitude)" if ml_results.get('is_altitude') else "")
                    render_tale_of_the_tape(
                        surf_str,
                        tape_side_from_ml('a', player_a['Player'], p1_rank, wl_a, phys_a, adv_a, ml_results),
                        tape_side_from_ml('b', player_b['Player'], p2_rank, wl_b, phys_b, adv_b, ml_results),
                    )
                    st.divider()

                    hist_odds_df = load_historical_odds_db()
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.markdown(f"## 👑 Pick: {fav['Player']}")
                        st.markdown(f"**AI True Prob:** {round(fav_p, 1)}% | **True Implied (Vig-Free):** {round(implied_fav, 1)}%")
                        actual_wr_fav, sample_fav = get_historical_odds_performance(fav['Player'], implied_fav / 100.0, hist_odds_df)
                        if actual_wr_fav is not None:
                            color = "#00FF00" if (actual_wr_fav - implied_fav) > 0 else "#FF0000"
                            st.markdown(f"<div style='background-color:#1E1E1E;padding:10px;border-radius:5px;margin-bottom:10px;border-left:4px solid {color};'>"
                                        f"<span style='color:#AAAAAA;font-size:0.9em;'>At {round(implied_fav)}% vig-free implied, <b>{fav['Player']}</b> "
                                        f"actually wins <span style='color:{color};font-weight:bold;'>{round(actual_wr_fav)}%</span> of the time.</span><br>"
                                        f"<span style='color:#666;font-size:0.75em;'>(Based on {sample_fav} historical matches)</span></div>", unsafe_allow_html=True)
                        g_fav2 = app_gates(fav_p, implied_fav / 100.0, odds=fav_o)
                        edge_fav = g_fav2['edge']
                        if g_fav2['ok']:
                            st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                            _, _, rec_str = calculate_recommended_bet(fav_p, fav_o, implied_fav / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                            st.success(f"**RECOMMENDED BET:** {rec_str}")
                        elif edge_fav > 0:
                            st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_fav*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS")
                        else:
                            st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS (-EV)")
                    with res_col2:
                        st.markdown(f"## 🎯 Fade: {dog['Player']}")
                        st.markdown(f"**AI True Prob:** {round(dog_p, 1)}% | **True Implied (Vig-Free):** {round(implied_dog, 1)}%")
                        actual_wr_dog, sample_dog = get_historical_odds_performance(dog['Player'], implied_dog / 100.0, hist_odds_df)
                        if actual_wr_dog is not None:
                            color = "#00FF00" if (actual_wr_dog - implied_dog) > 0 else "#FF0000"
                            st.markdown(f"<div style='background-color:#1E1E1E;padding:10px;border-radius:5px;margin-bottom:10px;border-left:4px solid {color};'>"
                                        f"<span style='color:#AAAAAA;font-size:0.9em;'>At {round(implied_dog)}% vig-free implied, <b>{dog['Player']}</b> "
                                        f"actually wins <span style='color:{color};font-weight:bold;'>{round(actual_wr_dog)}%</span> of the time.</span><br>"
                                        f"<span style='color:#666;font-size:0.75em;'>(Based on {sample_dog} historical matches)</span></div>", unsafe_allow_html=True)
                        g_dog2 = app_gates(dog_p, implied_dog / 100.0, odds=dog_o)
                        edge_dog = g_dog2['edge']
                        if g_dog2['ok']:
                            st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                            _, _, rec_str = calculate_recommended_bet(dog_p, dog_o, implied_dog / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                            st.success(f"**RECOMMENDED BET:** {rec_str}")
                        elif edge_dog > 0:
                            st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_dog*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS")
                        else:
                            st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS (-EV)")

                    st.divider()
                    st.subheader("⚙️ Underlying Flow Matrix")
                    st.dataframe(stats_df[['Player', 'YTD_Win_Rate', 'Overall_Matches', 'Avg_Dominance_Score']], use_container_width=True)

                    st.divider()
                    st.subheader("🧠 Machine Learning Brain: Feature Weights")
                    importances = ml_results.get('importances', {})
                    if importances:
                        weight_df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance (%)'])
                        weight_df['Feature'] = weight_df['Feature'].map(XGB_FEATURE_MAP).fillna(weight_df['Feature'])
                        weight_df = weight_df.sort_values('Importance (%)', ascending=True).set_index('Feature')
                        st.bar_chart(weight_df, horizontal=True)
                    else:
                        st.info("Feature importances not available for this model type.")

                    with st.expander("🛠️ Data Diagnostics & Raw Scraper Output (Click to view)"):
                        st.markdown("**Raw YTD Stats (From Player Profiles)**")
                        st.dataframe(ytd_df, use_container_width=True)
                        st.markdown("**Raw Recent Matches (With Opponent Ranks)**")
                        display_df = recent_df.copy()
                        if not display_df.empty:
                            display_df['Opponent_Rank'] = display_df['Opponent'].apply(lambda x: get_player_rank(x, rank_dict))
                            cols = list(display_df.columns)
                            if 'Opponent_Rank' in cols:
                                cols.insert(3, cols.pop(cols.index('Opponent_Rank')))
                                display_df = display_df[cols]
                        st.dataframe(display_df, use_container_width=True)
                else:
                    st.error("Insufficient historical data to analyze this match.")
                    debug_logs.append("❌ ML Pipeline aborted. Engineered stats dataframe was empty or invalid.")
    except Exception as e:
        st.error("❌ CRITICAL SCRIPT FAILURE")
        st.error(str(e))
        debug_logs.append(f"❌ CRITICAL ERROR: {str(e)}")
        debug_logs.append(traceback.format_exc())

    with st.expander("🪲 Execution Trace Logs", expanded=False):
        for log in debug_logs:
            st.text(log)


XGB_FEATURE_MAP = {
    'Markov_Prob_A': 'Markov Chain Simulation Prob',
    'Elo_Diff': 'Overall Elo Rating Difference',
    'Elo_Surf_Diff': 'Surface-Specific Elo Difference',
    'Elo_Hot_Diff': 'Hot-Form Elo Difference (L9)',
    'Dom_Diff': 'Elo-Adjusted Dominance Difference',
    'Fatigue_Diff': 'True Fatigue Adv (L3 Days)',
    'Matches_L21_Diff': 'Schedule Density (L21 Days)',
    'Age_Diff': 'Age / Career Trajectory Differential',
    'Clutch_Diff': 'Clutch Factor (BP Over-performance)',
    'Deciding_Set_Win_Diff': 'Deciding Set (3rd/5th) Win %',
    'Streak_Diff': 'Active Win/Loss Streak',
    'True_Lefty_Adv': 'Stylistic Matchup Adv (Career vs Lefty)',
    'Alt_Serve_Adv': 'High Altitude Serve Physics',
    'YTD_Diff': 'YTD Win Rate Difference',
    'Momentum_Diff': 'Recent Form / Momentum (EMA)',
    'Height_Diff': 'Height Advantage (cm)',
    'H2H_Diff': 'Head-to-Head Record',
    'Hold_Diff': 'Serve Hold % Advantage',
    'Brk_Diff': 'Return Break % Advantage',
    'Ace_Diff': 'Ace % Advantage',
    '1stIn_Diff': '1st Serve In % Advantage',
    '1stW_Diff': '1st Serve Win % Advantage',
    '2ndW_Diff': '2nd Serve Win % Advantage',
    'DF_Diff': 'Double Fault % Advantage',
    'SPW_Diff': 'Serve Points Won % Advantage',
    'RPW_Diff': 'Return Points Won % Advantage',
    'TPW_Diff': 'Total Points Won % Advantage',
    'DR_Diff': 'Dominance Ratio Advantage',
    'Win_Pct_Diff': 'Match Win % Advantage',
    'Set_Pct_Diff': 'Set Win % Advantage',
    'Game_Pct_Diff': 'Game Win % Advantage',
    'TB_Pct_Diff': 'Tiebreak Win % Advantage'
}

tab1, tab2, tab3, tab4 = st.tabs(["🎾 Single Match Inference", "📈 Point-In-Time Historical Backtester", "📡 Live Kalshi Dashboard", "🌐 All Kalshi Matches"])

# ==========================================
# TAB 1: SINGLE MATCH INFERENCE
# ==========================================
with tab1:
    url_input = st.text_input("🔗 Paste TennisTonic OR Kalshi Match URL:", placeholder="https://kalshi.com/markets/... OR https://tennistonic.com/...")
    url_input = str(url_input or "").strip()
    if url_input and not (_is_kalshi_url(url_input) or _is_tennistonic_url(url_input)):
        st.error("Only HTTPS links from kalshi.com or tennistonic.com are accepted.")
        url_input = ""

    if url_input and _is_kalshi_url(url_input):
        with st.spinner("🕵️‍♂️ Attempting Kalshi API decode..."):
            try:
                from kalshi_client import KalshiApiClient, KalshiNetworkError
                ticker = _kalshi_ticker_from_url(url_input)
                client = KalshiApiClient(timeout=20, max_retries=3)
                
                events_response = client.get_tennis_events(max_pages=20, verbose=False)
                if not events_response.success: raise KalshiNetworkError("Could not fetch Kalshi events")
                
                markets_response = client.extract_tennis_markets(events_response.data, min_price_cents=10, max_price_cents=90, verbose=False)
                if not markets_response.success: raise KalshiNetworkError("Could not extract markets")
                
                matching_market = next((m for m in markets_response.data if ticker in m.ticker or ticker == m.event_title), None)
                
                if matching_market:
                    p1_alias = apply_alias(matching_market.player1.name)
                    p2_alias = apply_alias(matching_market.player2.name)
                    st.success(f"✅ **{p1_alias}** vs **{p2_alias}**")
                    st.session_state['kalshi_ticker'] = matching_market.ticker
                    p1_slug = generate_tt_slug(p1_alias)
                    p2_slug = generate_tt_slug(p2_alias)
                    url_input = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
                else:
                    st.info("💡 Kalshi market found, but couldn't extract player info. Please enter manually below:")
                    col_p1, col_p2 = st.columns(2)
                    with col_p1: manual_p1 = st.text_input("Player 1:", placeholder="e.g., Loffhagen", key="kalshi_p1")
                    with col_p2: manual_p2 = st.text_input("Player 2:", placeholder="e.g., Sorger", key="kalshi_p2")
                    if manual_p1 and manual_p2:
                        p1_slug = generate_tt_slug(apply_alias(manual_p1))
                        p2_slug = generate_tt_slug(apply_alias(manual_p2))
                        url_input = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
                    else: url_input = ""
            except Exception as e:
                st.warning(f"⚠️ Could not auto-parse Kalshi link ({type(e).__name__}). Enter player names manually:")
                col_p1, col_p2 = st.columns(2)
                with col_p1: manual_p1 = st.text_input("Player 1:", placeholder="e.g., Loffhagen", key="error_p1")
                with col_p2: manual_p2 = st.text_input("Player 2:", placeholder="e.g., Sorger", key="error_p2")
                if manual_p1 and manual_p2:
                    p1_slug = generate_tt_slug(apply_alias(manual_p1))
                    p2_slug = generate_tt_slug(apply_alias(manual_p2))
                    url_input = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
                else: url_input = ""

    p1_name, p2_name = "Player 1", "Player 2"
    if url_input and "-Vs-" in url_input:
        parts = url_input.strip('/').split('/')[-1]
        p1_name = parts.split('-Vs-')[0].replace('-', ' ').replace('~', '-').replace('%20', ' ')
        p2_name = parts.split('-Vs-')[1].replace('-', ' ').replace('~', '-').replace('%20', ' ')
        
        if url_input != st.session_state['last_url']:
            with st.spinner("Syncing Live Match Context..."):
                st.session_state['meta'] = scrape_metadata(url_input)
                st.session_state['last_url'] = url_input
                if not _is_kalshi_url(url_input):
                    st.session_state['kalshi_ticker'] = ""

    meta = st.session_state['meta']
    
    with st.expander("🛠️ Scraper Debug (Raw Metadata Extract)"):
        st.write("If the surface or tournament is incorrect, you can see what the scraper actually found on the page below:")
        st.json(meta)
    
    predicted_surface = meta.get('surface')
    if not predicted_surface or predicted_surface not in ["Hard", "Clay", "Grass", "Indoor Hard"]:
        if meta.get('tourney_name'):
            surface_guess = map_tournament_surface(meta['tourney_name'])
            predicted_surface = surface_guess if surface_guess in ["Hard", "Clay", "Grass", "Indoor Hard"] else "All Surfaces"
        else:
            predicted_surface = "All Surfaces"

    col_s, col_h1, col_h2 = st.columns(3)
    with col_s: surface_filter = st.selectbox("Court Surface", ["All Surfaces", "Hard", "Clay", "Grass", "Indoor Hard"], index=["All Surfaces", "Hard", "Clay", "Grass", "Indoor Hard"].index(predicted_surface))
    with col_h1: h2h_a_input = st.number_input(f"{p1_name} H2H Wins", min_value=0, value=meta.get('h2h_1', 0))
    with col_h2: h2h_b_input = st.number_input(f"{p2_name} H2H Wins", min_value=0, value=meta.get('h2h_2', 0))

    col_r1, col_r2 = st.columns(2)
    with col_r1: override_rank_a = st.number_input(f"{p1_name} Rank Override (0 = Auto)", min_value=0, value=0)
    with col_r2: override_rank_b = st.number_input(f"{p2_name} Rank Override (0 = Auto)", min_value=0, value=0)

    o1, o2 = st.columns(2)
    with o1: odds_a_input = st.number_input(f"{p1_name} Odds", value=-110, step=10)
    with o2: odds_b_input = st.number_input(f"{p2_name} Odds", value=-110, step=10)

    if st.button("🚀 EXECUTE QUANT PIPELINE", type="primary", use_container_width=True):
        if not url_input: st.warning("Please provide a match URL.")
        else:
            with st.spinner('Compiling features and running Inference...'):
                try:
                    rank_dict = get_live_atp_rankings()
                    recent_df, ytd_df, p1, p2, p1_url, p2_url = scrape_h2h_data(url_input)
                    stats_df = engineer_features(recent_df, ytd_df, p1, p2, rank_dict, surface_filter)
                    
                    if stats_df['Recent_Matches'].sum() == 0 and stats_df['Overall_Matches'].sum() == 0:
                        st.error(f"⚠️ Zero historical data found for these players on {surface_filter}.")
                    else:
                        player_a, player_b = stats_df.iloc[0], stats_df.iloc[1]
                        
                        p1_name_clean = p1_name.lower().strip()
                        player_a_clean = player_a['Player'].lower().strip()
                        
                        sim_a = difflib.SequenceMatcher(None, p1_name_clean, player_a_clean).ratio()
                        sim_b = difflib.SequenceMatcher(None, p1_name_clean, player_b['Player'].lower().strip()).ratio()
                        kalshi_p1_is_player_a = sim_a > sim_b
                        
                        if kalshi_p1_is_player_a:
                            mapped_h2h_a, mapped_h2h_b = h2h_a_input, h2h_b_input
                            mapped_odds_a, mapped_odds_b = odds_a_input, odds_b_input
                            rank_a_mapped = override_rank_a if override_rank_a > 0 else get_player_rank(player_a['Player'], rank_dict, default=DEFAULT_RANK)
                            rank_b_mapped = override_rank_b if override_rank_b > 0 else get_player_rank(player_b['Player'], rank_dict, default=DEFAULT_RANK)
                            url_a, url_b = p1_url, p2_url
                        else:
                            mapped_h2h_a, mapped_h2h_b = h2h_b_input, h2h_a_input
                            mapped_odds_a, mapped_odds_b = odds_b_input, odds_a_input
                            rank_a_mapped = override_rank_b if override_rank_b > 0 else get_player_rank(player_a['Player'], rank_dict, default=DEFAULT_RANK)
                            rank_b_mapped = override_rank_a if override_rank_a > 0 else get_player_rank(player_b['Player'], rank_dict, default=DEFAULT_RANK)
                            url_a, url_b = p2_url, p1_url

                        wl_a, wl_b = "N/A", "N/A"
                        if not ytd_df.empty and 'Sum.' in ytd_df.columns:
                            for _, r in ytd_df.iterrows():
                                if player_a['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_a = str(r.get('Sum.', 'N/A'))
                                elif player_b['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_b = str(r.get('Sum.', 'N/A'))
                        
                        if wl_a == "N/A" and pd.notna(stats_df.iloc[0]['YTD_Wins']): wl_a = f"{int(stats_df.iloc[0]['YTD_Wins'])}-{int(stats_df.iloc[0]['YTD_Losses'])}"
                        if wl_b == "N/A" and pd.notna(stats_df.iloc[1]['YTD_Wins']): wl_b = f"{int(stats_df.iloc[1]['YTD_Wins'])}-{int(stats_df.iloc[1]['YTD_Losses'])}"

                        phys_a = get_physical_traits(player_a['Player'], player_db)
                        phys_b = get_physical_traits(player_b['Player'], player_db)
                        
                        # Tour Detection for V12 Routing
                        # 100% Foolproof Tour Routing via Kalshi Ticker
                        kalshi_ticker = st.session_state.get('kalshi_ticker', '')
                        if not kalshi_ticker and url_input and _is_kalshi_url(url_input):
                            kalshi_ticker = _kalshi_ticker_from_url(url_input)
                        
                        if kalshi_ticker:
                            ticker_str = kalshi_ticker.upper()
                            if "WTA" in ticker_str or "ITFW" in ticker_str: tour_detected = "WTA"
                            else: tour_detected = "ATP"
                        else:
                            tour_detected = _detect_tour_for_stats(player_a['Player'], rank_dict)

                        adv_a = get_local_advanced_stats(player_a['Player'], surface_filter, recent_df=recent_df, player_url=url_a, tour=tour_detected)
                        adv_b = get_local_advanced_stats(player_b['Player'], surface_filter, recent_df=recent_df, player_url=url_b, tour=tour_detected)
                        
                        # Power Method Implied Probabilities
                        true_prob_a, true_prob_b = get_true_implied_probabilities(mapped_odds_a, mapped_odds_b)
                        blend_prob_a, sharp_book = get_blend_market_prob(player_a['Player'], player_b['Player'], true_prob_a)
                        if sharp_book:
                            st.caption(f"📡 Sharp line ({sharp_book}): {blend_prob_a*100:.1f}% vs Kalshi {true_prob_a*100:.1f}% "
                                       f"(divergence {abs(blend_prob_a-true_prob_a)*100:.1f}%) — blend uses the sharp price")

                        ml_results = calculate_ml_probabilities(
                            stats_df, mapped_h2h_a, mapped_h2h_b, rank_a_mapped, rank_b_mapped,
                            phys_a, phys_b, adv_a, adv_b, vegas_prob_a=blend_prob_a,
                            recent_df=recent_df, ytd_df=ytd_df, target_surface=predicted_surface, rank_dict=rank_dict,
                            tournament_name=meta.get('tourney_name', ''),
                            tour=tour_detected
                        )
                        prob_a, prob_b = ml_results['ml_prediction']
                        
                        if ml_results.get('tier_warning'): st.warning("⚠️ **Tier Mismatch Detected:** One player's stats are likely inflated by lower-tier (ITF) competition. Proceed with caution.")
                        
                        adv_a['Momentum'] = ml_results.get('momentum_a', adv_a.get('Momentum', 0.5))
                        adv_b['Momentum'] = ml_results.get('momentum_b', adv_b.get('Momentum', 0.5))
                        importances = ml_results.get('importances', {})

                        # Reference price for the implied-odds / calibration note is the
                        # SHARP line (Pinnacle via blend_prob_a) when available, NOT Kalshi —
                        # Kalshi is the soft/mispriced book we bet against, so anchoring the
                        # "fair" implied to it would be wrong. blend_prob_a falls back to
                        # Kalshi only when no sharp line matched.
                        _ref_a = blend_prob_a if sharp_book else true_prob_a
                        if prob_a >= prob_b:
                            fav, dog, fav_p, dog_p, fav_o, dog_o = player_a, player_b, prob_a, prob_b, mapped_odds_a, mapped_odds_b
                            implied_fav = _ref_a * 100.0
                            implied_dog = (1.0 - _ref_a) * 100.0
                        else:
                            fav, dog, fav_p, dog_p, fav_o, dog_o = player_b, player_a, prob_b, prob_a, mapped_odds_b, mapped_odds_a
                            implied_fav = (1.0 - _ref_a) * 100.0
                            implied_dog = _ref_a * 100.0

                        st.success(f"Inference Complete. PURE INDEPENDENT Edge calculated for **{predicted_surface}**.")
                        _raw_p = ml_results.get('ml_prediction_raw', (None,))[0]
                        _cal_p = ml_results.get('ml_prediction_calibrated', (None,))[0]
                        if _raw_p is not None and _cal_p is not None:
                            _chain = f"🌡️ Player A prob: raw {_raw_p:.1f}% → calibrated {_cal_p:.1f}%"
                            if ml_results.get('blend_applied'):
                                _chain += f" → blended w/ market {ml_results['ml_prediction'][0]:.1f}%"
                            st.caption(_chain)
                        if ytd_df.empty: st.warning("⚠️ Live YTD Win/Loss stats could not be scraped from TennisTonic. The AI safely fell back to internal historical win logs.")

                        st.markdown(f"<h1 style='text-align: center; margin-bottom: 0;'>⚔️ {fav['Player']} <span style='color: #888; font-size: 0.6em;'>vs</span> {dog['Player']}</h1>", unsafe_allow_html=True)
                        st.markdown(f"<p style='text-align: center; color: #888; margin-top: 0;'><em>AI Pick on the left</em></p>", unsafe_allow_html=True)
                        st.code(f"{fav['Player']} vs {dog['Player']}", language="text")
                        st.divider()

                        surf_str = predicted_surface + (" 🏔️ (High Altitude)" if ml_results.get('is_altitude') else "")
                        render_tale_of_the_tape(
                            surf_str,
                            tape_side_from_ml('a', player_a['Player'], rank_a_mapped, wl_a, phys_a, adv_a, ml_results),
                            tape_side_from_ml('b', player_b['Player'], rank_b_mapped, wl_b, phys_b, adv_b, ml_results),
                        )
                            
                        st.divider()
                        
                        res_col1, res_col2 = st.columns(2)
                        with res_col1:
                            st.markdown(f"## 👑 Pick: {fav['Player']}")
                            st.code(f"{fav['Player']} vs {dog['Player']}", language="text")
                            edge_fav = (fav_p / 100.0) - (implied_fav / 100.0)
                            st.markdown(f"**AI True Prob:** {round(fav_p, 1)}% | **True Implied (Vig-Free):** {round(implied_fav, 1)}%")
                            st.code(f"{round(fav_p, 1)}%", language="text")

                            hist_odds_df = load_historical_odds_db()
                            actual_wr_fav, sample_fav = get_historical_odds_performance(fav['Player'], implied_fav / 100.0, hist_odds_df)
                            if actual_wr_fav is not None:
                                diff = actual_wr_fav - implied_fav
                                color = "#00FF00" if diff > 0 else "#FF0000"
                                st.markdown(f"""
                                <div style='background-color: #1E1E1E; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color};'>
                                    <span style='color: #AAAAAA; font-size: 0.9em;'>When vig-free implied odds are {round(implied_fav)}%, the expected chance of winning is {round(implied_fav)}%. <br>
                                    But <b>{fav['Player']}</b> actually wins <span style='color: {color}; font-weight: bold;'>{round(actual_wr_fav)}%</span> of the time at these odds.</span><br>
                                    <span style='color: #666666; font-size: 0.75em;'>(Based on {sample_fav} historical matches)</span>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            g_fav = app_gates(fav_p, implied_fav / 100.0, odds=fav_o)
                            edge_fav = g_fav['edge']  # NET of execution costs
                            is_opt_edge, is_opt_vegas, is_opt_conf = g_fav['edge_ok'], g_fav['band_ok'], g_fav['conf_ok']

                            if g_fav['ok']:
                                st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                                k_pct, k_amt, rec_str = calculate_recommended_bet(fav_p, fav_o, implied_fav / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                                st.success(f"**RECOMMENDED BET:** {rec_str}")
                            elif edge_fav > 0:
                                st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_fav*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                                st.warning("**RECOMMENDATION:** PASS")
                            else:
                                st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                                st.warning("**RECOMMENDATION:** PASS (-EV)")

                        with res_col2:
                            st.markdown(f"## 🎯 Fade: {dog['Player']}")
                            edge_dog = (dog_p / 100.0) - (implied_dog / 100.0)
                            st.markdown(f"**AI True Prob:** {round(dog_p, 1)}% | **True Implied (Vig-Free):** {round(implied_dog, 1)}%")
                            st.code(f"{round(dog_p, 1)}%", language="text")

                            actual_wr_dog, sample_dog = get_historical_odds_performance(dog['Player'], implied_dog / 100.0, hist_odds_df)
                            if actual_wr_dog is not None:
                                diff = actual_wr_dog - implied_dog
                                color = "#00FF00" if diff > 0 else "#FF0000"
                                st.markdown(f"""
                                <div style='background-color: #1E1E1E; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color};'>
                                    <span style='color: #AAAAAA; font-size: 0.9em;'>When vig-free implied odds are {round(implied_dog)}%, the expected chance of winning is {round(implied_dog)}%. <br>
                                    But <b>{dog['Player']}</b> actually wins <span style='color: {color}; font-weight: bold;'>{round(actual_wr_dog)}%</span> of the time at these odds.</span><br>
                                    <span style='color: #666666; font-size: 0.75em;'>(Based on {sample_dog} historical matches)</span>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            g_dog = app_gates(dog_p, implied_dog / 100.0, odds=dog_o)
                            edge_dog = g_dog['edge']  # NET of execution costs
                            is_opt_edge_dog, is_opt_vegas_dog, is_opt_conf_dog = g_dog['edge_ok'], g_dog['band_ok'], g_dog['conf_ok']

                            if g_dog['ok']:
                                st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                                k_pct, k_amt, rec_str = calculate_recommended_bet(dog_p, dog_o, implied_dog / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                                st.success(f"**RECOMMENDED BET:** {rec_str}")
                            elif edge_dog > 0:
                                st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_dog*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                                st.warning("**RECOMMENDATION:** PASS")
                            else:
                                st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                                st.warning("**RECOMMENDATION:** PASS (-EV)")
                                
                        p1_last = p1_name.replace('-', ' ').split()[-1]
                        p2_last = p2_name.replace('-', ' ').split()[-1]
                        sofa_url = sofascore_url(p1_last, p2_last)
                        pass  # removed broken footer links (Kalshi + TennisTonic both pointed at the same URL); working links are at the top of each card

                        st.divider()
                        st.subheader("⚙️ Underlying Flow Matrix")
                        st.dataframe(stats_df[['Player', 'YTD_Win_Rate', 'Overall_Matches', 'Avg_Dominance_Score']], use_container_width=True)

                        st.divider()
                        st.subheader("🧠 Machine Learning Brain: Feature Weights")
                        importances = ml_results.get('importances', {})
                        if importances:
                            weight_df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance (%)'])
                            weight_df['Feature'] = weight_df['Feature'].map(XGB_FEATURE_MAP).fillna(weight_df['Feature'])
                            weight_df = weight_df.sort_values('Importance (%)', ascending=True).set_index('Feature')
                            st.bar_chart(weight_df, horizontal=True)
                        else:
                            st.info("Feature importances not available for this model type.")

                        with st.expander("🛠️ Data Diagnostics & Raw Scraper Output (Click to view)"):
                            st.markdown("**Raw YTD Stats (From Player Profiles)**")
                            st.dataframe(ytd_df, use_container_width=True)

                            st.markdown("**Raw Recent Matches (With Opponent Ranks)**")
                            display_df = recent_df.copy()
                            if not display_df.empty:
                                display_df['Opponent_Rank'] = display_df['Opponent'].apply(lambda x: get_player_rank(x, rank_dict))
                                cols = list(display_df.columns)
                                if 'Opponent_Rank' in cols:
                                    cols.insert(3, cols.pop(cols.index('Opponent_Rank')))
                                    display_df = display_df[cols]
                            st.dataframe(display_df, use_container_width=True)

                except Exception as e:
                    st.error("❌ CRITICAL SCRIPT FAILURE")
                    st.error(str(e))
                    st.error(traceback.format_exc())

# ==========================================
# TAB 2: POINT-IN-TIME HISTORICAL BACKTESTER
# ==========================================
with tab2:
    st.markdown("### 📊 Point-In-Time Historical Backtester")
    st.markdown("Evaluates historical matches using strictly point-in-time data and applies your **Optimized Strategy Parameters** to simulate exact PnL.")
    
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        atp_csv = st.file_uploader("Upload ATP CSV", type=['csv'], key="atp_csv")
    with col_up2:
        wta_csv = st.file_uploader("Upload WTA CSV", type=['csv'], key="wta_csv")
    
    st.markdown("#### ⚙️ Backtest Settings")
    batch_size = st.number_input("Max Matches to Evaluate (per CSV)", min_value=1, max_value=10000, value=1000)

    if (atp_csv or wta_csv) and st.button("🤖 Run Strategy Backtest", type="primary"):
        if not os.path.exists("historical_data.csv") or not (os.path.exists("atp_ml_model.pkl") and os.path.exists("wta_ml_model.pkl")):
            st.error("Missing historical_data.csv or Dual-Brain models. Please run build_dataset.py and train_model_v3.py first.")
        else:
            with st.spinner("Loading Point-In-Time Database & Models..."):
                hist_df = pd.read_csv("historical_data.csv")
                
                if 'Match_Date' in hist_df.columns:
                    hist_df['Match_Date'] = pd.to_datetime(hist_df['Match_Date'], errors='coerce')
                else:
                    st.error("Your historical_data.csv is outdated and missing metadata. Please re-run build_dataset.py.")
                    st.stop()
                    
                hist_df['w_norm'] = hist_df['Winner'].astype(str).str.replace(r'[^a-zA-Z\s]', '', regex=True).str.strip().str.lower()
                hist_df['l_norm'] = hist_df['Loser'].astype(str).str.replace(r'[^a-zA-Z\s]', '', regex=True).str.strip().str.lower()
                
                from pipeline import load_model_bundle
                atp_bundle = load_model_bundle("ATP")
                wta_bundle = load_model_bundle("WTA")
            
            def run_evaluation(test_df, label):
                st.markdown(f"### 🎾 {label} Strategy Backtest Results")
                progress_bar = st.progress(0)
                status_text = st.empty()
                results_log = []
                
                completed = 0
                total_tasks = len(test_df)
                
                # Dynamic sizing trackers
                bankroll = current_bankroll  # Pulls from your UI Sidebar!
                wins = 0
                bets_placed = 0
                total_wagered = 0.0  # <--- Tracking for True Yield
                
                # Select correct model bundle (calibrated + market blend, same as live)
                bundle = atp_bundle if label == "ATP" else wta_bundle
                model = bundle['model']
                
                for idx, row in test_df.iterrows():
                    actual_winner = str(row['winner_name']).strip()
                    actual_loser = str(row['loser_name']).strip()
                    w_clean = re.sub(r'[^a-zA-Z\s]', '', actual_winner).lower()
                    l_clean = re.sub(r'[^a-zA-Z\s]', '', actual_loser).lower()
                    
                    match_date = pd.to_datetime(row.get('tourney_date', ''), format='%Y%m%d', errors='coerce')
                    
                    match_rows = hist_df[(hist_df['w_norm'] == w_clean) & (hist_df['l_norm'] == l_clean)]
                    
                    if not match_rows.empty and pd.notna(match_date):
                        match_rows = match_rows.copy()
                        match_rows['days_diff'] = (match_rows['Match_Date'] - match_date).dt.days.abs()
                        best_match = match_rows.sort_values('days_diff').iloc[0]
                        
                        if best_match['days_diff'] <= 30:
                            vegas_prob_a = best_match.get('Vegas_Implied_Prob_A')
                            if pd.isna(vegas_prob_a):
                                continue

                            import feature_prep
                            X = feature_prep.model_matrix(best_match[FEATURES].to_frame().T, bundle)
                            from calibration import apply_calibrator, apply_blend
                            p_raw_bt = float(model.predict_proba(X)[0][1])
                            p_cal_bt = float(apply_calibrator(p_raw_bt, bundle.get('calibrator')))
                            if STRAT_CFG.get('use_market_blend', True) and bundle.get('blend') is not None:
                                p_cal_bt = float(apply_blend(p_cal_bt, float(vegas_prob_a), bundle['blend']))
                            prob_a = p_cal_bt * 100
                            prob_b = 100.0 - prob_a
                                
                            vegas_prob_b = 1.0 - vegas_prob_a
                            
                            # NET edge with the same simulated cost as daily_backtest/optimizer
                            from daily_backtest import sim_entry_cost
                            _fee, _slip = STRAT_CFG['fee_rate'], STRAT_CFG.get('slippage_cents', 0)
                            _mode = STRAT_CFG.get('entry_mode', 'taker')
                            cost_a = float(sim_entry_cost(vegas_prob_a, _fee, _slip, _mode))
                            cost_b = float(sim_entry_cost(vegas_prob_b, _fee, _slip, _mode))
                            edge_a = (prob_a / 100.0) - cost_a
                            edge_b = (prob_b / 100.0) - cost_b

                            # Filter using your Sidebar Parameters!
                            is_opt_a = (MIN_EDGE <= edge_a <= MAX_EDGE) and (MIN_VEGAS_PROB <= vegas_prob_a <= MAX_VEGAS_PROB) and (prob_a >= MIN_CONFIDENCE)
                            is_opt_b = (MIN_EDGE <= edge_b <= MAX_EDGE) and (MIN_VEGAS_PROB <= vegas_prob_b <= MAX_VEGAS_PROB) and (prob_b >= MIN_CONFIDENCE)
                            
                            bet_placed = False
                            
                            if is_opt_a:
                                ai_pick, conf, edge_val, vegas_val = best_match['Player_A'], prob_a, edge_a, vegas_prob_a
                                is_correct = (best_match['Player_A_Won'] == 1)
                                bet_placed = True
                            elif is_opt_b:
                                ai_pick, conf, edge_val, vegas_val = best_match['Player_B'], prob_b, edge_b, vegas_prob_b
                                is_correct = (best_match['Player_A_Won'] == 0)
                                bet_placed = True
                                
                            if bet_placed:
                                # EXACT KALSHI BACKTEST MATH (same simulated cost as the gate)
                                true_cost = cost_a if is_opt_a else cost_b
                                decimal_odds_true = 1.0 / true_cost
                                b = decimal_odds_true - 1.0
                                p_kelly = conf / 100.0
                                q_kelly = 1.0 - p_kelly
                                kelly_pct = ((b * p_kelly) - q_kelly) / b
                                
                                # Use Kelly if requested in UI, otherwise Flat Base Unit
                                if kelly_pct > 0:
                                    if "Kelly" in bet_sizing_strat:
                                        adj_kelly_pct = min(kelly_pct * k_frac, 0.05) # Cap at 5%
                                        bet_amount = bankroll * adj_kelly_pct
                                    else:
                                        bet_amount = base_unit_size
                                else:
                                    bet_amount = 0.0

                                if bet_amount > 0:
                                    bets_placed += 1
                                    total_wagered += bet_amount 
                                    
                                    if is_correct:
                                        profit = bet_amount * b
                                        bankroll += profit
                                        wins += 1
                                    else:
                                        profit = -bet_amount
                                        bankroll -= bet_amount
                                        
                                    results_log.append({
                                        'Date': best_match['Match_Date'].strftime('%Y-%m-%d') if pd.notna(best_match['Match_Date']) else 'Unknown',
                                        'Matchup (Left is Pick)': f"{ai_pick} vs {best_match['Player_B'] if ai_pick == best_match['Player_A'] else best_match['Player_A']}", 
                                        'Odds': prob_to_american_str(vegas_val * 100),
                                        'Wager': f"${bet_amount:.2f}",
                                        'Bot Win %': f"{conf:.1f}%", 
                                        'Edge': f"+{edge_val * 100:.1f}%",
                                        'Result': f"✅ WIN (+${profit:.2f})" if is_correct else f"❌ LOSS (-${bet_amount:.2f})",
                                        'Bankroll': f"${bankroll:.2f}",
                                        
                                        # Hidden columns for stat tracking
                                        '_raw_conf': conf,
                                        '_raw_profit': profit,
                                        '_raw_wager': bet_amount,
                                        '_is_win': 1 if is_correct else 0,
                                        '_raw_vegas': vegas_val * 100,
                                        '_raw_edge': edge_val * 100   # <--- Tracking raw edge
                                    })
                    
                    completed += 1
                    if completed % 50 == 0 or completed == total_tasks:
                        progress_bar.progress(completed / total_tasks)
                        status_text.text(f"Evaluated [{completed}/{total_tasks}] {label} matches...")
                        
                progress_bar.empty()
                status_text.text(f"✅ {label} Backtest Complete!")
                
                if results_log:
                    scored_df = pd.DataFrame(results_log)
                    
                    # Display Institutional UI Metrics
                    b1, b2, b3, b4, b5 = st.columns(5)
                    b1.metric(f"{label} Total Bets", f"{bets_placed}")
                    
                    wr = (wins / bets_placed) * 100 if bets_placed > 0 else 0
                    b2.metric(f"Win Rate", f"{wr:.1f}%", f"{wins}-{bets_placed-wins}")
                    
                    total_profit = bankroll - current_bankroll
                    b3.metric(f"Total Profit", f"${total_profit:.2f}")
                    
                    yield_roi = (total_profit / total_wagered) * 100 if total_wagered > 0 else 0
                    b4.metric(f"True Yield (ROI)", f"{yield_roi:.1f}%")
                    
                    bankroll_growth = (total_profit / current_bankroll) * 100 if current_bankroll > 0 else 0
                    b5.metric(f"Bank Growth", f"{bankroll_growth:.1f}%")
                    
                    # Hide the raw tracking columns before displaying main table
                    display_df = scored_df.drop(columns=['_raw_conf', '_raw_profit', '_raw_wager', '_is_win', '_raw_vegas', '_raw_edge'], errors='ignore')
                    st.dataframe(display_df, use_container_width=True)
                    
                    # --- PERFORMANCE ANALYTICS BREAKDOWN ---
                    with st.expander("📊 View Performance Breakdowns (Win % by Tier)", expanded=True):
                        c1, c2, c3 = st.columns(3) # <--- Expanded to 3 columns
                        
                        with c1:
                            st.markdown("**By AI Confidence Tier**")
                            bins = [0, 60, 65, 70, 75, 80, 85, 100]
                            labels = ['<60%', '60-65%', '65-70%', '70-75%', '75-80%', '80-85%', '85%+']
                            scored_df['Conf_Tier'] = pd.cut(scored_df['_raw_conf'], bins=bins, labels=labels, right=False)
                            
                            tier_stats = scored_df.groupby('Conf_Tier', observed=False).agg(
                                Bets=('_raw_conf', 'count'),
                                Wins=('_is_win', 'sum'),
                                Wagered=('_raw_wager', 'sum'),
                                Profit=('_raw_profit', 'sum')
                            ).reset_index()
                            
                            tier_stats = tier_stats[tier_stats['Bets'] > 0].copy()
                            tier_stats['Win Rate'] = (tier_stats['Wins'] / tier_stats['Bets'] * 100).apply(lambda x: f"{x:.1f}%")
                            tier_stats['Yield'] = (tier_stats['Profit'] / tier_stats['Wagered'] * 100).apply(lambda x: f"{x:.1f}%")
                            tier_stats['Profit'] = tier_stats['Profit'].apply(lambda x: f"${x:.2f}")
                            
                            st.dataframe(tier_stats[['Conf_Tier', 'Bets', 'Win Rate', 'Yield', 'Profit']], hide_index=True, use_container_width=True)

                        with c2:
                            st.markdown("**By Vegas Implied Odds Tier**")
                            v_bins = [0, 50, 60, 70, 80, 100]
                            v_labels = ['Underdogs (<50%)', '50-60%', '60-70%', '70-80%', 'Heavy Favs (80%+)']
                            scored_df['Vegas_Tier'] = pd.cut(scored_df['_raw_vegas'], bins=v_bins, labels=v_labels, right=False)
                            
                            v_stats = scored_df.groupby('Vegas_Tier', observed=False).agg(
                                Bets=('_raw_vegas', 'count'),
                                Wins=('_is_win', 'sum'),
                                Wagered=('_raw_wager', 'sum'),
                                Profit=('_raw_profit', 'sum')
                            ).reset_index()
                            
                            v_stats = v_stats[v_stats['Bets'] > 0].copy()
                            v_stats['Win Rate'] = (v_stats['Wins'] / v_stats['Bets'] * 100).apply(lambda x: f"{x:.1f}%")
                            v_stats['Yield'] = (v_stats['Profit'] / v_stats['Wagered'] * 100).apply(lambda x: f"{x:.1f}%")
                            v_stats['Profit'] = v_stats['Profit'].apply(lambda x: f"${x:.2f}")
                            
                            st.dataframe(v_stats[['Vegas_Tier', 'Bets', 'Win Rate', 'Yield', 'Profit']], hide_index=True, use_container_width=True)

                        with c3:
                            st.markdown("**By AI Edge Tier**")
                            e_bins = [0, 5, 8, 11, 15, 100]
                            e_labels = ['< 5%', '5-8%', '8-11%', '11-15%', '15%+']
                            scored_df['Edge_Tier'] = pd.cut(scored_df['_raw_edge'], bins=e_bins, labels=e_labels, right=False)
                            
                            e_stats = scored_df.groupby('Edge_Tier', observed=False).agg(
                                Bets=('_raw_edge', 'count'),
                                Wins=('_is_win', 'sum'),
                                Wagered=('_raw_wager', 'sum'),
                                Profit=('_raw_profit', 'sum')
                            ).reset_index()
                            
                            e_stats = e_stats[e_stats['Bets'] > 0].copy()
                            e_stats['Win Rate'] = (e_stats['Wins'] / e_stats['Bets'] * 100).apply(lambda x: f"{x:.1f}%")
                            e_stats['Yield'] = (e_stats['Profit'] / e_stats['Wagered'] * 100).apply(lambda x: f"{x:.1f}%")
                            e_stats['Profit'] = e_stats['Profit'].apply(lambda x: f"${x:.2f}")
                            
                            st.dataframe(e_stats[['Edge_Tier', 'Bets', 'Win Rate', 'Yield', 'Profit']], hide_index=True, use_container_width=True)

                else:
                    st.warning("No matches fit the Optimized Parameters for this dataset.")
                
                st.divider()

            if atp_csv:
                atp_df = pd.read_csv(atp_csv).dropna(subset=['winner_name', 'loser_name']).head(int(batch_size))
                run_evaluation(atp_df, "ATP")
                
            if wta_csv:
                wta_df = pd.read_csv(wta_csv).dropna(subset=['winner_name', 'loser_name']).head(int(batch_size))
                run_evaluation(wta_df, "WTA")

# ==========================================
# TAB 3: LIVE KALSHI DASHBOARD 
# ==========================================
with tab3:
    st.markdown("### 📡 Live Kalshi Dashboard")

    # ── 📊 Kalshi vs Pinnacle divergence — the actual edge ──
    with st.expander("🎯 Edge Finder — Kalshi vs Pinnacle (the 'AI' here IS the sharp line)", expanded=True):
        st.caption("This is the scanner you want: the **fair value is Pinnacle's sharp price** "
                   "(not the model). **'Sharp ¢' = Pinnacle's vig-free price** — treat it as the true "
                   "probability. The edge is where **Kalshi is cheaper than Pinnacle after costs** "
                   "(positive Gap). Ranked best-first; ✅ rows clear your bet gate.")
        st.info("**How to use:**  1️⃣ **Scan**  →  2️⃣ keep **Show = Qualifying only ✅**  →  "
                "3️⃣ bet the rows (prefer **Book = pinnacle**; **maker** if you can) on Kalshi  →  "
                "4️⃣ **Log this bet to my ledger** so it tracks fills/CLV  →  5️⃣ **Settle** after the match. "
                "Most scans show nothing — that's normal; edges come in bursts near match start.")
        if st.button("🔍 Scan Kalshi vs Pinnacle", key="div_scan", type="primary"):
            with st.spinner("Fetching Pinnacle sharp lines + Kalshi markets..."):
                try:
                    import divergence_tracker as _dt
                    _rows, _bets, _unm, _meta = _dt.compute_divergences(STRAT_CFG)
                    st.session_state['_div'] = {'rows': _rows, 'meta': _meta, 'unm': _unm,
                                                'at': datetime.datetime.now()}
                except Exception as _e:
                    _diag("Divergence scan", _e)
                    st.error(f"Scan failed: {_e}")
        _div = st.session_state.get('_div')
        if _div:
            _meta = _div['meta']
            if _meta.get('error'):
                st.warning(_meta['error'])
            _age_min = (datetime.datetime.now() - _div['at']).total_seconds() / 60 if _div.get('at') else None
            _age_str = (f" · scanned {_div['at'].strftime('%H:%M')} "
                        + ("⚠️ stale, re-scan" if _age_min and _age_min > 10 else f"({_age_min:.0f}m ago)")
                        ) if _age_min is not None else ""
            st.caption(f"Pinnacle {_meta['pin']} lines"
                       + (f" · Odds API {_meta['odds']}" if _meta['odds_on'] else "")
                       + f" · {_meta['n_markets']} Kalshi markets · {len(_div['rows'])} matched"
                       + (f" · {len(_div['unm'])} unmatched" if _div['unm'] else "")
                       + (" · ITF on" if _meta['allow_itf'] else " · ITF off")
                       + _age_str)
            if _age_min and _age_min > 10:
                st.info("⏳ Pinnacle posts lines progressively (~1 day before each match), so unmatched ATP/WTA "
                        "games usually just aren't priced yet — re-scan closer to match time and they'll appear.")
            if _div['unm']:
                with st.expander(f"🔍 {len(_div['unm'])} unmatched Kalshi market(s) — no fair value found (why)"):
                    st.caption("These Kalshi markets got **no** sharp/model price, so no edge can be computed. "
                               "**`[ATP]`/`[WTA]`** = **Pinnacle hasn't posted this line yet** — the overwhelming "
                               "cause. Kalshi lists matches days early; Pinnacle opens markets ~1 day before each "
                               "match, so upcoming-round games (Halle/Berlin/Wimbledon) simply aren't priced yet. "
                               "Re-scan closer to match time (note: Pinnacle is cached 5 min) and they appear "
                               "automatically — the name-matcher handles spelling/accents/reversed order and rarely "
                               "misses. **`[ITF…, no line/unrated]`** = no Pinnacle line **and** the ITF Elo has <15 "
                               "matches for a player (cold-start, no fair value) — can't be fixed without more history.")
                    for _u in _div['unm']:
                        st.write(f"• {_u}")
            _rows = _div['rows']
            if _rows:
                _t = pd.DataFrame(_rows)
                _t['Sharp ¢'] = (_t['pick_fair'] * 100).round(1)
                _t['Kalshi ¢'] = _t['pick_ask_c'].round(1)
                _t['Gap ¢'] = (_t['Sharp ¢'] - _t['Kalshi ¢']).round(1)   # +ve = Kalshi cheaper than fair
                from betslip_export import cents_to_american as _c2a
                _t['Odds'] = _t['Kalshi ¢'].apply(_c2a)   # American odds of the side you'd bet

                # 🟢/🔴 Zone — how this exact slice (source + tour + win-prob bucket) has
                # actually paid in the paper forward-test. Directional hint, NOT a gate:
                # samples are tiny, so it just flags "this kind of pick has historically
                # made/lost money for you" next to the live edge.
                import divergence_tracker as _dt
                try:
                    _byield = _dt.tour_bucket_yields()
                except Exception as _e:
                    _diag("tour_bucket_yields", _e); _byield = {}

                def _zone(_row):
                    _srcn = 'ITF-Elo' if _row.get('sharp_book') == 'ITF-Elo' else 'Pinnacle/sharp'
                    _s = _byield.get((_srcn, _row.get('tour'), _dt.bucket_label(_row.get('pick_fair'))))
                    if not _s:
                        return '⚪ —'
                    _y = _s['maker']
                    _ic = '🟢' if _y > 5 else ('🔴' if _y < -5 else '🟡')
                    return f"{_ic} {_y:+.0f}% (n{_s['n']})"
                _t['Zone'] = _t.apply(_zone, axis=1)
                _t = _t.sort_values('net_maker_c', ascending=False)
                _n_bet = int(_t['qualifies'].sum())
                if _n_bet:
                    st.success(f"🎯 {_n_bet} qualifying bet(s) — Kalshi is mispriced vs Pinnacle right now.")
                else:
                    st.info("💤 No qualifying bets — Kalshi is in line with the sharps. Scan again near match start.")
                # ── filters so you don't scan the whole table ──
                _vc1, _vcs, _vc2, _vc3 = st.columns([1.4, 1, 1, 1])
                _view = _vc1.radio("Show", ["Edges only (gap>0)", "Qualifying only ✅", "All matched"],
                                   key="div_view", horizontal=True)
                _src = _vcs.radio("Source", ["All", "Sharp (no ITF)", "Pinnacle only", "ITF-Elo only"],
                                  key="div_src", horizontal=True,
                                  help="**Sharp (no ITF)** = any sharp book (Pinnacle, Betfair, etc.) — check the "
                                       "Book column for which. **Pinnacle only** = strictly the Pinnacle line (the "
                                       "one whose calibration you've validated). **ITF-Elo only** = your thin-data "
                                       "model (speculative).")
                _min_e = _vc2.number_input("Min maker edge ¢", value=0.0, step=0.5, key="div_min_e",
                                           help="Hide anything below this maker edge. 0 = all positive edges.")
                # One shared sort that drives BOTH the table and the bet picker below, so
                # they always line up (st.dataframe's click-to-sort is view-only and can't
                # be read back, so we sort the data here instead).
                _sort_opts = {
                    "Maker edge ▼": ('net_maker_c', False),
                    "Taker edge ▼": ('net_taker_c', False),
                    "Gap ¢ ▼": ('Gap ¢', False),
                    "Kalshi ¢ ▲ (cheapest)": ('Kalshi ¢', True),
                    "Kalshi ¢ ▼ (priciest)": ('Kalshi ¢', False),
                    "Tour (A–Z)": ('tour', True),
                }
                _sort_choice = _vc3.selectbox("Sort by", list(_sort_opts), key="div_sort",
                                              help="Orders both the table and the click-to-bet picker below "
                                                   "identically. (Clicking a column header only re-sorts the "
                                                   "view you're looking at, not the picker.)")
                _pmin, _pmax = st.slider(
                    "Price band of the side you'd bet (Kalshi ¢)", 1, 99, (1, 99), key="div_price_band",
                    help="Restrict by the PICK's price. 59–99¢ ≈ only favorites (−145 or shorter); "
                         "1–41¢ ≈ only underdogs (+145 or longer). This is a risk/variance preference — it does "
                         "NOT find edge. Flipping a market to the favorite side never turns a negative gap positive.")
                _f = _t[_t['net_maker_c'] >= _min_e]
                _f = _f[(_f['Kalshi ¢'] >= _pmin) & (_f['Kalshi ¢'] <= _pmax)]
                if _view == "Qualifying only ✅":
                    _f = _f[_f['qualifies'] == True]
                elif _view == "Edges only (gap>0)":
                    _f = _f[_f['Gap ¢'] > 0]
                if _src == "Sharp (no ITF)":
                    _f = _f[_f['sharp_book'] != 'ITF-Elo']
                elif _src == "Pinnacle only":
                    _f = _f[_f['sharp_book'] == 'pinnacle']
                elif _src == "ITF-Elo only":
                    _f = _f[_f['sharp_book'] == 'ITF-Elo']
                # apply the shared sort (tie-break tour by maker edge so it's stable)
                _sort_col, _sort_asc = _sort_opts[_sort_choice]
                if _sort_col == 'tour':
                    _f = _f.sort_values(['tour', 'net_maker_c'], ascending=[True, False])
                else:
                    _f = _f.sort_values(_sort_col, ascending=_sort_asc)
                _show = _f[['tour', 'pick_player', 'pick_side', 'Odds', 'Sharp ¢', 'Kalshi ¢', 'Gap ¢',
                            'net_maker_c', 'net_taker_c', 'Zone', 'qualifies', 'sharp_book', 'ticker']].copy()
                # "Backing (to win)" = the player who must WIN for you to profit.
                # "Buy" = the Kalshi contract you place. Kalshi writes each market as
                # "will the FIRST-named player win?", so backing the second player is
                # the NO contract — that's why a winning pick can show "buy NO".
                _show.columns = ['Tour', 'Backing (to win)', 'Buy', 'Odds', 'Sharp ¢', 'Kalshi ¢', 'Gap ¢',
                                 'Maker Edge ¢', 'Taker Edge ¢', 'Zone', 'Bet?', 'Book', 'Ticker']
                st.caption(f"Showing **{len(_f)}** of {len(_t)} matched. **Backing (to win)** = who must win; "
                           f"**Buy** = the Kalshi contract to place (NO just means you're backing the market's "
                           f"second-named player — still a bet *for* your pick). **Sharp ¢ = Pinnacle** (your fair "
                           f"value); **Gap ¢ = how much cheaper Kalshi is**. **Book** = pinnacle vs ITF-Elo (speculative).")
                st.dataframe(_show, use_container_width=True, hide_index=True,
                             column_config={
                                 "Bet?": st.column_config.CheckboxColumn(disabled=True),
                                 "Buy": st.column_config.TextColumn(
                                     "Buy", help="The Kalshi contract you actually buy. YES = the market's "
                                     "first-named player wins; NO = the other player wins. It's keyed to the "
                                     "market, not your pick — so backing the favorite often means buying NO."),
                                 "Odds": st.column_config.TextColumn(
                                     "Odds", help="American odds of the RAW price (the Kalshi ¢ column), pre-fee. "
                                     "Kalshi's own screen shows slightly worse odds because it bakes in its ~7% "
                                     "trading fee (e.g. 75¢ = -300 here, but -323 on Kalshi after the fee). The fee "
                                     "is captured in the Taker/Maker Edge columns, not here."),
                                 "Zone": st.column_config.TextColumn(
                                     "Zone", help="How this exact slice — source + tour + the pick's win-prob "
                                     "bucket — has actually paid in the paper forward-test (maker yield, ×70% fill). "
                                     "🟢 historically profitable · 🔴 historically losing · 🟡 ~break-even · ⚪ too "
                                     "little data (n<3). Directional only, NOT a gate — it just flags whether this "
                                     "KIND of pick has made you money before.")})
                # ── 💰 Bet a pick → your REAL ledger (fill sync, CLV, betslip) ──
                # exclude model-flip rows (ITF-Elo picks where the model disagrees with
                # Kalshi on who wins — phantom edges) from what you can bet
                _clean = _f[_f.get('model_flip', False) != True] if 'model_flip' in _f.columns else _f
                if (_f.get('model_flip', False) == True).any() if 'model_flip' in _f.columns else False:
                    _nflip = int((_f['model_flip'] == True).sum())
                    st.caption(f"⚠️ {_nflip} ITF-Elo pick(s) hidden from betting: the model says they win but "
                               f"Kalshi has them as the underdog — that's the model fighting the market on thin "
                               f"data, almost always model error, not a real edge.")
                # The dropdown mirrors the table you filtered above — every clean row
                # (model-flips excluded) is bettable, not just the qualifying subset.
                # Qualifying picks already float to the top (sorted by maker edge) and
                # carry a ✅ in their label, so you can still bet a near-edge pick on
                # purpose without the list silently collapsing to gates-only.
                _betable = _clean
                if not _betable.empty:
                    _nq = int((_betable['qualifies'] == True).sum())
                    st.markdown("**💰 Bet a pick → your real ledger** — unlike the paper forward-test, this gets "
                                "Kalshi fill sync, CLV, and betslip export.")

                    # Which of these picks are already in my REAL ledger? Match by ticker
                    # so a pick I've bet shows a 🎫 badge (with stake + result) instead of
                    # me re-betting it by accident.
                    _bet_map = {}
                    try:
                        import bet_ledger as _bl0
                        _led0 = _bl0.load_ledger()
                        for _, _lr in _led0.iterrows():
                            _tk = str(_lr.get('Ticker', '') or '')
                            if not _tk:
                                continue
                            try:
                                _stk = float(_lr.get('Stake'))
                            except (TypeError, ValueError):
                                _stk = None
                            _bet_map[_tk] = (_stk, str(_lr.get('Result', '') or 'PENDING'),
                                             str(_lr.get('Fill_Status', '') or ''))
                    except Exception as _e:
                        _diag("Edge Finder ledger badge", _e)

                    # Picks you've reviewed and decided to skip — persisted to disk
                    # (keyed by ticker) so a PASS sticks across reruns, re-scans, and
                    # app restarts. Separate from the ledger: passing ≠ betting.
                    import json as _json
                    _PASSED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'passed_picks.json')

                    def _load_passed():
                        try:
                            with open(_PASSED_PATH) as _pf:
                                return _json.load(_pf)
                        except (OSError, ValueError):
                            return {}

                    def _save_passed(_d):
                        with open(_PASSED_PATH, 'w') as _pf:
                            _json.dump(_d, _pf, indent=2)

                    _passed = _load_passed()

                    def _status(r):
                        bet = _bet_map.get(str(r['ticker']))
                        if bet:
                            stk, res, fill = bet
                            tag = f"🎫 BET ${stk:.0f}" if stk else "🎫 BET"
                            if res and res not in ('PENDING', ''):
                                tag += f" · {res}"
                            elif fill == 'UNFILLED':
                                tag += " · unfilled"
                            return tag
                        if str(r['ticker']) in _passed:
                            return "⏭️ passed"
                        return "✅ qualifies" if r['qualifies'] else ""

                    _disp = pd.DataFrame({
                        'Pick (to win)': _betable['pick_player'].values,
                        'Buy': _betable['pick_side'].values,
                        'Tour': _betable['tour'].values,
                        'Kalshi ¢': _betable['Kalshi ¢'].astype(float).round(1).values,
                        'Odds': _betable['Odds'].values,
                        'Gap ¢': _betable['Gap ¢'].astype(float).round(1).values,
                        'Maker ¢': _betable['net_maker_c'].astype(float).round(1).values,
                        'Taker ¢': _betable['net_taker_c'].astype(float).round(1).values,
                        'Zone': _betable['Zone'].values,
                        'Status': [_status(r) for _, r in _betable.iterrows()],
                    }, index=_betable.index)

                    _nbet = sum(1 for _, r in _betable.iterrows() if str(r['ticker']) in _bet_map)
                    _npass = sum(1 for _, r in _betable.iterrows() if str(r['ticker']) in _passed)
                    st.caption(f"👆 **Click a row to load the bet form below.** {len(_betable)} pick(s) "
                               f"({_nq} qualifying ✅, {_nbet} already in your ledger 🎫, {_npass} passed ⏭️) — "
                               f"same filters & order as the table above (sorted by **{_sort_choice}**). "
                               f"**Buy** = the Kalshi contract; NO still backs the named pick.")
                    _seltbl = st.dataframe(
                        _disp, use_container_width=True, hide_index=True,
                        on_select="rerun", selection_mode="single-row", key="ef_bet_table",
                        column_config={
                            "Buy": st.column_config.TextColumn(
                                "Buy", help="The Kalshi contract you buy. YES = market's first-named player "
                                "wins; NO = the other wins. Keyed to the market, not your pick."),
                            "Kalshi ¢": st.column_config.NumberColumn(
                                "Kalshi ¢", format="%.0f",
                                help="The Kalshi ask price (cents) of the side you'd buy — what it costs per share."),
                            "Odds": st.column_config.TextColumn(
                                "Odds", help="American odds of the Kalshi ¢ price (raw, pre-fee). Kalshi's screen "
                                "shows slightly worse after its ~7% fee — that fee is in the Maker/Taker ¢ columns."),
                            "Gap ¢": st.column_config.NumberColumn(
                                "Gap ¢", format="%+.1f",
                                help="Sharp fair value − Kalshi price. Positive = Kalshi is cheaper than fair "
                                "(raw mispricing, before fees). Maker/Taker ¢ are this net of trading costs."),
                            "Maker ¢": st.column_config.NumberColumn(
                                "Maker ¢", format="%+.1f", help="Net edge resting a maker limit (no fee), ¢/share."),
                            "Taker ¢": st.column_config.NumberColumn(
                                "Taker ¢", format="%+.1f", help="Net edge buying now as a taker (after fee), ¢/share."),
                            "Zone": st.column_config.TextColumn(
                                "Zone", help="How this slice (source + tour + win-prob bucket) has paid in the paper "
                                "forward-test (maker yield, ×70% fill). 🟢 profitable · 🔴 losing · 🟡 ~break-even · "
                                "⚪ too little data. Directional, not a gate."),
                            "Status": st.column_config.TextColumn(
                                "Status", help="🎫 BET = already in your real ledger (with stake/result). "
                                "⏭️ passed = you reviewed and skipped it (use the Pass button below). "
                                "✅ qualifies = passes the betting gates."),
                        })
                    _rows_sel = list(_seltbl.selection.rows) if _seltbl and _seltbl.selection else []
                    # clamp: if the filter shrank the table, a stale selected position
                    # could point past the end — fall back to the top pick.
                    _sel_pos = _rows_sel[0] if (_rows_sel and _rows_sel[0] < len(_disp)) else 0
                    _sel_idx = _disp.index[_sel_pos]

                    _def_stake = 50.0
                    _stake = st.number_input("Stake $", min_value=1.0, value=_def_stake, step=1.0, key="ef_bet_stake")

                    # ── selected pick: how many shares to buy + the match links ──
                    _sr = _betable.loc[_sel_idx]
                    if str(_sr['ticker']) in _bet_map:
                        _b = _bet_map[str(_sr['ticker'])]
                        st.info(f"🎫 You've already bet **{_sr['pick_player']}** "
                                f"({('$%.0f' % _b[0]) if _b[0] else 'logged'}, {_b[1]}) — "
                                f"logging again updates the existing pending row, it won't duplicate.")
                    _smode = STRAT_CFG.get('entry_mode', 'taker')
                    _ask_c = float(_sr['pick_ask_c'])
                    _auto_c = max(1.0, min(float(_sr['cost_maker']) * 100 if _smode == 'maker' else _ask_c, 99.0))
                    _fee, _slip = STRAT_CFG['fee_rate'], STRAT_CFG.get('slippage_cents', 0)
                    # Editable entry price in BOTH modes. The scan's ask goes stale fast;
                    # type what you actually pay/rest at and shares, edge, and the logged
                    # bet all follow it (so the ledger records your real fill, not the
                    # snapshot price you may have missed).
                    if _smode == 'maker':
                        _entry_c = st.number_input(
                            "Resting limit ¢ — where you place the maker order",
                            min_value=1.0, max_value=99.0, value=round(_auto_c, 1), step=1.0,
                            key=f"ef_entry_px_{_sel_idx}",
                            help=f"Auto-suggests {_auto_c:.0f}¢ (a few cents under the {_ask_c:.0f}¢ ask, where a "
                                 "resting buy can realistically fill). Set it to whatever price you actually rest at.")
                    else:
                        _entry_c = st.number_input(
                            "Buy price ¢ — what you actually paid",
                            min_value=1.0, max_value=99.0, value=round(_auto_c, 1), step=1.0,
                            key=f"ef_entry_px_{_sel_idx}",
                            help=f"Defaults to the scanned ask ({_ask_c:.0f}¢). If the market moved before you "
                                 "filled, type the price you actually got — shares, edge, and the logged bet all "
                                 "use this number.")
                    # net edge at the price you actually entered: fee-aware for taker,
                    # no-fee for maker (matches strategy.effective_cost semantics).
                    _net_at = float(_sr['pick_fair']) - strat.effective_cost(_entry_c / 100.0, _fee, _slip, _smode)
                    if abs(_entry_c - _ask_c) >= 0.5:
                        st.caption(f"↔️ Pricing at **{_entry_c:.0f}¢** — scanned ask was {_ask_c:.0f}¢ "
                                   f"({_entry_c - _ask_c:+.0f}¢ {'worse' if _entry_c > _ask_c else 'better'} "
                                   f"than the snapshot).")
                    _shares = _stake / (_entry_c / 100.0)
                    _nearby = " · ".join(f"{c:.0f}¢→**{_stake/(c/100.0):.2f}**"
                                         for c in (_entry_c - 1, _entry_c, _entry_c + 1) if 1 < c < 99)
                    st.markdown(f"📦 To stake **${_stake:.2f}** on **{_sr['pick_player']} to win** "
                                f"(buy the **{_sr['pick_side']}** contract) as a **{_smode}** at "
                                f"**{_entry_c:.0f}¢**: buy **{_shares:.2f} shares**. "
                                f"Shares at nearby prices: {_nearby}  ·  net edge here **{_net_at*100:+.1f}¢**")

                    # ── 🎯 Odds vs. reality — per-player calibration vs the closing line ──
                    # Prefers each player's OWN career record vs de-vigged Pinnacle odds
                    # (player_calibration, shrunk + significance-tested) — the honest
                    # version of SofaScore's "they actually win Y%". Falls back to the
                    # market-wide forward-test stat for ITF/unknown players.
                    try:
                        _p1imp = float(_sr.get('kalshi_imp_p1'))
                    except (TypeError, ValueError):
                        _p1imp = None
                    if _p1imp is not None and 0.0 < _p1imp < 1.0:
                        import player_calibration as _pcal

                        def _calib_line(_name, _imp):
                            _pc = _pcal.lookup(_name)
                            if _pc is not None:
                                _verdict = ("✅ **beats the line**" if (_pc['sig'] and _pc['edge'] > 0)
                                            else "🔻 **fades the line**" if (_pc['sig'] and _pc['edge'] < 0)
                                            else "≈ priced right (edge not significant — likely noise)")
                                return (f"- **{_name}** — won **{_pc['actual']:.0f}%** vs **{_pc['implied']:.0f}%** "
                                        f"fair-odds implied over **{_pc['n']}** matches · edge **{_pc['edge']:+.0f}pp** "
                                        f"(shrunk **{_pc['shrunk']:+.0f}pp**, ±{_pc['ci']:.0f}) → {_verdict}")
                            # fallback: market-wide calibration at this price
                            _od = _c2a(int(round(_imp * 100)))
                            _act, _cn = _dt.implied_calibration(_imp)
                            if _act is None:
                                return (f"- **{_name}** · {_od} = **{_imp*100:.0f}%** implied — not in the odds "
                                        f"database (ITF/Challenger) and too little price history yet")
                            return (f"- **{_name}** · {_od} = **{_imp*100:.0f}%** implied — not in the odds "
                                    f"database; sides priced here won **{_act*100:.0f}%** market-wide (n={_cn})")
                        st.markdown("**🎯 Odds vs. reality** — does each player beat their closing odds?")
                        st.markdown(_calib_line(_sr['p1'], _p1imp) + "\n"
                                    + _calib_line(_sr['p2'], 1.0 - _p1imp))
                        st.caption("Each player's career win-rate vs the **de-vigged Pinnacle** fair odds (2015–). "
                                   "**Shrunk** pulls thin samples toward 0; **±** is the 95% band. Most edges are "
                                   "*not* significant — that's the point: a hot SofaScore number is usually noise. "
                                   "ITF/Challenger players aren't in this data (market-wide fallback shown).")

                    st.markdown(f"🔗 [Open on Kalshi]({kalshi_market_url(_sr['ticker'])}) · "
                                f"[TennisTonic H2H]({tennistonic_url(_sr['p1'], _sr['p2'])}) · "
                                f"[SofaScore]({sofascore_url(_sr['p1'], _sr['p2'])})")

                    # ── 📋 match details + what the models say about this pick ──
                    with st.expander(f"📋 Match details + model view — {_sr['pick_player']}", expanded=False):
                        _opp = _sr['p2'] if _sr['pick_side'] == 'YES' else _sr['p1']
                        _pf = float(_sr['pick_fair'])
                        _src = _sr.get('sharp_book', 'pinnacle')
                        _stt = str(_sr.get('start_time') or '').replace('T', ' ')[:16]
                        st.markdown(f"**{_sr['p1']} vs {_sr['p2']}** · {_sr['tour']}"
                                    + (f" · starts {_stt}" if _stt else ""))
                        st.markdown(
                            f"- **Your bet:** {_sr['pick_player']} **to win** — buy the **{_sr['pick_side']}** "
                            f"contract at **{_ask_c:.0f}¢** (Kalshi-implied {_ask_c:.0f}%). "
                            f"_Kalshi lists this market as “{_sr['p1']} wins?” (YES), so backing "
                            f"{_sr['pick_player']} = the {_sr['pick_side']} side._\n"
                            f"- **Fair value ({_src}):** {_sr['pick_player']} **{_pf*100:.1f}%** · "
                            f"{_opp} {(1 - _pf) * 100:.1f}%\n"
                            f"- **Gap** {_sr['Gap ¢']:+.1f}¢  ·  **Maker edge** {_sr['net_maker_c']:+.1f}¢  ·  "
                            f"**Taker edge** {_sr['net_taker_c']:+.1f}¢")
                        if _src == 'ITF-Elo':
                            st.caption("⚠️ Fair value here **is** your ITF-Elo model (no sharp line exists for this "
                                       "match) — speculative. The Gap is model-vs-Kalshi, not sharp-vs-Kalshi.")
                        else:
                            try:
                                import pipeline as _pl
                                _ea, _, _, _ = _pl.get_elo(_sr['pick_player'])
                                _eo, _, _, _ = _pl.get_elo(_opp)
                                _elop = 1.0 / (1.0 + 10 ** ((_eo - _ea) / 400.0))
                                _agree = "agrees with" if ((_elop > 0.5) == (_pf > 0.5)) else "⚠️ DISAGREES with"
                                st.markdown(f"- **Your Elo model (independent check):** {_sr['pick_player']} "
                                            f"**{_elop * 100:.0f}%** (Elo {_ea:.0f} vs {_eo:.0f}) — {_agree} "
                                            f"Pinnacle on who's favored")
                                st.caption("For ATP/WTA the engine's fair value is Pinnacle — the trained ML model is "
                                           "set to defer to the market (α=0), so Pinnacle *is* your model here. Elo "
                                           "above is just a sanity check, not the bet's fair value.")
                            except Exception as _e:
                                _diag("Edge Finder Elo detail", _e)

                        # ── full ML deep scan, on demand (same engine as the Deep Scan Analyzer) ──
                        st.divider()
                        st.caption("Want the full institutional view (tale of the tape, 33-feature ensemble, "
                                   "ML Brain feature weights)? It scrapes TennisTonic live + runs the model — "
                                   "a few seconds, and can fail if TennisTonic has no page for these players.")
                        if st.button("🧠 Run full ML deep scan", key=f"ef_deepscan_{_sel_idx}"):
                            _p1d, _p2d = _sr['p1'], _sr['p2']
                            _s1d, _s2d = generate_tt_slug(_p1d), generate_tt_slug(_p2d)
                            _tt1d = f"https://tennistonic.com/head-to-head-compare/{_s1d}-Vs-{_s2d}/"
                            _tt2d = f"https://tennistonic.com/head-to-head-compare/{_s2d}-Vs-{_s1d}/"
                            _pp1 = min(max(float(_sr.get('kalshi_imp_p1', 0.5)), 0.01), 0.99)
                            _toam = lambda p: int(round(-(p / (1 - p)) * 100)) if p >= 0.5 else int(round(((1 - p) / p) * 100))
                            render_deep_scan_analysis(
                                _p1d, _p2d, _tt1d, _tt2d, _sr['ticker'],
                                _toam(_pp1), _toam(1 - _pp1), 0, 0, 0, 0, "Auto-Detect",
                                current_bankroll, bet_sizing_strat, k_frac, base_unit_size)

                    _logcol, _passcol = st.columns(2)
                    _is_passed = str(_sr['ticker']) in _passed
                    if _is_passed:
                        if _passcol.button("↩️ Un-pass this pick", key="ef_pass", use_container_width=True):
                            _passed.pop(str(_sr['ticker']), None)
                            _save_passed(_passed)
                            st.rerun()
                    else:
                        if _passcol.button("⏭️ Pass on this pick", key="ef_pass", use_container_width=True,
                                           help="Mark this pick as reviewed-and-skipped. It stays in the table with "
                                                "a ⏭️ passed badge and is remembered across scans/restarts."):
                            _passed[str(_sr['ticker'])] = {
                                'pick': str(_sr['pick_player']), 'side': str(_sr['pick_side']),
                                'ticker': str(_sr['ticker']),
                                'at': datetime.datetime.now().isoformat(timespec='seconds')}
                            _save_passed(_passed)
                            st.rerun()
                    if _logcol.button("💰 Log this bet to my ledger", key="ef_bet_log", use_container_width=True):
                        try:
                            _r = _sr
                            import bet_ledger as _bl
                            _mode = STRAT_CFG.get('entry_mode', 'taker')
                            # Log the price you actually entered above, not the stale snapshot.
                            # Maker: rest at _entry_c (the limit); the scanned ask stays the
                            # slippage benchmark for fill-sync. Taker: _entry_c IS the buy price.
                            if _mode == 'maker':
                                _price_c, _lim = round(float(_r['pick_ask_c']), 1), round(_entry_c, 1)
                            else:
                                _price_c, _lim = round(_entry_c, 1), None
                            _bl.log_bet(ticker=_r['ticker'], matchup=f"{_r['p1']} vs {_r['p2']}",
                                        pick=_r['pick_player'], model_prob_pct=float(_r['pick_fair']) * 100,
                                        market_prob=_price_c / 100.0, price_cents=_price_c,
                                        stake=_stake, sharp_prob=float(_r['pick_fair']), entry_mode=_mode,
                                        limit_price_cents=_lim, net_edge=_net_at)
                            st.success(f"✅ Logged {_r['pick_player']} (${_stake:.0f}, {_mode}) at "
                                       f"{(_lim if _mode == 'maker' else _price_c):.0f}¢ to your real ledger. "
                                       f"It's in the 📒 Bet Ledger below — settle/sync fills there.")
                        except Exception as _e:
                            _diag("Edge Finder bet log", _e); st.error(f"Couldn't log: {_e}")

                if st.button("📝 Also log all to paper forward-test (for tuning)", key="div_log"):
                    import divergence_tracker as _dt2
                    n = _dt2.log_rows(_rows)
                    st.success(f"Logged {n} rows to the paper forward-test (divergence_log.csv).")
                st.caption("ℹ️ **Two logs, two jobs:** your **real bets** go to the **📒 Bet Ledger** (one place for "
                           "all real money — fill sync, CLV, betslip). The **paper forward-test** (divergence_log) "
                           "logs *every* scanned market to tune thresholds over time — it's not your money record.")
            elif not _meta.get('error'):
                st.info("No Kalshi market matched a sharp line right now.")

        # ── Forward-test controls (no terminal needed) ──
        st.divider()
        st.caption("**Forward test** — settle finished matches and read the running yield, all here.")
        _fc1, _fc2 = st.columns(2)
        if _fc1.button("✅ Settle finished matches", key="div_settle"):
            import io as _io, contextlib as _ctx, divergence_tracker as _dt3
            _buf = _io.StringIO()
            with st.spinner("Checking Kalshi for finished matches..."):
                try:
                    with _ctx.redirect_stdout(_buf):
                        _dt3.settle()
                    st.code(_buf.getvalue() or "(nothing to settle)")
                except Exception as _e:
                    _diag("Divergence settle", _e); st.error(f"Settle failed: {_e}")
        if st.session_state.get("div_report_open") or _fc2.button("📈 Show forward-test report", key="div_report"):
            st.session_state["div_report_open"] = True
            import divergence_tracker as _dt4
            try:
                _data = _dt4.report_data()
                if _data is None:
                    st.info("No settled bets yet — log some and settle after they finish.")
                else:
                    st.markdown(f"#### 📈 Paper forward-test — {_data['n_obs']} settled markets")
                    _c1, _c2, _c3 = st.columns(3)
                    _c1.metric("Settled markets", _data['n_obs'])
                    _c2.metric("Qualifying", f"{_data['n_qual']} / 50")
                    _c3.metric("Window", f"{_data['date_min']} → {_data['date_max']}")
                    if _data['n_qual'] < 50:
                        st.caption(f"⚠️ Only {_data['n_qual']}/50 qualifying observations — keep collecting before "
                                   "trusting any yield below.")

                    # Color taker/maker yield columns green(+)/red(−) without depending
                    # on matplotlib gradients — plain CSS so it renders everywhere.
                    def _yield_css(v):
                        try:
                            v = float(v)
                        except (TypeError, ValueError):
                            return ''
                        if v > 0:
                            return 'background-color: rgba(38,166,91,0.18); color:#0a7d3c; font-weight:600'
                        if v < 0:
                            return 'background-color: rgba(214,40,57,0.16); color:#b21f2d; font-weight:600'
                        return ''

                    _NICE = {'n': 'N', 'win': 'Win %', 'taker': 'Taker %', 'maker': 'Maker %'}

                    def _style(_df, _idx_cols):
                        _show = _df.rename(columns=_NICE)
                        _sty = (_show.style
                                .hide(axis='index')
                                .format({'Win %': '{:.1f}', 'Taker %': '{:+.2f}', 'Maker %': '{:+.2f}'})
                                .map(_yield_css, subset=['Taker %', 'Maker %']))
                        return _sty

                    _src_tabs = st.tabs([f"{_e}  {_lbl}" for _k, _lbl, _e in _dt4.SOURCES])
                    for _tab, (_srcname, _lbl, _emoji) in zip(_src_tabs, _dt4.SOURCES):
                        with _tab:
                            _sd = _data['sources'].get(_srcname)
                            if _sd is None:
                                st.caption("No settled markets from this source yet.")
                                continue
                            _q = _sd['qualifying']
                            if _q:
                                st.markdown(f"**Qualifying bets** (what the gates would have bet): "
                                            f"n={_q['n']} · win {_q['win']:.1f}% · "
                                            f"taker {_q['taker']:+.2f}% · maker {_q['maker']:+.2f}%")
                            else:
                                st.caption("No qualifying bets from this source yet (control data only).")

                            _bz = _sd.get('best_zones')
                            if _bz is not None and not _bz.empty:
                                st.markdown("🏅 **Most robust win-prob zone per tour** — best contiguous "
                                            "win-prob *range* (data-driven bounds, e.g. 55–75%), ranked by "
                                            "confidence-bounded maker yield: n≥8, edge survives normal variance "
                                            "AND dropping its single best bet (no one-lucky-longshot zones). "
                                            "Tours with no robust zone are omitted. Directional, not a gate.")
                                st.dataframe(_style(_bz, ['Best win-prob zone']),
                                             use_container_width=True, hide_index=True)

                            st.markdown("**By maker net edge** (incl. non-qualifying control)")
                            st.dataframe(_style(_sd['by_edge'], ['Edge bucket']),
                                         use_container_width=True, hide_index=True)

                            st.markdown("**By model win-probability of the pick — per tour** (all obs)")
                            _bpt = _sd['by_prob_tour']
                            for _tour in _bpt['Tour'].unique():   # already in TOUR_ORDER + TOTAL order
                                _tdf = _bpt[_bpt['Tour'] == _tour].drop(columns=['Tour'])
                                st.markdown(f"▸ **{_tour}**  (n={int(_tdf['n'].sum())})")
                                st.dataframe(_style(_tdf, ['Win-prob bucket']),
                                             use_container_width=True, hide_index=True)
                    st.caption(f"Maker yields assume ×{_dt4.MAKER_FILL_RATE:.0%} fill. "
                               "Sources judged separately — never read an ITF-Elo yield as if it were a sharp line.")
            except Exception as _e:
                _diag("Divergence report", _e); st.error(f"Report failed: {_e}")
        if st.session_state.get("div_report_open"):
            if st.button("✖ Hide forward-test report", key="div_report_hide"):
                st.session_state["div_report_open"] = False
                st.rerun()

    # ── 🗓️ Scheduled jobs & logs — central view of all background runs ──
    with st.expander("🗓️ Scheduled Jobs & Logs", expanded=False):
        import subprocess as _sp
        st.caption("All background jobs (launchd) and their latest output land here.")
        try:
            _ll = _sp.run(['/bin/launchctl', 'list'], capture_output=True, text=True, timeout=5).stdout
            _jobs = [l for l in _ll.splitlines() if 'tennis' in l.lower()]
            if _jobs:
                st.markdown("**Loaded jobs** (PID · last-exit · label):")
                for _j in _jobs:
                    st.text(_j)
            else:
                st.info("No tennis jobs loaded yet. Install the every-3h Pinnacle-vs-Kalshi scanner:")
        except Exception as _e:
            _diag("launchctl list", _e)
        st.caption("Install / reinstall the divergence scanner (runs 06:00–21:00 every 3h):")
        st.code("cp 'com.tennis.divergence-scan.plist' ~/Library/LaunchAgents/ && "
                "launchctl load ~/Library/LaunchAgents/com.tennis.divergence-scan.plist", language="bash")
        for _label, _path in [("📊 Divergence scans", "logs/divergence_scan.log"),
                              ("🔄 Weekly refresh", "weekly_refresh.log")]:
            if os.path.exists(_path):
                _mt = datetime.datetime.fromtimestamp(os.path.getmtime(_path))
                with open(_path) as _f:
                    _tail = ''.join(_f.readlines()[-25:])
                st.markdown(f"**{_label}** — last wrote {_mt:%Y-%m-%d %H:%M}")
                st.code(_tail or "(empty)")
            else:
                st.caption(f"{_label}: no log yet — runs once the job is installed.")
        if os.path.exists("divergence_log.csv"):
            try:
                _dl = pd.read_csv("divergence_log.csv")
                _settled = int(_dl['result'].isin(['yes', 'no']).sum()) if 'result' in _dl else 0
                _qual = int((_dl['qualifies'] == True).sum()) if 'qualifies' in _dl else 0
                st.markdown(f"**Forward-test log** (`divergence_log.csv`): {len(_dl)} snapshots · "
                            f"{_qual} qualifying · {_settled} settled. "
                            f"Run `divergence_tracker.py settle` then `report` to grade them.")
            except Exception as _e:
                _diag("divergence_log read", _e)

    # ── 📊 Model accuracy report — held-out validation, on demand ──
    with st.expander("📊 Model Accuracy Report (held-out validation)", expanded=False):
        st.caption("How accurate is each model, on matches it never trained on? "
                   "ATP/WTA are graded vs the Pinnacle line; ITF vs the Elo baseline. "
                   "Don't take my word for it — pull the numbers.")
        if st.button("📊 Run accuracy report", key="acc_report"):
            import io as _io, contextlib as _ctx
            _buf = _io.StringIO()
            with st.spinner("Validating all 4 models on held-out data..."):
                try:
                    import validate_models as _vm
                    with _ctx.redirect_stdout(_buf):
                        _vm.report()
                    st.code(_buf.getvalue())
                except Exception as _e:
                    _diag("Model accuracy report", _e); st.error(f"Report failed: {_e}")

    # ── 📒 Unified bet ledger — ALL real bets in one always-visible place ──
    with st.expander("📒 Bet Ledger — all your real bets (Edge Finder + scanner, one place)", expanded=False):
        try:
            import bet_ledger as _bl0
            _led0 = _bl0.load_ledger()
            if _led0.empty:
                st.caption("No real bets yet. Use **💰 Log this bet to my ledger** in the Edge Finder above, "
                           "or **💰 Betted** on a scanned market — both land here.")
                _render_manual_add_bet(_bl0)
            else:
                _led0, _s0 = _bl0.settle_and_summarize(_led0)
                _m1, _m2, _m3, _m4 = st.columns(4)
                _m1.metric("Settled P/L", f"${_s0['pnl']:+.2f}", f"{_s0['yield_pct']:+.1f}% yield")
                _m2.metric("Record", f"{_s0['wins']}-{_s0['n_settled']-_s0['wins']}", f"{_s0['n_pending']} pending")
                _m3.metric("Total bets", _s0['n_total'])
                _m4.metric("Avg CLV", f"{_s0['avg_clv_cents']:+.1f}¢" if _s0.get('avg_clv_cents') is not None else "—")
                st.caption("👆 Click a row → **Kalshi · TennisTonic · SofaScore** links appear right below.")
                _disp_led = _led0.tail(15).reset_index(drop=True)
                _ledsel = st.dataframe(
                    _disp_led[['Timestamp', 'Matchup', 'Pick', 'Price_Cents', 'Stake', 'Result', 'PnL']],
                    use_container_width=True, hide_index=True,
                    on_select="rerun", selection_mode="single-row", key="led0_table")
                _lrows = list(_ledsel.selection.rows) if _ledsel and _ledsel.selection else []
                if _lrows and _lrows[0] < len(_disp_led):
                    st.markdown(_bet_links_md(_disp_led.iloc[_lrows[0]]))
                _render_ledger_tools(_bl0, "led0", show_links=False)
                if st.button("🔄 Auto-settle + sync Kalshi fills", key="led0_sync"):
                    with st.spinner("Settling results + importing fills from Kalshi..."):
                        try:
                            _, _r1 = _bl0.auto_settle()
                            _, _r2 = _bl0.import_fills()
                            for _l in (_r1 + _r2):
                                st.caption(_l)
                            st.rerun()
                        except Exception as _e:
                            _diag("Ledger sync", _e); st.error(f"Sync failed: {_e}")

                # ── ➕ manually add a bet placed outside the app (forgot to log one?) ──
                _render_manual_add_bet(_bl0)
                # ── 🎟️ Betslip card export (here too — no need to fetch markets first) ──
                st.divider()
                st.markdown("**🎟️ Export Betslip Card** — a shareable image for Discord")
                _ledc = _led0.reset_index(drop=True)
                _u1, _u2 = st.columns([2, 1])
                _preset0 = _u1.selectbox("Which bets?",
                                         ["All", "Settled (W/L)", "Wins only", "Pending", "Today", "Yesterday", "Pick manually"],
                                         key="bs_preset_u")
                _unit0 = _u2.number_input("Unit size $ (0 = show $)", min_value=0.0, value=0.0, step=5.0,
                                          key="bs_unit_u", help="Show stakes as units instead of dollars.")
                _title0 = st.text_input("Card title", value="Tennis Betslip", key="bs_title_u")
                if _preset0 == "Pick manually":
                    # Newest bets first (Timestamp descending); keep each row's original
                    # index in the label so selection still maps to the right rows.
                    _ledc_disp = _ledc.sort_values('Timestamp', ascending=False, na_position='last')
                    _opts0 = [f"{i}: {str(r.get('Timestamp',''))[5:10]} {str(r.get('Pick',''))[:24]} "
                              f"({str(r.get('Result',''))})" for i, r in _ledc_disp.iterrows()]
                    _picked0 = st.multiselect("Select bets to include", _opts0, key="bs_multi_u")
                    _idx0 = [int(s.split(':', 1)[0]) for s in _picked0]
                    _sel0 = _ledc.loc[_ledc.index.isin(_idx0)]
                elif _preset0 == "Settled (W/L)":
                    _sel0 = _ledc[_ledc['Result'].isin(['WIN', 'LOSS'])]
                elif _preset0 == "Wins only":
                    _sel0 = _ledc[_ledc['Result'] == 'WIN']
                elif _preset0 == "Pending":
                    _sel0 = _ledc[_ledc['Result'] == 'PENDING']
                elif _preset0 == "Today":
                    _t0 = pd.Timestamp.now().strftime('%Y-%m-%d')
                    _sel0 = _ledc[_ledc['Timestamp'].astype(str).str.startswith(_t0)]
                elif _preset0 == "Yesterday":
                    _y0 = (pd.Timestamp.now() - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                    _sel0 = _ledc[_ledc['Timestamp'].astype(str).str.startswith(_y0)]
                else:
                    _sel0 = _ledc
                if st.button("🎟️ Generate Betslip", key="gen_betslip_u", use_container_width=True):
                    if _sel0.empty:
                        st.warning("No bets match that selection.")
                    else:
                        import io
                        from types import SimpleNamespace
                        import betslip_export as _bs0
                        _args0 = SimpleNamespace(title=_title0.strip() or "Tennis Betslip", unit=(_unit0 or None))
                        _buf0 = io.BytesIO()
                        _bs0.render(_sel0, _bs0.summarize(_sel0), _args0).save(_buf0, format="PNG")
                        st.session_state['_betslip_png_u'] = _buf0.getvalue()
                if st.session_state.get('_betslip_png_u'):
                    st.image(st.session_state['_betslip_png_u'], use_container_width=True)
                    st.download_button("⬇️ Download PNG", st.session_state['_betslip_png_u'],
                                       file_name="betslip.png", mime="image/png", key="dl_betslip_u")
                    st.caption("Right-click → Copy Image, or download and drag into Discord.")
                st.caption("Need the full row-by-row editor (hand-edit results/fills)? It's in the **Active Markets "
                           "Board** below after you fetch markets — same ledger, same data.")
        except Exception as _e:
            _diag("Unified ledger view", _e)

    st.markdown(f"Instantly sweep the Kalshi sportsbook for all active tennis markets. The Auto-Scanner will automatically filter them using your optimized Vegas bounds (**{MIN_VEGAS_PROB*100:.1f}% to {MAX_VEGAS_PROB*100:.1f}%**).")

    if st.button("🔄 Fetch Live Kalshi Markets", type="primary"):
        fetch_logs = []
        fetch_logs.append("📡 Initializing Kalshi API Client with robust error handling (TraderBot pattern)...")
        
        with st.spinner("Handshaking with Kalshi API and locating Tennis events..."):
            try:
                from kalshi_client import KalshiApiClient, KalshiRateLimitError, KalshiAuthenticationError
                
                client = KalshiApiClient(timeout=20, max_retries=3, min_odds_cents=10, max_odds_cents=90)
                fetch_logs.append("✅ Client initialized with 20s timeout, 3x exponential backoff retry strategy")
                
                events_response = client.get_tennis_events(max_pages=200, verbose=True)
                fetch_logs.extend(events_response.logs)
                
                if not events_response.success or not events_response.data:
                    st.error("❌ Failed to fetch events from Kalshi")
                    fetch_logs.append("❌ No events data returned")
                else:
                    events = events_response.data
                    fetch_logs.append(f"📊 Processing {len(events)} events...")
                    
                    markets_response = client.extract_tennis_markets(
                        events,
                        min_price_cents=10,
                        max_price_cents=90,
                        verbose=True
                    )
                    fetch_logs.extend(markets_response.logs)
                    
                    if not markets_response.success or not markets_response.data:
                        st.error("❌ Failed to extract markets from events")
                        fetch_logs.append("❌ No markets extracted")
                    else:
                        markets = markets_response.data
                        
                        seen_matchups = set()
                        fetched_markets = []
                        scan_bar = st.progress(0)

                        for i, market in enumerate(markets):
                            scan_bar.progress((i + 1) / len(markets))

                            p1_name = apply_alias(market.player1.name)
                            p2_name = apply_alias(market.player2.name)
                            yes_cents = market.yes_price_cents
                            no_cents = market.no_price_cents

                            dedup_key = tuple(sorted([p1_name.lower(), p2_name.lower()]))
                            if dedup_key in seen_matchups: continue
                            seen_matchups.add(dedup_key)

                            if yes_cents <= 0 or no_cents <= 0: continue

                            american_p1 = cents_to_american_str(yes_cents)
                            american_p2 = cents_to_american_str(no_cents)

                            p1_prob, p2_prob = get_true_implied_probabilities(
                                int(american_p1.replace('+','')), int(american_p2.replace('+',''))
                            )
                            
                            # --- STRICT BOARD FILTER ---
                            if not ((MIN_VEGAS_PROB <= p1_prob <= MAX_VEGAS_PROB) or (MIN_VEGAS_PROB <= p2_prob <= MAX_VEGAS_PROB)):
                                continue

                            match_time_raw = market.start_time
                            if match_time_raw:
                                try:
                                    try:
                                        import zoneinfo
                                        et_tz = zoneinfo.ZoneInfo("America/New_York")
                                    except ImportError:
                                        from datetime import timezone, timedelta
                                        et_tz = timezone(timedelta(hours=-4))
                                        
                                    match_time_et = match_time_raw.astimezone(et_tz)
                                    time_str = match_time_et.strftime("%b %d, %I:%M %p ET")
                                    match_time_str = re.sub(r' 0(\d:)', r' \1', time_str)
                                except Exception: 
                                    match_time_str = match_time_raw.strftime("%b %d %H:%MZ")
                            else: match_time_str = "TBD"

                            status = st.session_state['match_status'].get(market.ticker, "Pending ⏳")

                            fetched_markets.append({
                                'Status': status,
                                'Matchup': f"{p1_name} vs {p2_name}",
                                'Event': market.event_title,
                                'Starts': match_time_str,
                                'P1 Odds (American)': american_p1,
                                'P2 Odds (American)': american_p2,
                                'P1 Odds (Cents)': f"{yes_cents:.2f}¢",
                                'P2 Odds (Cents)': f"{no_cents:.2f}¢",
                                'P1 Implied %': f"{p1_prob:.1%}",
                                'P2 Implied %': f"{p2_prob:.1%}",
                                'Liquidity': "✅" if market.is_liquid(10, 90) else "⚠️",
                                'P1_Name': p1_name,
                                'P2_Name': p2_name,
                                'Ticker': market.ticker,
                                'Kalshi_URL': kalshi_market_url(market.ticker),
                                '_sort_time': match_time_raw,
                                # Raw exchange prices (no UI fee) for money math
                                'P1_Ask_Cents': market.yes_ask_cents,
                                'P1_Bid_Cents': market.yes_bid_cents,
                                'P2_Ask_Cents': market.no_ask_cents,
                                'P2_Bid_Cents': market.no_bid_cents,
                            })
                        
                        scan_bar.empty()
                        
                        from datetime import timezone as _tz
                        _far_future = __import__('datetime').datetime(9999, 12, 31, tzinfo=_tz.utc)
                        
                        fetched_markets.sort(key=lambda m: (
                            abs(50 - float(str(m['P1 Odds (Cents)']).replace('¢', ''))), 
                            m['_sort_time'] if m['_sort_time'] else _far_future
                        ))
                        
                        st.session_state['kalshi_markets'] = fetched_markets
                        if fetched_markets:
                            st.success(f"✅ Successfully loaded {len(fetched_markets)} live tennis markets with proper error handling!")
                        else:
                            st.warning("⚠️ Kalshi API returned data, but no markets matched your odds filter.")
                        
                        fetch_logs.append(f"📈 Final result: {len(fetched_markets)} tradable markets")
                    
            except KalshiRateLimitError as e:
                fetch_logs.append(f"❌ RATE LIMIT ERROR: {str(e)} - Kalshi API is rate-limiting requests")
                st.error("Rate limit exceeded. Please wait a moment and try again.")
            except KalshiAuthenticationError as e:
                fetch_logs.append(f"❌ AUTH ERROR: {str(e)}")
                st.error("Authentication failed with Kalshi API. Check your connection.")
            except Exception as e:
                fetch_logs.append(f"❌ CRITICAL ERROR: {str(e)}")
                st.error(f"Error fetching markets: {e}")
                
        with st.expander("🪲 Fetch Debug Logs", expanded=False):
            for log in fetch_logs:
                st.text(log)

    if st.session_state['kalshi_markets']:
        st.divider()
        st.subheader("📋 Active Kalshi Markets Board")
        
        status_filter = st.radio("Filter Markets by Status", ["All", "Pending ⏳", "Betted 💰", "Passed 🛑"], horizontal=True)
        
        df_board = pd.DataFrame(st.session_state['kalshi_markets'])
        
        if status_filter != "All":
            df_board = df_board[df_board['Status'] == status_filter]
            
        st.dataframe(df_board[['Status', 'Starts', 'Matchup', 'P1 Odds (American)', 'P2 Odds (American)', 'P1 Odds (Cents)', 'P2 Odds (Cents)']], use_container_width=True)
        
        # ==========================================
        # 📒 BET LEDGER (realized P/L + CLV tracking)
        # ==========================================
        st.divider()
        with st.expander("📒 Bet Ledger — realized P/L & Closing Line Value", expanded=False):
            render_bet_ledger_panel("t3")

        # ==========================================
        # TAB 3: BULK AUTO-SCANNER
        # ==========================================
        st.divider()
        st.subheader("🚀 Bulk Auto-Scanner")
        st.markdown(f"Instantly scan all markets currently on the board and filter only the matches that fit the **Optimized Parameters**. You can then tweak the odds and H2H manually to update the edge in real-time.")
        
        if st.button("🤖 Run Auto-Scan", type="primary", use_container_width=True):
            markets_to_scan = st.session_state.get('kalshi_markets', [])
            if not markets_to_scan:
                st.warning("No markets to scan! Please fetch Kalshi markets first.")
            else:
                st.session_state['auto_scan_run'] = True
                rank_dict = get_live_atp_rankings()

                # One sharp-odds snapshot covers the whole scan (a few API credits total);
                # per-market lookups below hit the module cache, never the network.
                try:
                    import pinnacle_odds, live_odds
                    _n_pin = len(pinnacle_odds.fetch_sharp_events(force=True))     # no quota, covers ITF
                    _n_odds = len(live_odds.fetch_sharp_events(force=True)) if live_odds.is_enabled() else 0
                    _quota = (f" · Odds API quota: {live_odds.quota['remaining']}"
                              if live_odds.is_enabled() and live_odds.quota.get('remaining') else "")
                    st.caption(f"📡 Sharp lines loaded — Pinnacle {_n_pin}"
                               + (f" + Odds API {_n_odds}" if _n_odds else "")
                               + f" live matches; scanner blends against them where matched.{_quota}")
                    if _n_pin == 0:
                        st.caption(f"   ⚠️ Pinnacle returned 0 (error: {pinnacle_odds.last_error['msg']}).")
                except Exception as _se:
                    st.caption(f"📡 Sharp feed unavailable this scan ({_se}) — using Kalshi prices.")

                scan_bar = st.progress(0)
                status_text = st.empty()
                
                st.session_state['auto_scan_edges'] = []
                temp_edges = []
                total_m = len(markets_to_scan)
                
                def process_single_market(args):
                    import concurrent.futures
                    idx, market = args
                    try:
                        time.sleep(random.uniform(0.2, 0.8)) 
                        
                        p1_name = market['P1_Name']
                        p2_name = market['P2_Name']
                        
                        try:
                            odds_1 = int(str(market['P1 Odds (American)']).replace('+', ''))
                            odds_2 = int(str(market['P2 Odds (American)']).replace('+', ''))
                        except:
                            odds_1, odds_2 = -110, -110
                            
                        p1_slug = generate_tt_slug(p1_name)
                        p2_slug = generate_tt_slug(p2_name)
                        
                        tt_url_1 = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
                        tt_url_2 = f"https://tennistonic.com/head-to-head-compare/{p2_slug}-Vs-{p1_slug}/"
                        
                        recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_1)
                        active_url = tt_url_1
                        
                        if recent_df.empty and ytd_df.empty:
                            time.sleep(random.uniform(0.5, 1.0))
                            recent_df, ytd_df, scraped_p1, scraped_p2, p1_url, p2_url = scrape_h2h_data(tt_url_2)
                            active_url = tt_url_2
                            
                        if not (recent_df.empty and ytd_df.empty):
                            meta = scrape_metadata(active_url)
                            predicted_surface = meta.get('surface')
                            if not predicted_surface or predicted_surface not in ["Hard", "Clay", "Grass", "Indoor Hard"]:
                                surface_guess = map_tournament_surface(meta.get('tourney_name', ''))
                                predicted_surface = surface_guess if surface_guess in ["Hard", "Clay", "Grass", "Indoor Hard"] else "All Surfaces"
                            
                            stats_df = engineer_features(recent_df, ytd_df, scraped_p1, scraped_p2, rank_dict, predicted_surface)
                            if len(stats_df) >= 2:
                                player_a, player_b = stats_df.iloc[0], stats_df.iloc[1]
                                
                                phys_a = get_physical_traits(player_a['Player'], player_db)
                                phys_b = get_physical_traits(player_b['Player'], player_db)
                                
                                p1_name_clean = p1_name.lower().strip()
                                player_a_clean = player_a['Player'].lower().strip()
                                
                                sim_a = difflib.SequenceMatcher(None, p1_name_clean, player_a_clean).ratio()
                                sim_b = difflib.SequenceMatcher(None, p1_name_clean, player_b['Player'].lower().strip()).ratio()
                                kalshi_p1_is_player_a = sim_a > sim_b
                                
                                url_a = p1_url if kalshi_p1_is_player_a else p2_url
                                url_b = p2_url if kalshi_p1_is_player_a else p1_url
                                
                                ticker_str = market['Ticker'].upper()
                                if "WTA" in ticker_str or "ITFW" in ticker_str:
                                    tour_detected = "WTA"
                                else:
                                    tour_detected = "ATP"

                                adv_a = get_local_advanced_stats(player_a['Player'], predicted_surface, recent_df=recent_df, player_url=url_a, tour=tour_detected)
                                adv_b = get_local_advanced_stats(player_b['Player'], predicted_surface, recent_df=recent_df, player_url=url_b, tour=tour_detected)
                                
                                if kalshi_p1_is_player_a:
                                    mapped_h2h_a, mapped_h2h_b = meta.get('h2h_1', 0), meta.get('h2h_2', 0)
                                    mapped_odds_a, mapped_odds_b = odds_1, odds_2
                                else: 
                                    mapped_h2h_a, mapped_h2h_b = meta.get('h2h_2', 0), meta.get('h2h_1', 0)
                                    mapped_odds_a, mapped_odds_b = odds_2, odds_1
                                    
                                p1_rank = get_player_rank(player_a['Player'], rank_dict, default=DEFAULT_RANK)
                                p2_rank = get_player_rank(player_b['Player'], rank_dict, default=DEFAULT_RANK)
                                
                                true_prob_a, true_prob_b = get_true_implied_probabilities(mapped_odds_a, mapped_odds_b)

                                # Blend against the sharp line when matched — Pinnacle first
                                # (no quota), Odds API fallback; cached snapshot, no network.
                                scan_blend_prob_a, scan_sharp_book = true_prob_a, None
                                try:
                                    _sp, _bk = get_sharp_prob(player_a['Player'], player_b['Player'])
                                    if _sp is not None:
                                        scan_blend_prob_a, scan_sharp_book = _sp, _bk
                                except Exception:
                                    pass

                                ml_results = calculate_ml_probabilities(
                                    stats_df, mapped_h2h_a, mapped_h2h_b, p1_rank, p2_rank,
                                    phys_a, phys_b, adv_a, adv_b, vegas_prob_a=scan_blend_prob_a,
                                    recent_df=recent_df, ytd_df=ytd_df, target_surface=predicted_surface, rank_dict=rank_dict,
                                    tournament_name=meta.get('tourney_name', ''),
                                    tour=tour_detected
                                )
                                prob_a, prob_b = ml_results['ml_prediction']
                                
                                if strict_data_mode:
                                    if p1_rank == DEFAULT_RANK or p2_rank == DEFAULT_RANK: return None
                                    src_a_elo = ml_results.get('elo_source_a', 'Calc')
                                    src_b_elo = ml_results.get('elo_source_b', 'Calc')
                                    if src_a_elo != 'TA' or src_b_elo != 'TA': return None
                                    adv_src_a = adv_a.get('_source', '')
                                    adv_src_b = adv_b.get('_source', '')
                                    if 'COMPUTED' in adv_src_a or 'HARDCODED' in adv_src_a: return None
                                    if 'COMPUTED' in adv_src_b or 'HARDCODED' in adv_src_b: return None
                                
                                wl_a, wl_b = "N/A", "N/A"
                                if not ytd_df.empty and 'Sum.' in ytd_df.columns:
                                    for _, r in ytd_df.iterrows():
                                        if player_a['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_a = str(r.get('Sum.', 'N/A'))
                                        elif player_b['Player'].split()[-1].lower() in str(r.get('Player', '')).lower(): wl_b = str(r.get('Sum.', 'N/A'))
                                
                                if wl_a == "N/A" and pd.notna(stats_df.iloc[0]['YTD_Wins']): wl_a = f"{int(stats_df.iloc[0]['YTD_Wins'])}-{int(stats_df.iloc[0]['YTD_Losses'])}"
                                if wl_b == "N/A" and pd.notna(stats_df.iloc[1]['YTD_Wins']): wl_b = f"{int(stats_df.iloc[1]['YTD_Wins'])}-{int(stats_df.iloc[1]['YTD_Losses'])}"
                                
                                implied_a = true_prob_a
                                implied_b = true_prob_b

                                # NET edge against each side's actual raw Kalshi ask
                                ask_a_c = market.get('P1_Ask_Cents') if kalshi_p1_is_player_a else market.get('P2_Ask_Cents')
                                ask_b_c = market.get('P2_Ask_Cents') if kalshi_p1_is_player_a else market.get('P1_Ask_Cents')
                                g_a = app_gates(prob_a, implied_a, ask_price=(ask_a_c / 100.0) if ask_a_c else None)
                                g_b = app_gates(prob_b, implied_b, ask_price=(ask_b_c / 100.0) if ask_b_c else None)
                                edge_a, edge_b = g_a['edge'], g_b['edge']
                                is_opt_a, is_opt_b = g_a['ok'], g_b['ok']
                                
                                if is_opt_a or (prob_a >= prob_b and not is_opt_b):
                                    fav, dog, fav_p, dog_p, fav_o, dog_o = player_a, player_b, prob_a, prob_b, mapped_odds_a, mapped_odds_b
                                    implied_fav = implied_a * 100.0
                                    implied_dog = implied_b * 100.0
                                else:
                                    fav, dog, fav_p, dog_p, fav_o, dog_o = player_b, player_a, prob_b, prob_a, mapped_odds_b, mapped_odds_a
                                    implied_fav = implied_b * 100.0
                                    implied_dog = implied_a * 100.0
                                    
                                if is_opt_a or is_opt_b:
                                    trigger_prob = prob_a if is_opt_a else prob_b
                                    trigger_edge = edge_a if is_opt_a else edge_b
                                    return {
                                        'Is_ITF': 'ITF' in ticker_str,
                                        'Market': f"{p1_name} vs {p2_name}",
                                        'Starts': market.get('Starts', 'TBD'),
                                        '_sort_time': market.get('_sort_time', None),
                                        'Trigger_Edge': trigger_edge,
                                        'AI_Pick': (player_a if is_opt_a else player_b)['Player'],
                                        'Pick_Market_Prob': implied_a if is_opt_a else implied_b,
                                        'Sharp_Book': scan_sharp_book,
                                        # Sharp-vs-Kalshi divergence from the PICK's perspective:
                                        # positive = sharps rate the pick higher than Kalshi prices it
                                        'Pick_Sharp_Divergence': ((scan_blend_prob_a - true_prob_a) * (1 if is_opt_a else -1)) if scan_sharp_book else None,
                                        'Pick_Sharp_Prob': (scan_blend_prob_a if is_opt_a else 1.0 - scan_blend_prob_a) if scan_sharp_book else None,
                                        # Raw exchange prices for the PICK's side (no UI fee) — money math only
                                        'Pick_Ask_Cents': market.get('P1_Ask_Cents') if (is_opt_a == kalshi_p1_is_player_a) else market.get('P2_Ask_Cents'),
                                        'Pick_Bid_Cents': market.get('P1_Bid_Cents') if (is_opt_a == kalshi_p1_is_player_a) else market.get('P2_Bid_Cents'),
                                        # Sharp prob minus your all-in entry cost: the model-free edge.
                                        # Negative = even the sharps' number doesn't cover Kalshi's price+fees.
                                        'Pick_Net_Divergence': (
                                            (scan_blend_prob_a if is_opt_a else 1.0 - scan_blend_prob_a)
                                            - strat.effective_cost(
                                                (market.get('P1_Ask_Cents') if (is_opt_a == kalshi_p1_is_player_a) else market.get('P2_Ask_Cents')) / 100.0,
                                                STRAT_CFG['fee_rate'], STRAT_CFG.get('slippage_cents', 0),
                                                STRAT_CFG.get('entry_mode', 'taker'))
                                        ) if (scan_sharp_book and (market.get('P1_Ask_Cents') if (is_opt_a == kalshi_p1_is_player_a) else market.get('P2_Ask_Cents'))) else None,
                                        'Surface': predicted_surface,
                                        'Tournament': meta.get('tourney_name', ''),
                                        'URL': market['Kalshi_URL'],
                                        'Ticker': market['Ticker'],
                                        'tt_h2h_url': active_url,
                                        'p1_name': p1_name,
                                        'p2_name': p2_name,
                                        'stats_df': stats_df,
                                        'phys_a': phys_a,
                                        'phys_b': phys_b,
                                        'adv_a': adv_a,
                                        'adv_b': adv_b,
                                        'recent_df': recent_df,
                                        'ytd_df': ytd_df,
                                        'rank_dict': rank_dict,
                                        'rank_a': p1_rank,
                                        'rank_b': p2_rank,
                                        'kalshi_p1_is_player_a': kalshi_p1_is_player_a,
                                        'wl_a': wl_a,
                                        'wl_b': wl_b,
                                        'default_odds_1': odds_1,
                                        'default_odds_2': odds_2,
                                        'default_h2h_1': meta.get('h2h_1', 0) if kalshi_p1_is_player_a else meta.get('h2h_2', 0),
                                        'default_h2h_2': meta.get('h2h_2', 0) if kalshi_p1_is_player_a else meta.get('h2h_1', 0),
                                        'AI_Prob_Original': trigger_prob,
                                        'importances': ml_results.get('importances', {}),
                                        'hot_elo_a': ml_results.get('hot_elo_a', DEFAULT_ELO),
                                        'hot_elo_b': ml_results.get('hot_elo_b', DEFAULT_ELO),
                                        'surf_elo_a': ml_results.get('surf_elo_a', DEFAULT_ELO),
                                        'surf_elo_b': ml_results.get('surf_elo_b', DEFAULT_ELO),
                                        'overall_elo_a': ml_results.get('overall_elo_a', DEFAULT_ELO),
                                        'overall_elo_b': ml_results.get('overall_elo_b', DEFAULT_ELO),
                                        'src_a': ml_results.get('elo_source_a', 'Calc'),
                                        'src_b': ml_results.get('elo_source_b', 'Calc'),
                                        'fatigue_a': ml_results.get('fatigue_a', 0),
                                        'fatigue_b': ml_results.get('fatigue_b', 0),
                                        'age_a': ml_results.get('age_a', DEFAULT_AGE),
                                        'age_b': ml_results.get('age_b', DEFAULT_AGE),
                                        'clutch_a': ml_results.get('clutch_a', 0),
                                        'clutch_b': ml_results.get('clutch_b', 0),
                                        'matches_l21_a': ml_results.get('matches_l21_a', 0),
                                        'matches_l21_b': ml_results.get('matches_l21_b', 0),
                                        'streak_a': ml_results.get('streak_a', 0),
                                        'streak_b': ml_results.get('streak_b', 0),
                                        'deciding_pct_a': ml_results.get('deciding_pct_a', 0.5),
                                        'deciding_pct_b': ml_results.get('deciding_pct_b', 0.5),
                                        'is_altitude': ml_results.get('is_altitude', False),
                                    }
                    except Exception as e:
                        pass
                    return None

                completed = 0
                import concurrent.futures
                # LOWERED TO 1 WORKER to prevent Cloudflare from detecting a bot swarm
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    market_args = [(idx, market) for idx, market in enumerate(markets_to_scan)]
                    futures = {executor.submit(process_single_market, args): args for args in market_args}
                    
                    for future in concurrent.futures.as_completed(futures):
                        res = future.result()
                        if res:
                            temp_edges.append(res)
                        completed += 1
                        scan_bar.progress(completed / total_m)
                        status_text.text(f"Scanning {completed}/{total_m} matches... (Sequential stealth mode)")
                        
                scan_bar.empty()
                status_text.empty()
                st.session_state['auto_scan_edges'] = temp_edges
                
        if st.session_state.get('auto_scan_run') and st.session_state['auto_scan_edges']:
            st.success(f"🎉 Auto-Scan Complete! Found {len(st.session_state['auto_scan_edges'])} matches matching your Optimized Parameters.")
            
            sort_col1, sort_col2 = st.columns([1, 2])
            with sort_col1:
                sort_pref = st.selectbox(
                    "↕️ Sort Matches By:",
                    ["Sharp Divergence (best first)", "Highest Edge", "Highest AI Probability", "Earliest Start Time"]
                )

            if sort_pref == "Highest AI Probability":
                sorted_edges = sorted(st.session_state['auto_scan_edges'], key=lambda x: x['AI_Prob_Original'], reverse=True)
            elif sort_pref == "Sharp Divergence (best first)":
                # Matches without a sharp price sort last
                sorted_edges = sorted(st.session_state['auto_scan_edges'],
                                      key=lambda x: x.get('Pick_Sharp_Divergence') if x.get('Pick_Sharp_Divergence') is not None else -1.0,
                                      reverse=True)
            elif sort_pref == "Highest Edge":
                sorted_edges = sorted(st.session_state['auto_scan_edges'], key=lambda x: x.get('Trigger_Edge', 0), reverse=True)
            else:
                import datetime
                _far_future = datetime.datetime(9999, 12, 31, tzinfo=datetime.timezone.utc)
                sorted_edges = sorted(st.session_state['auto_scan_edges'], key=lambda x: x['_sort_time'] if x.get('_sort_time') else _far_future)
            
            summary_rows = []

            for idx, edge in enumerate(sorted_edges):
                with st.container(border=True):
                    
                    st.markdown(f"### 🎯 {edge.get('Starts', 'TBD')} · {edge['Market']}")
                    p1_last = edge['p1_name'].replace('-', ' ').split()[-1]
                    p2_last = edge['p2_name'].replace('-', ' ').split()[-1]
                    sofa_url = sofascore_url(p1_last, p2_last)
                    
                    surf_str = edge['Surface'] + (" 🏔️ (High Altitude)" if edge.get('is_altitude') else "")
                    st.caption(f"Auto-Surface: **{surf_str}** | [🔗 Open Kalshi Market]({edge['URL']}) | [🎾 TennisTonic H2H]({edge['tt_h2h_url']}) | [📈 SofaScore]({sofa_url})")
                    if edge.get('Pick_Sharp_Divergence') is not None:
                        _dvg = edge['Pick_Sharp_Divergence'] * 100
                        _dvg_icon = "🟢" if _dvg > 0.5 else ("🔴" if _dvg < -0.5 else "⚪")
                        st.caption(f"{_dvg_icon} Sharp line ({edge.get('Sharp_Book')}): rates **{edge.get('AI_Pick','pick')}** "
                                   f"{_dvg:+.1f}% vs Kalshi's price — {'Kalshi is underpricing your pick' if _dvg > 0.5 else ('sharps disagree with this pick — caution' if _dvg < -0.5 else 'priced in line with sharps')}")
                        if edge.get('Pick_Sharp_Prob') is not None:
                            _spp = edge['Pick_Sharp_Prob'] * 100
                            st.caption(f"📊 Pinnacle line on **{edge.get('AI_Pick','pick')}**: "
                                       f"**{prob_to_american_str(_spp)}** · **{_spp:.0f}¢** · **{_spp:.1f}%** implied (vig-free)")

                    # ── ITF guard: models are trained with ITF excluded — OOD predictions ──
                    if edge.get('Is_ITF') and not STRAT_CFG.get('allow_itf', False):
                        _nd_ok = (edge.get('Pick_Net_Divergence') or -1) > 0
                        if _nd_ok:
                            st.warning("🧪 **ITF market** — the model is NOT trained on ITF matches, so its edge is "
                                       "out-of-distribution noise. The positive sharp divergence below stands on its "
                                       "own (sharps do price ITF); bet only on that signal, sized down.")
                        else:
                            st.error("🧪 **ITF market** — model untrained on ITF AND no positive sharp divergence. "
                                     "Nothing real to bet on here; skip.")

                    # ── Model-free sanity check: does the SHARP price beat your all-in cost? ──
                    # Computed against your ACTUAL entry cost for the current mode: a maker
                    # rests below the ask (no fee), so use the realistic maker limit, not the
                    # full ask — otherwise maker bets get flagged 🚫 on taker-level costs.
                    _spp = edge.get('Pick_Sharp_Prob')
                    _ndiv_ask = edge.get('Pick_Ask_Cents')
                    _ndiv_bid = edge.get('Pick_Bid_Cents') or 0
                    if _spp is not None and _ndiv_ask and _ndiv_ask > 1:
                        if STRAT_CFG.get('entry_mode', 'taker') == 'maker':
                            # rest just above the bid, but at most 3¢ below the ask (you won't
                            # fill a limit far below the ask in a thin market)
                            _mk_c = max(_ndiv_bid + 1, _ndiv_ask - 3)
                            _mk_c = max(1, min(_mk_c, _ndiv_ask - 1))
                            _cost_frac = _mk_c / 100.0
                            _cost_lbl = f"maker @ {_mk_c:.0f}¢"
                        else:
                            _cost_frac = strat.effective_cost(_ndiv_ask / 100.0, STRAT_CFG['fee_rate'],
                                                              STRAT_CFG.get('slippage_cents', 0), 'taker')
                            _cost_lbl = f"taker @ {_ndiv_ask:.0f}¢ + fee"
                        _nd_c = (_spp - _cost_frac) * 100
                        _min_div_c = STRAT_CFG.get('min_sharp_divergence_cents', 0)
                        if _nd_c < _min_div_c:
                            st.error(f"🚫 **Net divergence ({_cost_lbl}): {_nd_c:+.1f}¢** — even the sharps' "
                                     f"probability doesn't cover your entry cost on this pick. No real edge; do not bet it.")
                        else:
                            st.caption(f"💠 Net divergence ({_cost_lbl}): **{_nd_c:+.1f}¢** — the sharps' price beats "
                                       f"your entry cost by this much (model-free edge). Fill risk: as a maker you must "
                                       f"actually get filled at {_mk_c:.0f}¢." if STRAT_CFG.get('entry_mode')=='maker'
                                       else f"💠 Net divergence ({_cost_lbl}): **{_nd_c:+.1f}¢** (model-free edge).")

                    # ── Execution plan: maker limit vs taker ask, both NET of costs ──
                    _ask_c = edge.get('Pick_Ask_Cents')
                    _bid_c = edge.get('Pick_Bid_Cents') or 0
                    _p_pick = edge.get('AI_Prob_Original', 0.0) / 100.0
                    if _ask_c and _ask_c > 1:
                        _net_taker = strat.net_edge(_p_pick, _ask_c / 100.0, dict(STRAT_CFG, entry_mode='taker'))
                        _limit_c = max(min(_ask_c - 1, _bid_c + 1), 1)
                        edge['Maker_Limit_Cents'] = _limit_c
                        _net_maker = _p_pick - _limit_c / 100.0  # resting limit: no fee, no slippage
                        _save_c = (_ask_c + strat.kalshi_fee(_ask_c / 100.0, STRAT_CFG['fee_rate']) * 100
                                   + STRAT_CFG.get('slippage_cents', 0)) - _limit_c
                        if STRAT_CFG.get('entry_mode', 'taker') == 'maker':
                            st.caption(f"🧾 **Maker plan:** rest a limit at **{_limit_c:.0f}¢** (book: {_bid_c:.0f}¢ bid / {_ask_c:.0f}¢ ask) "
                                       f"→ net edge **{_net_maker*100:+.1f}%** vs {_net_taker*100:+.1f}% as taker "
                                       f"(saves ~{_save_c:.1f}¢/share ≈ {_save_c/_limit_c*100:.1f}% of stake). "
                                       f"Confirm the fill in the Ledger after the match goes live.")
                        else:
                            st.caption(f"🧾 **Taker plan:** pay the {_ask_c:.0f}¢ ask → net edge **{_net_taker*100:+.1f}%** after fees+slippage. "
                                       f"A resting limit at {_limit_c:.0f}¢ would net {_net_maker*100:+.1f}% "
                                       f"(saves ~{_save_c:.1f}¢/share) — set entry_mode to 'maker' to default to that.")

                    market_ticker = edge['Ticker']
                    current_status = st.session_state['match_status'].get(market_ticker, "Pending ⏳")
                    
                    if "Betted" in current_status: st.success(f"**Status:** {current_status}")
                    elif "Passed" in current_status: st.error(f"**Status:** {current_status}")
                    else: st.info(f"**Status:** {current_status}")

                    c1, c2, c3 = st.columns(3)
                    if c1.button("💰 Betted", key=f"as_bet_{market_ticker}", use_container_width=True):
                        save_status(market_ticker, "Betted 💰")
                        for m in st.session_state['kalshi_markets']:
                            if m['Ticker'] == market_ticker: m['Status'] = "Betted 💰"
                        try:
                            import bet_ledger
                            _mkt_p = edge.get('Pick_Market_Prob')
                            _stake = base_unit_size if base_unit_size else round(current_bankroll * 0.015, 2)
                            # Ledger price must be the raw exchange ask — never the
                            # de-vigged prob (that corrupted CLV/PnL historically).
                            _ask_c = edge.get('Pick_Ask_Cents') or (_mkt_p * 100 if _mkt_p else 50.0)
                            _entry_mode = STRAT_CFG.get('entry_mode', 'taker')
                            _net_edge = None
                            if _mkt_p:
                                _net_edge = strat.net_edge(
                                    edge.get('AI_Prob_Original', 0.0) / 100.0, _ask_c / 100.0, STRAT_CFG)
                            bet_ledger.log_bet(
                                ticker=market_ticker, matchup=edge['Market'],
                                pick=edge.get('AI_Pick', ''),
                                model_prob_pct=edge.get('AI_Prob_Original', 0.0),
                                market_prob=_mkt_p if _mkt_p else 0.5,
                                price_cents=_ask_c,
                                stake=_stake,
                                sharp_prob=edge.get('Pick_Sharp_Prob'),
                                entry_mode=_entry_mode,
                                limit_price_cents=edge.get('Maker_Limit_Cents') if _entry_mode == 'maker' else None,
                                net_edge=_net_edge,
                            )
                            st.toast(f"📒 Logged to bet ledger (${_stake:.2f} @ {_ask_c:.0f}¢ ask, {_entry_mode})")
                        except Exception as _le:
                            st.warning(f"Ledger logging failed: {_le}")
                        st.rerun()
                    if c2.button("🛑 Passed", key=f"as_pass_{market_ticker}", use_container_width=True):
                        save_status(market_ticker, "Passed 🛑")
                        for m in st.session_state['kalshi_markets']:
                            if m['Ticker'] == market_ticker: m['Status'] = "Passed 🛑"
                        st.rerun()
                    if c3.button("⏳ Reset", key=f"as_reset_{market_ticker}", use_container_width=True):
                        save_status(market_ticker, "Pending ⏳")
                        for m in st.session_state['kalshi_markets']:
                            if m['Ticker'] == market_ticker: m['Status'] = "Pending ⏳"
                        st.rerun()
                    st.divider()
                    
                    col_in1, col_in2, col_in3, col_in4 = st.columns(4)
                    with col_in1: new_h2h_1 = st.number_input(f"{edge['p1_name']} H2H", min_value=0, value=edge['default_h2h_1'], key=f"as_h2h1_{market_ticker}")
                    with col_in2: new_h2h_2 = st.number_input(f"{edge['p2_name']} H2H", min_value=0, value=edge['default_h2h_2'], key=f"as_h2h2_{market_ticker}")
                    with col_in3: new_odds_1 = st.number_input(f"{edge['p1_name']} Odds", value=edge['default_odds_1'], step=10, key=f"as_odds1_{market_ticker}")
                    with col_in4: new_odds_2 = st.number_input(f"{edge['p2_name']} Odds", value=edge['default_odds_2'], step=10, key=f"as_odds2_{market_ticker}")
                        
                    if edge['kalshi_p1_is_player_a']:
                        mapped_h2h_a, mapped_h2h_b = new_h2h_1, new_h2h_2
                        mapped_odds_a, mapped_odds_b = new_odds_1, new_odds_2
                    else:
                        mapped_h2h_a, mapped_h2h_b = new_h2h_2, new_h2h_1
                        mapped_odds_a, mapped_odds_b = new_odds_2, new_odds_1

                    true_prob_a, true_prob_b = get_true_implied_probabilities(mapped_odds_a, mapped_odds_b)
                    
                    ticker_str = edge.get('Ticker', '').upper()
                    if "WTA" in ticker_str or "ITFW" in ticker_str:
                        tour_detected = "WTA"
                    else:
                        tour_detected = "ATP"

                    ml_results = calculate_ml_probabilities(
                        edge['stats_df'], mapped_h2h_a, mapped_h2h_b, 
                        edge['rank_a'], edge['rank_b'], 
                        edge['phys_a'], edge['phys_b'], 
                        edge['adv_a'], edge['adv_b'], vegas_prob_a=true_prob_a, 
                        recent_df=edge['recent_df'], ytd_df=edge['ytd_df'], 
                        target_surface=edge['Surface'], rank_dict=edge['rank_dict'],
                        tournament_name=edge.get('Tournament', ''),
                        tour=tour_detected
                    )
                    prob_a, prob_b = ml_results['ml_prediction']
                    
                    player_a, player_b = edge['stats_df'].iloc[0], edge['stats_df'].iloc[1]
                    
                    implied_a = true_prob_a
                    implied_b = true_prob_b
                    
                    # NET edges (after execution costs) via the shared gate helper
                    g_a = app_gates(prob_a, implied_a, odds=mapped_odds_a)
                    g_b = app_gates(prob_b, implied_b, odds=mapped_odds_b)
                    edge_a, edge_b = g_a['edge'], g_b['edge']

                    # Generate Data for Summary Table
                    is_opt_fav = g_a['ok']
                    is_opt_dog = g_b['ok']
                
                    if is_opt_fav or (prob_a >= prob_b and not is_opt_dog):
                        fav, dog, fav_p, dog_p, fav_o, dog_o = player_a, player_b, prob_a, prob_b, mapped_odds_a, mapped_odds_b
                        implied_fav = implied_a * 100.0
                        implied_dog = implied_b * 100.0
                        edge_fav = edge_a
                        edge_dog = edge_b
                    else:
                        fav, dog, fav_p, dog_p, fav_o, dog_o = player_b, player_a, prob_b, prob_a, mapped_odds_b, mapped_odds_a
                        implied_fav = implied_b * 100.0
                        implied_dog = implied_a * 100.0
                        edge_fav = edge_b
                        edge_dog = edge_a
                        
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.markdown(f"## 👑 Pick: {fav['Player']}")
                        st.code(f"{fav['Player']} vs {dog['Player']}", language="text")
                        st.markdown(f"**AI True Prob:** {round(fav_p, 1)}% | **True Implied (Vig-Free):** {round(implied_fav, 1)}%")
                        st.code(f"{round(fav_p, 1)}%", language="text")

                        hist_odds_df = load_historical_odds_db()
                        actual_wr_fav, sample_fav = get_historical_odds_performance(fav['Player'], implied_fav / 100.0, hist_odds_df)
                        if actual_wr_fav is not None:
                            diff = actual_wr_fav - implied_fav
                            color = "#00FF00" if diff > 0 else "#FF0000"
                            st.markdown(f"""
                            <div style='background-color: #1E1E1E; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color};'>
                                <span style='color: #AAAAAA; font-size: 0.9em;'>When vig-free implied odds are {round(implied_fav)}%, the expected chance of winning is {round(implied_fav)}%. <br>
                                But <b>{fav['Player']}</b> actually wins <span style='color: {color}; font-weight: bold;'>{round(actual_wr_fav)}%</span> of the time at these odds.</span><br>
                                <span style='color: #666666; font-size: 0.75em;'>(Based on {sample_fav} historical matches)</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        is_opt_edge_fav_check = app_gates(fav_p, implied_fav / 100.0, odds=fav_o)['ok']

                        if is_opt_edge_fav_check:
                            st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                            k_pct, k_amt, rec_str = calculate_recommended_bet(fav_p, fav_o, implied_fav / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                            st.success(f"**RECOMMENDED BET:** {rec_str}")
                        elif edge_fav > 0:
                            st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_fav*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS")
                        else:
                            st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_fav*100, 1)}%</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS (-EV)")

                    with res_col2:
                        st.markdown(f"## 🎯 Fade: {dog['Player']}")
                        st.markdown(f"**AI True Prob:** {round(dog_p, 1)}% | **True Implied (Vig-Free):** {round(implied_dog, 1)}%")
                        st.code(f"{round(dog_p, 1)}%", language="text")

                        actual_wr_dog, sample_dog = get_historical_odds_performance(dog['Player'], implied_dog / 100.0, hist_odds_df)
                        if actual_wr_dog is not None:
                            diff = actual_wr_dog - implied_dog
                            color = "#00FF00" if diff > 0 else "#FF0000"
                            st.markdown(f"""
                            <div style='background-color: #1E1E1E; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color};'>
                                <span style='color: #AAAAAA; font-size: 0.9em;'>When vig-free implied odds are {round(implied_dog)}%, the expected chance of winning is {round(implied_dog)}%. <br>
                                But <b>{dog['Player']}</b> actually wins <span style='color: {color}; font-weight: bold;'>{round(actual_wr_dog)}%</span> of the time at these odds.</span><br>
                                <span style='color: #666666; font-size: 0.75em;'>(Based on {sample_dog} historical matches)</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        is_opt_edge_dog_check = app_gates(dog_p, implied_dog / 100.0, odds=dog_o)['ok']

                        if is_opt_edge_dog_check:
                            st.markdown(f"<span class='edge-positive'>🔥 OPTIMIZED NET EDGE (after fees): +{round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                            k_pct, k_amt, rec_str = calculate_recommended_bet(dog_p, dog_o, implied_dog / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                            st.success(f"**RECOMMENDED BET:** {rec_str}")
                        elif edge_dog > 0:
                            st.markdown(f"<span class='edge-positive'>⚠️ SLIGHT EDGE: +{round(edge_dog*100, 1)}% (PASS - OUTSIDE OPTIMIZED ZONE)</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS")
                        else:
                            st.markdown(f"<span class='edge-negative'>🛑 NO EDGE: {round(edge_dog*100, 1)}%</span>", unsafe_allow_html=True)
                            st.warning("**RECOMMENDATION:** PASS (-EV)")
                            
                    p1_last = p1_name.replace('-', ' ').split()[-1]
                    p2_last = p2_name.replace('-', ' ').split()[-1]
                    sofa_url = sofascore_url(p1_last, p2_last)
                    pass  # removed broken footer links (Kalshi + TennisTonic both pointed at the same URL); working links are at the top of each card

                    st.divider()
                    with st.expander("📊 View Full Match Analysis & Data"):
                        render_tale_of_the_tape(
                            surf_str,
                            tape_side_from_edge('a', player_a['Player'], edge),
                            tape_side_from_edge('b', player_b['Player'], edge),
                        )
                            
                        st.divider()
                        st.subheader("⚙️ Underlying Flow Matrix")
                        st.dataframe(edge['stats_df'][['Player', 'YTD_Win_Rate', 'Overall_Matches', 'Avg_Dominance_Score']], use_container_width=True)

                        st.divider()
                        st.subheader("🧠 Machine Learning Brain: Feature Weights")
                        importances = ml_results.get('importances', {})
                        if importances:
                            weight_df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance (%)'])
                            weight_df['Feature'] = weight_df['Feature'].map(XGB_FEATURE_MAP).fillna(weight_df['Feature'])
                            weight_df = weight_df.sort_values('Importance (%)', ascending=True).set_index('Feature')
                            st.bar_chart(weight_df, horizontal=True)
                        else:
                            st.info("Feature importances not available for this model type.")

                        st.markdown("**Raw YTD Stats (From Player Profiles)**")
                        st.dataframe(edge['ytd_df'], use_container_width=True)

                        st.markdown("**Raw Recent Matches (With Opponent Ranks)**")
                        display_df = edge['recent_df'].copy()
                        if not display_df.empty:
                            display_df['Opponent_Rank'] = display_df['Opponent'].apply(lambda x: get_player_rank(x, edge['rank_dict']))
                            cols = list(display_df.columns)
                            if 'Opponent_Rank' in cols:
                                cols.insert(3, cols.pop(cols.index('Opponent_Rank')))
                                display_df = display_df[cols]
                        st.dataframe(display_df, use_container_width=True)

                    # Generate Data for Summary Table
                    is_opt_fav = app_gates(fav_p, implied_fav / 100.0, odds=fav_o)['ok']

                    matchup_str = f"{fav['Player']} vs {dog['Player']}"  # Pick is ALWAYS on the left
                    final_ai = fav_p
                    final_veg = implied_fav
                    final_edge = edge_fav * 100.0
                    
                    if is_opt_fav:
                        final_pick = f"✅ {fav['Player']}"
                        _, _, final_rec = calculate_recommended_bet(fav_p, fav_o, implied_fav / 100.0, current_bankroll, bet_sizing_strat, k_frac, base_unit_size)
                    else:
                        final_pick = "🛑 NO PLAY"
                        final_rec = "PASS"
                        
                    raw_time = edge.get('_sort_time')
                    if raw_time:
                        formatted_date = f"{raw_time.month}/{raw_time.day}/{raw_time.year}"
                    else:
                        formatted_date = "TBD"
                
                    summary_rows.append({
                        "Date": formatted_date,
                        "Matchup (Left is the Pick)": matchup_str,
                        "Odds": prob_to_american_str(final_veg),
                        "Bot Win %": f"{final_ai:.1f}%",
                        "Edge": f"+{final_edge:.1f}%" if final_edge > 0 else f"{final_edge:.1f}%",
                        "Action": final_rec,
                        "Surface": edge['Surface'],
                        "Status": current_status
                    })

            if summary_rows:
                st.divider()
                st.subheader("📋 Bulk Scan Summary Board")
                st.markdown("A consolidated view of all optimized edges and recommended bets from the deep scan.")
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        elif st.session_state.get('auto_scan_run') and len(st.session_state.get('auto_scan_edges', [])) == 0:
            st.info("🤖 Auto-Scan Complete. No matches found matching your Optimized Parameters.")

        st.divider()
        st.subheader("🧠 Deep Scan Analyzer")
        st.markdown("Select a matchup from the board above to pull historical data, map surface physics, and execute the Ensemble Engine.")
        
        market_options = {}
        for m in st.session_state['kalshi_markets']:
            time_prefix = f"🕐 {m['Starts']} · " if m['Starts'] != "TBD" else ""
            label = f"{time_prefix}{m['Matchup']}"
            market_options[label] = m

        selected_match_str = st.selectbox("Select Matchup to Analyze:", list(market_options.keys()))
        selected_data = market_options[selected_match_str]
        market_ticker = selected_data['Ticker']

        p1_name, p2_name = selected_data['P1_Name'], selected_data['P2_Name']
        p1_slug = generate_tt_slug(p1_name)
        p2_slug = generate_tt_slug(p2_name)
        
        tt_url_1 = f"https://tennistonic.com/head-to-head-compare/{p1_slug}-Vs-{p2_slug}/"
        tt_url_2 = f"https://tennistonic.com/head-to-head-compare/{p2_slug}-Vs-{p1_slug}/"

        if 'tab3_last_ticker' not in st.session_state:
            st.session_state['tab3_last_ticker'] = ''
        if 'tab3_meta' not in st.session_state:
            st.session_state['tab3_meta'] = {'h2h_1': 0, 'h2h_2': 0, 'tourney_name': '', 'surface': None}

        if market_ticker != st.session_state['tab3_last_ticker']:
            with st.spinner(f"Syncing H2H context for {p1_name} vs {p2_name}..."):
                meta1 = scrape_metadata(tt_url_1)
                if not meta1.get('tourney_name') and meta1.get('h2h_1', 0) == 0 and meta1.get('h2h_2', 0) == 0:
                    meta2 = scrape_metadata(tt_url_2)
                    if meta2.get('tourney_name') or meta2.get('h2h_1', 0) > 0 or meta2.get('h2h_2', 0) > 0:
                        meta1 = {'h2h_1': meta2.get('h2h_2', 0), 'h2h_2': meta2.get('h2h_1', 0), 'tourney_name': meta2.get('tourney_name', ''), 'surface': meta2.get('surface')}
                
                st.session_state['tab3_meta'] = meta1
                st.session_state['tab3_last_ticker'] = market_ticker

        tab3_meta = st.session_state['tab3_meta']

        st.markdown("#### ✅ Match Tracker")
        current_status = st.session_state['match_status'].get(market_ticker, "Pending ⏳")
        st.caption(f"Current Status: **{current_status}**")
        
        c1, c2, c3 = st.columns(3)
        if c1.button("💰 Mark as Betted", key=f"bet_{market_ticker}", use_container_width=True):
            save_status(market_ticker, "Betted 💰")
            for m in st.session_state['kalshi_markets']:
                if m['Ticker'] == market_ticker:
                    m['Status'] = "Betted 💰"
            try:
                import bet_ledger
                _stake = base_unit_size if base_unit_size else round(current_bankroll * 0.015, 2)
                bet_ledger.log_bet(ticker=market_ticker, matchup=f"{p1_name} vs {p2_name}",
                                   pick='', model_prob_pct=0.0, market_prob=0.5,
                                   price_cents=50.0, stake=_stake)
                st.toast("📒 Logged to bet ledger — fill in pick/price in the Ledger expander")
            except Exception as _le:
                st.warning(f"Ledger logging failed: {_le}")
            st.rerun()
        if c2.button("🛑 Mark as Passed", key=f"pass_{market_ticker}", use_container_width=True):
            save_status(market_ticker, "Passed 🛑")
            for m in st.session_state['kalshi_markets']:
                if m['Ticker'] == market_ticker:
                    m['Status'] = "Passed 🛑"
            st.rerun()
        if c3.button("⏳ Reset Status", key=f"reset_{market_ticker}", use_container_width=True):
            save_status(market_ticker, "Pending ⏳")
            for m in st.session_state['kalshi_markets']:
                if m['Ticker'] == market_ticker:
                    m['Status'] = "Pending ⏳"
            st.rerun()
            
        st.divider()

        col_surf_override, _ = st.columns([1, 2])
        with col_surf_override:
            deep_scan_surface_override = st.selectbox(
                "🎾 Court Surface Override",
                ["Auto-Detect", "Hard", "Clay", "Grass", "Indoor Hard"],
                index=0,
                help="Auto-Detect uses tournament name to guess surface. Override if you know the surface."
            )

        st.markdown("**📊 Manual Overrides (Head-to-Head, Rank & Odds)**")
        st.caption("Kalshi doesn't expose H2H data or ranks reliably. Live odds are pre-filled but can be tweaked.")
        
        try:
            default_odds_1 = int(str(selected_data['P1 Odds (American)']).replace('+', ''))
            default_odds_2 = int(str(selected_data['P2 Odds (American)']).replace('+', ''))
        except (ValueError, TypeError):
            default_odds_1, default_odds_2 = -110, -110
            
        _raw_label = selected_match_str.split("·")[-1].strip() if "·" in selected_match_str else selected_match_str
        _h2h_p1_label = _raw_label.split(" vs ")[0].strip()
        _h2h_p2_label = _raw_label.split(" vs ")[-1].strip() if " vs " in _raw_label else "Player 2"
        
        col_h2h1, col_h2h2, col_r1, col_r2 = st.columns(4)
        with col_h2h1:
            deep_scan_h2h_1 = st.number_input(f"{_h2h_p1_label} H2H", min_value=0, value=int(tab3_meta.get('h2h_1', 0)), key=f"h2h_1_{market_ticker}")
        with col_h2h2:
            deep_scan_h2h_2 = st.number_input(f"{_h2h_p2_label} H2H", min_value=0, value=int(tab3_meta.get('h2h_2', 0)), key=f"h2h_2_{market_ticker}")
        with col_r1:
            deep_scan_rank_1 = st.number_input(f"{_h2h_p1_label} Rank (0=Auto)", min_value=0, value=0, key=f"rank_1_{market_ticker}")
        with col_r2:
            deep_scan_rank_2 = st.number_input(f"{_h2h_p2_label} Rank (0=Auto)", min_value=0, value=0, key=f"rank_2_{market_ticker}")

        col_o1, col_o2 = st.columns(2)
        with col_o1:
            deep_scan_odds_1 = st.number_input(f"{_h2h_p1_label} Odds", value=default_odds_1, step=10, key=f"odds_1_{market_ticker}")
        with col_o2:
            deep_scan_odds_2 = st.number_input(f"{_h2h_p2_label} Odds", value=default_odds_2, step=10, key=f"odds_2_{market_ticker}")

        if st.button("🚀 EXECUTE AI DEEP SCAN", type="primary"):
            render_deep_scan_analysis(
                p1_name, p2_name, tt_url_1, tt_url_2, market_ticker,
                deep_scan_odds_1, deep_scan_odds_2, deep_scan_h2h_1, deep_scan_h2h_2,
                deep_scan_rank_1, deep_scan_rank_2, deep_scan_surface_override,
                current_bankroll, bet_sizing_strat, k_frac, base_unit_size)


# ==========================================
# TAB 4: ALL KALSHI TENNIS MATCHES (unfiltered browser → same bet ledger)
# ==========================================
def _fmt_start_et(dt_raw):
    """Match start (a tz-aware UTC datetime) → 'Jun 21, 1:07 AM ET', or 'TBD'."""
    if not dt_raw:
        return "TBD"
    try:
        try:
            import zoneinfo
            et_tz = zoneinfo.ZoneInfo("America/New_York")
        except ImportError:
            from datetime import timezone as _tz, timedelta as _td
            et_tz = _tz(_td(hours=-4))
        s = dt_raw.astimezone(et_tz).strftime("%b %d, %I:%M %p ET")
        return re.sub(r' 0(\d:)', r' \1', s)
    except Exception:
        return dt_raw.strftime("%b %d %H:%MZ")


with tab4:
    st.markdown("### 🌐 All Kalshi Tennis Matches")
    st.caption("Every open tennis **match-winner** market on Kalshi — including the lopsided / "
               "low-liquidity ones the Edge Finder & Markets Board filter out. Click a row to open "
               "its Kalshi / TennisTonic / SofaScore pages and log a bet to your real ledger.")

    if 'all_kalshi_markets' not in st.session_state:
        st.session_state['all_kalshi_markets'] = []

    if st.button("🔄 Fetch ALL Kalshi tennis matches", type="primary", key="fetch_all_matches"):
        with st.spinner("Sweeping every open tennis market on Kalshi (no odds filter)..."):
            try:
                from kalshi_client import KalshiApiClient
                _cl = KalshiApiClient(timeout=20, max_retries=3)
                _ev = _cl.get_tennis_events(max_pages=200, verbose=False)
                if not _ev.success or not _ev.data:
                    st.error("❌ Kalshi returned no tennis events.")
                else:
                    # min/max 1–99 → keep every priced market, no edge/liquidity filtering
                    _mr = _cl.extract_tennis_markets(_ev.data, min_price_cents=1, max_price_cents=99, verbose=False)
                    # Pinnacle sharp lines (de-vigged) for the whole board — warm the
                    # 5-min cache once so per-row lookups below are cheap.
                    import pinnacle_odds as _pin
                    try:
                        _pin.fetch_sharp_events()
                    except Exception:
                        pass
                    _rows = []
                    for _m in (_mr.data or []):
                        _p1, _p2 = apply_alias(_m.player1.name), apply_alias(_m.player2.name)
                        _yc, _nc = _m.yes_price_cents, _m.no_price_cents
                        if _yc <= 0 or _nc <= 0:
                            continue
                        _am1, _am2 = cents_to_american_str(_yc), cents_to_american_str(_nc)
                        _pr1, _pr2 = get_true_implied_probabilities(
                            int(_am1.replace('+', '')), int(_am2.replace('+', '')))
                        # raw exchange asks (no UI fee) for honest ledger pricing
                        _fee = KalshiApiClient.KALSHI_UI_FEE_CENTS
                        _ask1 = _m.yes_ask_cents if _m.yes_ask_cents > 0 else max(_yc - _fee, 1.0)
                        _ask2 = _m.no_ask_cents if _m.no_ask_cents > 0 else max(_nc - _fee, 1.0)
                        # Pinnacle de-vigged fair line for this matchup (sharp benchmark).
                        # P1/P2 here follow the YES-side-first ledger convention.
                        try:
                            _pp1, _ = _pin.lookup_sharp_prob(_p1, _p2)
                        except Exception:
                            _pp1 = None
                        # de-vigged fair win% (easier to gauge than American odds);
                        # Kalshi from its de-vigged implied probs, Pinnacle from its sharp line.
                        _pin1 = f"{_pp1 * 100:.1f}%" if _pp1 else '—'
                        _pin2 = f"{(1.0 - _pp1) * 100:.1f}%" if _pp1 else '—'
                        _rows.append({
                            'Starts': _fmt_start_et(_m.start_time),
                            'Matchup': f"{_p1} vs {_p2}",          # YES-side player first (ledger convention)
                            'P1 (Yes) ¢': f"{_yc:.0f}¢",
                            'P2 (No) ¢': f"{_nc:.0f}¢",
                            'P1 %': f"{_pr1 * 100:.1f}%",          # Kalshi de-vigged fair win%
                            'P2 %': f"{_pr2 * 100:.1f}%",
                            'P1 Pinn %': _pin1,                    # Pinnacle de-vigged fair win%
                            'P2 Pinn %': _pin2,
                            'Event': _m.event_title,
                            # hidden helpers for links + logging
                            'Ticker': _m.ticker,
                            'P1_Name': _p1, 'P2_Name': _p2,
                            'P1_Am': _am1, 'P2_Am': _am2,          # American odds (model-run + bet labels)
                            'P1_Ask': round(_ask1, 1), 'P2_Ask': round(_ask2, 1),
                            'P1_Prob': _pr1, 'P2_Prob': _pr2,
                            '_sort': _m.start_time,
                        })
                    from datetime import datetime as _dtmod, timezone as _tzmod
                    _far = _dtmod(9999, 12, 31, tzinfo=_tzmod.utc)
                    _rows.sort(key=lambda r: r['_sort'] or _far)
                    st.session_state['all_kalshi_markets'] = _rows
                    if _rows:
                        st.success(f"✅ Loaded {len(_rows)} tennis matches from Kalshi.")
                    else:
                        st.warning("⚠️ No priced tennis match markets found.")
            except Exception as _e:
                _diag("All-matches fetch", _e)
                st.error(f"Fetch failed: {_e}")

    _all = st.session_state['all_kalshi_markets']
    if _all:
        df_all = pd.DataFrame(_all)
        _q = st.text_input("🔎 Filter by player or event", key="all_matches_q",
                           placeholder="e.g. Alcaraz, ITF, WTA Eastbourne")
        _view = df_all
        if _q.strip():
            _ql = _q.strip().lower()
            _view = df_all[df_all['Matchup'].str.lower().str.contains(_ql, na=False)
                           | df_all['Event'].str.lower().str.contains(_ql, na=False)]
        _view = _view.reset_index(drop=True)
        st.caption(f"Showing **{len(_view)}** of {len(df_all)} matches.")

        _show_cols = [c for c in ['Starts', 'Matchup', 'P1 (Yes) ¢', 'P2 (No) ¢', 'P1 %',
                                  'P2 %', 'P1 Pinn %', 'P2 Pinn %', 'Event'] if c in _view.columns]
        _sel = st.dataframe(_view[_show_cols], use_container_width=True, hide_index=True,
                            on_select="rerun", selection_mode="single-row", key="all_matches_df")

        _picked = _sel.selection.rows if (_sel and _sel.selection) else []
        if _picked:
            _row = _view.iloc[_picked[0]]
            st.divider()
            st.markdown(f"#### 🎾 {_row['Matchup']}  ·  {_row['Starts']}")
            st.markdown(_bet_links_md(_row))

            # ── 🧠 Run the model on demand (same engine as tab 3's Deep Scan) ──
            if st.button("🧠 Run my model on this match", key="all_run_model"):
                try:
                    _o1 = int(str(_row['P1_Am']).replace('+', ''))
                    _o2 = int(str(_row['P2_Am']).replace('+', ''))
                except (ValueError, TypeError):
                    _o1, _o2 = -110, -110
                _s1, _s2 = generate_tt_slug(_row['P1_Name']), generate_tt_slug(_row['P2_Name'])
                _tt1 = f"https://tennistonic.com/head-to-head-compare/{_s1}-Vs-{_s2}/"
                _tt2 = f"https://tennistonic.com/head-to-head-compare/{_s2}-Vs-{_s1}/"
                render_deep_scan_analysis(
                    _row['P1_Name'], _row['P2_Name'], _tt1, _tt2, _row['Ticker'],
                    _o1, _o2, 0, 0, 0, 0, "Auto-Detect",
                    current_bankroll, bet_sizing_strat, k_frac, base_unit_size)

            st.markdown("**💰 Log a bet on this match → your real Bet Ledger**")
            _opt1 = f"{_row['P1_Name']}  ({_row['P1 (Yes) ¢']} · {_row['P1_Am']})"
            _opt2 = f"{_row['P2_Name']}  ({_row['P2 (No) ¢']} · {_row['P2_Am']})"
            _who = st.radio("Pick", [_opt1, _opt2], key="all_log_who", horizontal=True)
            _bet_p1 = (_who == _opt1)
            _pick = _row['P1_Name'] if _bet_p1 else _row['P2_Name']
            _k_ask = float(_row['P1_Ask'] if _bet_p1 else _row['P2_Ask'])
            _prob = float(_row['P1_Prob'] if _bet_p1 else _row['P2_Prob'])

            # ── 🔵 Cross-venue: compare Polymarket (no trading fee) for the picked player ──
            import strategy as _strat
            _pm_match, _pm_ask, _pm_prob = None, None, None
            if st.button("🔵 Find this match on Polymarket US", key="all_pm_find"):
                with st.spinner("Searching open Polymarket US tennis markets…"):
                    try:
                        import polymarket_us_client as _pmc
                        st.session_state['pm_matches'] = _pmc.get_tennis_matches()
                    except Exception as _e:
                        st.session_state['pm_matches'] = []
                        _diag("Polymarket fetch", _e)
                        st.error(f"Polymarket lookup failed: {_e}")
            if st.session_state.get('pm_matches'):
                import polymarket_us_client as _pmc
                _pm_match, _pm_orient = _pmc.find_match(
                    _row['P1_Name'], _row['P2_Name'], st.session_state['pm_matches'])
                if _pm_match:
                    # Refresh this match with the live order book so the comparison
                    # uses the true tradeable US ask. Cache the BBO per market for
                    # 45s so frequent UI reruns don't blow the 60 req/min limit.
                    try:
                        _bbo_key = f"_pm_bbo_{_pm_match.condition_id}"
                        _bbo_cache = st.session_state.get(_bbo_key)
                        if not _bbo_cache or (time.time() - _bbo_cache.get('ts', 0)) > 45:
                            _bbo_cache = {'bbo': _pmc.fetch_bbo(_pm_match.condition_id),
                                          'ts': time.time()}
                            st.session_state[_bbo_key] = _bbo_cache
                        _pmc.apply_bbo(_pm_match, _bbo_cache.get('bbo'))
                    except Exception as _e:
                        _diag("Polymarket US BBO refresh", _e)
                    # Which Polymarket outcome is the player we picked?
                    _pick_is_first = _bet_p1 if _pm_orient else (not _bet_p1)
                    _pm_ask = _pm_match.p1_ask_cents if _pick_is_first else _pm_match.p2_ask_cents
                    _pm_prob = _pm_match.p1_prob if _pick_is_first else _pm_match.p2_prob
                    # apples-to-apples: taker all-in cost (raw ask + that venue's fee)
                    _k_fee = _strat.kalshi_fee(_k_ask / 100.0) * 100.0
                    _pm_fee = _strat.kalshi_fee(_pm_ask / 100.0, fee_rate=_pm_match.fee_rate) * 100.0
                    _k_cost, _pm_cost = _k_ask + _k_fee, _pm_ask + _pm_fee
                    _delta = _k_cost - _pm_cost              # >0 → Polymarket pays more
                    _better = "Polymarket" if _delta > 0 else "Kalshi"
                    # effective odds after fees: lower all-in cost = better price/payout
                    _k_odds = cents_to_american_str(_k_cost)
                    _pm_odds = cents_to_american_str(_pm_cost)
                    # Pinnacle sharp fair value for the pick → edge vs each venue's
                    # all-in cost (fair¢ − cost¢; positive = we're paying under fair).
                    _other = _row['P2_Name'] if _bet_p1 else _row['P1_Name']
                    try:
                        import pinnacle_odds as _pin
                        _pin_prob, _ = _pin.lookup_sharp_prob(_pick, _other)
                    except Exception as _e:
                        _diag("Pinnacle edge lookup", _e)
                        _pin_prob = None
                    if _pin_prob:
                        _fair_c = _pin_prob * 100.0
                        _k_edge, _pm_edge = _fair_c - _k_cost, _fair_c - _pm_cost
                        _edge_md = (f"\n\n📊 Pinnacle fair (de-vig): **{_fair_c:.1f}%** — "
                                    f"edge vs fair:  Kalshi **{_k_edge:+.1f}¢**  ·  "
                                    f"Polymarket **{_pm_edge:+.1f}¢** per share.")
                    else:
                        _edge_md = "\n\n📊 Pinnacle: no matching sharp line for this matchup."
                    st.success(
                        f"🔵 Found on Polymarket — **{_pm_match.event_title}**\n\n"
                        f"For **{_pick}** — effective odds after fees (taker):  "
                        f"Kalshi **{_k_odds}** ({_k_cost:.1f}¢ all-in)  ·  "
                        f"Polymarket **{_pm_odds}** ({_pm_cost:.1f}¢ all-in)  →  "
                        f"✅ **bet on {_better}** — better price for this player "
                        f"by {abs(_delta):.1f}¢/share." + _edge_md)
                else:
                    st.caption("🔵 No matching open Polymarket market found for this matchup.")

            _venues = ["Kalshi"] + (["Polymarket"] if _pm_match else [])
            _venue = (st.radio("Venue", _venues, horizontal=True, key="all_log_venue")
                      if len(_venues) > 1 else "Kalshi")
            _is_poly = (_venue == "Polymarket")
            _def_px = min(max(float(_pm_ask) if (_is_poly and _pm_ask) else _k_ask, 1.0), 99.0)

            _c1, _c2, _c3 = st.columns(3)
            # Reset the buy price to the selected venue's ask whenever venue or pick
            # changes — otherwise the widget keeps the previous venue's price (which
            # also meant Polymarket bets could be logged at the Kalshi price).
            _sel_key = f"{_row['Ticker']}_{_venue}_{int(_bet_p1)}"
            if st.session_state.get('all_log_px_sel') != _sel_key:
                st.session_state['all_log_px_sel'] = _sel_key
                st.session_state['all_log_px_val'] = _def_px
            _px = _c1.number_input("Buy price ¢ (raw ask)", min_value=1.0, max_value=99.0,
                                   step=0.1, format="%.1f", key='all_log_px_val')
            _stake = _c2.number_input("Stake $", min_value=0.01,
                                      value=float(base_unit_size) if base_unit_size else 50.0,
                                      step=1.0, key="all_log_stake")
            if _is_poly:
                import polymarket_us_client as _pmc2
                _mode = _c3.radio("Entry mode", ["taker", "maker"], horizontal=True,
                                  key="all_log_mode_pm")
                _p = _px / 100.0
                if _mode == "maker":
                    _reb_c = _strat.kalshi_fee(_p, fee_rate=_pmc2.POLY_MAKER_REBATE_RATE) * 100.0
                    _c3.caption(f"🔵 Polymarket US · maker **rebate ≈ +{_reb_c:.1f}¢/sh**")
                else:
                    _fee_c = _strat.kalshi_fee(_p, fee_rate=_pm_match.fee_rate) * 100.0
                    _c3.caption(f"🔵 Polymarket US · taker fee ≈ {_fee_c:.1f}¢/sh")
            else:
                _mode = _c3.radio("Entry mode", ["taker", "maker"], horizontal=True, key="all_log_mode")
            _cap = (f"📦 ${_stake:.2f} @ {_px:.0f}¢ → **{_stake/(_px/100.0):.2f} shares** "
                    f"· venue: **{_venue}**")
            if _pm_match and _pm_ask:
                # Show the OTHER venue for a like-for-like share comparison.
                if _is_poly:
                    _alt_sh = _stake / (float(_k_ask) / 100.0)
                    _cap += f"  ·  vs Kalshi @ {float(_k_ask):.0f}¢ → **{_alt_sh:.2f} shares**"
                else:
                    _alt_sh = _stake / (float(_pm_ask) / 100.0)
                    _cap += f"  ·  vs 🔵 Polymarket US @ {float(_pm_ask):.0f}¢ → **{_alt_sh:.2f} shares**"
            st.caption(_cap)

            if st.button("➕ Add to ledger", key="all_log_submit", type="primary"):
                try:
                    import bet_ledger as _bl
                    if _is_poly and _pm_match:
                        _bl.log_bet(
                            ticker=_pm_match.condition_id,   # Polymarket settles by condition id
                            matchup=_row['Matchup'],
                            pick=_pick,
                            model_prob_pct=(_pm_prob or _prob) * 100.0,
                            market_prob=(_pm_prob or _prob),
                            price_cents=_px,                 # raw Polymarket ask
                            stake=_stake,
                            entry_mode=_mode,
                            platform='polymarket',
                        )
                        st.success(f"✅ Logged **{_pick}** @ {_px:.0f}¢ (${_stake:.0f}, {_mode}) on **Polymarket US** "
                                   f"— settle/sync it in the 📒 Bet Ledger on the Live Kalshi Dashboard tab.")
                    else:
                        _bl.log_bet(
                            ticker=_row['Ticker'],
                            matchup=_row['Matchup'],          # already YES-side-first
                            pick=_pick,
                            model_prob_pct=_prob * 100.0,     # no model here → log market implied %
                            market_prob=_prob,
                            price_cents=_px,                  # raw exchange ask (no UI fee)
                            stake=_stake,
                            entry_mode=_mode,
                            platform='kalshi',
                        )
                        st.success(f"✅ Logged **{_pick}** @ {_px:.0f}¢ (${_stake:.0f}, {_mode}) on **Kalshi** "
                                   f"— settle/sync it in the 📒 Bet Ledger on the Live Kalshi Dashboard tab.")
                except Exception as _e:
                    _diag("All-matches log bet", _e)
                    st.error(f"Couldn't log: {_e}")
    else:
        st.info("Click **Fetch ALL Kalshi tennis matches** to load every open match.")

    # ── ➕ Manual Polymarket US bet (for matches on Polymarket but NOT on Kalshi) ──
    st.divider()
    with st.expander("➕ Log a Polymarket US bet (match not on Kalshi)", expanded=False):
        st.caption("For matches that trade on Polymarket US but aren't on Kalshi. Fetch the open "
                   "PM tennis markets, pick a match + player, and log it straight to your ledger "
                   "(it settles via the Polymarket US market slug).")
        if st.button("🔵 Fetch open Polymarket US tennis matches", key="pm_manual_fetch"):
            with st.spinner("Loading open Polymarket US tennis markets…"):
                try:
                    import polymarket_us_client as _pmc
                    st.session_state['pm_manual_matches'] = _pmc.get_tennis_matches()
                except Exception as _e:
                    st.session_state['pm_manual_matches'] = []
                    _diag("PM manual fetch", _e)
                    st.error(f"Polymarket lookup failed: {_e}")
        _pmm = st.session_state.get('pm_manual_matches') or []
        if not _pmm:
            st.caption("Click the fetch button to load open Polymarket US tennis markets.")
        else:
            import strategy as _strat
            import polymarket_us_client as _pmc
            _mq = st.text_input("🔎 Filter matches", key="pm_manual_q",
                                placeholder="e.g. Alcaraz, ITF, Challenger")
            _filt = [m for m in _pmm if not _mq.strip()
                     or _mq.strip().lower() in f"{m.p1_name} {m.p2_name} {m.event_title}".lower()]
            st.caption(f"{len(_filt)} of {len(_pmm)} open Polymarket US matches.")
            if _filt:
                _labels = [f"{m.p1_name} vs {m.p2_name}  ·  {m.event_title}" for m in _filt]
                _si = st.selectbox("Match", range(len(_filt)), format_func=lambda i: _labels[i],
                                   key="pm_manual_match")
                _m = _filt[_si]
                # Live BBO for the chosen match (cached 45s per market to respect the rate limit).
                try:
                    _bk = f"_pm_bbo_{_m.condition_id}"
                    _bc = st.session_state.get(_bk)
                    if not _bc or (time.time() - _bc.get('ts', 0)) > 45:
                        _bc = {'bbo': _pmc.fetch_bbo(_m.condition_id), 'ts': time.time()}
                        st.session_state[_bk] = _bc
                    _pmc.apply_bbo(_m, _bc.get('bbo'))
                except Exception as _e:
                    _diag("PM manual BBO", _e)
                _p1o = f"{_m.p1_name}  ({_m.p1_ask_cents:.0f}¢)"
                _p2o = f"{_m.p2_name}  ({_m.p2_ask_cents:.0f}¢)"
                _who = st.radio("Pick", [_p1o, _p2o], horizontal=True, key="pm_manual_who")
                _is_p1 = (_who == _p1o)
                _pick = _m.p1_name if _is_p1 else _m.p2_name
                _ask = _m.p1_ask_cents if _is_p1 else _m.p2_ask_cents
                _mprob = _m.p1_prob if _is_p1 else _m.p2_prob
                _mc1, _mc2, _mc3 = st.columns(3)
                _mpx = _mc1.number_input("Buy price ¢ (raw ask)", min_value=1.0, max_value=99.0,
                                         value=min(max(float(_ask), 1.0), 99.0), step=0.1, format="%.1f",
                                         key=f"pm_manual_px_{_m.condition_id}_{int(_is_p1)}")
                _mstake = _mc2.number_input("Stake $", min_value=0.01,
                                            value=float(base_unit_size) if base_unit_size else 50.0,
                                            step=1.0, key="pm_manual_stake")
                _mmode = _mc3.radio("Entry mode", ["taker", "maker"], horizontal=True, key="pm_manual_mode")
                _mp = _mpx / 100.0
                if _mmode == "maker":
                    _mreb = _strat.kalshi_fee(_mp, fee_rate=_pmc.POLY_MAKER_REBATE_RATE) * 100.0
                    st.caption(f"🔵 Polymarket US · maker **rebate ≈ +{_mreb:.1f}¢/sh** · "
                               f"**{_mstake/_mp:.2f} shares**")
                else:
                    _mfee = _strat.kalshi_fee(_mp, fee_rate=_m.fee_rate) * 100.0
                    st.caption(f"🔵 Polymarket US · taker fee ≈ {_mfee:.1f}¢/sh · "
                               f"**{_mstake/_mp:.2f} shares**")
                if st.button("➕ Add Polymarket bet to ledger", key="pm_manual_submit", type="primary"):
                    try:
                        import bet_ledger as _bl
                        _bl.log_bet(
                            ticker=_m.condition_id,                 # market slug → settles on PM US
                            matchup=f"{_m.p1_name} vs {_m.p2_name}",
                            pick=_pick,
                            model_prob_pct=_mprob * 100.0,
                            market_prob=_mprob,
                            price_cents=_mpx,
                            stake=_mstake,
                            entry_mode=_mmode,
                            platform='polymarket',
                        )
                        st.success(f"✅ Logged **{_pick}** @ {_mpx:.0f}¢ (${_mstake:.0f}, {_mmode}) on "
                                   f"**Polymarket US** — settle it with Auto-Settle in the ledger.")
                    except Exception as _e:
                        _diag("PM manual log", _e)
                        st.error(f"Couldn't log: {_e}")

    # ── 📒 Bet Ledger + 🎟️ Betslip export (same panel as the Live Kalshi Dashboard) ──
    st.divider()
    with st.expander("📒 Bet Ledger — realized P/L, CLV & Betslip export", expanded=False):
        render_bet_ledger_panel("t4")
