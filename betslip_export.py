"""Render selected ledger bets into a clean PNG 'betslip' card for Discord.

The card shows a header strip (P/L, ROI, record, win rate) over a table of the
bets you picked, color-coded WIN/LOSS/PENDING. Output is a PNG you can drag into
Discord or copy to the clipboard.

Examples:
  python betslip_export.py                       # every bet in the ledger
  python betslip_export.py --settled             # only graded (WIN/LOSS) bets
  python betslip_export.py --today               # bets logged today
  python betslip_export.py --wins                # only winners (flex card)
  python betslip_export.py --last 10             # the 10 most recent bets
  python betslip_export.py --date 2026-06-12     # one day's slate
  python betslip_export.py --ids 0,3,4           # hand-pick rows by ledger index
  python betslip_export.py --unit 50 --title "Tennis Plays — June"  # show units
  python betslip_export.py --settled -o ~/Desktop/recap.png

Stats in the header are computed on the SETTLED bets within your selection;
pending bets are listed but don't count toward P/L or win rate.
"""

import argparse
import os
import sys
from datetime import datetime, timedelta

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except Exception:
    _ET = None

from bet_ledger import load_ledger, compute_pnl, entry_price_cents, fetch_market

# ── palette (Discord-dark friendly) ──
BG = (16, 19, 26)
CARD = (24, 28, 38)
ROW_A = (28, 33, 44)
ROW_B = (24, 28, 38)
LINE = (44, 50, 64)
TEXT = (232, 236, 244)
MUTED = (140, 149, 168)
GREEN = (59, 165, 93)
RED = (237, 66, 69)
AMBER = (240, 178, 64)
ACCENT = (88, 140, 255)
KALSHI_GREEN = (0, 209, 178)   # Kalshi brand teal-green for the BOOK column

FONT_CANDIDATES = {
    'bold': ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"],
    'reg': ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"],
    'mono': ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"],
}


def _font(kind, size):
    for path in FONT_CANDIDATES[kind]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def cents_to_american(cents):
    """Kalshi entry price in cents → American-odds string a capper expects."""
    try:
        c = float(cents)
    except (TypeError, ValueError):
        return "—"
    if c <= 0 or c >= 100:
        return "—"
    if abs(c - 50.0) < 0.5:
        return "EVEN"
    if c > 50.0:
        return f"-{round(c / (100.0 - c) * 100):d}"
    return f"+{round((100.0 - c) / c * 100):d}"


def match_start_et(ticker, _cache={}):
    """Match start (ET) for a Kalshi ticker, or None. Kalshi convention (see
    kalshi_client.parse_start_time): match start ≈ expected_expiration_time − 3h.
    Cached per-ticker; settled markets still return the field so old ledger rows
    resolve too."""
    key = str(ticker).strip()
    if key in _cache:
        return _cache[key]
    out = None
    if key and key.lower() != 'nan':
        m = fetch_market(key)
        raw = (m or {}).get('expected_expiration_time')
        if raw:
            try:
                dt = datetime.fromisoformat(raw.replace('Z', '+00:00')) - timedelta(hours=3)
                out = dt.astimezone(_ET) if _ET else dt
            except Exception:
                out = None
    _cache[key] = out
    return out


def select_rows(df, args):
    """Filter the ledger to the rows the user asked for; returns a sub-DataFrame."""
    df = df.reset_index(drop=True)
    if args.ids:
        want = [int(x) for x in args.ids.split(',') if x.strip() != '']
        df = df.loc[df.index.isin(want)]
    if args.wins:
        df = df[df['Result'] == 'WIN']
    elif args.settled:
        df = df[df['Result'].isin(['WIN', 'LOSS'])]
    elif args.pending:
        df = df[df['Result'] == 'PENDING']
    if args.date:
        df = df[df['Timestamp'].astype(str).str.startswith(args.date)]
    if args.today:
        today = datetime.now().strftime('%Y-%m-%d')
        df = df[df['Timestamp'].astype(str).str.startswith(today)]
    if args.last:
        df = df.tail(args.last)
    return df


def summarize(df):
    """P/L, ROI, record and win rate over the selection. Money (P/L, ROI) counts
    WIN/LOSS/VOID (voids settle at 50¢/share); the record counts WIN/LOSS only."""
    graded = df[df['Result'].isin(['WIN', 'LOSS', 'VOID'])].copy()   # money basis
    settled = df[df['Result'].isin(['WIN', 'LOSS'])].copy()          # record basis
    if graded.empty:
        return {'pnl': 0.0, 'staked': 0.0, 'roi': 0.0, 'wins': 0, 'losses': 0,
                'n': 0, 'win_rate': 0.0, 'pending': int((df['Result'] == 'PENDING').sum())}
    pnl = 0.0
    for _, r in graded.iterrows():
        # Recompute as source of truth so a stale stored PnL (e.g. after a fee or
        # settlement-rule change) can't make the card disagree with the app.
        v = compute_pnl(r)
        if v is None:
            try:
                v = float(r.get('PnL'))
                assert v == v
            except (TypeError, ValueError, AssertionError):
                v = 0.0
        pnl += v
    staked = pd.to_numeric(graded['Stake'], errors='coerce').fillna(0).sum()
    wins = int((settled['Result'] == 'WIN').sum())
    losses = int((settled['Result'] == 'LOSS').sum())
    return {
        'pnl': pnl, 'staked': float(staked),
        'roi': (pnl / staked * 100) if staked else 0.0,
        'wins': wins, 'losses': losses, 'n': wins + losses,
        'win_rate': (wins / (wins + losses) * 100) if (wins + losses) else 0.0,
        'pending': int((df['Result'] == 'PENDING').sum()),
    }


def _venue_label(r):
    """Ledger Platform → short book label for the betslip column."""
    p = str(r.get('Platform', '')).strip().lower()
    return "Poly US" if p in ('polymarket', 'poly') else "Kalshi"


def _stake_str(stake, unit):
    try:
        s = float(stake)
    except (TypeError, ValueError):
        return "—"
    if unit:
        u = s / unit
        return (f"{u:.2f}".rstrip('0').rstrip('.') or "0") + "u"
    return f"${s:,.0f}"


def render(df, stats, args):
    W = 1180
    pad = 36
    header_h = 196
    row_h = 70
    n = len(df)
    H = header_h + 54 + n * row_h + pad + 34

    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = _font('bold', 34)
    f_sub = _font('reg', 18)
    f_stat = _font('bold', 38)
    f_statlbl = _font('reg', 15)
    f_pick = _font('bold', 22)
    f_match = _font('reg', 15)
    f_cell = _font('bold', 20)
    f_hdr = _font('bold', 14)
    f_mono = _font('mono', 19)

    def text_r(xy, s, font, fill, anchor='la'):
        d.text(xy, s, font=font, fill=fill, anchor=anchor)

    # ── header card ──
    d.rounded_rectangle([pad, pad, W - pad, pad + header_h], radius=18, fill=CARD)
    title = args.title or "Tennis Betslip"
    text_r((pad + 28, pad + 26), title, f_title, TEXT)
    span = "—"
    ts = df['Timestamp'].astype(str)
    if len(ts):
        span = ts.iloc[0][:10] if ts.iloc[0][:10] == ts.iloc[-1][:10] else f"{ts.iloc[0][:10]} → {ts.iloc[-1][:10]}"
    text_r((pad + 30, pad + 70), f"{span}   ·   {n} pick{'s' if n != 1 else ''}"
           + (f"   ·   {stats['pending']} pending" if stats['pending'] else ""),
           f_sub, MUTED)

    # all-time badge (top-right): lifetime totals over the WHOLE ledger, not the selection
    at = summarize(load_ledger())
    bx2, bx1, by1, by2 = W - pad - 28, W - pad - 28 - 250, pad + 18, pad + 92
    d.rounded_rectangle([bx1, by1, bx2, by2], radius=12, fill=(33, 39, 52))
    cxm = (bx1 + bx2) / 2
    text_r((cxm, by1 + 9), "ALL-TIME", f_hdr, MUTED, anchor='ma')
    at_pnl_c = GREEN if at['pnl'] >= 0 else RED
    text_r((cxm, by1 + 27), f"{'+' if at['pnl'] >= 0 else '-'}${abs(at['pnl']):,.2f}",
           _font('bold', 23), at_pnl_c, anchor='ma')
    text_r((cxm, by1 + 56),
           f"{at['roi']:+.1f}%  ·  {at['wins']}-{at['losses']}  ·  {at['win_rate']:.0f}% WR",
           f_match, MUTED, anchor='ma')

    # stat strip
    pnl_color = GREEN if stats['pnl'] >= 0 else RED
    cols = [
        (f"{'+' if stats['pnl'] >= 0 else '-'}${abs(stats['pnl']):,.2f}", "PROFIT / LOSS", pnl_color),
        (f"{stats['roi']:+.1f}%", "ROI", GREEN if stats['roi'] >= 0 else RED),
        (f"{stats['wins']}-{stats['losses']}", "RECORD", TEXT),
        (f"{stats['win_rate']:.0f}%", "WIN RATE", ACCENT),
    ]
    cw = (W - 2 * pad - 56) / 4
    y_stat = pad + 116
    for i, (big, lbl, color) in enumerate(cols):
        cx = pad + 28 + cw * i + cw / 2
        text_r((cx, y_stat), big, f_stat, color, anchor='ma')
        text_r((cx, y_stat + 50), lbl, f_statlbl, MUTED, anchor='ma')
        if i:
            lx = pad + 28 + cw * i
            d.line([lx, y_stat + 4, lx, y_stat + 64], fill=LINE, width=1)

    # ── table header ──
    ty = pad + header_h + 22
    cx_date, cx_pick = pad + 30, pad + 150
    cx_starts = cx_pick + 340
    cx_line, cx_stake, cx_towin, cx_res = W - 470, W - 360, W - 215, W - pad - 28
    cx_book = (cx_starts + cx_line) // 2
    text_r((cx_date, ty), "DATE", f_hdr, MUTED)
    text_r((cx_pick, ty), "PICK", f_hdr, MUTED)
    text_r((cx_starts, ty), "STARTS", f_hdr, MUTED, anchor='ma')
    text_r((cx_book, ty), "BOOK", f_hdr, MUTED, anchor='ma')
    text_r((cx_line, ty), "LINE", f_hdr, MUTED, anchor='ma')
    text_r((cx_stake, ty), "STAKE", f_hdr, MUTED, anchor='ma')
    text_r((cx_towin, ty), "TO WIN", f_hdr, MUTED, anchor='ma')
    text_r((cx_res, ty), "RESULT", f_hdr, MUTED, anchor='ra')
    d.line([pad + 28, ty + 26, W - pad - 28, ty + 26], fill=LINE, width=1)

    # ── rows ──
    y = ty + 40
    for i, (_, r) in enumerate(df.iterrows()):
        d.rectangle([pad + 12, y, W - pad - 12, y + row_h], fill=ROW_A if i % 2 == 0 else ROW_B)
        res = str(r.get('Result', '')).upper()
        rc = GREEN if res == 'WIN' else RED if res == 'LOSS' else AMBER if res == 'PENDING' else MUTED
        # accent bar
        d.rectangle([pad + 12, y, pad + 16, y + row_h], fill=rc)

        ts_s = str(r.get('Timestamp', ''))
        text_r((cx_date, y + 16), ts_s[5:10], f_cell, TEXT)        # MM-DD
        text_r((cx_date, y + 42), ts_s[11:16], f_match, MUTED)     # HH:MM

        pick = str(r.get('Pick', ''))[:26]
        text_r((cx_pick, y + 13), pick, f_pick, TEXT)
        match = str(r.get('Matchup', ''))
        if len(match) > 30:
            match = match[:28] + '…'
        text_r((cx_pick, y + 44), match, f_match, MUTED)

        # STARTS: real match start (ET) from Kalshi, mirroring the DATE cell style.
        ms = None if getattr(args, 'no_times', False) else match_start_et(r.get('Ticker'))
        if ms is not None:
            text_r((cx_starts, y + 16), ms.strftime('%b %d'), f_cell, TEXT, anchor='ma')
            t_line = ms.strftime('%I:%M%p').lstrip('0').lower()  # "7:00pm"
            text_r((cx_starts, y + 42), f"{t_line} ET", f_match, MUTED, anchor='ma')
        else:
            text_r((cx_starts, y + 24), "TBD", f_cell, MUTED, anchor='ma')

        # BOOK: which venue the bet was placed on (Kalshi / Polymarket US).
        _vlbl = _venue_label(r)
        _vcolor = ACCENT if _vlbl == "Poly US" else KALSHI_GREEN
        text_r((cx_book, y + 24), _vlbl, f_cell, _vcolor, anchor='ma')

        line = cents_to_american(entry_price_cents(r))
        text_r((cx_line, y + 24), line, f_mono, TEXT, anchor='ma')
        text_r((cx_stake, y + 24), _stake_str(r.get('Stake'), args.unit), f_mono, TEXT, anchor='ma')

        # TO WIN = payout if this pick wins (Kalshi-style): shares × $1, and the
        # profit over stake. shares = stake / entry price (each contract pays $1).
        try:
            _stk = float(r.get('Stake'))
            _ec = float(entry_price_cents(r))
            if _stk > 0 and _ec > 0:
                _payout = _stk / (_ec / 100.0)      # = shares × $1
                _profit = _payout - _stk
                text_r((cx_towin, y + 13), f"${_payout:,.2f}", f_mono, TEXT, anchor='ma')
                text_r((cx_towin, y + 42), f"+${_profit:,.2f}", f_match, GREEN, anchor='ma')
        except (TypeError, ValueError):
            pass

        if res in ('WIN', 'LOSS', 'VOID'):
            pl = compute_pnl(r)   # source of truth (stored PnL can be stale)
            if pl is None:
                try:
                    pl = float(r.get('PnL'))
                    assert pl == pl
                except (TypeError, ValueError, AssertionError):
                    pl = 0.0
            label = f"{'+' if pl >= 0 else '-'}${abs(pl):,.0f}"
            # WIN/LOSS use the row colour; a void can be ±, so colour it by sign.
            amt_color = rc if res in ('WIN', 'LOSS') else (GREEN if pl >= 0 else RED)
            text_r((cx_res, y + 13), res, f_cell, rc, anchor='ra')
            text_r((cx_res, y + 42), label, f_match, amt_color, anchor='ra')
        else:
            text_r((cx_res, y + 24), res or '—', f_cell, rc, anchor='ra')
        y += row_h

    # ── big faint "icybay" watermark (diagonal, drawn over everything) ──
    wm = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(wm).text((W / 2, H / 2), "icybay", font=_font('bold', 168),
                            fill=(255, 255, 255, 16), anchor='mm')
    wm = wm.rotate(22, resample=Image.BICUBIC, center=(W / 2, H / 2))
    img = Image.alpha_composite(img.convert('RGBA'), wm).convert('RGB')
    return img


def main():
    ap = argparse.ArgumentParser(description="Render ledger bets into a PNG betslip card.")
    ap.add_argument('--settled', action='store_true', help="only graded WIN/LOSS bets")
    ap.add_argument('--pending', action='store_true', help="only PENDING bets")
    ap.add_argument('--wins', action='store_true', help="only winners")
    ap.add_argument('--today', action='store_true', help="only bets logged today")
    ap.add_argument('--date', type=str, help="bets on a date (YYYY-MM-DD)")
    ap.add_argument('--last', type=int, help="the N most recent bets")
    ap.add_argument('--ids', type=str, help="hand-pick ledger row indices, e.g. 0,3,4")
    ap.add_argument('--no-times', action='store_true',
                    help="skip Kalshi match-start lookups (show TBD, fully offline)")
    ap.add_argument('--unit', type=float, help="show stakes as units of this dollar size")
    ap.add_argument('--title', type=str, help="custom card title")
    ap.add_argument('-o', '--out', type=str, default='betslip.png', help="output PNG path")
    args = ap.parse_args()

    df = load_ledger()
    if df.empty:
        print("Ledger is empty — nothing to export.")
        return
    sel = select_rows(df, args)
    if sel.empty:
        print("No bets matched that selection.")
        return

    stats = summarize(sel)
    img = render(sel, stats, args)
    out = os.path.expanduser(args.out)
    img.save(out)
    print(f"🎟️  {len(sel)} bet(s) → {out}")
    print(f"    P/L {'+' if stats['pnl'] >= 0 else '-'}${abs(stats['pnl']):,.2f} | "
          f"ROI {stats['roi']:+.1f}% | {stats['wins']}-{stats['losses']} | "
          f"win rate {stats['win_rate']:.0f}%"
          + (f" | {stats['pending']} pending" if stats['pending'] else ""))
    # auto-copy to clipboard on macOS so you can paste straight into Discord
    if sys.platform == 'darwin':
        try:
            import subprocess
            osa = 'on run argv\nset the clipboard to (read (POSIX file (item 1 of argv)) as «class PNGf»)\nend run'
            subprocess.run(  # noqa: S603 - fixed executable/script; user path is a separate argv item
                ['/usr/bin/osascript', '-e', osa, os.path.abspath(out)],
                check=True,
                capture_output=True,
            )
            print("    📋 copied to clipboard — paste straight into Discord (Cmd+V)")
        except Exception:
            pass


if __name__ == '__main__':
    main()
