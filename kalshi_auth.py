"""Read-only authenticated Kalshi client: account balance + real fill prices.

Strictly read-only — there is deliberately NO order-placement code here
(ROADMAP gates that on 50+ settled bets of positive CLV evidence).

Credentials never live in strategy_config.json. Two ways to provide them,
checked in order:

1. Environment variables:
     KALSHI_API_KEY_ID        — the API key id from kalshi.com → Settings → API
     KALSHI_PRIVATE_KEY_PATH  — path to the RSA private key file Kalshi gave you

2. Local files in this folder (both git-ignored):
     kalshi_credentials.json  — {"api_key_id": "...", "private_key_path": "kalshi_private_key.txt"}
     kalshi_private_key.txt   — the key file downloaded from Kalshi, dropped in as-is
   A relative private_key_path is resolved against this folder.

Auth scheme (Kalshi API v2): each request is signed with RSA-PSS/SHA256 over
"<timestamp_ms><METHOD><path>" and sent as KALSHI-ACCESS-* headers.
"""

import base64
import datetime
import json
import os

import requests

API_BASE = "https://api.elections.kalshi.com"
API_PREFIX = "/trade-api/v2"

_HERE = os.path.dirname(os.path.abspath(__file__))
_CRED_FILE = os.path.join(_HERE, "kalshi_credentials.json")


def _credentials():
    """(api_key_id, private_key_pem_bytes) or None. Never raises."""
    try:
        key_id = os.environ.get("KALSHI_API_KEY_ID")
        path = os.environ.get("KALSHI_PRIVATE_KEY_PATH")
        if not (key_id and path):
            with open(_CRED_FILE) as f:
                cfg = json.load(f)
            key_id = (cfg.get("api_key_id") or "").strip()
            path = (cfg.get("private_key_path") or "").strip()
            if not key_id or "PASTE" in key_id.upper():
                return None
        path = os.path.expanduser(path)
        if not os.path.isabs(path):
            path = os.path.join(_HERE, path)
        with open(path, "rb") as f:
            return key_id, f.read()
    except (OSError, ValueError):
        return None


def is_configured():
    return _credentials() is not None


def _load_private_key(pem_bytes):
    from cryptography.hazmat.primitives import serialization
    return serialization.load_pem_private_key(pem_bytes, password=None)


def _signed_headers(method, path):
    """KALSHI-ACCESS-* headers for one request. path includes the API prefix."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    key_id, pem_bytes = _credentials()
    key = _load_private_key(pem_bytes)
    ts_ms = str(int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000))
    msg = (ts_ms + method.upper() + path).encode("utf-8")
    sig = key.sign(
        msg,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode("utf-8"),
        "KALSHI-ACCESS-TIMESTAMP": ts_ms,
        "Content-Type": "application/json",
    }


def _get(path, params=None, timeout=15):
    """Authenticated GET. path is relative to the API prefix, e.g. '/portfolio/balance'."""
    full_path = API_PREFIX + path
    r = requests.get(API_BASE + full_path, params=params,
                     headers=_signed_headers("GET", full_path), timeout=timeout)
    r.raise_for_status()
    return r.json()


def get_balance():
    """Account balance in dollars, or None when not configured / on error."""
    if not is_configured():
        return None
    try:
        data = _get("/portfolio/balance")
        return float(data.get("balance", 0)) / 100.0  # API returns cents
    except Exception as e:
        print(f"⚠️ kalshi_auth: balance fetch failed ({e})")
        return None


def get_fills(ticker=None, limit=200):
    """Recent fills: list of {'ticker', 'side', 'price_cents', 'count', 'created_time'}.

    Returns [] when not configured / on error. price_cents is the price paid
    for YOUR side of the contract (no_price for 'no' fills). count may be
    fractional (Kalshi reports fractional contracts as count_fp).
    """
    if not is_configured():
        return []
    try:
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        data = _get("/portfolio/fills", params=params)
        out = []
        for f in data.get("fills", []):
            side = f.get("side", "yes")
            # Older payloads: integer cents in yes_price/no_price.
            # Current payloads: dollar strings in yes_price_dollars/no_price_dollars.
            price = f.get("yes_price") if side == "yes" else f.get("no_price")
            if price is None:
                dollars = f.get("yes_price_dollars") if side == "yes" else f.get("no_price_dollars")
                if dollars is not None:
                    price = float(dollars) * 100.0
            if price is None:
                continue
            count = f.get("count")
            if count is None:
                count = f.get("count_fp", 0)
            out.append({
                "ticker": f.get("ticker", ""),
                "side": side,
                "price_cents": float(price),
                "count": float(count or 0),
                "created_time": f.get("created_time", ""),
            })
        return out
    except Exception as e:
        print(f"⚠️ kalshi_auth: fills fetch failed ({e})")
        return []


if __name__ == "__main__":
    if not is_configured():
        print("Not configured. Either paste your key id into kalshi_credentials.json and put")
        print("the downloaded key file next to it as kalshi_private_key.txt, or set the")
        print("KALSHI_API_KEY_ID / KALSHI_PRIVATE_KEY_PATH environment variables.")
    else:
        bal = get_balance()
        print(f"Balance: ${bal:.2f}" if bal is not None else "Balance fetch failed.")
        fills = get_fills()
        print(f"Recent fills: {len(fills)}")
        for f in fills[:10]:
            print(f"  {f['created_time']} {f['ticker']} {f['side']} ×{f['count']} @ {f['price_cents']:.0f}¢")
