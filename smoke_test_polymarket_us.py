"""Smoke test for the Polymarket US client. Run this ONCE on a machine that can
reach the Polymarket US API (the dev sandbox can't), then send me the output.

It checks, in order:
  1. Credentials load + Ed25519 signing.
  2. An authenticated call (account/balance) — confirms the key works.
  3. The public tennis events endpoint — confirms host/path.
  4. Parsing into PolyMatch — confirms the field mapping is right.

Usage:
    python smoke_test_polymarket_us.py
"""

import json

import polymarket_us_client as us


def hr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    hr("1. Credentials + signing")
    creds = us._load_creds()
    print("credentials file found:", bool(creds.get("key_id")))
    h = us._auth_headers("GET", "/v1/account")
    print("signed headers built:", "X-PM-Signature" in h)

    hr("2. Authenticated call (account / balance)")
    for base, path in [(us.API_BASE, "/v1/account"),
                       (us.API_BASE, "/v1/portfolio/balance"),
                       (us.GATEWAY_BASE, "/v1/account")]:
        data = us._get(base, path, auth=True)
        print(f"  GET {base}{path} -> {'OK' if data is not None else 'no/err'}")
        if data is not None:
            print("   ", json.dumps(data, indent=2)[:600])
            break

    hr("3. Public tennis events (raw)")
    events = us._fetch_tennis_events(max_pages=1, page_size=20)
    print("events fetched:", len(events))
    if events:
        ev = events[0]
        print("\n--- sample event (keys) ---")
        print(sorted(ev.keys()))
        # Dump one event fully so the field mapping can be confirmed/tightened.
        print("\n--- sample event (full JSON, first one) ---")
        print(json.dumps(ev, indent=2)[:4000])

    hr("4. Parsed PolyMatch list")
    matches = us.get_tennis_matches(max_pages=2)
    print("parsed matches:", len(matches))
    for m in matches[:10]:
        print(f"  {m.p1_name} ({m.p1_ask_cents}c) vs {m.p2_name} ({m.p2_ask_cents}c) "
              f"| cid={m.condition_id} | start={m.start_time}")

    hr("DONE — send me everything above")


if __name__ == "__main__":
    main()
