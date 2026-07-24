# Data sources and usage boundaries

This repository contains source code, not a grant of rights to third-party
data. Generated CSV files, trained models, caches, logs, and personal ledgers
are intentionally excluded from Git.

## Jeff Sackmann / Tennis Abstract match data

`download_data.py` expects the file layout historically published by the
`JeffSackmann/tennis_atp` and `JeffSackmann/tennis_wta` repositories.

The upstream license statement identifies the tennis databases, files, and
algorithms as **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International (CC BY-NC-SA 4.0)**:

- Attribution is required.
- Commercial use is not permitted without separate permission.
- Adapted datasets must be shared under the same license.

Canonical source: <https://github.com/JeffSackmann>

License text: <https://creativecommons.org/licenses/by-nc-sa/4.0/>

The canonical ATP/WTA repository URLs returned HTTP 404 during the July 24,
2026 release audit. The downloader therefore validates both sources before
writing files and supports an authorized compatible mirror through
`TENNIS_ATP_BASE_URL`, `TENNIS_WTA_BASE_URL`, `--atp-base`, and `--wta-base`.
Confirm a mirror's provenance and license before using it.

## Live pages and odds sources

The engine can retrieve information from Tennis Abstract, TennisTonic,
TennisExplorer, ATP Tour, tennis-data.co.uk, Kalshi, Polymarket, Pinnacle, and
The Odds API. Each provider controls its own data and terms.

- The scraper does not request Tennis Abstract's `/jsfrags/`, `/jsmatches/`,
  or `/jsplayers/` paths, which are disallowed by its published `robots.txt`.
- Requests use timeouts and the update workflows include delays where bulk
  access occurs.
- Do not redistribute scraped pages or provider datasets unless their terms
  permit it.
- API keys and account data remain local and are excluded by `.gitignore`.

Before operating this software at scale or for monetary gain, review each
provider's current terms and obtain permission where required. This document
is a technical provenance notice, not legal advice.
