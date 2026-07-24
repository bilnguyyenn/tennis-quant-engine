"""One-command refresh: data → dataset → models → strategy → backtest.

    python update_all.py              # full refresh (~45-90 min, mostly training)
    python update_all.py --data-only  # just refresh raw data (no rebuild/retrain)
    python update_all.py --no-opt     # skip threshold re-optimization

Steps (later steps depend on earlier ones; the chain stops on critical failure):
  1. Sackmann match CSVs (current year, via download_data.py)
  2. tennis-data.co.uk closing odds (current year XLSX → data/{tour}_odds_{year}.csv)
  3. Tennis Abstract Elo + rankings refresh (best-effort scrapes; chain continues on failure)
  4. build_dataset.py   (rebuild historical_data.csv, ~20-60 min)
  5. train_model_v3.py  (retrain + recalibrate, ~15-40 min)
  6. optimize_strategy.py (walk-forward thresholds; only writes config if validation passes)
  7. daily_backtest.py  (final out-of-sample report)
"""

import argparse
import io
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd
import requests

import notify

CURRENT_YEAR = datetime.now().year

TD_URLS = {
    'atp': f"http://www.tennis-data.co.uk/{CURRENT_YEAR}/{CURRENT_YEAR}.xlsx",
    'wta': f"http://www.tennis-data.co.uk/{CURRENT_YEAR}w/{CURRENT_YEAR}.xlsx",
}


_step_warnings = []


def run_step(label, args, critical=True):
    print(f"\n{'='*70}\n▶️  {label}\n{'='*70}")
    t0 = time.time()
    result = subprocess.run([sys.executable] + args)
    mins = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f"\n❌ {label} FAILED (exit {result.returncode}) after {mins:.1f} min.")
        if critical:
            print("⛔ Stopping the chain — later steps depend on this one.")
            notify.post_failure(label, f"Exit code {result.returncode} after {mins:.1f} min — chain stopped.")
            sys.exit(result.returncode)
        print("↪️  Non-critical — continuing.")
        _step_warnings.append(f"⚠️ {label} failed (non-critical) — its data is now stale.")
        return False
    print(f"✅ {label} done in {mins:.1f} min.")
    return True


def refresh_closing_odds():
    """Download current-year tennis-data.co.uk odds and convert to the CSV
    format build_dataset.py expects (same columns as the XLSX sheet)."""
    print(f"\n{'='*70}\n▶️  tennis-data.co.uk closing odds ({CURRENT_YEAR})\n{'='*70}")
    ok = True
    for tour, url in TD_URLS.items():
        dest = f"data/{tour}_odds_{CURRENT_YEAR}.csv"
        for attempt in range(3):  # the site is slow; be patient
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=180)
                r.raise_for_status()
                df = pd.read_excel(io.BytesIO(r.content))
                df.to_csv(dest, index=False)
                dates = pd.to_datetime(df['Date'], errors='coerce')
                print(f"   ✅ {dest}: {len(df):,} matches, through {dates.max().date()}")
                break
            except Exception as e:
                if attempt < 2:
                    print(f"   ⏳ {dest}: {type(e).__name__}, retrying...")
                    time.sleep(5)
                else:
                    print(f"   ❌ {dest}: {e} — keeping the existing file.")
                    _step_warnings.append(f"⚠️ Closing-odds download failed for {tour.upper()} — odds file is stale.")
                    ok = False
    return ok


def main():
    ap = argparse.ArgumentParser(description="Full data + model + strategy refresh")
    ap.add_argument("--data-only", action="store_true", help="refresh raw data, skip rebuild/retrain")
    ap.add_argument("--no-opt", action="store_true", help="skip strategy re-optimization")
    ap.add_argument("--skip-scrapes", action="store_true", help="skip TA Elo / rankings scrapes")
    args = ap.parse_args()

    t0 = time.time()
    print(f"🔄 FULL REFRESH started {datetime.now():%Y-%m-%d %H:%M}")

    # 1. Sackmann match data (current year files are re-downloaded)
    run_step("Sackmann match data (current year)", ["download_data.py", "--update"], critical=True)

    # 2. Closing odds
    refresh_closing_odds()

    # 3. Best-effort scrapes (sites change; never block the chain on them)
    if not args.skip_scrapes:
        run_step("Tennis Abstract Elo ratings", ["update_ta_elo.py"], critical=False)
        run_step("Global rankings (TennisExplorer)", ["update_rankings.py"], critical=False)

    # 3b. ITF Elo (soft-market fair value) — derived straight from the refreshed
    # futures/ITF match files, so it runs in --data-only mode too.
    run_step("ITF Elo ratings (ITF-M / ITF-W)", ["itf_elo.py"], critical=False)

    if args.data_only:
        print(f"\n🏁 Data refresh complete in {(time.time()-t0)/60:.1f} min."
              f" Run without --data-only to rebuild + retrain.")
        return

    # 4-7. Rebuild → retrain → re-optimize → report
    run_step("Rebuild dataset (build_dataset.py)", ["build_dataset.py"], critical=True)
    run_step("Retrain models (train_model_v3.py)", ["train_model_v3.py"], critical=True)
    run_step("Evaluate vs closing line (evaluate_model.py)", ["evaluate_model.py"], critical=False)
    if not args.no_opt:
        run_step("Walk-forward strategy optimization", ["optimize_strategy.py"], critical=False)
    run_step("Out-of-sample backtest", ["daily_backtest.py"], critical=False)

    # 8. ITF heavy models (soft-market fair value). Independent of the main models;
    # never block the chain on them.
    run_step("Build ITF dataset (build_itf_dataset.py)", ["build_itf_dataset.py"], critical=False)
    run_step("Train ITF models (train_itf_models.py)", ["train_itf_models.py"], critical=False)

    mins_total = (time.time() - t0) / 60
    print(f"\n🏁 FULL REFRESH complete in {mins_total:.1f} min. "
          f"Restart the Streamlit app to pick up the new models.")

    # Completion alert: optimizer gate result + any stale-data warnings
    summary = [f"Full refresh finished in {mins_total:.0f} min."]
    try:
        import json as _json
        with open('strategy_config.json') as _f:
            _prov = _json.load(_f).get('provenance', {})
        summary.append(f"Strategy config: optimized_at {_prov.get('optimized_at')} | "
                       f"entry {_prov.get('entry_mode', '?')} | val yield {_prov.get('val_yield')}% "
                       f"(CI {_prov.get('val_ci_95')}) on {_prov.get('val_window_bets')} bets.")
        if _prov.get('optimized_at', '') < datetime.now().strftime('%Y-%m-%d'):
            summary.append("ℹ️ Optimizer validation gate did NOT pass today — previous thresholds kept (this is the gate working, not a bug).")
    except Exception:
        pass
    summary.extend(_step_warnings)
    notify.post_success("\n".join(summary))


if __name__ == "__main__":
    main()
