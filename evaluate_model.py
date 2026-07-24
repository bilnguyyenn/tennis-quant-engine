"""Honest model evaluation on the untouched holdout (matches after train_cutoff).

For each tour, compares four probability sources on the same matches:
  raw model | calibrated | calibrated+market blend | Vegas closing baseline

If the blend doesn't beat Vegas on log loss (CI excluding zero), the model has
no demonstrated edge over the closing line and bet thresholds are doing all
the work — treat backtest profits with suspicion.

Run after every retrain:  python evaluate_model.py
"""

import os
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from config import FEATURES
from calibration import apply_calibrator, apply_blend
from pipeline import load_model_bundle

BOOTSTRAP_N = 10_000


def _normalize(name):
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', name.lower().strip())


def decile_table(p, y, n_bins=10):
    dfb = pd.DataFrame({'p': p, 'y': y})
    dfb['bin'] = pd.cut(dfb['p'], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    rows = []
    for b, grp in dfb.groupby('bin', observed=True):
        if len(grp) == 0:
            continue
        rows.append({'Range': str(b), 'N': len(grp),
                     'Predicted': f"{grp['p'].mean():.3f}",
                     'Realized': f"{grp['y'].mean():.3f}",
                     'Gap': f"{grp['p'].mean() - grp['y'].mean():+.3f}"})
    return pd.DataFrame(rows)


def evaluate(tour, df):
    bundle = load_model_bundle(tour)
    cutoff = bundle.get('train_cutoff')
    if cutoff is None:
        print(f"⚠️ {tour}: legacy model without train_cutoff — evaluating on 2026+ as fallback")
        cutoff = '2026-01-01'
    cutoff = pd.Timestamp(cutoff)

    sub = df[(df['Tour'] == tour) & (df['Match_Date'] > cutoff)]
    if sub.empty:
        print(f"⚠️ {tour}: no holdout rows after {cutoff.date()}")
        return

    import feature_prep
    X = feature_prep.model_matrix(sub[FEATURES], bundle)
    y = sub['Player_A_Won'].astype(int).values
    mkt = sub['Vegas_Implied_Prob_A'].astype(float).values

    p_raw = bundle['model'].predict_proba(X)[:, 1]
    p_cal = apply_calibrator(p_raw, bundle.get('calibrator'))
    p_blend = apply_blend(p_cal, mkt, bundle.get('blend'))

    print(f"\n{'='*72}")
    print(f"📊 {tour} HOLDOUT — matches after {cutoff.date()} (n={len(y):,})")
    print(f"{'='*72}")
    print(f"{'Source':<22} {'LogLoss':>8} {'Brier':>8} {'AUC':>8}")
    for label, p in [('Raw model', p_raw), ('Calibrated', p_cal),
                     ('Calibrated+Blend', p_blend), ('Vegas closing line', mkt)]:
        auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float('nan')
        print(f"{label:<22} {log_loss(y, p, labels=[0,1]):>8.4f} {brier_score_loss(y, p):>8.4f} {auc:>8.4f}")

    # Bootstrap CI on per-match log-loss difference: blend - vegas (negative = blend better)
    ll_blend = -(y * np.log(np.clip(p_blend, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p_blend, 1e-9, 1)))
    ll_vegas = -(y * np.log(np.clip(mkt, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - mkt, 1e-9, 1)))
    diff = ll_blend - ll_vegas
    rng = np.random.default_rng(42)
    boots = rng.choice(diff, size=(BOOTSTRAP_N, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nBlend vs Vegas log-loss diff: {diff.mean():+.5f}  (95% CI {lo:+.5f} … {hi:+.5f})")
    if hi < 0:
        print("✅ Blend beats the closing line with statistical significance.")
    elif lo > 0:
        print("🛑 Blend is significantly WORSE than the closing line — do not bet this model.")
    else:
        print("⚠️ Not statistically distinguishable from the closing line on this sample.")

    print(f"\nCalibration deciles (calibrated probs):")
    print(decile_table(p_cal, y).to_string(index=False))


def main():
    df = pd.read_csv('historical_data.csv')
    df = df.dropna(subset=['Player_A_Won', 'Match_Date', 'Vegas_Implied_Prob_A'])
    df['Match_Date'] = pd.to_datetime(df['Match_Date'])

    tour_map = {}
    for path, tour in [('data_full/atp_players.csv', 'ATP'), ('data_full/wta_players.csv', 'WTA')]:
        if os.path.exists(path):
            pl = pd.read_csv(path, low_memory=False)
            for _, r in pl.iterrows():
                tour_map[_normalize(f"{r.get('name_first', '')} {r.get('name_last', '')}")] = tour
    df['Tour'] = df['Player_A'].apply(lambda x: tour_map.get(_normalize(x), 'ATP'))

    for tour in ['ATP', 'WTA']:
        evaluate(tour, df)


if __name__ == "__main__":
    main()
