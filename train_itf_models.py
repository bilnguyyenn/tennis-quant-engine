"""Train the heavy ITF models (ITF-M, ITF-W) on itf_historical_data.csv.

Same 32-feature architecture as the ATP/WTA models, with two differences:
  • no market blend — ITF has no odds, so the calibrated model prob IS the fair
    value (there is no closing line to blend toward).
  • the decisive validation is model-vs-ELO-ALONE on a held-out time slice:
    does adding 31 features beat the ITF Elo we already built? If not, the Elo
    fair value stays and the heavy models aren't worth wiring in.

  python train_itf_models.py

Saves models/itf-m_model_bundle.pkl, models/itf-w_model_bundle.pkl (bundle format
matches the main models so feature_prep.model_matrix works), and prints the
heavy-vs-Elo comparison.
"""

import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score

from config import FEATURES
from calibration import fit_calibrator, apply_calibrator
import feature_prep

DATA = 'itf_historical_data.csv'
MODELS_DIR = 'models'
PARAMS = dict(n_estimators=700, max_depth=4, learning_rate=0.02, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=60, reg_alpha=0.01, reg_lambda=1.0,
              tree_method='hist', n_jobs=-1, random_state=42, eval_metric='logloss')


def elo_prob(elo_diff):
    """Pure-Elo win prob for player A from the Elo_Diff feature (already A-B, clipped)."""
    return 1.0 / (1.0 + 10.0 ** (-np.asarray(elo_diff, dtype=float) / 400.0))


def train_tour(df, tour):
    sub = df[df['Tour'] == tour].sort_values('Match_Date').reset_index(drop=True)
    if len(sub) < 2000:
        print(f"⚠️ {tour}: only {len(sub)} rows — skipping."); return None
    dates = pd.to_datetime(sub['Match_Date'])
    T1, T2 = dates.quantile(0.70), dates.quantile(0.85)
    opt_m = (dates < T1).values
    cal_m = ((dates >= T1) & (dates < T2)).values
    prod_m = (dates < T2).values
    hold_m = (dates >= T2).values

    X_raw, y = sub[FEATURES], sub['Player_A_Won'].astype(int).values
    medians = feature_prep.fit_medians(X_raw[prod_m])
    X = feature_prep.prepare(X_raw, medians)

    # calibration-fit model on < T1, calibrate on [T1,T2)
    cal_model = XGBClassifier(**PARAMS).fit(X[opt_m], y[opt_m])
    calibrator = fit_calibrator(cal_model.predict_proba(X[cal_m])[:, 1], y[cal_m])

    # production model on < T2
    model = XGBClassifier(**PARAMS).fit(X[prod_m], y[prod_m])

    # ---- decisive validation on the held-out slice: heavy model vs Elo-alone ----
    yh = y[hold_m]
    p_model = apply_calibrator(model.predict_proba(X[hold_m])[:, 1], calibrator)
    p_elo = elo_prob(sub.loc[hold_m, 'Elo_Diff'].values)
    metrics = {
        'holdout_n': int(hold_m.sum()),
        'log_loss_model': round(float(log_loss(yh, p_model)), 4),
        'log_loss_elo': round(float(log_loss(yh, np.clip(p_elo, 1e-6, 1 - 1e-6))), 4),
        'brier_model': round(float(brier_score_loss(yh, p_model)), 4),
        'brier_elo': round(float(brier_score_loss(yh, p_elo)), 4),
        'auc_model': round(float(roc_auc_score(yh, p_model)), 4),
        'auc_elo': round(float(roc_auc_score(yh, p_elo)), 4),
        'acc_model': round(float(accuracy_score(yh, (p_model > 0.5))) * 100, 1),
    }
    beats = metrics['log_loss_model'] < metrics['log_loss_elo'] - 1e-4
    print(f"\n📊 {tour} holdout (n={metrics['holdout_n']:,}) — heavy model vs Elo-alone:")
    print(f"   log loss : model {metrics['log_loss_model']}  vs  Elo {metrics['log_loss_elo']}")
    print(f"   brier    : model {metrics['brier_model']}  vs  Elo {metrics['brier_elo']}")
    print(f"   AUC      : model {metrics['auc_model']}  vs  Elo {metrics['auc_elo']}")
    print(f"   → heavy model {'BEATS Elo ✅ (worth wiring in)' if beats else 'does NOT beat Elo — keep the Elo fair value'}")

    bundle = {
        'version': 3, 'model': model, 'calibrator': calibrator, 'blend': None,
        'features': list(FEATURES), 'feature_columns': list(feature_prep.MODEL_COLUMNS),
        'impute_medians': medians, 'train_cutoff': str(T2.date()),
        'trained_at': pd.Timestamp.now().isoformat(timespec='seconds'),
        'holdout_metrics': metrics, 'tour': tour,
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{tour.lower()}_model_bundle.pkl")
    import joblib
    joblib.dump(bundle, path)
    print(f"   💾 saved {path}")
    return beats


def main():
    if not os.path.exists(DATA):
        print(f"❌ {DATA} not found — run build_itf_dataset.py first."); return
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df):,} ITF rows from {DATA}")
    results = {}
    for tour in ['ITF-M', 'ITF-W']:
        results[tour] = train_tour(df, tour)
    print("\n=== SUMMARY ===")
    for tour, beats in results.items():
        verdict = ('beats Elo → wire model in' if beats else
                   'no gain over Elo → keep Elo fair value') if beats is not None else 'skipped'
        print(f"  {tour}: {verdict}")


if __name__ == "__main__":
    main()
