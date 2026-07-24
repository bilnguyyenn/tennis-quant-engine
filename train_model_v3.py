import warnings
import json
import os
import re
import unicodedata
from datetime import datetime

import pandas as pd
import numpy as np
import optuna
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score

from config import FEATURES
from calibration import fit_calibrator, apply_calibrator, fit_blend, apply_blend
import feature_prep

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── TEMPORAL CUTOFFS ──
# Optuna + calibration-fit model train on < T1.
# [T1, T2) is the out-of-sample slice used to fit the calibrator and market blend.
# Production model trains on < T2. [T2, latest] stays untouched as the holdout.
T1 = pd.Timestamp('2025-06-01')
T2 = pd.Timestamp('2026-01-01')

N_OPTUNA_TRIALS = 75
MODELS_DIR = 'models'


def normalize_name(name):
    if not isinstance(name, str): return ""
    name = ''.join(c for c in unicodedata.normalize('NFD', name) if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z\s]', '', name.lower().strip())


def recency_weights(n):
    return np.exp(np.linspace(0, 1.5, n))


def calibration_table(p_pred, y_true, n_bins=10):
    """Decile table: predicted prob vs realized win rate."""
    dfb = pd.DataFrame({'p': p_pred, 'y': y_true})
    dfb['bin'] = pd.cut(dfb['p'], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    rows = []
    for b, grp in dfb.groupby('bin', observed=True):
        if len(grp) == 0: continue
        rows.append({
            'Bin': str(b),
            'N': len(grp),
            'Predicted': round(grp['p'].mean(), 3),
            'Realized': round(grp['y'].mean(), 3),
        })
    return pd.DataFrame(rows)


def safe_metrics(y, p, prefix):
    out = {}
    try:
        out[f'log_loss_{prefix}'] = round(float(log_loss(y, p, labels=[0, 1])), 4)
        out[f'brier_{prefix}'] = round(float(brier_score_loss(y, p)), 4)
        out[f'auc_{prefix}'] = round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) > 1 else None
    except Exception:
        pass
    return out


def train_optuna_model_v3():
    print("🎾 Initializing V14 Quant Optimizer (Dual-Brain + Calibration + Market Blend)...")

    df = pd.read_csv('historical_data.csv')
    df = df.dropna(subset=['Player_A_Won', 'Match_Date', 'Vegas_Implied_Prob_A'])
    df['Match_Date'] = pd.to_datetime(df['Match_Date'])
    df = df.sort_values('Match_Date').reset_index(drop=True)

    # ── MAP HISTORICAL MATCHES TO ATP / WTA ──
    print("🧬 Mapping historical matches to respective tours...")
    tour_map = {}

    if os.path.exists('data_full/atp_players.csv'):
        atp = pd.read_csv('data_full/atp_players.csv', low_memory=False)
        for _, r in atp.iterrows():
            n = normalize_name(f"{r.get('name_first', '')} {r.get('name_last', '')}")
            tour_map[n] = 'ATP'

    if os.path.exists('data_full/wta_players.csv'):
        wta = pd.read_csv('data_full/wta_players.csv', low_memory=False)
        for _, r in wta.iterrows():
            n = normalize_name(f"{r.get('name_first', '')} {r.get('name_last', '')}")
            tour_map[n] = 'WTA'

    df['Tour'] = df['Player_A'].apply(lambda x: tour_map.get(normalize_name(x), 'ATP'))

    atp_df = df[df['Tour'] == 'ATP'].copy()
    wta_df = df[df['Tour'] == 'WTA'].copy()

    print(f"✅ Separated Data: {len(atp_df):,} ATP matches | {len(wta_df):,} WTA matches")

    os.makedirs(MODELS_DIR, exist_ok=True)
    all_metadata = {}

    def train_tour_model(tour_df, tour_label):
        print(f"\n{'='*60}")
        print(f"🚀 TRAINING SPECIALIZED {tour_label} MODEL")
        print(f"{'='*60}")

        X_raw = tour_df[FEATURES]
        y = tour_df['Player_A_Won'].astype(int)
        dates = tour_df['Match_Date']
        p_market = tour_df['Vegas_Implied_Prob_A'].astype(float)

        opt_mask = dates < T1                      # Optuna + calibration-fit model
        cal_mask = (dates >= T1) & (dates < T2)    # calibrator/blend fitting slice
        prod_mask = dates < T2                     # production model
        hold_mask = dates >= T2                    # untouched holdout

        # Freeze imputation medians on the production slice only (no holdout leak),
        # then build the model matrix: imputed FEATURES + a Data_Missing_Frac flag.
        impute_medians = feature_prep.fit_medians(X_raw[prod_mask])
        X = feature_prep.prepare(X_raw, impute_medians)

        print(f"📅 Splits: optuna<{T1.date()} n={opt_mask.sum():,} | "
              f"calib [{T1.date()},{T2.date()}) n={cal_mask.sum():,} | "
              f"holdout >={T2.date()} n={hold_mask.sum():,}")

        X_opt, y_opt = X[opt_mask], y[opt_mask]
        tscv = TimeSeriesSplit(n_splits=3)

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 300, 1000, step=50),
                'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
                'max_depth': trial.suggest_int('max_depth', 4, 8),
                'min_child_weight': trial.suggest_int('min_child_weight', 10, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 0.95),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 1.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 1.0, log=True),
                'tree_method': 'hist',
                'n_jobs': -1,
                'random_state': 42,
                'eval_metric': 'logloss'
            }

            cv_log_losses = []
            for train_index, val_index in tscv.split(X_opt):
                X_cv_train, X_cv_val = X_opt.iloc[train_index], X_opt.iloc[val_index]
                y_cv_train, y_cv_val = y_opt.iloc[train_index], y_opt.iloc[val_index]

                model = XGBClassifier(**params)
                model.fit(X_cv_train, y_cv_train, sample_weight=recency_weights(len(X_cv_train)))
                preds = model.predict_proba(X_cv_val)
                cv_log_losses.append(log_loss(y_cv_val, preds))

            return np.mean(cv_log_losses)

        print(f"🧠 Running Optuna ({N_OPTUNA_TRIALS} trials) for {tour_label}...")
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))

        def _progress_callback(study, trial):
            n = trial.number + 1
            if n % 10 == 0 or n == 1:
                print(f"   {tour_label} Trial {n:>2}/{N_OPTUNA_TRIALS}  |  best log-loss: {study.best_value:.4f}")

        study.optimize(objective, n_trials=N_OPTUNA_TRIALS, n_jobs=1, callbacks=[_progress_callback])

        final_params = dict(study.best_params)
        final_params.update({'tree_method': 'hist', 'n_jobs': -1, 'random_state': 42, 'eval_metric': 'logloss'})
        final_params['n_estimators'] = min(int(final_params['n_estimators'] * 1.3), 1200)

        # ── STEP 1: calibration-fit model (< T1) → OOS predictions on [T1, T2) ──
        print(f"\n🌡️  Fitting calibrator + market blend on [{T1.date()}, {T2.date()})...")
        cal_model = XGBClassifier(**final_params)
        cal_model.fit(X_opt, y_opt, sample_weight=recency_weights(len(X_opt)))

        p_raw_cal_slice = cal_model.predict_proba(X[cal_mask])[:, 1]
        y_cal_slice = y[cal_mask].values
        mkt_cal_slice = p_market[cal_mask].values

        calibrator = fit_calibrator(p_raw_cal_slice, y_cal_slice)
        p_cal_slice = apply_calibrator(p_raw_cal_slice, calibrator)
        blend = fit_blend(p_cal_slice, mkt_cal_slice, y_cal_slice)

        print(f"   Calibrator: p = sigmoid({calibrator['a']:.3f}·logit(p_raw) + {calibrator['b']:.3f})")
        print(f"   Blend:      α(model)={blend['alpha']:.3f}  β(market)={blend['beta']:.3f}  "
              f"c={blend['intercept']:.3f}  mode={blend.get('mode', 'full')}")
        if blend.get('mode') == 'market_only':
            print("   ⚠️  Fitted α was NEGATIVE (model anti-signal on this slice) — blend clamped to")
            print("      market-only. The model currently adds nothing beyond the closing line;")
            print("      real edge must come from Kalshi-vs-sharp divergence and execution, not the model.")
        elif blend['beta'] > blend['alpha']:
            print("   ℹ️  Market carries more weight than the model — expected; edge comes from the residual.")

        # ── STEP 2: production model (< T2), same hyperparams ──
        print(f"⚖️  Training Final {tour_label} XGBoost Model (< {T2.date()})...")
        best_xgb = XGBClassifier(**final_params)
        best_xgb.fit(X[prod_mask], y[prod_mask], sample_weight=recency_weights(int(prod_mask.sum())))

        # ── STEP 3: holdout evaluation (>= T2) — raw vs calibrated vs blended vs market ──
        X_hold, y_hold = X[hold_mask], y[hold_mask].values
        mkt_hold = p_market[hold_mask].values

        metrics = {}
        if len(y_hold) > 0:
            p_raw_hold = best_xgb.predict_proba(X_hold)[:, 1]
            p_cal_hold = apply_calibrator(p_raw_hold, calibrator)
            p_blend_hold = apply_blend(p_cal_hold, mkt_hold, blend)

            metrics.update(safe_metrics(y_hold, p_raw_hold, 'raw'))
            metrics.update(safe_metrics(y_hold, p_cal_hold, 'cal'))
            metrics.update(safe_metrics(y_hold, p_blend_hold, 'blend'))
            metrics.update(safe_metrics(y_hold, mkt_hold, 'vegas'))
            metrics['holdout_n'] = int(len(y_hold))
            metrics['accuracy_raw'] = round(float(accuracy_score(y_hold, (p_raw_hold > 0.5).astype(int))) * 100, 1)

            print(f"\n📊 {tour_label} Holdout (>= {T2.date()}, n={len(y_hold):,}):")
            print(f"   Log Loss — raw: {metrics.get('log_loss_raw')} | cal: {metrics.get('log_loss_cal')} | "
                  f"blend: {metrics.get('log_loss_blend')} | vegas: {metrics.get('log_loss_vegas')}")
            print(f"   Brier    — raw: {metrics.get('brier_raw')} | cal: {metrics.get('brier_cal')} | "
                  f"blend: {metrics.get('brier_blend')} | vegas: {metrics.get('brier_vegas')}")

            print(f"\n🌡️  {tour_label} Calibration Table (calibrated probs on holdout):")
            print(calibration_table(p_cal_hold, y_hold).to_string(index=False))
        else:
            print("⚠️  No holdout rows after T2 — metrics skipped.")

        # ── STEP 4: persist bundle + legacy artifact ──
        bundle = {
            'version': 3,
            'model': best_xgb,
            'calibrator': calibrator,
            'blend': blend,
            'features': list(FEATURES),
            'feature_columns': list(feature_prep.MODEL_COLUMNS),
            'impute_medians': impute_medians,
            'train_cutoff': str(T2.date()),
            'calibration_window': [str(T1.date()), str(T2.date())],
            'trained_at': datetime.now().isoformat(timespec='seconds'),
            'holdout_metrics': metrics,
        }
        bundle_path = os.path.join(MODELS_DIR, f"{tour_label.lower()}_model_bundle.pkl")
        joblib.dump(bundle, bundle_path)

        # Legacy artifact so older scripts keep working during the transition
        joblib.dump(best_xgb, f"{tour_label.lower()}_ml_model.pkl")

        importances = best_xgb.feature_importances_
        imp_df = pd.DataFrame({
            'Feature': feature_prep.MODEL_COLUMNS,   # FEATURES + Data_Missing_Frac (33)
            'Importance': np.round(importances * 100, 2),
        }).sort_values('Importance', ascending=False).reset_index(drop=True)

        print(f"\n🏆 {tour_label} Feature Importances:")
        print(imp_df.head(10).to_string(index=False))

        all_metadata[tour_label] = {
            'bundle_path': bundle_path,
            'train_cutoff': str(T2.date()),
            'calibration_window': [str(T1.date()), str(T2.date())],
            'trained_at': bundle['trained_at'],
            'calibrator': calibrator,
            'blend': blend,
            'best_params': final_params,
            'holdout_metrics': metrics,
        }

    train_tour_model(atp_df, 'ATP')
    train_tour_model(wta_df, 'WTA')

    with open(os.path.join(MODELS_DIR, 'metadata.json'), 'w') as f:
        json.dump(all_metadata, f, indent=2, default=str)

    print(f"\n✅ Dual-Brain Engine Build Complete!")
    print(f"   Bundles: {MODELS_DIR}/atp_model_bundle.pkl, {MODELS_DIR}/wta_model_bundle.pkl")
    print(f"   Metadata: {MODELS_DIR}/metadata.json (train_cutoff anchors the backtest window)")


if __name__ == "__main__":
    train_optuna_model_v3()
