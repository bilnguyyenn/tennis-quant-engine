"""Single, shared feature-preparation step for train / serve / backtest / eval.

Replaces the previously divergent `fillna(0)` calls scattered across
train_model_v3.py, pipeline.py, daily_backtest.py, evaluate_model.py and app.py.
Two improvements over the bare fillna(0):

  1. Missing FEATURES are filled with medians frozen at TRAIN time (stored in the
     model bundle), so serving uses the exact same fill values — no train/serve
     skew, and "0" is no longer assumed to mean "evenly matched".
  2. A Data_Missing_Frac column is appended (row-wise fraction of FEATURES that
     were missing) so the model can learn to discount matches with sparse inputs.
     On the main tour missingness is ~1%, so this is mild; it matters most for
     obscure / ITF players who lack full stat coverage.

Backward compatible: model_matrix() falls back to legacy FEATURES.fillna(0) for
old bundles that predate the frozen medians, so nothing breaks before a retrain.
"""

import pandas as pd

from config import FEATURES

MISSING_FLAG = 'Data_Missing_Frac'
MODEL_COLUMNS = list(FEATURES) + [MISSING_FLAG]


def fit_medians(X):
    """Per-feature medians (plain-float dict) from a training feature frame."""
    med = X.reindex(columns=FEATURES).astype(float).median(numeric_only=True)
    return {f: (float(med[f]) if pd.notna(med[f]) else 0.0) for f in FEATURES}


def prepare(X, medians):
    """Impute FEATURES with frozen medians and append the row-wise missing frac.

    Returns a DataFrame with columns MODEL_COLUMNS, in fixed order, no NaNs.
    """
    Xf = X.reindex(columns=FEATURES).astype(float)
    frac = Xf.isna().mean(axis=1)
    Xf = Xf.fillna(medians).fillna(0.0)        # 0.0 only for features missing a median
    Xf[MISSING_FLAG] = frac.values
    return Xf[MODEL_COLUMNS]


def model_matrix(X, bundle):
    """Feature matrix in exactly the shape this bundle's model expects.

    New bundles (carrying 'feature_columns' + 'impute_medians') get the imputed
    medians + missing-fraction flag; legacy bundles fall back to the old
    FEATURES.fillna(0) so existing models keep working until retrained.
    """
    cols = bundle.get('feature_columns')
    medians = bundle.get('impute_medians')
    if cols and medians is not None:
        return prepare(X, medians).reindex(columns=cols)
    return X.reindex(columns=FEATURES).astype(float).fillna(0.0)
