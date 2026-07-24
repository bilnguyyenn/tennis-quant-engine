"""Probability calibration and model+market blending.

Shared by training (fit), evaluation, backtesting, and live inference (apply).
Calibrators and blends are stored as plain-float dicts so model bundles stay
portable across sklearn versions.

Probabilities are always handled in the 0-1 range here. Callers working in
percentages must convert at the boundary.
"""

import numpy as np

_EPS = 1e-6


def to_logit(p, eps=_EPS):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def from_logit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_calibrator(p_raw, y):
    """Platt scaling in logit space: sigmoid(a * logit(p_raw) + b).

    Returns {'a': float, 'b': float}. Fit on genuinely out-of-sample
    predictions only — calibrating on training predictions is meaningless.
    """
    from sklearn.linear_model import LogisticRegression

    X = to_logit(p_raw).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
    lr.fit(X, np.asarray(y, dtype=int))
    return {'a': float(lr.coef_[0][0]), 'b': float(lr.intercept_[0])}


def apply_calibrator(p_raw, cal):
    if cal is None:
        return np.asarray(p_raw, dtype=float)
    return from_logit(cal['a'] * to_logit(p_raw) + cal['b'])


def fit_blend(p_model, p_market, y):
    """Logistic blend of calibrated model prob and vig-free market prob.

    sigmoid(alpha*logit(p_model) + beta*logit(p_market) + intercept).
    Returns {'alpha','beta','intercept','mode'} as plain floats/str. Mild L2
    (C=1.0) keeps the coefficients stable on few-thousand-row slices.

    alpha is clamped >= 0: a negative model weight means the fit found the
    model to be anti-signal on this slice, which is overfitting noise — and a
    production blend must never bet AGAINST its own model's information. In
    that case the blend is refit on the market alone (mode='market_only'),
    which is the honest statement that the model adds nothing beyond market.
    """
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    X = np.column_stack([to_logit(p_model), to_logit(p_market)])
    lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    lr.fit(X, y)
    alpha = float(lr.coef_[0][0])

    if alpha < 0.0:
        Xm = to_logit(p_market).reshape(-1, 1)
        lr_m = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
        lr_m.fit(Xm, y)
        return {
            'alpha': 0.0,
            'beta': float(lr_m.coef_[0][0]),
            'intercept': float(lr_m.intercept_[0]),
            'mode': 'market_only',
        }

    return {
        'alpha': alpha,
        'beta': float(lr.coef_[0][1]),
        'intercept': float(lr.intercept_[0]),
        'mode': 'full',
    }


def apply_blend(p_model, p_market, blend):
    """Blend model prob with market prob; passthrough when either is unusable."""
    if blend is None or p_market is None:
        return np.asarray(p_model, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    if p_market.ndim == 0 and not (0.0 < float(p_market) < 1.0):
        return np.asarray(p_model, dtype=float)
    z = (blend['alpha'] * to_logit(p_model)
         + blend['beta'] * to_logit(p_market)
         + blend['intercept'])
    return from_logit(z)
