"""V2 offline temporal ridge; missing target values never enter the design."""
import numpy as np
import pandas as pd

from ecg_core import FEATURES, case_parts, feature_vector, reconstruct

FEATURES_V2 = FEATURES + ['temporal_observed_mae', 'temporal_observed_p95',
                          'temporal_local_disagreement']
CANDIDATES = [('local_ridge', 0, .001), ('temporal_r1_p001', 1, .001),
              ('temporal_r1_p01', 1, .01), ('temporal_r2_p001', 2, .001),
              ('temporal_r2_p01', 2, .01)]


def reconstruct_temporal(observed, mask, radius, penalty):
    if not isinstance(radius, (int, np.integer)) or radius not in (1, 2) or penalty not in (.001, .01):
        raise ValueError('Supported radius: 1/2, ridge multiplier: .001/.01')
    lead, start, end, keep = case_parts(observed, mask)
    other = np.delete(observed, lead, axis=1)
    indices = np.arange(len(other))
    design = np.column_stack([other[np.clip(indices + lag, 0, len(other) - 1)]
                              for lag in range(-radius, radius + 1)] + [np.ones(len(other))])
    keep[:radius] = False
    keep[-radius:] = False
    train = design[keep]
    xtx = train.T @ train
    scale = max(float(np.trace(xtx[:-1, :-1]) / (xtx.shape[0] - 1) * penalty), 1e-10)
    regularizer = np.eye(xtx.shape[0]) * scale
    regularizer[-1, -1] = 0
    beta = np.linalg.solve(xtx + regularizer, train.T @ observed[keep, lead])
    filled = observed.copy()
    filled[start:end, lead] = design[start:end] @ beta
    residual = np.abs(train @ beta - observed[keep, lead])
    if not np.isfinite(filled).all() or not np.isfinite(residual).all():
        raise ValueError('Nonfinite temporal reconstruction')
    return filled, residual


def temporal_features(observed, mask, base, filled, residual):
    features = feature_vector(observed, mask, base)
    return np.r_[features, residual.mean(), np.quantile(residual, .95),
                 np.abs(filled[mask] - base['local_ridge'][mask]).mean()]


def predict_v2(observed, mask, bundle):
    """Apply a trusted locally trained bundle; acceptance is not clinical clearance."""
    _, start, end, _ = case_parts(observed, mask)
    if end - start not in (20, 50, 100) or start < 50 or end > 950:
        raise ValueError('V2 supports 0.2/0.5/1.0-second gaps with at least 0.5-second edge margins')
    base = reconstruct(observed, mask, bundle['global_models'])
    _, radius, penalty = bundle['config']
    if radius:
        filled, residual = reconstruct_temporal(observed, mask, radius, penalty)
        values = temporal_features(observed, mask, base, filled, residual)
        columns = FEATURES_V2
    else:
        filled = base['local_ridge']
        values = feature_vector(observed, mask, base)
        columns = FEATURES
    if bundle['features'] != columns:
        raise ValueError('Incompatible V2 features')
    prediction = bundle['system_risk_model'].predict(pd.DataFrame([values], columns=columns))[0]
    risk = float(max(0, .01 * np.expm1(prediction)))
    threshold = float(bundle['thresholds']['system']['0.8'])
    if not np.isfinite([risk, threshold]).all():
        raise ValueError('Nonfinite V2 score or threshold')
    return {'reconstruction': filled, 'risk': risk, 'threshold': threshold, 'accepted': risk <= threshold}
