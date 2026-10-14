"""Offline V3 context candidates and risk-score inference; no diagnostic claims."""
import numpy as np
import pandas as pd

from ecg_core import case_parts, reconstruct
from ecg_v2 import FEATURES_V2, temporal_features, reconstruct_temporal as reconstruct_v2

CANDIDATES = [('temporal_r2_p01', 2, .01), ('temporal_r4_p01', 4, .01),
              ('temporal_r4_p1', 4, .1), ('temporal_r8_p01', 8, .01), ('temporal_r8_p1', 8, .1)]


def reconstruct_temporal(observed, mask, radius, penalty):
    if not isinstance(radius, (int, np.integer)) or radius not in (2, 4, 8) or penalty not in (.01, .1):
        raise ValueError('Supported radius: 2/4/8; ridge multiplier: .01/.1')
    if radius == 2:
        return reconstruct_v2(observed, mask, radius, penalty)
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
        raise ValueError('Nonfinite V3 reconstruction')
    return filled, residual


def decode_scores(prediction, target):
    prediction = np.asarray(prediction, dtype=float)
    if target == 'log':
        with np.errstate(over='ignore', invalid='ignore'):
            prediction = .01 * np.expm1(prediction)
    elif target != 'mae':
        raise ValueError('Unknown risk target')
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite risk score')
    return np.maximum(0, prediction)


def predict_v3(observed, mask, bundle):
    """Apply only a trusted local bundle, with its frozen nominal-80% threshold."""
    _, start, end, _ = case_parts(observed, mask)
    if end - start not in (20, 50, 100) or start < 50 or end > 950:
        raise ValueError('V3 supports 0.2/0.5/1.0-second gaps with at least 0.5-second edge margins')
    if bundle['features'] != FEATURES_V2 or tuple(bundle['config']) not in CANDIDATES:
        raise ValueError('Incompatible V3 bundle')
    base = reconstruct(observed, mask, bundle['global_models'])
    _, radius, penalty = bundle['config']
    filled, residual = reconstruct_temporal(observed, mask, radius, penalty)
    values = temporal_features(observed, mask, base, filled, residual)
    prediction = bundle['system_risk_model'].predict(pd.DataFrame([values], columns=FEATURES_V2))
    risk = float(decode_scores(prediction, bundle['system_risk_target'])[0])
    threshold = float(bundle['thresholds']['system']['0.8'])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Invalid V3 threshold')
    return {'reconstruction': filled, 'risk': risk, 'threshold': threshold, 'accepted': risk <= threshold}
