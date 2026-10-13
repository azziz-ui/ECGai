"""Observable-only ECG gap reconstruction and risk features; all amplitudes in mV."""
import numpy as np

SEED = 20261011
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
FEATURES = ['gap_seconds', 'lead_index', 'observed_residual_mae', 'observed_residual_p95',
            'global_local_disagreement', 'local_linear_disagreement', 'predicted_std',
            'predicted_peak_to_peak', 'boundary_jump', 'observed_target_std',
            'available_gap_rms', 'available_gap_derivative_rms']


def make_case(signal, lead, length, seed):
    x = np.asarray(signal, dtype=float)
    if x.shape != (1000, 12) or not np.isfinite(x).all():
        raise ValueError('Expected a finite 1000 x 12 signal at 100 Hz, in mV.')
    if lead not in range(6, 12) or length not in (20, 50, 100):
        raise ValueError('Supported: V1–V6, gaps of 20/50/100 samples.')
    start = np.random.default_rng(seed).integers(50, 951 - length)
    mask = np.zeros_like(x, dtype=bool)
    mask[start:start + length, lead] = True
    observed = x.copy()
    observed[mask] = np.nan
    return observed, mask


def ridge_from_stats(xtx, xty):
    penalty = max(float(np.trace(xtx[:-1, :-1]) / (len(xty) - 1) * 0.001), 1e-10)
    regularizer = np.eye(len(xty)) * penalty
    regularizer[-1, -1] = 0
    return np.linalg.solve(xtx + regularizer, xty)


def design(x, lead):
    return np.column_stack([np.delete(x, lead, axis=1), np.ones(len(x))])


def fit_global(signals):
    models = {}
    for lead in range(6, 12):
        xtx, xty = np.zeros((12, 12)), np.zeros(12)
        for x in signals:
            a = design(x, lead)
            xtx += a.T @ a
            xty += a.T @ x[:, lead]
        models[lead] = ridge_from_stats(xtx, xty)
    return models


def case_parts(observed, mask):
    if observed.shape != (1000, 12) or mask.shape != observed.shape or mask.dtype != bool:
        raise ValueError('Invalid shape or mask type.')
    leads = np.flatnonzero(mask.any(axis=0))
    if len(leads) != 1 or leads[0] not in range(6, 12):
        raise ValueError('Mask must cover exactly one precordial lead.')
    lead = int(leads[0])
    missing = np.flatnonzero(mask[:, lead])
    start, end = int(missing[0]), int(missing[-1]) + 1
    if len(missing) != end - start or start < 10 or end > 990:
        raise ValueError('Expected one interior contiguous gap.')
    if not np.isfinite(observed[~mask]).all():
        raise ValueError('Observed samples must be finite.')
    keep = np.ones(1000, dtype=bool)
    keep[start - 10:end + 10] = False
    return lead, start, end, keep


def reconstruct(observed, mask, global_models):
    lead, start, end, keep = case_parts(observed, mask)
    a = design(observed, lead)
    beta = ridge_from_stats(a[keep].T @ a[keep], a[keep].T @ observed[keep, lead])
    values = {
        'zero': np.zeros(end - start),
        'linear': np.interp(np.arange(start, end), [start - 1, end],
                            observed[[start - 1, end], lead]),
        'global_ridge': a[start:end] @ global_models[lead],
        'local_ridge': a[start:end] @ beta,
    }
    result = {}
    for name, fill in values.items():
        result[name] = observed.copy()
        result[name][start:end, lead] = fill
    return result


def feature_vector(observed, mask, reconstructions):
    lead, start, end, keep = case_parts(observed, mask)
    a = design(observed, lead)
    beta = ridge_from_stats(a[keep].T @ a[keep], a[keep].T @ observed[keep, lead])
    residual = np.abs(a[keep] @ beta - observed[keep, lead])
    pred = reconstructions['local_ridge'][start:end, lead]
    other = np.delete(observed[start:end], lead, axis=1)
    features = [
        (end - start) / 100, lead - 6, residual.mean(), np.quantile(residual, .95),
        np.abs(pred - reconstructions['global_ridge'][start:end, lead]).mean(),
        np.abs(pred - reconstructions['linear'][start:end, lead]).mean(),
        pred.std(), np.ptp(pred),
        (abs(pred[0] - observed[start - 1, lead]) + abs(pred[-1] - observed[end, lead])) / 2,
        observed[keep, lead].std(), np.sqrt(np.mean(other ** 2)),
        np.sqrt(np.mean(np.diff(other, axis=0) ** 2)),
    ]
    return np.asarray(features, dtype=float)


def calibration_threshold(scores, coverage):
    scores = np.asarray(scores)
    if scores.size == 0 or not np.isfinite(scores).all() or not 0 < coverage <= 1:
        raise ValueError('Finite scores and 0 < coverage <= 1 required.')
    return float(np.quantile(scores, coverage))
