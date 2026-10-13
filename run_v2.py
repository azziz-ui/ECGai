"""Train on expanded data, select only on validation, freeze before fresh tests."""
from hashlib import sha256
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits

from ecg_core import LEADS, FEATURES, make_case, reconstruct, feature_vector, calibration_threshold
from ecg_v2 import CANDIDATES, FEATURES_V2, reconstruct_temporal
from prepare_v2 import ROOT, DATA, SEED, protect_original
from prepare_data import verify
from run_experiment import selected_indices

ART = ROOT / 'artifacts' / 'v2'
POLICIES = {'old': ('local_ridge', 'old_risk'),
            'expanded_local': ('local_ridge', 'new_local_risk'), 'system': ('system', 'system_risk')}


def selected_mean(error, score, tie):
    return float(np.asarray(error)[selected_indices(np.asarray(score), np.asarray(tie), .8)].mean())


def policy_metrics(error, rmse, scores, tie, threshold):
    error, rmse, scores, tie = [np.asarray(a) for a in [error, rmse, scores, tie]]
    if not len(error) or len({len(a) for a in [error, rmse, scores, tie]}) != 1:
        raise ValueError('Expected equal nonempty case arrays')
    if not all(np.isfinite(a).all() for a in [error, rmse, scores, tie]) or not np.isfinite(threshold):
        raise ValueError('Nonfinite metrics input')
    labels = error > .1
    rejected = scores > threshold
    accepted = ~rejected
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(labels, rejected, labels=[False, True]).ravel()]
    both_classes = bool(labels.any() and (~labels).any())
    return {'mean_mae': float(error.mean()), 'mean_rmse': float(rmse.mean()),
            'selected_80_mae': selected_mean(error, scores, tie),
            'auroc': float(roc_auc_score(labels, scores)) if both_classes else None,
            'auprc': float(average_precision_score(labels, scores)) if both_classes else None,
            'large_error_prevalence': float(labels.mean()), 'threshold': float(threshold),
            'fixed_coverage': float(accepted.mean()),
            'fixed_accepted_mae': float(error[accepted].mean()) if accepted.any() else None,
            'fixed_accepted_large_error_rate': float(labels[accepted].mean()) if accepted.any() else None,
            'missed_large_error_fraction': float(fn / (tp + fn)) if tp + fn else None,
            'accuracy': float((tn + tp) / len(error)),
            'balanced_accuracy': float((tn / (tn + fp) + tp / (tp + fn)) / 2) if both_classes else None,
            'always_accept_accuracy': float((~labels).mean()), 'tn_fp_fn_tp': [tn, fp, fn, tp]}


def paired_bootstrap(frame, repeats=1000):
    frame = frame.reset_index(drop=True)
    groups = list(frame.groupby('record', sort=False).indices.values())
    rng = np.random.default_rng(SEED)
    def estimates(sample):
        base = sample.local_ridge_mae.to_numpy()
        new = sample.system_mae.to_numpy()
        old_selected = selected_mean(base, sample.old_risk, sample.tie_break)
        return [float((new - base).mean()),
                selected_mean(base, sample.new_local_risk, sample.tie_break) - old_selected,
                selected_mean(new, sample.system_risk, sample.tie_break) - old_selected,
                float(base.mean()), float(new.mean())]
    results = []
    for _ in range(repeats):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        results.append(estimates(frame.iloc[indices]))
    ci = np.quantile(results, [.025, .975], axis=0)
    point = estimates(frame)
    keys = ['reconstruction', 'risk_training_only_80', 'full_system_80', 'baseline_mae', 'system_mae']
    return {**{key: {'estimate': point[i], 'ci95': ci[:, i].tolist()} for i, key in enumerate(keys)},
            'clusters': len(groups), 'repeats': repeats}


def set_system(frame, config):
    name, radius, _ = config
    frame['system_mae'] = frame[f'{name}_mae']
    frame['system_rmse'] = frame[f'{name}_rmse']
    frame['temporal_observed_mae'] = frame[f'{name}_observed_mae'] if radius else frame.observed_residual_mae
    frame['temporal_observed_p95'] = frame[f'{name}_observed_p95'] if radius else frame.observed_residual_p95
    frame['temporal_local_disagreement'] = frame[f'{name}_disagreement'] if radius else 0.
    return frame


def evaluate(split, original, config=None):
    rows = []
    variants = CANDIDATES[1:] if config is None else [config] if config[1] else []
    with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
        for i, (record, signal) in enumerate(zip(pack['ids'], pack['signals']), 1):
            for lead in range(6, 12):
                for length in [20, 50, 100]:
                    key = f'{SEED}:v2:{split}:{record}:{lead}:{length}'
                    seed = int.from_bytes(sha256(key.encode()).digest()[:4], 'little')
                    observed, mask = make_case(signal, lead, length, seed)
                    base = reconstruct(observed, mask, original['global_models'])
                    features = feature_vector(observed, mask, base)
                    missing = np.flatnonzero(mask[:, lead])
                    row = {'split': split, 'record': str(record), 'lead': LEADS[lead], 'seed': seed,
                           'start': int(missing[0]), 'end': int(missing[-1]) + 1}
                    row.update(zip(FEATURES, features))
                    truth = signal[mask]
                    error = base['local_ridge'][mask] - truth
                    row['local_ridge_mae'] = float(np.abs(error).mean())
                    row['local_ridge_rmse'] = float(np.sqrt(np.mean(error ** 2)))
                    if not all(np.array_equal(rec[~mask], signal[~mask]) for rec in base.values()):
                        raise AssertionError('Original observed samples changed')
                    for name, radius, penalty in variants:
                        filled, residual = reconstruct_temporal(observed, mask, radius, penalty)
                        if not np.array_equal(filled[~mask], signal[~mask]):
                            raise AssertionError('Temporal observed samples changed')
                        error = filled[mask] - truth
                        row[f'{name}_mae'] = float(np.abs(error).mean())
                        row[f'{name}_rmse'] = float(np.sqrt(np.mean(error ** 2)))
                        row[f'{name}_observed_mae'] = float(residual.mean())
                        row[f'{name}_observed_p95'] = float(np.quantile(residual, .95))
                        row[f'{name}_disagreement'] = float(np.abs(filled[mask] - base['local_ridge'][mask]).mean())
                    rows.append(row)
            if i % 100 == 0:
                print(f'V2 {split}: {i}/{len(pack["ids"])} records', flush=True)
    frame = pd.DataFrame(rows)
    frame['tie_break'] = np.random.default_rng(SEED).random(len(frame))
    frame['old_risk'] = np.maximum(0, .01 * np.expm1(original['risk_model'].predict(frame[FEATURES])))
    if not np.isfinite(frame.select_dtypes('number').to_numpy()).all():
        raise ValueError('Nonfinite case results')
    return set_system(frame, config) if config is not None else frame


def fit_risk(training, validation, features, target):
    candidates = []
    models = []
    for iterations, leaves in [(100, 7), (300, 15)]:
        model = HistGradientBoostingRegressor(max_iter=iterations, max_leaf_nodes=leaves,
                    min_samples_leaf=30, learning_rate=.05, l2_regularization=1.,
                    early_stopping=False, random_state=SEED)
        started = time.time()
        model.fit(training[features], np.log1p(training[target] / .01))
        scores = np.maximum(0, .01 * np.expm1(model.predict(validation[features])))
        objective = selected_mean(validation[target], scores, validation.tie_break)
        candidates.append({'max_iter': iterations, 'max_leaf_nodes': leaves,
                           'validation_selected_80_mae': objective, 'fit_seconds': time.time() - started})
        models.append(model)
    selected = min(range(2), key=lambda i: candidates[i]['validation_selected_80_mae'])
    return models[selected], {'candidates': candidates, 'selected_index': selected}


def apply_scores(frame, local_model, system_model, system_features):
    frame['new_local_risk'] = np.maximum(0, .01 * np.expm1(local_model.predict(frame[FEATURES])))
    frame['system_risk'] = np.maximum(0, .01 * np.expm1(system_model.predict(frame[system_features])))
    return frame


def main():
    ART.mkdir(parents=True, exist_ok=True)
    started = time.time()
    protect_original()
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    verify(ROOT / 'PROTOCOL_V2.md', provenance['protocol_sha256'])
    for name, expected in provenance['prepared_sha256'].items():
        verify(DATA / name, expected)
    original = joblib.load(ROOT / 'artifacts' / 'models.joblib')
    if original['features'] != FEATURES:
        raise ValueError('Incompatible original features')
    validation = evaluate('validation', original)
    objectives = {name: float(validation[f'{name}_mae'].mean()) for name, _, _ in CANDIDATES}
    config = min(CANDIDATES, key=lambda c: objectives[c[0]])
    set_system(validation, config)
    print('Validation reconstruction MAE:', objectives, '; selected:', config, flush=True)
    training = evaluate('risk', original, config)
    local_model, local_choice = fit_risk(training, validation, FEATURES, 'local_ridge_mae')
    system_features = FEATURES_V2 if config[1] else FEATURES
    if config[1]:
        system_model, system_choice = fit_risk(training, validation, system_features, 'system_mae')
    else:
        system_model, system_choice = local_model, local_choice
    calibration = evaluate('calibration', original, config)
    for split, frame in [('risk', training), ('validation', validation), ('calibration', calibration)]:
        apply_scores(frame, local_model, system_model, system_features)
        frame.to_csv(ART / f'{split}_cases.csv', index=False)
    thresholds = {'old': original['thresholds']['learned_risk'], **{
        policy: {str(c): calibration_threshold(calibration[score], c) for c in [.5, .8]}
        for policy, score in [('expanded_local', 'new_local_risk'), ('system', 'system_risk')]}}
    (ART / 'thresholds.json').write_text(json.dumps(thresholds, indent=2), encoding='utf-8')
    selection = {'reconstruction_validation_mae': objectives, 'selected_reconstruction': list(config),
                 'local_risk': local_choice, 'system_risk': system_choice}
    (ART / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    joblib.dump({'global_models': original['global_models'], 'old_risk_model': original['risk_model'],
                 'local_risk_model': local_model, 'system_risk_model': system_model,
                 'features': system_features, 'config': config, 'thresholds': thresholds,
                 'seed': SEED}, ART / 'models.joblib', compress=3)
    source_names = ['PROTOCOL_V2.md', 'ecg_core.py', 'prepare_data.py', 'ecg_v2.py', 'prepare_v2.py', 'run_v2.py']
    frozen = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'selection': selection,
              'thresholds': thresholds, 'source_sha256': {
                  name: sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names},
              'artifact_sha256': {name: sha256((ART / name).read_bytes()).hexdigest() for name in
                                  ['models.joblib', 'thresholds.json', 'selection.json', 'risk_cases.csv',
                                   'validation_cases.csv', 'calibration_cases.csv']},
              'test_outcomes_used_for_selection': False}
    (ART / 'frozen_before_test.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    del training
    print('Models and thresholds frozen; starting fresh tests.', flush=True)
    summary = {'selection': selection, 'thresholds': thresholds, 'training_records': 1600,
               'training_cases': 28800, 'seed': SEED, 'protocol_sha256': provenance['protocol_sha256'],
               'source_sha256': frozen['source_sha256']}
    demo_signals, demo_ids, demo_splits = [], [], []
    for split in ['internal', 'external']:
        frame = evaluate(split, original, config)
        apply_scores(frame, local_model, system_model, system_features)
        frame.to_csv(ART / f'{split}_cases.csv', index=False)
        summary[split] = {'records': int(frame.record.nunique()), 'cases': len(frame), 'policies': {
            policy: policy_metrics(frame[f'{method}_mae'], frame[f'{method}_rmse'], frame[score],
                                   frame.tie_break, thresholds[policy]['0.8'])
            for policy, (method, score) in POLICIES.items()}, 'bootstrap': paired_bootstrap(frame)}
        frame.groupby(['lead', 'gap_seconds'])[['local_ridge_mae', 'system_mae']].mean().to_csv(ART / f'{split}_strata.csv')
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            demo_signals.extend(pack['signals'][:8])
            demo_ids.extend(pack['ids'][:8])
            demo_splits.extend([split] * 8)
    np.savez_compressed(ART / 'demo.npz', signals=np.array(demo_signals), ids=np.array(demo_ids),
                        splits=np.array(demo_splits))
    summary['runtime'] = {'total_seconds': time.time() - started, 'platform': platform.platform(),
                          'python': platform.python_version(), 'blas_threads': 1, 'gpu': False}
    (ART / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    protect_original()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
