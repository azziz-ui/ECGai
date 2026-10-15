"""Approved V3 training/validation/calibration, then one frozen evaluation."""
from hashlib import sha256
import gzip
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ecg_core import LEADS, FEATURES, make_case, reconstruct, feature_vector, calibration_threshold
from ecg_v2 import FEATURES_V2
from ecg_v3 import CANDIDATES, reconstruct_temporal, decode_scores
from prepare_v3 import ROOT, DATA, SEED, COUNTS, protect_baseline
from prepare_data import verify
from run_v2 import selected_mean, policy_metrics

ART = ROOT / 'artifacts/v3'
CHECKPOINT_RECORDS = 100
POLICIES = {'v2': ('v2', 'v2_risk'), 'score_only': ('v2', 'new_v2_risk'), 'system': ('system', 'system_risk')}


def features_for(frame, config):
    name = config[0]
    result = frame[FEATURES].copy()
    for feature, suffix in zip(FEATURES_V2[-3:], ['observed_mae', 'observed_p95', 'disagreement']):
        result[feature] = frame[f'{name}_{suffix}']
    return result


def evaluate(split, baseline, config=None, checkpoint=False):
    variants = CANDIDATES if config is None else list(dict.fromkeys([tuple(baseline['config']), tuple(config)]))
    rows = []
    with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
        signals, ids = pack['signals'], pack['ids']
    completed = 0
    cache = DATA / 'checkpoints' / split
    if checkpoint:
        identity = {'split': split, 'seed': SEED, 'variants': variants, 'baseline': joblib.hash(baseline),
                    'data': sha256((DATA / f'{split}.npz').read_bytes()).hexdigest(),
                    'numpy': np.__version__, 'python': platform.python_version(),
                    'sources': {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in
                                ['ecg_core.py', 'ecg_v2.py', 'ecg_v3.py', 'run_v3.py']}}
        fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        for offset in range(0, len(ids), CHECKPOINT_RECORDS):
            stop = min(offset + CHECKPOINT_RECORDS, len(ids))
            path = cache / f'{offset:05d}_{stop:05d}.json.gz'
            if not path.exists():
                break
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                saved = json.load(stream)
            chunk_ids = ids[offset:stop].astype(str).tolist()
            if (saved['fingerprint'] != fingerprint or saved['ids'] != chunk_ids or
                    [row['record'] for row in saved['rows']] != [r for r in chunk_ids for _ in range(18)]):
                raise ValueError(f'Invalid or stale V3 checkpoint: {path}')
            rows.extend(saved['rows'])
            completed = stop
        if completed:
            print(f'V3 {split}: restored {completed}/{len(ids)} records from checkpoints', flush=True)
    for i, (record, signal) in enumerate(zip(ids, signals), 1):
        if i <= completed:
            continue
        for lead in range(6, 12):
            for length in [20, 50, 100]:
                key = f'{SEED}:v3:{split}:{record}:{lead}:{length}'
                seed = int.from_bytes(sha256(key.encode()).digest()[:4], 'little')
                observed, mask = make_case(signal, lead, length, seed)
                base = reconstruct(observed, mask, baseline['global_models'])
                missing = np.flatnonzero(mask[:, lead])
                row = {'split': split, 'record': str(record), 'lead': LEADS[lead], 'seed': seed,
                       'start': int(missing[0]), 'end': int(missing[-1]) + 1}
                row.update(zip(FEATURES, feature_vector(observed, mask, base)))
                for name, radius, penalty in variants:
                    filled, residual = reconstruct_temporal(observed, mask, radius, penalty)
                    if not np.array_equal(filled[~mask], signal[~mask]):
                        raise AssertionError('Observed samples changed')
                    error = filled[mask] - signal[mask]
                    row[f'{name}_mae'] = float(np.abs(error).mean())
                    row[f'{name}_rmse'] = float(np.sqrt(np.mean(error ** 2)))
                    row[f'{name}_observed_mae'] = float(residual.mean())
                    row[f'{name}_observed_p95'] = float(np.quantile(residual, .95))
                    row[f'{name}_disagreement'] = float(np.abs(filled[mask] - base['local_ridge'][mask]).mean())
                rows.append(row)
        if i % CHECKPOINT_RECORDS == 0 or i == len(ids):
            if checkpoint:
                cache.mkdir(parents=True, exist_ok=True)
                offset = (i - 1) // CHECKPOINT_RECORDS * CHECKPOINT_RECORDS
                path = cache / f'{offset:05d}_{i:05d}.json.gz'
                temporary = path.with_suffix('.part')
                with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=3) as stream:
                    json.dump({'fingerprint': fingerprint, 'ids': ids[offset:i].astype(str).tolist(),
                               'rows': rows[offset * 18:i * 18]}, stream, allow_nan=False)
                temporary.replace(path)
            print(f'V3 {split}: {i}/{len(ids)} records' + ('; checkpoint saved' if checkpoint else ''), flush=True)
    frame = pd.DataFrame(rows)
    frame['tie_break'] = np.random.default_rng(SEED).random(len(frame))
    for metric in ['mae', 'rmse']:
        frame[f'v2_{metric}'] = frame[f'{baseline["config"][0]}_{metric}']
        if config is not None:
            frame[f'system_{metric}'] = frame[f'{config[0]}_{metric}']
    frame['v2_risk'] = decode_scores(baseline['system_risk_model'].predict(features_for(frame, baseline['config'])), 'log')
    if not np.isfinite(frame.select_dtypes('number').to_numpy()).all():
        raise ValueError('Nonfinite case results')
    return frame


def fit_risk(training, validation, config):
    train_x, val_x = features_for(training, config), features_for(validation, config)
    train_error = training[f'{config[0]}_mae'].to_numpy()
    val_error = validation[f'{config[0]}_mae'].to_numpy()
    candidates, best_model, best_objective, selected = [], None, float('inf'), -1
    for target in ['log', 'mae']:
        for iterations, leaves in [(300, 15), (600, 15), (600, 31)]:
            model = HistGradientBoostingRegressor(max_iter=iterations, max_leaf_nodes=leaves,
                        min_samples_leaf=30, learning_rate=.05, l2_regularization=1.,
                        early_stopping=False, random_state=SEED)
            started = time.time()
            model.fit(train_x, np.log1p(train_error / .01) if target == 'log' else train_error)
            score = decode_scores(model.predict(val_x), target)
            objective = selected_mean(val_error, score, validation.tie_break)
            candidates.append({'target': target, 'max_iter': iterations, 'max_leaf_nodes': leaves,
                               'validation_selected_80_mae': objective, 'fit_seconds': time.time() - started})
            print(f'V3 score {config[0]}: {candidates[-1]}', flush=True)
            if objective < best_objective:
                selected, best_model, best_objective = len(candidates) - 1, model, objective
    return best_model, {'candidates': candidates, 'selected_index': selected}


def paired_bootstrap(frame, repeats=1000):
    frame = frame.reset_index(drop=True)
    groups = list(frame.groupby('record', sort=False).indices.values())
    rng = np.random.default_rng(SEED)
    base, new = frame.v2_mae.to_numpy(), frame.system_mae.to_numpy()
    scores = [frame[c].to_numpy() for c in ['v2_risk', 'new_v2_risk', 'system_risk']]
    tie = frame.tie_break.to_numpy()
    def estimates(indices):
        old_selected = selected_mean(base[indices], scores[0][indices], tie[indices])
        return [float((new[indices] - base[indices]).mean()),
                selected_mean(base[indices], scores[1][indices], tie[indices]) - old_selected,
                selected_mean(new[indices], scores[2][indices], tie[indices]) - old_selected,
                float(base[indices].mean()), float(new[indices].mean())]
    results = [estimates(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
               for _ in range(repeats)]
    ci = np.quantile(results, [.025, .975], axis=0)
    point = estimates(np.arange(len(frame)))
    keys = ['reconstruction', 'risk_training_only_80', 'full_system_80', 'baseline_mae', 'system_mae']
    return {**{key: {'estimate': point[i], 'ci95': ci[:, i].tolist()} for i, key in enumerate(keys)},
            'clusters': len(groups), 'repeats': repeats, 'seed': SEED}


def apply_scores(frame, bundle):
    for column, config, model, target in [
            ('new_v2_risk', bundle['v2_config'], bundle['score_only_model'], bundle['score_only_target']),
            ('system_risk', bundle['config'], bundle['system_risk_model'], bundle['system_risk_target'])]:
        frame[column] = decode_scores(model.predict(features_for(frame, config)), target)
    for metric in ['mae', 'rmse']:
        frame[f'system_{metric}'] = frame[f'{bundle["config"][0]}_{metric}']
    return frame


def main():
    if (ART / 'frozen_before_test.json').exists():
        raise FileExistsError('V3 is already frozen; refusing to retrain or overwrite test results')
    ART.mkdir(parents=True, exist_ok=True)
    started = time.time()
    protect_baseline()
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    verify(ROOT / 'PROTOCOL_V3.md', provenance['protocol_sha256'])
    verify(ROOT / 'PROTOCOL_V3_AMENDMENT_01.md', provenance['amendment_sha256'])
    for name, digest in {**provenance['prepared_sha256'], **provenance['selection_sha256'],
                         **provenance['license_sha256']}.items():
        verify(DATA / name, digest)
    baseline = joblib.load(ROOT / 'artifacts/v2/models.joblib')
    if baseline['features'] != FEATURES_V2 or tuple(baseline['config']) != CANDIDATES[0]:
        raise ValueError('Unexpected frozen V2 baseline')
    # shortcut: case blocks resume, add per-fit recovery if boosting becomes the bottleneck.
    validation = evaluate('validation', baseline, checkpoint=True)
    objectives = {name: float(validation[f'{name}_mae'].mean()) for name, _, _ in CANDIDATES}
    config = min(CANDIDATES, key=lambda c: objectives[c[0]])
    print('V3 validation reconstruction MAE:', objectives, '; selected:', config, flush=True)
    training = evaluate('risk', baseline, config, checkpoint=True)
    score_only_model, score_only_choice = fit_risk(training, validation, baseline['config'])
    if config == tuple(baseline['config']):
        system_model, system_choice = score_only_model, score_only_choice
    else:
        system_model, system_choice = fit_risk(training, validation, config)
    selected = lambda choice: choice['candidates'][choice['selected_index']]
    bundle = {'global_models': baseline['global_models'], 'v2_config': tuple(baseline['config']),
              'v2_risk_model': baseline['system_risk_model'], 'features': FEATURES_V2, 'config': config,
              'score_only_model': score_only_model, 'score_only_target': selected(score_only_choice)['target'],
              'system_risk_model': system_model, 'system_risk_target': selected(system_choice)['target'],
              'seed': SEED}
    calibration = evaluate('calibration', baseline, config, checkpoint=True)
    for split, frame in [('risk', training), ('validation', validation), ('calibration', calibration)]:
        apply_scores(frame, bundle)
        frame.to_csv(ART / f'{split}_cases.csv', index=False)
    thresholds = {'v2': baseline['thresholds']['system'], **{
        policy: {str(c): calibration_threshold(calibration[score], c) for c in [.5, .8]}
        for policy, score in [('score_only', 'new_v2_risk'), ('system', 'system_risk')]}}
    bundle['thresholds'] = thresholds
    selection = {'reconstruction_validation_mae': objectives, 'selected_reconstruction': list(config),
                 'score_only': score_only_choice, 'system_risk': system_choice}
    for name, value in [('thresholds.json', thresholds), ('selection.json', selection)]:
        (ART / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    joblib.dump(bundle, ART / 'models.joblib', compress=3)
    source_names = ['PROTOCOL_V3.md', 'PROTOCOL_V3_AMENDMENT_01.md', 'ecg_core.py', 'ecg_v2.py', 'ecg_v3.py', 'prepare_data.py',
                    'prepare_v2.py', 'prepare_v3.py', 'run_experiment.py', 'run_v2.py', 'run_v3.py']
    frozen = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'selection': selection,
              'thresholds': thresholds, 'source_sha256': {
                  name: sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names},
              'data_sha256': {'provenance.json': sha256((DATA / 'provenance.json').read_bytes()).hexdigest(),
                             **provenance['selection_sha256'], **provenance['prepared_sha256'],
                             **provenance['license_sha256']},
              'artifact_sha256': {name: sha256((ART / name).read_bytes()).hexdigest() for name in
                                  ['models.joblib', 'thresholds.json', 'selection.json', 'risk_cases.csv',
                                   'validation_cases.csv', 'calibration_cases.csv']},
              'test_outcomes_used_for_selection': False}
    (ART / 'frozen_before_test.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    del training
    print('V3 models, target kinds and thresholds frozen; starting fresh tests.', flush=True)
    summary = {'selection': selection, 'thresholds': thresholds, 'training_records': COUNTS['risk'],
               'training_cases': COUNTS['risk'] * 18, 'seed': SEED, 'protocol_sha256': provenance['protocol_sha256'],
               'source_sha256': frozen['source_sha256']}
    demo_signals, demo_ids, demo_splits = [], [], []
    for split in ['internal', 'external']:
        frame = apply_scores(evaluate(split, baseline, config, checkpoint=True), bundle)
        frame.to_csv(ART / f'{split}_cases.csv', index=False)
        summary[split] = {'records': int(frame.record.nunique()), 'cases': len(frame), 'policies': {
            policy: policy_metrics(frame[f'{method}_mae'], frame[f'{method}_rmse'], frame[score],
                                   frame.tie_break, thresholds[policy]['0.8'])
            for policy, (method, score) in POLICIES.items()}, 'bootstrap': paired_bootstrap(frame)}
        frame.groupby(['lead', 'gap_seconds'])[['v2_mae', 'system_mae']].mean().to_csv(ART / f'{split}_strata.csv')
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            demo_signals.extend(pack['signals'][:8])
            demo_ids.extend(pack['ids'][:8])
            demo_splits.extend([split] * 8)
    np.savez_compressed(ART / 'demo.npz', signals=np.array(demo_signals), ids=np.array(demo_ids),
                        splits=np.array(demo_splits))
    summary['runtime'] = {'total_seconds': time.time() - started, 'platform': platform.platform(),
                          'python': platform.python_version(), 'blas_threads': 1, 'gpu': False}
    (ART / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    protect_baseline()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
