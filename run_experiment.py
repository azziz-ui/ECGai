"""Run the frozen protocol and save auditable case-level results and figures."""
from hashlib import sha256
from pathlib import Path
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ecg_core import (SEED, LEADS, FEATURES, make_case, reconstruct, feature_vector,
                      fit_global, calibration_threshold)

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
MODELS = ['zero', 'linear', 'global_ridge', 'local_ridge']
SCORES = ['gap_seconds', 'observed_residual_mae', 'global_local_disagreement', 'learned_risk']
LABELS = {'gap_seconds': 'Длина пропуска', 'observed_residual_mae': 'Остаток на наблюдаемом',
          'global_local_disagreement': 'Расхождение моделей', 'learned_risk': 'Обученная оценка',
          'zero': 'Заполнение нулём', 'linear': 'Интерполяция',
          'global_ridge': 'Популяционный ridge', 'local_ridge': 'Локальный ridge'}


def case_seed(split, record, lead, length):
    key = f'{SEED}:{split}:{record}:{lead}:{length}'
    return int.from_bytes(sha256(key.encode()).digest()[:4], 'little')


def evaluate_split(split, global_models):
    pack = np.load(ROOT / 'data' / f'{split}.npz', allow_pickle=False)
    rows = []
    for i, (record, signal) in enumerate(zip(pack['ids'], pack['signals']), 1):
        for lead in range(6, 12):
            for length in [20, 50, 100]:
                seed = case_seed(split, record, lead, length)
                observed, mask = make_case(signal, lead, length, seed)
                recs = reconstruct(observed, mask, global_models)
                features = feature_vector(observed, mask, recs)
                missing = np.flatnonzero(mask[:, lead])
                row = {'split': split, 'record': str(record), 'lead': LEADS[lead],
                       'seed': seed, 'start': int(missing[0]), 'end': int(missing[-1]) + 1}
                row.update(zip(FEATURES, features))
                truth = signal[mask]
                for name, reconstruction in recs.items():
                    error = reconstruction[mask] - truth
                    if not np.array_equal(reconstruction[~mask], signal[~mask]):
                        raise AssertionError('Observed samples changed.')
                    row[f'{name}_mae'] = np.abs(error).mean()
                    row[f'{name}_rmse'] = np.sqrt(np.mean(error ** 2))
                    row[f'{name}_p95_abs'] = np.quantile(np.abs(error), .95)
                    row[f'{name}_ptp_error'] = abs(np.ptp(reconstruction[mask]) - np.ptp(truth))
                rows.append(row)
        if i % 100 == 0:
            print(f'{split}: {i}/{len(pack["ids"])} records', flush=True)
    pack.close()
    frame = pd.DataFrame(rows)
    frame['tie_break'] = np.random.default_rng(SEED).random(len(frame))
    return frame


def selected_indices(scores, tie, coverage):
    if not 0 < coverage <= 1 or len(scores) == 0:
        raise ValueError('Expected nonempty scores and 0 < coverage <= 1.')
    return np.lexsort((tie, scores))[:max(1, int(np.ceil(len(scores) * coverage)))]


def selective_error(frame, score, coverage):
    selected = selected_indices(frame[score].to_numpy(), frame.tie_break.to_numpy(), coverage)
    return float(frame.local_ridge_mae.to_numpy()[selected].mean())


def bootstrap(frame, repeats=1000):
    frame = frame.reset_index(drop=True)
    groups = [np.asarray(indices) for indices in frame.groupby('record', sort=False).indices.values()]
    rng = np.random.default_rng(SEED)
    estimates, risk_differences = [], []
    for _ in range(repeats):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sample = frame.iloc[indices]
        estimates.append(sample[[f'{name}_mae' for name in MODELS]].mean().to_numpy())
        risk_differences.append(selective_error(sample, 'learned_risk', .8) -
                                selective_error(sample, 'observed_residual_mae', .8))
    intervals = np.quantile(estimates, [.025, .975], axis=0)
    return {'mae_ci': {name: intervals[:, i].tolist() for i, name in enumerate(MODELS)},
            'learned_minus_residual_80': {
                'estimate': selective_error(frame, 'learned_risk', .8) -
                            selective_error(frame, 'observed_residual_mae', .8),
                'ci95': np.quantile(risk_differences, [.025, .975]).tolist()},
            'clusters': len(groups), 'repeats': repeats}


def summarize(frame, thresholds):
    error = frame.local_ridge_mae.to_numpy()
    result = {'records': int(frame.record.nunique()), 'cases': len(frame), 'models': {},
              'ranking': {}, 'fixed_thresholds': {}, 'error_detection': {}}
    for name in MODELS:
        result['models'][name] = {metric: float(frame[f'{name}_{metric}'].mean())
                                  for metric in ['mae', 'rmse', 'p95_abs', 'ptp_error']}
    for score in SCORES:
        result['ranking'][score] = {str(c): selective_error(frame, score, c) for c in [.5, .8, 1.]}
        result['fixed_thresholds'][score] = {}
        for coverage, threshold in thresholds[score].items():
            accepted = frame[score].to_numpy() <= threshold
            result['fixed_thresholds'][score][coverage] = {
                'threshold': threshold, 'coverage': float(accepted.mean()),
                'mae': float(error[accepted].mean()) if accepted.any() else None,
                'large_error_rate': float((error[accepted] > .1).mean()) if accepted.any() else None,
                'rejected_large_error_fraction': float((~accepted & (error > .1)).sum() / (error > .1).sum())
                if (error > .1).any() else None}
        result['error_detection'][score] = {}
        for cutoff in [.05, .1, .2]:
            labels = error > cutoff
            auc = float(roc_auc_score(labels, frame[score])) if len(np.unique(labels)) == 2 else None
            result['error_detection'][score][str(cutoff)] = {'auroc': auc, 'positives': int(labels.sum()),
                                                            'prevalence': float(labels.mean())}
    result['learned_spearman'] = float(spearmanr(frame.learned_risk, error).statistic)
    result['bootstrap'] = bootstrap(frame)
    return result


def figures(frames, summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 130})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, split, title in zip(axes, ['internal', 'external'], ['PTB-XL: внутренний тест', 'CSN: внешний тест']):
        values = [summary[split]['models'][m]['mae'] for m in MODELS]
        ci = np.array([summary[split]['bootstrap']['mae_ci'][m] for m in MODELS])
        ax.bar(range(4), values, color=['#a0a7ad', '#d49a3a', '#497c97', '#176f61'])
        ax.errorbar(range(4), values, yerr=[np.array(values) - ci[:, 0], ci[:, 1] - np.array(values)],
                    fmt='none', color='#263238', capsize=3)
        ax.set_xticks(range(4), ['Ноль', 'Линейная', 'Общий\nridge', 'Локальный\nridge'])
        ax.set_title(title)
        ax.set_ylabel('Средняя MAE, мВ (95% ДИ)')
    fig.tight_layout()
    fig.savefig(ART / 'reconstruction.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, split in zip(axes, ['internal', 'external']):
        frame = frames[split]
        coverages = np.linspace(.1, 1, 19)
        for score in SCORES:
            ax.plot(coverages, [selective_error(frame, score, c) for c in coverages],
                    label=LABELS[score], linewidth=1.8)
        ax.axhline(frame.local_ridge_mae.mean(), color='gray', linestyle=':', label='Случайный отбор: ожидание')
        ax.plot(coverages, [selective_error(frame, 'local_ridge_mae', c) for c in coverages],
                color='black', linestyle='--', label='Oracle: знает истинную ошибку')
        ax.set(xlabel='Доля принятых восстановлений', ylabel='MAE принятых, мВ',
               title='PTB-XL' if split == 'internal' else 'CSN')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8)
    fig.tight_layout(rect=[0, .25, 1, 1])
    fig.savefig(ART / 'risk_coverage.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, split in zip(axes, ['internal', 'external']):
        f = frames[split]
        bins = pd.qcut(f.learned_risk, 10, duplicates='drop')
        grouped = f.groupby(bins, observed=True)[['learned_risk', 'local_ridge_mae']].mean()
        ax.plot(grouped.learned_risk, grouped.local_ridge_mae, 'o-', color='#176f61')
        maximum = grouped.to_numpy().max() * 1.05
        ax.plot([0, maximum], [0, maximum], '--', color='gray')
        ax.set(xlabel='Оценка ошибки, мВ', ylabel='Фактическая средняя MAE, мВ',
               title='PTB-XL' if split == 'internal' else 'CSN')
    fig.tight_layout()
    fig.savefig(ART / 'error_bins.png')
    plt.close(fig)


def main():
    ART.mkdir(exist_ok=True)
    started = time.time()
    with np.load(ROOT / 'data' / 'train.npz', allow_pickle=False) as training:
        global_models = fit_global(training['signals'])
    frames = {}
    for split in ['risk', 'calibration', 'internal', 'external']:
        frames[split] = evaluate_split(split, global_models)
        frames[split].to_csv(ART / f'{split}_cases.csv', index=False)
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7, min_samples_leaf=30,
                                          learning_rate=.05, l2_regularization=1.,
                                          early_stopping=False, random_state=SEED)
    fit_started = time.time()
    model.fit(frames['risk'][FEATURES], np.log1p(frames['risk'].local_ridge_mae / .01))
    fit_seconds = time.time() - fit_started
    for split, frame in frames.items():
        frame['learned_risk'] = np.maximum(0, .01 * np.expm1(model.predict(frame[FEATURES])))
        frame.to_csv(ART / f'{split}_cases.csv', index=False)
    thresholds = {score: {str(c): calibration_threshold(frames['calibration'][score], c) for c in [.5, .8]}
                  for score in SCORES}
    (ART / 'thresholds.json').write_text(json.dumps(thresholds, indent=2), encoding='utf-8')
    joblib.dump({'global_models': global_models, 'risk_model': model, 'features': FEATURES,
                 'thresholds': thresholds}, ART / 'models.joblib')
    summary = {split: summarize(frames[split], thresholds) for split in ['internal', 'external']}
    for split in ['internal', 'external']:
        frames[split].groupby(['lead', 'gap_seconds'])[[f'{m}_mae' for m in MODELS] + ['learned_risk']].mean().to_csv(
            ART / f'{split}_strata.csv')
    figures(frames, summary)
    demo_x, demo_ids, demo_splits = [], [], []
    for split in ['internal', 'external']:
        with np.load(ROOT / 'data' / f'{split}.npz', allow_pickle=False) as pack:
            demo_x.extend(pack['signals'][:12])
            demo_ids.extend(str(x) for x in pack['ids'][:12])
            demo_splits.extend([split] * 12)
    np.savez_compressed(ART / 'demo.npz', signals=np.array(demo_x), ids=np.array(demo_ids),
                        splits=np.array(demo_splits))
    summary['runtime'] = {'total_seconds': time.time() - started, 'risk_fit_seconds': fit_seconds,
                          'platform': platform.platform(), 'python': platform.python_version(),
                          'blas_threads': 1, 'gpu': False}
    summary['source_sha256'] = {name: sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ['ecg_core.py', 'prepare_data.py', 'run_experiment.py', 'PROTOCOL.md']}
    (ART / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
