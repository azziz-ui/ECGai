"""Independent arithmetic, cohort, frozen-file and inference checks for V2."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from ecg_core import FEATURES, LEADS, make_case
from ecg_v2 import predict_v2
from prepare_v2 import ROOT, DATA, protect_original
from prepare_data import verify
from run_v2 import ART, POLICIES


def close(actual, expected):
    if actual is None or expected is None:
        assert actual is expected
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def main():
    if not (DATA / 'baseline_sha256.json').is_file():
        raise FileNotFoundError('Original artifact snapshot missing')
    protect_original()
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    frozen = json.loads((ART / 'frozen_before_test.json').read_text(encoding='utf-8'))
    assert frozen['test_outcomes_used_for_selection'] is False
    assert summary['selection'] == frozen['selection']
    assert summary['thresholds'] == frozen['thresholds']
    for relative, digest in frozen['source_sha256'].items():
        verify(ROOT / relative, digest)
    for relative, digest in frozen['artifact_sha256'].items():
        verify(ART / relative, digest)
    assert provenance['counts'] == {'risk': 1600, 'validation': 200, 'calibration': 200, 'internal': 300, 'external': 200}
    assert provenance['exact_duplicates'] == provenance['normalized_duplicates'] == 0
    assert provenance['audited_unique_records'] == 4700
    for name, digest in provenance['license_sha256'].items():
        verify(DATA / name, digest)
    old = pd.read_csv(ROOT / 'data' / 'ptb_selection.csv')
    selected = pd.read_csv(DATA / 'ptb_selection.csv')
    assert len(selected) == 1300 and not selected.patient_id.duplicated().any()
    assert not selected.patient_id.isin(old.patient_id).any()
    full_arrays = 0
    for relative, digest in provenance['prepared_sha256'].items():
        if (DATA / relative).exists():
            verify(DATA / relative, digest)
            full_arrays += 1
    frames = {}
    for split, count in provenance['counts'].items():
        f = pd.read_csv(ART / f'{split}_cases.csv')
        assert len(f) == count * 18 and f.record.nunique() == count
        assert (f.groupby('record').size() == 18).all()
        assert not f.duplicated(['record', 'lead', 'gap_seconds']).any()
        assert np.isfinite(f.select_dtypes('number').to_numpy()).all()
        assert set(f.lead) == set(LEADS[6:]) and set(f.gap_seconds) == {.2, .5, 1.}
        np.testing.assert_allclose(f.end - f.start, f.gap_seconds * 100)
        frames[split] = f
    assert sum(len(f) for f in frames.values()) == 45000
    assert sum(f.record.nunique() for f in frames.values()) == len(set().union(*(set(f.record) for f in frames.values())))
    for policy, (_, score) in POLICIES.items():
        if policy != 'old':
            for coverage, threshold in summary['thresholds'][policy].items():
                close(threshold, np.quantile(frames['calibration'][score], float(coverage)))
    for split in ['internal', 'external']:
        f = frames[split]
        for policy, (method, score) in POLICIES.items():
            stats = summary[split]['policies'][policy]
            error = f[f'{method}_mae'].to_numpy()
            risk = f[score].to_numpy()
            labels = error > .1
            rejected = risk > stats['threshold']
            accepted = ~rejected
            indices = np.lexsort((f.tie_break.to_numpy(), risk))[:int(np.ceil(.8 * len(f)))]
            close(stats['mean_mae'], error.mean())
            close(stats['mean_rmse'], f[f'{method}_rmse'].mean())
            close(stats['selected_80_mae'], error[indices].mean())
            close(stats['fixed_coverage'], accepted.mean())
            close(stats['fixed_accepted_mae'], error[accepted].mean() if accepted.any() else None)
            counts = [int((~labels & ~rejected).sum()), int((~labels & rejected).sum()),
                      int((labels & ~rejected).sum()), int((labels & rejected).sum())]
            assert stats['tn_fp_fn_tp'] == counts
            close(stats['accuracy'], (counts[0] + counts[3]) / len(f))
            close(stats['always_accept_accuracy'], (~labels).mean())
            if labels.any() and (~labels).any():
                close(stats['balanced_accuracy'], (counts[0] / (counts[0] + counts[1]) + counts[3] / (counts[3] + counts[2])) / 2)
                close(stats['auroc'], roc_auc_score(labels, risk))
                close(stats['auprc'], average_precision_score(labels, risk))
        close(summary[split]['bootstrap']['reconstruction']['estimate'], (f.system_mae - f.local_ridge_mae).mean())
        for comparison, new_policy in [('risk_training_only_80', 'expanded_local'), ('full_system_80', 'system')]:
            close(summary[split]['bootstrap'][comparison]['estimate'],
                  summary[split]['policies'][new_policy]['selected_80_mae'] - summary[split]['policies']['old']['selected_80_mae'])
            assert summary[split]['bootstrap'][comparison]['ci95'][0] <= summary[split]['bootstrap'][comparison]['ci95'][1]
    bundle = joblib.load(ART / 'models.joblib')
    assert list(bundle['config']) == summary['selection']['selected_reconstruction']
    for key, choice in [('local_risk_model', 'local_risk'), ('system_risk_model', 'system_risk')]:
        selected_choice = summary['selection'][choice]
        params = selected_choice['candidates'][selected_choice['selected_index']]
        assert bundle[key].n_iter_ == params['max_iter']
    with np.load(ART / 'demo.npz', allow_pickle=False) as pack:
        assert len(pack['ids']) == 16
        for signal, record, split in zip(pack['signals'], pack['ids'], pack['splits']):
            row = frames[str(split)][frames[str(split)].record == str(record)].iloc[0]
            observed, mask = make_case(signal, LEADS.index(row.lead), int(row.end - row.start), int(row.seed))
            result = predict_v2(observed, mask, bundle)
            close(result['risk'], row.system_risk)
            close(np.abs(result['reconstruction'][mask] - signal[mask]).mean(), row.system_mae)
            np.testing.assert_array_equal(result['reconstruction'][~mask], signal[~mask])
            observed[mask] = 10000
            changed = predict_v2(observed, mask, bundle)
            close(changed['risk'], result['risk'])
            np.testing.assert_array_equal(changed['reconstruction'], result['reconstruction'])
    print(f'V2 verified: 45,000 cases; frozen models/thresholds; 16 inference/leakage checks; original artifacts unchanged. Full prepared arrays checked: {full_arrays}/5 (omitted from portable ZIP).')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
