"""Verify V3 from case CSVs, frozen bytes, cohorts and actual bundle inference."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from ecg_core import LEADS, make_case
from ecg_v2 import FEATURES_V2, predict_v2
from ecg_v3 import predict_v3, decode_scores, CANDIDATES
from prepare_data import verify
from prepare_v3 import ROOT, DATA, COUNTS, SEED, protect_baseline
from run_v3 import ART, POLICIES, features_for
from verify_v2 import close


def read_cases(split):
    # Default parsing can move a feature across a tree's float64 split threshold.
    return pd.read_csv(ART / f'{split}_cases.csv', float_precision='round_trip')


def main():
    if not (DATA / 'baseline_sha256.json').is_file():
        raise FileNotFoundError('V1/V2 snapshot missing')
    protect_baseline()
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    frozen = json.loads((ART / 'frozen_before_test.json').read_text(encoding='utf-8'))
    assert frozen['test_outcomes_used_for_selection'] is False
    assert summary['selection'] == frozen['selection'] and summary['thresholds'] == frozen['thresholds']
    assert provenance['counts'] == COUNTS and summary['seed'] == provenance['seed'] == SEED
    assert provenance['exact_duplicates'] == provenance['normalized_duplicates'] == provenance['patient_overlap_ptb'] == 0
    assert provenance['audited_unique_records'] == 8400 and provenance['new_records'] == 3700
    for name, digest in frozen['source_sha256'].items():
        verify(ROOT / name, digest)
    for name, digest in frozen['artifact_sha256'].items():
        verify(ART / name, digest)
    arrays = 0
    for name, digest in frozen['data_sha256'].items():
        path = DATA / name
        if path.is_file():
            verify(path, digest)
            arrays += int(path.suffix == '.npz')
        elif path.suffix != '.npz':
            raise FileNotFoundError(path)
    old = pd.concat([pd.read_csv(ROOT / 'data/ptb_selection.csv'), pd.read_csv(ROOT / 'data/v2/ptb_selection.csv')])
    ptb = pd.read_csv(DATA / 'ptb_selection.csv')
    assert len(ptb) == 3500 and not ptb.patient_id.duplicated().any()
    assert not ptb.patient_id.isin(old.patient_id).any()
    assert ptb.groupby('split').size().to_dict() == {'risk_new': 2400, 'validation': 300, 'calibration': 300, 'internal': 500}
    for split, folds in [('risk_new', set(range(1, 9))), ('validation', {9}), ('calibration', {9}), ('internal', {10})]:
        assert set(ptb[ptb.split == split].strat_fold) <= folds
    cpsc = pd.read_csv(DATA / 'cpsc_selection.csv')
    assert len(cpsc) == 200 and not cpsc.record.duplicated().any()
    assert (cpsc.source_samples >= 5000).all() and (cpsc.window_start == 0).all() and (cpsc.window_end == 5000).all()
    screening = pd.read_csv(DATA / 'cpsc_screening.csv')
    assert screening.accepted.sum() == 200 and (~screening.accepted).sum() == len(provenance['exclusions'])
    assert set('CPSC:' + screening[screening.accepted].path.str.extract(r'(A\d+)\.hea$', expand=False)) == set(cpsc.record)
    verify(ROOT / 'PROTOCOL_V3_AMENDMENT_01.md', provenance['amendment_sha256'])
    expected_training = set('PTB:' + old[old.split.isin(['risk', 'risk_new'])].ecg_id.astype(str))
    expected_training |= set(pd.read_csv(ROOT / 'data/v2/georgia_selection.csv').record)
    expected_training |= set('PTB:' + ptb[ptb.split == 'risk_new'].ecg_id.astype(str))
    frames = {}
    for split, count in COUNTS.items():
        frame = read_cases(split)
        assert len(frame) == count * 18 and frame.record.nunique() == count
        assert (frame.groupby('record').size() == 18).all() and not frame.duplicated(['record', 'lead', 'gap_seconds']).any()
        assert np.isfinite(frame.select_dtypes('number').to_numpy()).all()
        assert set(frame.lead) == set(LEADS[6:]) and set(frame.gap_seconds) == {.2, .5, 1.}
        np.testing.assert_allclose(frame.end - frame.start, frame.gap_seconds * 100)
        assert (frame.start >= 50).all() and (frame.end <= 950).all()
        expected = expected_training if split == 'risk' else set(cpsc.record) if split == 'external' else set(
            'PTB:' + ptb[ptb.split == split].ecg_id.astype(str))
        assert set(frame.record) == expected
        frames[split] = frame
    assert sum(len(f) for f in frames.values()) == 95400
    assert sum(f.record.nunique() for f in frames.values()) == len(set().union(*(set(f.record) for f in frames.values())))
    assert summary['training_records'] == 4000 and summary['training_cases'] == 72000
    baseline = joblib.load(ROOT / 'artifacts/v2/models.joblib')
    bundle = joblib.load(ART / 'models.joblib')
    assert bundle['thresholds']['v2'] == summary['thresholds']['v2'] == baseline['thresholds']['system']
    assert tuple(bundle['config']) in CANDIDATES and list(bundle['config']) == summary['selection']['selected_reconstruction']
    assert bundle['features'] == FEATURES_V2 and tuple(bundle['v2_config']) == tuple(baseline['config'])
    objectives = summary['selection']['reconstruction_validation_mae']
    for candidate in CANDIDATES:
        close(objectives[candidate[0]], frames['validation'][f'{candidate[0]}_mae'].mean())
    assert bundle['config'][0] == min(objectives, key=objectives.get)
    for model_key, target_key, choice_key, config, score in [
            ('score_only_model', 'score_only_target', 'score_only', bundle['v2_config'], 'new_v2_risk'),
            ('system_risk_model', 'system_risk_target', 'system_risk', bundle['config'], 'system_risk')]:
        choice = summary['selection'][choice_key]
        assert len(choice['candidates']) == 6
        assert choice['selected_index'] == int(np.argmin([c['validation_selected_80_mae'] for c in choice['candidates']]))
        params = choice['candidates'][choice['selected_index']]
        model = bundle[model_key]
        assert model.n_iter_ == params['max_iter'] and model.max_leaf_nodes == params['max_leaf_nodes']
        assert bundle[target_key] == params['target'] and list(model.feature_names_in_) == FEATURES_V2
        for frame in frames.values():
            close(frame[score].to_numpy(), decode_scores(model.predict(features_for(frame, config)), params['target']))
    for policy, (_, score) in POLICIES.items():
        if policy != 'v2':
            for coverage, threshold in summary['thresholds'][policy].items():
                close(threshold, np.quantile(frames['calibration'][score], float(coverage)))
    for split in ['internal', 'external']:
        frame = frames[split]
        assert summary[split]['records'] == COUNTS[split] and summary[split]['cases'] == len(frame)
        for policy, (method, score) in POLICIES.items():
            stats = summary[split]['policies'][policy]
            error, risk = frame[f'{method}_mae'].to_numpy(), frame[score].to_numpy()
            labels, rejected = error > .1, risk > summary['thresholds'][policy]['0.8']
            accepted = ~rejected
            indices = np.lexsort((frame.tie_break.to_numpy(), risk))[:int(np.ceil(.8 * len(frame)))]
            close(stats['mean_mae'], error.mean())
            close(stats['mean_rmse'], frame[f'{method}_rmse'].mean())
            close(stats['selected_80_mae'], error[indices].mean())
            close(stats['fixed_coverage'], accepted.mean())
            close(stats['fixed_accepted_mae'], error[accepted].mean() if accepted.any() else None)
            close(stats['fixed_accepted_large_error_rate'], labels[accepted].mean() if accepted.any() else None)
            counts = [int((~labels & ~rejected).sum()), int((~labels & rejected).sum()),
                      int((labels & ~rejected).sum()), int((labels & rejected).sum())]
            assert stats['tn_fp_fn_tp'] == counts
            close(stats['accuracy'], (counts[0] + counts[3]) / len(frame))
            close(stats['always_accept_accuracy'], (~labels).mean())
            close(stats['large_error_prevalence'], labels.mean())
            close(stats['missed_large_error_fraction'], counts[2] / (counts[2] + counts[3]) if labels.any() else None)
            if labels.any() and (~labels).any():
                close(stats['balanced_accuracy'], (counts[0] / (counts[0] + counts[1]) + counts[3] / (counts[3] + counts[2])) / 2)
                close(stats['auroc'], roc_auc_score(labels, risk))
                close(stats['auprc'], average_precision_score(labels, risk))
            else:
                assert stats['auroc'] is stats['auprc'] is stats['balanced_accuracy'] is None
        close(summary[split]['bootstrap']['reconstruction']['estimate'], (frame.system_mae - frame.v2_mae).mean())
        for comparison, policy in [('risk_training_only_80', 'score_only'), ('full_system_80', 'system')]:
            close(summary[split]['bootstrap'][comparison]['estimate'],
                  summary[split]['policies'][policy]['selected_80_mae'] - summary[split]['policies']['v2']['selected_80_mae'])
    with np.load(ART / 'demo.npz', allow_pickle=False) as pack:
        assert len(pack['ids']) == 16
        for signal, record, split in zip(pack['signals'], pack['ids'], pack['splits']):
            row = frames[str(split)][frames[str(split)].record == str(record)].iloc[0]
            observed, mask = make_case(signal, LEADS.index(row.lead), int(row.end - row.start), int(row.seed))
            result, old_result = predict_v3(observed, mask, bundle), predict_v2(observed, mask, baseline)
            close(result['risk'], row.system_risk)
            close(old_result['risk'], row.v2_risk)
            close(np.abs(result['reconstruction'][mask] - signal[mask]).mean(), row.system_mae)
            close(np.abs(old_result['reconstruction'][mask] - signal[mask]).mean(), row.v2_mae)
            assert result['accepted'] == (row.system_risk <= bundle['thresholds']['system']['0.8'])
            np.testing.assert_array_equal(result['reconstruction'][~mask], signal[~mask])
            observed[mask] = 10000
            changed = predict_v3(observed, mask, bundle)
            close(changed['risk'], result['risk'])
            np.testing.assert_array_equal(changed['reconstruction'], result['reconstruction'])
    print(f'V3 verified: 95,400 cases; cohorts; frozen bytes/targets/thresholds; arithmetic; 16 V2/V3 inference/leakage checks. Prepared arrays: {arrays}/5; earlier artifacts preserved.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
