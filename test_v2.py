from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from prepare_v2 import select_ptb_v2, fetch_checked
from ecg_core import FEATURES, make_case, fit_global, reconstruct, feature_vector
from ecg_v2 import reconstruct_temporal, temporal_features


def test_v2_selection_excludes_all_previous_patients_and_separates_roles():
    meta = pd.DataFrame({'ecg_id': np.arange(12000), 'patient_id': np.arange(12000),
                         'strat_fold': np.arange(12000) % 10 + 1})
    duplicate = meta.copy()
    duplicate.ecg_id += 12000
    old = meta.iloc[:2300]
    chosen = select_ptb_v2(pd.concat([meta, duplicate]), old)
    assert not chosen.patient_id.duplicated().any()
    assert not set(chosen.patient_id) & set(old.patient_id)
    assert chosen.groupby('split').size().to_dict() == {
        'risk_new': 600, 'validation': 200, 'calibration': 200, 'internal': 300}
    assert set(chosen[chosen.split == 'internal'].strat_fold) == {10}
    assert set(chosen[chosen.split.isin(['validation', 'calibration'])].strat_fold) == {9}
    assert chosen.ecg_id.max() < 12000
    pd.testing.assert_frame_equal(chosen, select_ptb_v2(pd.concat([meta, duplicate]), old))


def test_checked_fetch_rejects_corrupt_cached_download_without_network(tmp_path, monkeypatch):
    import prepare_v2
    path = tmp_path / 'signal.dat'
    path.write_bytes(b'wrong')
    monkeypatch.setattr(prepare_v2.requests, 'get', lambda *a, **k: pytest.fail('network'))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        fetch_checked('https://example.invalid/signal.dat', path, sha256(b'correct').hexdigest())


def test_range_download_rejects_a_server_ignoring_range(tmp_path, monkeypatch):
    import prepare_v2
    import requests
    response = requests.Response()
    response.status_code = 200
    response._content = b'abcd'
    monkeypatch.setattr(prepare_v2.requests, 'get', lambda *a, **k: response)
    with pytest.raises(ValueError, match='Content-Range'):
        fetch_checked('https://example.invalid/manifest', tmp_path / 'part', byte_range=(0, 3, 100))
    assert not (tmp_path / 'part').exists()


def test_temporal_ridge_recovers_known_lag_and_does_not_see_hidden_truth():
    rng = np.random.default_rng(42)
    signal = rng.normal(0, .1, (1000, 12))
    signal[1:, 6] = .8 * signal[:-1, 0] - .3 * signal[1:, 1] + .02
    observed, mask = make_case(signal, 6, 50, 55)
    filled, residual = reconstruct_temporal(observed, mask, 1, .001)
    assert np.abs(filled[mask] - signal[mask]).mean() < .001
    np.testing.assert_array_equal(filled[~mask], signal[~mask])
    assert np.isfinite(filled).all()
    changed = observed.copy()
    changed[mask] = 10000
    other, other_residual = reconstruct_temporal(changed, mask, 1, .001)
    np.testing.assert_array_equal(filled, other)
    np.testing.assert_array_equal(residual, other_residual)
    base = reconstruct(observed, mask, fit_global(np.array([signal])))
    f = temporal_features(observed, mask, base, filled, residual)
    g = temporal_features(changed, mask, base, other, other_residual)
    np.testing.assert_array_equal(f, g)
    assert len(f) == 15
    assert np.isfinite(f).all()


def test_temporal_ridge_rejects_unsupported_radius_and_invalid_observation():
    x = np.ones((1000, 12))
    observed, mask = make_case(x, 6, 50, 10)
    with pytest.raises(ValueError):
        reconstruct_temporal(observed, mask, 0, .001)
    observed[0, 0] = np.inf
    with pytest.raises(ValueError):
        reconstruct_temporal(observed, mask, 1, .001)


def test_v2_policy_uses_fixed_threshold_and_reports_majority_baseline():
    from run_v2 import policy_metrics
    error = np.array([.01, .02, .2, .3])
    score = np.array([1., 4., 3., 5.])
    result = policy_metrics(error, error, score, np.arange(4), 3.5)
    assert result['fixed_coverage'] == .5
    assert result['tn_fp_fn_tp'] == [1, 1, 1, 1]
    assert result['accuracy'] == .5
    assert result['balanced_accuracy'] == .5
    assert result['always_accept_accuracy'] == .5
    assert result['threshold'] == 3.5


def test_v2_paired_bootstrap_preserves_equal_methods():
    from run_v2 import paired_bootstrap
    frame = pd.DataFrame({'record': ['a', 'a', 'b', 'b'], 'tie_break': np.arange(4),
                          'local_ridge_mae': [.01, .1, .02, .2], 'system_mae': [.01, .1, .02, .2],
                          'old_risk': [1., 2., 3., 4.], 'new_local_risk': [1., 2., 3., 4.],
                          'system_risk': [1., 2., 3., 4.]})
    result = paired_bootstrap(frame, repeats=20)
    for comparison in ['reconstruction', 'risk_training_only_80', 'full_system_80']:
        assert result[comparison]['estimate'] == 0
        assert result[comparison]['ci95'] == [0, 0]


def test_v2_inference_uses_bundle_features_and_frozen_threshold():
    from sklearn.dummy import DummyRegressor
    from ecg_v2 import predict_v2, FEATURES_V2
    signal = np.random.default_rng(10).normal(0, .1, (1000, 12))
    observed, mask = make_case(signal, 7, 20, 12)
    model = DummyRegressor(strategy='constant', constant=np.log1p(.03 / .01))
    model.fit(pd.DataFrame(np.zeros((2, 15)), columns=FEATURES_V2), [0, 0])
    bundle = {'global_models': fit_global(np.array([signal])), 'config': ('temporal_r1_p001', 1, .001),
              'features': FEATURES_V2, 'system_risk_model': model,
              'thresholds': {'system': {'0.8': .02}}}
    result = predict_v2(observed, mask, bundle)
    assert np.isclose(result['risk'], .03)
    assert not result['accepted']
    assert result['threshold'] == .02
    np.testing.assert_array_equal(result['reconstruction'][~mask], signal[~mask])


def test_policy_without_large_errors_does_not_invent_an_auc():
    from run_v2 import policy_metrics
    result = policy_metrics(np.zeros(4), np.zeros(4), np.arange(4), np.arange(4), 10.)
    assert result['auroc'] is None
    assert result['auprc'] is None
    assert result['balanced_accuracy'] is None
    assert result['always_accept_accuracy'] == 1.


def test_v2_evaluator_produces_paired_cases_and_recomputable_features(tmp_path, monkeypatch):
    import run_v2
    from ecg_v2 import CANDIDATES, FEATURES_V2
    from sklearn.dummy import DummyRegressor
    signal = np.random.default_rng(20).normal(0, .1, (1000, 12)).astype(np.float32)
    np.savez_compressed(tmp_path / 'validation.npz', signals=signal[None], ids=np.array(['test']))
    model = DummyRegressor(strategy='constant', constant=0)
    model.fit(pd.DataFrame(np.zeros((2, 12)), columns=run_v2.FEATURES), [0, 0])
    original = {'global_models': fit_global(np.array([signal])), 'risk_model': model}
    monkeypatch.setattr(run_v2, 'DATA', tmp_path)
    frame = run_v2.evaluate('validation', original)
    assert len(frame) == 18
    run_v2.set_system(frame, CANDIDATES[1])
    row = frame.iloc[0]
    lead = run_v2.LEADS.index(row.lead)
    observed, mask = make_case(signal, lead, row.end - row.start, int(row.seed))
    base = reconstruct(observed, mask, original['global_models'])
    filled, residual = reconstruct_temporal(observed, mask, 1, .001)
    expected = temporal_features(observed, mask, base, filled, residual)
    np.testing.assert_allclose(row[FEATURES_V2].to_numpy(dtype=float), expected)
    assert np.isclose(row.system_mae, np.abs(filled[mask] - signal[mask]).mean())


def test_checked_fetch_retries_transient_server_error_then_verifies_hash(tmp_path, monkeypatch):
    import prepare_v2
    import requests
    responses = []
    for status in [500, 200]:
        response = requests.Response()
        response.status_code = status
        response._content = b'valid'
        responses.append(response)
    monkeypatch.setattr(prepare_v2.requests, 'get', lambda *a, **k: responses.pop(0))
    delays = []
    monkeypatch.setattr(prepare_v2.time, 'sleep', delays.append)
    path = fetch_checked('https://example.invalid/file', tmp_path / 'file', sha256(b'valid').hexdigest())
    assert path.read_bytes() == b'valid'
    assert delays == [1]
    assert not responses


def test_v2_report_verdict_requires_an_interval_strictly_below_zero():
    from make_report_v2 import verdict
    assert 'ниже' in verdict({'ci95': [-2., -1.]})
    assert 'выше' in verdict({'ci95': [1., 2.]})
    assert 'не установлено' in verdict({'ci95': [-1., 0.]})


def test_portable_package_includes_v2_artifacts_but_not_full_prepared_data(tmp_path, monkeypatch):
    import package_project
    for name in ['artifacts/v2/models.joblib', 'artifacts/v2/demo.npz', 'data/v2/provenance.json',
                 'data/v2/internal.npz', 'data/raw/signal.dat', 'tasks/plan.md', '.venv/secret.txt', '.gitattributes']:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'file')
    monkeypatch.setattr(package_project, 'ROOT', tmp_path)
    names = {p.relative_to(tmp_path).as_posix() for p in package_project.collect_files()}
    assert names == {'artifacts/v2/models.joblib', 'artifacts/v2/demo.npz', 'data/v2/provenance.json',
                     'tasks/plan.md', '.gitattributes'}


def test_risk_fit_uses_training_targets_not_validation_targets():
    from run_v2 import fit_risk
    from threadpoolctl import threadpool_limits
    training = pd.DataFrame(np.zeros((4, 12)), columns=FEATURES)
    training['error'] = .03
    validation = pd.DataFrame(np.zeros((4, 12)), columns=FEATURES)
    validation['error'] = [1., 2., 3., 4.]
    validation['tie_break'] = np.arange(4)
    with threadpool_limits(limits=1):
        model, choice = fit_risk(training, validation, FEATURES, 'error')
        predictions = .01 * np.expm1(model.predict(validation[FEATURES]))
    np.testing.assert_allclose(predictions, .03)
    assert choice['selected_index'] == 0
    assert model.n_iter_ == 100


@pytest.mark.parametrize('start,length', [(100, 10), (11, 50), (930, 50)])
def test_inference_rejects_gaps_outside_the_experimental_domain(start, length):
    from ecg_v2 import predict_v2
    observed = np.zeros((1000, 12))
    mask = np.zeros_like(observed, dtype=bool)
    mask[start:start + length, 6] = True
    observed[mask] = np.nan
    with pytest.raises(ValueError, match='V2 supports'):
        predict_v2(observed, mask, {})


def test_findings_summary_shows_improvement_and_deterioration_without_diagnosis_claims():
    from make_findings_v2 import findings
    summary = {'training_records': 1600, 'training_cases': 28800,
               'selection': {'selected_reconstruction': ['temporal_r2_p001', 2, .001],
                             'system_risk': {'selected_index': 0, 'candidates': [{'max_iter': 300, 'max_leaf_nodes': 15}]}}}
    for split, before, after in [('internal', .05, .04), ('external', .1, .12)]:
        summary[split] = {'records': 300 if split == 'internal' else 200,
                         'policies': {p: {'mean_mae': before if p == 'old' else after,
                                         'selected_80_mae': (before if p == 'old' else after) / 2,
                                         'auroc': .9, 'accuracy': .8, 'balanced_accuracy': .9,
                                         'always_accept_accuracy': .95, 'fixed_coverage': .8}
                                      for p in ['old', 'expanded_local', 'system']},
                         'bootstrap': {key: {'ci95': [-.01, .01], 'estimate': 0}
                                       for key in ['reconstruction', 'risk_training_only_80', 'full_system_80']}}
    blocks = findings(summary)
    rows = next(value[1] for kind, value in blocks
                if kind == 'table' and value[0].startswith('Меньшая MAE'))
    assert rows[1][2] == '-20.00%'
    assert rows[2][2] == '+20.00%'
    text = str(blocks)
    assert '28 800' in text and '300' in text and '15' in text
    assert 'диагностики' in text and 'не установлено' in text
