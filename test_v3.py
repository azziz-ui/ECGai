from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecg_core import LEADS


def test_v3_selection_separates_patients_and_excludes_v1_v2():
    from prepare_v3 import select_ptb_v3
    meta = pd.DataFrame({'ecg_id': np.arange(20000), 'patient_id': np.arange(20000),
                         'strat_fold': np.arange(20000) % 10 + 1})
    duplicate = meta.copy()
    duplicate.ecg_id += 20000
    old = meta.iloc[:3600]
    chosen = select_ptb_v3(pd.concat([meta, duplicate]), old)
    assert len(chosen) == 3500 and not chosen.patient_id.duplicated().any()
    assert not set(chosen.patient_id) & set(old.patient_id)
    assert chosen.groupby('split').size().to_dict() == {
        'risk_new': 2400, 'validation': 300, 'calibration': 300, 'internal': 500}
    assert set(chosen[chosen.split == 'risk_new'].strat_fold) <= set(range(1, 9))
    assert set(chosen[chosen.split == 'internal'].strat_fold) == {10}
    assert set(chosen[chosen.split.isin(['validation', 'calibration'])].strat_fold) == {9}
    assert chosen.ecg_id.max() < 20000
    pd.testing.assert_frame_equal(chosen, select_ptb_v3(pd.concat([meta, duplicate]), old))


def test_cpsc_eligibility_excludes_short_records_and_rejects_bad_units():
    from prepare_v3 import cpsc_eligible
    header = SimpleNamespace(n_sig=12, fs=500, sig_len=3000,
                             sig_name=LEADS, units=['mV'] * 12)
    assert not cpsc_eligible(header)
    header.sig_len = 5000
    assert cpsc_eligible(header)
    header.sig_len = 30000
    assert cpsc_eligible(header)
    header.units = ['uV'] * 12
    with pytest.raises(ValueError, match='CPSC'):
        cpsc_eligible(header)


def test_cpsc_reader_trims_before_resampling_and_never_pads(monkeypatch):
    import prepare_v3
    from scipy.signal import resample_poly
    first = np.random.default_rng(5).normal(0, .1, (5000, 12))
    fields = {'sig_name': LEADS, 'units': ['mV'] * 12, 'fs': 500}
    def read(path, **kwargs):
        assert kwargs == {'sampfrom': 0, 'sampto': 5000}
        return first.copy(), fields
    monkeypatch.setattr(prepare_v3.wfdb, 'rdsamp', read)
    result = prepare_v3.read_cpsc('unused')
    np.testing.assert_array_equal(result, resample_poly(first, 1, 5, axis=0).astype(np.float32))
    assert result.shape == (1000, 12)


def test_cpsc_reader_rejects_incomplete_window(monkeypatch):
    import prepare_v3
    fields = {'sig_name': LEADS, 'units': ['mV'] * 12, 'fs': 500}
    monkeypatch.setattr(prepare_v3.wfdb, 'rdsamp', lambda *a, **k: (np.zeros((3000, 12)), fields))
    with pytest.raises(ValueError, match='first-ten-second'):
        prepare_v3.read_cpsc('unused')


def test_cpsc_duplicate_filter_keeps_first_and_does_not_admit_scaled_copy():
    from prepare_v3 import admit_cpsc
    signal = np.random.default_rng(81).normal(size=(1000, 12)).astype(np.float32)
    seen = {}
    assert admit_cpsc('first', signal, seen) is None
    before = seen.copy()
    assert admit_cpsc('exact_repeat', signal.copy(), seen) == 'first'
    assert admit_cpsc('scaled_repeat', signal * 2, seen) == 'first'
    assert seen == before
    other = np.random.default_rng(82).normal(size=(1000, 12)).astype(np.float32)
    assert admit_cpsc('next_unique', other, seen) is None
    assert len(seen) == 4


def test_v3_duplicate_audit_catches_normalized_copies(tmp_path):
    from prepare_v3 import audit_duplicates
    signal = np.random.default_rng(8).normal(size=(1000, 12)).astype(np.float32)
    first, second = tmp_path / 'one.npz', tmp_path / 'two.npz'
    np.savez_compressed(first, signals=signal[None], ids=np.array(['a']))
    assert audit_duplicates([first]) == 1
    np.savez_compressed(second, signals=signal[None], ids=np.array(['b']))
    with pytest.raises(ValueError, match='Duplicate'):
        audit_duplicates([first, second])
    np.savez_compressed(second, signals=(signal * 2)[None], ids=np.array(['b']))
    with pytest.raises(ValueError, match='Duplicate'):
        audit_duplicates([first, second])


@pytest.mark.parametrize('radius', [4, 8])
def test_v3_wider_context_recovers_lag_without_hidden_truth(radius):
    from ecg_core import make_case
    from ecg_v3 import reconstruct_temporal
    signal = np.random.default_rng(42).normal(0, .1, (1000, 12))
    signal[radius:, 6] = .8 * signal[:-radius, 0] - .3 * signal[radius:, 1] + .02
    observed, mask = make_case(signal, 6, 100, 55)
    filled, residual = reconstruct_temporal(observed, mask, radius, .01)
    assert np.abs(filled[mask] - signal[mask]).mean() < .004
    np.testing.assert_array_equal(filled[~mask], signal[~mask])
    observed[mask] = 10000
    changed, changed_residual = reconstruct_temporal(observed, mask, radius, .01)
    np.testing.assert_array_equal(changed, filled)
    np.testing.assert_array_equal(changed_residual, residual)


def test_v3_baseline_is_byte_identical_to_frozen_v2_reconstruction():
    from ecg_core import make_case
    from ecg_v2 import reconstruct_temporal as v2
    from ecg_v3 import reconstruct_temporal as v3
    signal = np.random.default_rng(43).normal(0, .1, (1000, 12))
    observed, mask = make_case(signal, 7, 50, 3)
    for before, after in zip(v2(observed, mask, 2, .01), v3(observed, mask, 2, .01)):
        np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError):
        v3(observed, mask, 16, .01)


def test_v3_score_decoding_supports_both_targets_and_rejects_nonfinite():
    from ecg_v3 import decode_scores
    np.testing.assert_allclose(decode_scores(np.log1p(np.array([.03, .05]) / .01), 'log'), [.03, .05])
    np.testing.assert_array_equal(decode_scores(np.array([-.01, .05]), 'mae'), [0, .05])
    with pytest.raises(ValueError):
        decode_scores([np.inf], 'mae')
    with pytest.raises(ValueError):
        decode_scores([0], 'disease_probability')


@pytest.mark.parametrize('target', ['log', 'mae'])
def test_v3_inference_uses_recorded_target_and_fixed_threshold(target):
    from sklearn.dummy import DummyRegressor
    from ecg_core import make_case, fit_global
    from ecg_v2 import FEATURES_V2
    from ecg_v3 import predict_v3
    signal = np.random.default_rng(44).normal(0, .1, (1000, 12))
    observed, mask = make_case(signal, 8, 20, 12)
    constant = np.log1p(.03 / .01) if target == 'log' else .03
    model = DummyRegressor(strategy='constant', constant=constant)
    model.fit(pd.DataFrame(np.zeros((2, 15)), columns=FEATURES_V2), [0, 0])
    bundle = {'global_models': fit_global(signal[None]), 'config': ('temporal_r4_p01', 4, .01),
              'features': FEATURES_V2, 'system_risk_model': model, 'system_risk_target': target,
              'thresholds': {'system': {'0.8': .02}}}
    result = predict_v3(observed, mask, bundle)
    assert np.isclose(result['risk'], .03) and not result['accepted']
    assert result['threshold'] == .02
    np.testing.assert_array_equal(result['reconstruction'][~mask], signal[~mask])


def test_v3_evaluator_pairs_candidates_and_matches_frozen_baseline(tmp_path, monkeypatch):
    import run_v3
    from sklearn.dummy import DummyRegressor
    from ecg_core import fit_global, make_case
    from ecg_v2 import FEATURES_V2, predict_v2
    signal = np.random.default_rng(46).normal(0, .1, (1000, 12)).astype(np.float32)
    np.savez_compressed(tmp_path / 'validation.npz', signals=signal[None], ids=np.array(['test']))
    model = DummyRegressor(strategy='constant', constant=np.log1p(.03 / .01))
    model.fit(pd.DataFrame(np.zeros((2, 15)), columns=FEATURES_V2), [0, 0])
    bundle = {'global_models': fit_global(signal[None]), 'config': ('temporal_r2_p01', 2, .01),
              'features': FEATURES_V2, 'system_risk_model': model, 'thresholds': {'system': {'0.8': .02}}}
    monkeypatch.setattr(run_v3, 'DATA', tmp_path)
    frame = run_v3.evaluate('validation', bundle)
    assert len(frame) == 18 and len(frame.columns) > 30
    row = frame.iloc[0]
    observed, mask = make_case(signal, LEADS.index(row.lead), int(row.end - row.start), int(row.seed))
    result = predict_v2(observed, mask, bundle)
    assert np.isclose(row.v2_risk, result['risk'])
    assert np.isclose(row.v2_mae, np.abs(result['reconstruction'][mask] - signal[mask]).mean())
    assert list(run_v3.features_for(frame, bundle['config']).columns) == FEATURES_V2


@pytest.mark.parametrize('radius', [2, 8])
def test_v3_case_checkpoints_survive_interruption_without_changing_results(tmp_path, monkeypatch, radius):
    import run_v3
    from shutil import copytree
    from sklearn.dummy import DummyRegressor
    from ecg_core import fit_global
    from ecg_v2 import FEATURES_V2
    signals = np.random.default_rng(84).normal(0, .1, (2, 1000, 12)).astype(np.float32)
    source = tmp_path / 'risk.npz'
    np.savez_compressed(source, signals=signals, ids=np.array(['first', 'second']))
    model = DummyRegressor(strategy='constant', constant=np.log1p(.03 / .01))
    model.fit(pd.DataFrame(np.zeros((2, 15)), columns=FEATURES_V2), [0, 0])
    bundle = {'global_models': fit_global(signals[:1]), 'config': ('temporal_r2_p01', 2, .01),
              'features': FEATURES_V2, 'system_risk_model': model}
    config = (f'temporal_r{radius}_p01', radius, .01)
    monkeypatch.setattr(run_v3, 'DATA', tmp_path)
    monkeypatch.setattr(run_v3, 'CHECKPOINT_RECORDS', 1)
    expected = run_v3.evaluate('risk', bundle, config)
    original = run_v3.make_case
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 19:
            raise InterruptedError('simulated server interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(run_v3, 'make_case', interrupted)
    with pytest.raises(InterruptedError):
        run_v3.evaluate('risk', bundle, config, checkpoint=True)
    assert len(list((tmp_path / 'checkpoints/risk').glob('*.json.gz'))) == 1
    calls = 0
    resumed = run_v3.evaluate('risk', bundle, config, checkpoint=True)
    assert calls == 18  # The first record came from disk, not a second calculation.
    pd.testing.assert_frame_equal(expected, resumed, check_exact=True)
    (tmp_path / 'validation.npz').write_bytes(source.read_bytes())
    copytree(tmp_path / 'checkpoints/risk', tmp_path / 'checkpoints/validation')
    with pytest.raises(ValueError, match='checkpoint'):
        run_v3.evaluate('validation', bundle, config, checkpoint=True)
    np.savez_compressed(source, signals=signals * 2, ids=np.array(['first', 'second']))
    with pytest.raises(ValueError, match='checkpoint'):
        run_v3.evaluate('risk', bundle, config, checkpoint=True)


def test_v3_risk_fit_uses_only_training_targets_and_records_target_kind():
    from run_v3 import fit_risk
    from ecg_v3 import decode_scores, CANDIDATES
    from ecg_core import FEATURES
    frame = pd.DataFrame(np.zeros((40, 12)), columns=FEATURES)
    name = CANDIDATES[0][0]
    for suffix in ['mae', 'observed_mae', 'observed_p95', 'disagreement']:
        frame[f'{name}_{suffix}'] = .03
    frame['tie_break'] = np.arange(40)
    validation = frame.copy()
    validation[f'{name}_mae'] = np.linspace(.1, 1., 40)
    model, choice = fit_risk(frame, validation, CANDIDATES[0])
    selected = choice['candidates'][choice['selected_index']]
    assert selected['target'] in ('log', 'mae') and len(choice['candidates']) == 6
    from run_v3 import features_for
    np.testing.assert_allclose(decode_scores(model.predict(features_for(validation, CANDIDATES[0])), selected['target']), .03)


def test_v3_cluster_bootstrap_returns_zero_for_identical_systems():
    from run_v3 import paired_bootstrap
    frame = pd.DataFrame({'record': ['a', 'a', 'b', 'b'], 'tie_break': np.arange(4),
                          'v2_mae': [.01, .1, .02, .2], 'system_mae': [.01, .1, .02, .2],
                          'v2_risk': [1., 2., 3., 4.], 'new_v2_risk': [1., 2., 3., 4.],
                          'system_risk': [1., 2., 3., 4.]})
    result = paired_bootstrap(frame, repeats=20)
    for name in ['reconstruction', 'risk_training_only_80', 'full_system_80']:
        assert result[name]['estimate'] == 0 and result[name]['ci95'] == [0, 0]
    assert result['clusters'] == 2 and result['repeats'] == 20


def test_v3_runner_refuses_to_overwrite_frozen_experiment(tmp_path, monkeypatch):
    import run_v3
    (tmp_path / 'frozen_before_test.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(run_v3, 'ART', tmp_path)
    with pytest.raises(FileExistsError, match='already frozen'):
        run_v3.main()


def test_v3_case_reader_preserves_branch_sensitive_float64_features(tmp_path, monkeypatch):
    import verify_v3
    frame = pd.DataFrame({'record': ['test'], 'observed_residual_mae': [0.12819339275418165],
                          'predicted_peak_to_peak': [2.2751064463128166],
                          'temporal_observed_mae': [0.13048798384673987],
                          'system_risk': [0.68084046856187]})
    frame.to_csv(tmp_path / 'risk_cases.csv', index=False)
    monkeypatch.setattr(verify_v3, 'ART', tmp_path)
    pd.testing.assert_frame_equal(verify_v3.read_cases('risk'), frame, check_exact=True)


@pytest.mark.parametrize('start,length', [(100, 10), (11, 50), (930, 50)])
def test_v3_inference_rejects_unstudied_gap_domain(start, length):
    from ecg_v3 import predict_v3
    observed = np.zeros((1000, 12))
    mask = np.zeros_like(observed, dtype=bool)
    mask[start:start + length, 6] = True
    observed[mask] = np.nan
    with pytest.raises(ValueError, match='V3 supports'):
        predict_v3(observed, mask, {})


def test_v3_report_preserves_negative_and_positive_changes():
    from make_report_v3 import findings
    summary = {'selection': {'selected_reconstruction': ['temporal_r8_p01', 8, .01]}}
    for split, before, after in [('internal', .05, .04), ('external', .1, .12)]:
        summary[split] = {'policies': {'v2': {'mean_mae': before, 'selected_80_mae': before},
                                     'system': {'mean_mae': after, 'selected_80_mae': after}},
                          'bootstrap': {key: {'estimate': 0, 'ci95': [-.01, .01]}
                                        for key in ['reconstruction', 'full_system_80']}}
    blocks = findings(summary)
    rows = next(value[1] for kind, value in blocks if kind == 'table')
    assert rows[1][-1] == '-20.00%' and rows[2][-1] == '+20.00%'
    assert 'не установлено' in str(blocks) and 'диагностики' in str(blocks)


def test_v3_packaging_uses_a_separate_archive_and_omits_full_arrays(tmp_path, monkeypatch):
    import package_project
    root = tmp_path / 'ECG_Trust_Research'
    names = ['PROTOCOL_V3.md', 'requirements.txt', 'artifacts/summary.json', 'artifacts/models.joblib',
             'artifacts/demo.npz', 'data/provenance.json', 'reports/ECG_Trust_Research_RU.pdf',
             'reports/ECG_Trust_Research_RU.docx', '.gitignore', 'artifacts/v3/summary.json',
             'artifacts/v3/models.joblib', 'artifacts/v3/demo.npz', 'artifacts/v3/frozen_before_test.json',
             'data/v3/provenance.json', 'data/v3/CPSC_LICENSE.txt', 'reports/ECG_Trust_Research_V3_RU.pdf',
             'reports/ECG_Trust_Research_V3_RU.docx', 'reports/ECG_Trust_Research_V3_RU.md',
             'data/v3/risk.npz', 'data/raw/private.dat', 'data/v3/checkpoints/risk/00000_00100.json.gz']
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'test')
    old = tmp_path / 'ECG_Trust_Research.zip'
    old.write_bytes(b'preserved V2')
    monkeypatch.setattr(package_project, 'ROOT', root)
    package_project.main()
    assert old.read_bytes() == b'preserved V2'
    from zipfile import ZipFile
    with ZipFile(tmp_path / 'ECG_Trust_Research_V3.zip') as archive:
        files = archive.namelist()
        assert 'ECG_Trust_Research/data/v3/provenance.json' in files
        assert 'ECG_Trust_Research/data/v3/CPSC_LICENSE.txt' in files
        assert not any(n.endswith('/risk.npz') or '/raw/' in n for n in files)
        assert not any('/checkpoints/' in n for n in files)


def test_v3_model_card_example_runs_on_a_trusted_synthetic_bundle(tmp_path, monkeypatch):
    from pathlib import Path
    import joblib
    from sklearn.dummy import DummyRegressor
    from ecg_core import fit_global
    from ecg_v2 import FEATURES_V2
    card = Path(__file__).with_name('MODEL_CARD_V3.md').read_text(encoding='utf-8')
    example = card.split('```python\n', 1)[1].split('\n```', 1)[0]
    signal = np.random.default_rng(83).normal(0, .1, (1000, 12)).astype(np.float32)
    model = DummyRegressor(strategy='constant', constant=.03)
    model.fit(pd.DataFrame(np.zeros((2, 15)), columns=FEATURES_V2), [0, 0])
    bundle = {'global_models': fit_global(signal[None]), 'config': ('temporal_r8_p01', 8, .01),
              'features': FEATURES_V2, 'system_risk_model': model, 'system_risk_target': 'mae',
              'thresholds': {'system': {'0.8': .04}}}
    art = tmp_path / 'artifacts/v3'
    art.mkdir(parents=True)
    joblib.dump(bundle, art / 'models.joblib')
    np.savez_compressed(art / 'demo.npz', signals=signal[None])
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(example, 'MODEL_CARD_V3.md', 'exec'), namespace)
    assert namespace['result']['accepted']
    assert np.isclose(namespace['result']['risk'], .03)
