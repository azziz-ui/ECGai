import numpy as np
import pandas as pd

from prepare_data import select_ptb
from run_experiment import selected_indices, selective_error, bootstrap, summarize, MODELS, SCORES


def test_patient_split_has_no_overlap_and_keeps_official_folds():
    # Multiple records per patient must not multiply the chance of selection.
    original = pd.DataFrame({'ecg_id': np.arange(6000), 'patient_id': np.arange(6000),
                             'strat_fold': np.arange(6000) % 10 + 1})
    duplicate = original.copy()
    duplicate.ecg_id += 6000
    selection = select_ptb(pd.concat([original, duplicate], ignore_index=True))
    assert not selection.patient_id.duplicated().any()
    assert selection.ecg_id.max() < 6000
    assert len(selection) == 2300
    assert set(selection[selection.split == 'internal'].strat_fold) == {10}
    assert set(selection[selection.split == 'calibration'].strat_fold) == {9}


def test_selective_error_uses_lowest_risk_not_lowest_truth():
    f = pd.DataFrame({'risk': [4., 1., 2., 3.], 'tie_break': [0., 1., 2., 3.],
                      'local_ridge_mae': [.1, .4, .3, .2]})
    assert np.isclose(selective_error(f, 'risk', .5), .35)
    assert np.isclose(selective_error(f, 'risk', 1.), .25)
    np.testing.assert_array_equal(selected_indices(np.ones(4), np.array([3, 1, 0, 2]), .5), [2, 1])


def test_cluster_bootstrap_keeps_paired_equal_rankings_equal():
    f = pd.DataFrame({'record': ['a', 'a', 'b', 'b'], 'learned_risk': [1., 2., 3., 4.],
                      'observed_residual_mae': [1., 2., 3., 4.], 'tie_break': [0., 1., 2., 3.]})
    for name in MODELS:
        f[f'{name}_mae'] = [.1, .2, .3, .4]
    result = bootstrap(f, repeats=20)
    assert result['clusters'] == 2
    assert result['learned_minus_residual_80']['estimate'] == 0
    assert result['learned_minus_residual_80']['ci95'] == [0, 0]


def test_fixed_threshold_is_not_recomputed_on_external_scores(monkeypatch):
    import run_experiment
    monkeypatch.setattr(run_experiment, 'bootstrap', lambda frame: {})
    f = pd.DataFrame({'record': ['a', 'b', 'c', 'd'], 'tie_break': [0., 1., 2., 3.]})
    for model in MODELS:
        for metric in ['mae', 'rmse', 'p95_abs', 'ptp_error']:
            f[f'{model}_{metric}'] = [.01, .04, .15, .3]
    for score in SCORES:
        f[score] = [1., 2., 3., 4.]
    thresholds = {score: {'0.8': 1.5} for score in SCORES}
    result = summarize(f, thresholds)
    for score in SCORES:
        assert result['fixed_thresholds'][score]['0.8']['coverage'] == .25
        assert result['fixed_thresholds'][score]['0.8']['threshold'] == 1.5
    assert thresholds['learned_risk']['0.8'] == 1.5
