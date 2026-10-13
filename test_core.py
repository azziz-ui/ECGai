import numpy as np
import pytest

from ecg_core import make_case, reconstruct, feature_vector, fit_global, calibration_threshold


def signal():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1000, 12)) * 0.1
    x[:, 6] = 0.8 * x[:, 0] - 0.3 * x[:, 1] + 0.02
    return x


def test_hidden_truth_cannot_change_prediction_or_risk_features():
    x = signal()
    global_models = fit_global(np.array([x]))
    a, mask = make_case(x, 6, 50, 123)
    changed = x.copy()
    changed[mask] = 10000
    b, mask_b = make_case(changed, 6, 50, 123)
    ra = reconstruct(a, mask, global_models)
    rb = reconstruct(b, mask_b, global_models)
    np.testing.assert_array_equal(mask, mask_b)
    for name in ra:
        np.testing.assert_array_equal(ra[name], rb[name])
    np.testing.assert_array_equal(feature_vector(a, mask, ra), feature_vector(b, mask, rb))


def test_observed_values_are_exactly_preserved():
    x = signal()
    obs, mask = make_case(x, 6, 100, 6)
    recs = reconstruct(obs, mask, fit_global(np.array([x])))
    for rec in recs.values():
        np.testing.assert_array_equal(rec[~mask], x[~mask])
        assert np.isfinite(rec).all()


def test_local_ridge_recovers_known_cross_lead_relation():
    x = signal()
    obs, mask = make_case(x, 6, 50, 55)
    rec = reconstruct(obs, mask, fit_global(np.array([x])))['local_ridge']
    assert np.abs(rec[mask] - x[mask]).mean() < 0.001


def test_mask_deterministic_and_restricted_to_one_precordial_lead():
    x = signal()
    _, m = make_case(x, 7, 50, 123)
    assert m.sum() == 50
    assert m[:, 7].sum() == 50
    assert np.flatnonzero(m[:, 7])[0] >= 50
    assert np.flatnonzero(m[:, 7])[-1] < 950
    np.testing.assert_array_equal(m, make_case(x, 7, 50, 123)[1])


def test_invalid_input_is_rejected():
    x = signal()
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        make_case(x, 6, 50, 1)


def test_calibration_uses_only_provided_scores_and_handles_ties():
    assert calibration_threshold(np.array([1., 2., 3., 4.]), 0.5) == 2.5
    assert calibration_threshold(np.ones(10), 0.8) == 1
    with pytest.raises(ValueError):
        calibration_threshold(np.array([]), 0.8)
