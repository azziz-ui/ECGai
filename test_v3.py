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
