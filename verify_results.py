"""Small end-to-end consistency check for the executed research artifacts."""
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from ecg_core import FEATURES, calibration_threshold
from run_experiment import MODELS, SCORES, selective_error

ROOT = Path(__file__).resolve().parent


def main():
    summary = json.loads((ROOT / 'artifacts' / 'summary.json').read_text(encoding='utf-8'))
    thresholds = json.loads((ROOT / 'artifacts' / 'thresholds.json').read_text(encoding='utf-8'))
    expected = {'risk': 7200, 'calibration': 5400, 'internal': 7200, 'external': 5400}
    frames = {}
    for split, count in expected.items():
        f = pd.read_csv(ROOT / 'artifacts' / f'{split}_cases.csv')
        assert len(f) == count, (split, len(f))
        assert not f[['record', 'lead', 'gap_seconds']].duplicated().any()
        assert (f.groupby('record').size() == 18).all()
        assert np.isfinite(f[FEATURES + ['learned_risk']].to_numpy()).all()
        assert (f.learned_risk >= 0).all()
        frames[split] = f
    for score in SCORES:
        for coverage in [.5, .8]:
            calibrated = calibration_threshold(frames['calibration'][score], coverage)
            assert np.isclose(calibrated, thresholds[score][str(coverage)], rtol=1e-12, atol=1e-14)
    for split in ['internal', 'external']:
        f = frames[split]
        for model in MODELS:
            assert np.isclose(f[f'{model}_mae'].mean(), summary[split]['models'][model]['mae'])
        for score in SCORES:
            for coverage in [.5, .8, 1.]:
                assert np.isclose(selective_error(f, score, coverage), summary[split]['ranking'][score][str(coverage)])
            for nominal in ['0.5', '0.8']:
                accepted = f[score] <= thresholds[score][nominal]
                fixed = summary[split]['fixed_thresholds'][score][nominal]
                assert np.isclose(accepted.mean(), fixed['coverage'])
                if accepted.any():
                    assert np.isclose(f.loc[accepted, 'local_ridge_mae'].mean(), fixed['mae'])
    selection = pd.read_csv(ROOT / 'data' / 'ptb_selection.csv')
    assert len(selection) == 2300 and not selection.patient_id.duplicated().any()
    assert len(pd.read_csv(ROOT / 'data' / 'ptb_checksums.csv')) == 4600
    assert len(pd.read_csv(ROOT / 'data' / 'external_checksums.csv')) == 600
    bundle = joblib.load(ROOT / 'artifacts' / 'models.joblib')
    assert bundle['features'] == FEATURES
    assert bundle['thresholds'] == thresholds
    assert set(bundle['global_models']) == set(range(6, 12))
    with np.load(ROOT / 'artifacts' / 'demo.npz', allow_pickle=False) as demo:
        assert demo['signals'].shape == (24, 1000, 12)
    for filename, expected_hash in summary['source_sha256'].items():
        assert sha256((ROOT / filename).read_bytes()).hexdigest() == expected_hash, filename
    print('Verified: 25200 scenarios; patient separation; 5200 raw checksums; calibration; CSV/JSON agreement; model/demo; source hashes.')


if __name__ == '__main__':
    main()
