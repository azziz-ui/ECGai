"""Prepare approved V3 cohorts; preserve all earlier models, reports and data."""
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import shutil
import time

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

from ecg_core import LEADS
from prepare_data import ROOT, RAW, verify, manifest, read_signal
from prepare_v2 import fetch_checked, PTB_OFFICIAL, GEORGIA

SEED = 20261015
DATA = ROOT / 'data' / 'v3'
COUNTS = {'risk': 4000, 'validation': 300, 'calibration': 300, 'internal': 500, 'external': 200}


def select_ptb_v3(meta, old):
    pool = meta.sort_values('ecg_id').drop_duplicates('patient_id')
    pool = pool[~pool.patient_id.isin(old.patient_id)]
    rng = np.random.default_rng(SEED)
    pieces = []
    for split, folds, count in [('risk_new', range(1, 9), 2400), ('validation', [9], 300),
                                ('calibration', [9], 300), ('internal', [10], 500)]:
        eligible = pool[pool.strat_fold.isin(folds)]
        chosen = eligible.loc[rng.choice(eligible.index, count, replace=False)].copy()
        chosen['split'] = split
        pieces.append(chosen)
        pool = pool[~pool.patient_id.isin(chosen.patient_id)]
    result = pd.concat(pieces).reset_index(drop=True)
    if result.patient_id.duplicated().any() or result.patient_id.isin(old.patient_id).any():
        raise ValueError('PTB patient overlap')
    return result


def cpsc_eligible(header):
    if (header.n_sig != 12 or header.fs != 500 or header.units != ['mV'] * 12 or
            [n.upper() for n in header.sig_name] != [n.upper() for n in LEADS]):
        raise ValueError('Unexpected CPSC channels, units or sampling rate')
    return header.sig_len >= 5000


def read_cpsc(path):
    # Trimming after resampling would let later samples enter the window's final filter outputs.
    signal, fields = wfdb.rdsamp(str(path), sampfrom=0, sampto=5000)
    if (fields['fs'] != 500 or fields['units'] != ['mV'] * 12 or
            [n.upper() for n in fields['sig_name']] != [n.upper() for n in LEADS] or
            signal.shape != (5000, 12) or not np.isfinite(signal).all()):
        raise ValueError(f'Invalid CPSC first-ten-second window: {path}')
    return resample_poly(signal, 1, 5, axis=0).astype(np.float32)


def signal_digests(signal):
    centered = signal.astype(float) - signal.mean(axis=0)
    scale = np.maximum(np.sqrt(np.mean(centered ** 2, axis=0)), 1e-12)
    normalized = np.round(centered / scale, 4).astype(np.float32)
    return sha256(signal.tobytes()).hexdigest(), sha256(normalized.tobytes()).hexdigest()


def admit_cpsc(record, signal, seen):
    keys = list(enumerate(signal_digests(signal)))
    for key in keys:
        if key in seen:
            return seen[key]
    for key in keys:
        seen[key] = record
    return None


def audit_duplicates(paths):
    exact, normalized = {}, {}
    for path in paths:
        with np.load(path, allow_pickle=False) as pack:
            for record, signal in zip(pack['ids'], pack['signals']):
                label = f'{path}:{record}'
                for table, digest in zip([exact, normalized], signal_digests(signal)):
                    if digest in table:
                        raise ValueError(f'Duplicate recordings: {label} / {table[digest]}')
                    table[digest] = label
    return len(exact)


def protect_baseline():
    DATA.mkdir(parents=True, exist_ok=True)
    snapshot = DATA / 'baseline_sha256.json'
    archive = ROOT.parent / 'ECG_Trust_Research.zip'
    if not snapshot.exists():
        if (ROOT / 'artifacts/v3/frozen_before_test.json').exists():
            raise FileNotFoundError('Cannot recreate baseline after freezing V3')
        verify(archive, '86cbf8a3a8ecfa128a94a85fe683baa64494dd625b3f27ca5059a177a49761fc')
        files = [p for p in (ROOT / 'artifacts').rglob('*') if p.is_file() and 'v3' not in p.parts]
        files += [p for p in (ROOT / 'reports').glob('*') if p.is_file() and '_V3_' not in p.name]
        files += [ROOT / name for name in ['ecg_core.py', 'ecg_v2.py', 'prepare_data.py', 'prepare_v2.py',
                  'run_experiment.py', 'run_v2.py', 'PROTOCOL.md', 'PROTOCOL_V2.md']]
        files += [p for folder in [ROOT / 'data', ROOT / 'data/v2'] for p in folder.glob('*')
                  if p.is_file() and p.suffix in ['.csv', '.json', '.txt']]
        hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
        hashes['../ECG_Trust_Research.zip'] = sha256(archive.read_bytes()).hexdigest()
        snapshot.write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    hashes = json.loads(snapshot.read_text(encoding='utf-8'))
    for relative, digest in hashes.items():
        path = ROOT / relative
        if relative == '../ECG_Trust_Research.zip' and not path.exists():
            continue  # The prior ZIP is deliberately not embedded in the portable V3 ZIP.
        verify(path, digest)
    return hashes


def prepare_ptb():
    meta = RAW / 'ptb/ptbxl_database.csv'
    verify(meta, '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b')
    mirror, official = RAW / 'ptb/SHA256SUMS.txt', RAW / 'v2/ptb/SHA256SUMS.txt'
    v2 = json.loads((ROOT / 'data/v2/provenance.json').read_text(encoding='utf-8'))
    verify(mirror, v2['source_manifests_sha256']['PTB'])
    verify(official, v2['ptb_official_manifest_sha256'])
    hashes, official_hashes = manifest(mirror.read_text()), manifest(official.read_text())
    fetch_checked(PTB_OFFICIAL + 'LICENSE.txt', DATA / 'PTB_LICENSE.txt', official_hashes['LICENSE.txt'])
    old = pd.concat([pd.read_csv(ROOT / 'data/ptb_selection.csv'), pd.read_csv(ROOT / 'data/v2/ptb_selection.csv')])
    selected = select_ptb_v3(pd.read_csv(meta), old)
    if not all(re.fullmatch(r'records100/\d{5}/\d{5}_lr', n) for n in selected.filename_lr):
        raise ValueError('Invalid PTB paths')
    selected.to_csv(DATA / 'ptb_selection.csv', index=False)
    tasks = [row.filename_lr + ext for row in selected.itertuples() for ext in ['.hea', '.dat']]
    def download(relative):
        if hashes[relative] != official_hashes[relative]:
            raise ValueError(f'PTB manifest disagreement: {relative}')
        path = fetch_checked(PTB_OFFICIAL + relative, RAW / 'ptb' / relative, hashes[relative])
        return {'dataset': 'PTB-XL', 'path': relative, 'sha256': verify(path, hashes[relative])}
    checksums = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(download, tasks), 1):
            checksums.append(result)
            if i % 500 == 0:
                print(f'V3 new PTB files: {i}/{len(tasks)}', flush=True)
    pd.DataFrame(checksums).to_csv(DATA / 'ptb_checksums.csv', index=False)
    for split, frame in selected.groupby('split', sort=False):
        signals = np.stack([read_signal(RAW / 'ptb' / row.filename_lr) for row in frame.itertuples()])
        np.savez_compressed(DATA / f'{split}.npz', signals=signals,
                            ids=np.array([f'PTB:{i}' for i in frame.ecg_id]), patients=frame.patient_id.to_numpy())
        print(f'V3 PTB {split}: {len(frame)} records', flush=True)
    return sha256(official.read_bytes()).hexdigest()


def prepare_cpsc():
    for name in ['cpsc_selection.csv', 'cpsc_screening.csv', 'cpsc_checksums.csv', 'external.npz']:
        path = DATA / name
        before = path.with_name(path.stem + '_before_dedup' + path.suffix)
        if path.exists() and not before.exists():
            shutil.copy2(path, before)
    source = RAW / 'v2/georgia/SHA256SUMS.txt'
    v2 = json.loads((ROOT / 'data/v2/provenance.json').read_text(encoding='utf-8'))
    verify(source, v2['source_manifests_sha256']['Georgia'])
    hashes = manifest(source.read_text())
    fetch_checked(GEORGIA + 'LICENSE.txt', DATA / 'CPSC_LICENSE.txt', hashes['LICENSE.txt'])
    names = sorted(n for n in hashes if re.fullmatch(r'training/cpsc_2018/g\d+/A\d+\.hea', n))
    if len(names) != 6877:
        raise ValueError(f'Incomplete CPSC catalog: {len(names)}')
    order = np.random.default_rng(SEED).permutation(names).tolist()
    root = RAW / 'v3/cpsc'
    selected, checksums, screening, signals, seen = [], [], [], [], {}
    def header(name):
        return fetch_checked(GEORGIA + name, root / name, hashes[name])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(order), 32):
            batch = order[offset:offset + 32]
            heads = list(pool.map(header, batch))
            for name, head in zip(batch, heads):
                checksums.append({'dataset': 'CPSC2018', 'path': name, 'sha256': hashes[name]})
                info = wfdb.rdheader(str(head.with_suffix('')))
                eligible = cpsc_eligible(info)
                row = {'path': name, 'samples': info.sig_len, 'duration_seconds': info.sig_len / 500,
                       'eligible': eligible, 'accepted': False, 'duplicate_of': '',
                       'reason': '' if eligible else 'Shorter than ten seconds'}
                if eligible:
                    waveform = name[:-4] + '.mat'
                    fetch_checked(GEORGIA + waveform, root / waveform, hashes[waveform])
                    checksums.append({'dataset': 'CPSC2018', 'path': waveform, 'sha256': hashes[waveform]})
                    signal = read_cpsc(root / name[:-4])
                    record = 'CPSC:' + head.stem
                    duplicate = admit_cpsc(record, signal, seen)
                    if duplicate is not None:
                        row.update(reason='Duplicate signal', duplicate_of=duplicate)
                    else:
                        row['accepted'] = True
                        selected.append({'record': record, 'path': name[:-4],
                                         'source_samples': info.sig_len, 'window_start': 0, 'window_end': 5000})
                        signals.append(signal)
                screening.append(row)
                if len(selected) == 200:
                    break
            print(f'V3 CPSC screened: {len(screening)}; selected: {len(selected)}/200', flush=True)
            if len(selected) == 200:
                break
    pd.DataFrame(screening).to_csv(DATA / 'cpsc_screening.csv', index=False)
    if len(selected) != 200:
        raise ValueError('Insufficient eligible CPSC records')
    frame = pd.DataFrame(selected)
    frame.to_csv(DATA / 'cpsc_selection.csv', index=False)
    pd.DataFrame(checksums).to_csv(DATA / 'cpsc_checksums.csv', index=False)
    np.savez_compressed(DATA / 'external.npz', signals=np.stack(signals), ids=frame.record.to_numpy(dtype=str))
    return sha256(source.read_bytes()).hexdigest(), [r for r in screening if not r['accepted']]


def finalize(ptb_hash, cpsc_hash, exclusions, started):
    v2 = json.loads((ROOT / 'data/v2/provenance.json').read_text(encoding='utf-8'))
    verify(ROOT / 'data/v2/risk.npz', v2['prepared_sha256']['risk.npz'])
    with np.load(ROOT / 'data/v2/risk.npz', allow_pickle=False) as old:
        with np.load(DATA / 'risk_new.npz', allow_pickle=False) as new:
            np.savez_compressed(DATA / 'risk.npz', signals=np.concatenate([old['signals'], new['signals']]),
                                ids=np.concatenate([old['ids'], new['ids']]))
    paths = [ROOT / 'data' / f'{s}.npz' for s in ['train', 'risk', 'calibration', 'internal', 'external']]
    paths += [ROOT / 'data/v2' / f'{s}.npz' for s in ['risk_new', 'georgia', 'validation', 'calibration', 'internal', 'external']]
    paths += [DATA / f'{s}.npz' for s in ['risk_new', 'validation', 'calibration', 'internal', 'external']]
    audited = audit_duplicates(paths)
    if audited != 8400:
        raise ValueError(f'Incorrect audit count: {audited}')
    counts = {}
    for split in COUNTS:
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            counts[split] = len(pack['ids'])
            if pack['signals'].shape != (counts[split], 1000, 12) or not np.isfinite(pack['signals']).all():
                raise ValueError(f'Invalid prepared signals: {split}')
    if counts != COUNTS:
        raise ValueError(f'Incorrect V3 roles: {counts}')
    info = {'seed': SEED, 'counts': counts, 'new_records': 3700, 'sources': {'PTB-XL': PTB_OFFICIAL, 'CPSC2018': GEORGIA},
            'source_manifests_sha256': {'PTB': ptb_hash, 'CPSC2018': cpsc_hash}, 'exclusions': exclusions,
            'license_sha256': {name: sha256((DATA / name).read_bytes()).hexdigest() for name in
                               ['PTB_LICENSE.txt', 'CPSC_LICENSE.txt']},
            'exact_duplicates': 0, 'normalized_duplicates': 0, 'audited_unique_records': audited,
            'patient_overlap_ptb': 0, 'cpsc_patient_ids_available': False,
            'prepared_sha256': {f'{s}.npz': sha256((DATA / f'{s}.npz').read_bytes()).hexdigest() for s in COUNTS},
            'selection_sha256': {name: sha256((DATA / name).read_bytes()).hexdigest() for name in
                                 ['ptb_selection.csv', 'ptb_checksums.csv', 'cpsc_selection.csv',
                                  'cpsc_screening.csv', 'cpsc_checksums.csv', 'baseline_sha256.json']},
            'protocol_sha256': sha256((ROOT / 'PROTOCOL_V3.md').read_bytes()).hexdigest(),
            'amendment_sha256': sha256((ROOT / 'PROTOCOL_V3_AMENDMENT_01.md').read_bytes()).hexdigest(),
            'normalized_hash_definition': 'Per-lead centered/RMS-normalized, rounded to 4 decimals, float32',
            'window_rule': 'CPSC: first 5000 source samples, then resample_poly(1,5); full MAT SHA256 verified',
            'download_seconds': time.time() - started}
    for name in ['cpsc_selection_before_dedup.csv', 'cpsc_screening_before_dedup.csv',
                 'cpsc_checksums_before_dedup.csv', 'duplicate_preflight.json']:
        info['selection_sha256'][name] = sha256((DATA / name).read_bytes()).hexdigest()
    (DATA / 'provenance.json').write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf-8')
    protect_baseline()
    print(json.dumps(info, indent=2), flush=True)


def main():
    if (ROOT / 'artifacts/v3/frozen_before_test.json').exists():
        raise FileExistsError('V3 is frozen; do not reprepare or overwrite its cohorts')
    started = time.time()
    protect_baseline()
    ptb_hash = prepare_ptb()
    cpsc_hash, exclusions = prepare_cpsc()
    finalize(ptb_hash, cpsc_hash, exclusions, started)


if __name__ == '__main__':
    main()
