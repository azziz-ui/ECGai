"""Prepare the approved V2 roles without changing original data or artifacts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import re
import time

import numpy as np
import pandas as pd
import requests

from prepare_data import ROOT, RAW, fetch, manifest, verify, read_signal

SEED = 20261014
DATA = ROOT / 'data' / 'v2'
GEORGIA = 'https://physionet.org/files/challenge-2020/1.0.2/'
LUDB = 'https://physionet-open.s3.amazonaws.com/ludb/1.0.1/'
PTB_OFFICIAL = 'https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/'


def select_ptb_v2(meta, old):
    pool = meta.sort_values('ecg_id').drop_duplicates('patient_id')
    pool = pool[~pool.patient_id.isin(old.patient_id)]
    rng = np.random.default_rng(SEED)
    pieces = []
    for split, folds, count in [('risk_new', range(1, 9), 600), ('validation', [9], 200),
                                ('calibration', [9], 200), ('internal', [10], 300)]:
        eligible = pool[pool.strat_fold.isin(folds)]
        chosen = eligible.loc[rng.choice(eligible.index, count, replace=False)].copy()
        chosen['split'] = split
        pieces.append(chosen)
        pool = pool[~pool.patient_id.isin(chosen.patient_id)]
    result = pd.concat(pieces).reset_index(drop=True)
    if result.patient_id.duplicated().any() or result.patient_id.isin(old.patient_id).any():
        raise ValueError('PTB patient overlap')
    return result


def fetch_checked(url, target, expected=None, byte_range=None):
    target = Path(target)
    if not target.exists():
        for attempt in range(3):
            try:
                headers = {'Range': f'bytes={byte_range[0]}-{byte_range[1]}'} if byte_range else {}
                response = requests.get(url, headers=headers, timeout=(10, 60))
                if response.status_code == 429:
                    delay = response.headers.get('Retry-After', '60')
                    time.sleep(float(delay) + 1 if delay.isdigit() else 61)
                    continue
                response.raise_for_status()
                if byte_range:
                    start, end, size = byte_range
                    if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Invalid Content-Range')
                    if len(response.content) != end - start + 1:
                        raise ValueError('Incomplete range response')
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(target.suffix + '.part')
                temp.write_bytes(response.content)
                if expected:
                    verify(temp, expected)
                temp.replace(target)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if not target.exists():
            raise RuntimeError(f'Download failed after retries: {url}')
    if expected:
        verify(target, expected)
    if byte_range and target.stat().st_size != byte_range[1] - byte_range[0] + 1:
        raise ValueError('Cached range has incorrect size')
    return target


def georgia_manifest():
    path = RAW / 'v2' / 'georgia' / 'SHA256SUMS.txt'
    # Official versioned manifest size checked before outcomes; incomplete fragments are never a sampling frame.
    size, chunk = 8372800, 262144
    if not path.exists():
        tasks = [(start, min(start + chunk, size) - 1, size) for start in range(0, size, chunk)]
        def download(bounds):
            return fetch_checked(GEORGIA + 'SHA256SUMS.txt', path.parent / 'parts' / f'{bounds[0]}.txt',
                                 byte_range=bounds)
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(download, tasks))
        content = b''.join(part.read_bytes() for part in parts)
        if len(content) != size:
            raise ValueError('Incomplete Georgia manifest')
        path.write_bytes(content)
    if path.stat().st_size != size:
        raise ValueError('Unexpected Georgia manifest size')
    return path


def protect_original():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / 'baseline_sha256.json'
    if path.exists():
        hashes = json.loads(path.read_text(encoding='utf-8'))
        for relative, expected in hashes.items():
            verify(ROOT / relative, expected)
    else:
        files = [p for folder in ['artifacts', 'reports'] for p in (ROOT / folder).glob('*') if p.is_file()]
        files += [ROOT / name for name in ['ecg_core.py', 'run_experiment.py', 'prepare_data.py', 'PROTOCOL.md']]
        hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
        path.write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    return hashes


def prepare_ptb_v2():
    protect_original()
    meta = fetch('ptbxl_database.csv')
    verify(meta, '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b')
    hashes_path = fetch('SHA256SUMS.txt')
    hashes = manifest(hashes_path.read_text())
    official_manifest = fetch_checked(PTB_OFFICIAL + 'SHA256SUMS.txt', RAW / 'v2' / 'ptb' / 'SHA256SUMS.txt')
    official_hashes = manifest(official_manifest.read_text())
    fetch_checked(PTB_OFFICIAL + 'LICENSE.txt', DATA / 'PTB_LICENSE.txt', official_hashes['LICENSE.txt'])
    selected = select_ptb_v2(pd.read_csv(meta), pd.read_csv(ROOT / 'data' / 'ptb_selection.csv'))
    selected.to_csv(DATA / 'ptb_selection.csv', index=False)
    tasks = [row.filename_lr + ext for row in selected.itertuples() for ext in ['.hea', '.dat']]
    def download(relative):
        if hashes[relative] != official_hashes[relative]:
            raise ValueError(f'PTB source manifest disagreement: {relative}')
        path = RAW / 'ptb' / relative
        cached = path.exists()
        fetch_checked(PTB_OFFICIAL + relative, path, hashes[relative])
        return {'dataset': 'PTB-XL', 'path': relative, 'sha256': verify(path, hashes[relative]),
                'source': 'existing SHA256-verified cache' if cached else PTB_OFFICIAL + relative}
    with ThreadPoolExecutor(max_workers=4) as pool:
        checksums = []
        for i, result in enumerate(pool.map(download, tasks), 1):
            checksums.append(result)
            if i % 200 == 0:
                print(f'New PTB files: {i}/{len(tasks)}', flush=True)
    pd.DataFrame(checksums).to_csv(DATA / 'ptb_checksums.csv', index=False)
    for split, frame in selected.groupby('split', sort=False):
        signals = np.stack([read_signal(RAW / 'ptb' / row.filename_lr) for row in frame.itertuples()])
        np.savez_compressed(DATA / f'{split}.npz', signals=signals,
                            ids=np.array([f'PTB:{i}' for i in frame.ecg_id]),
                            patients=frame.patient_id.to_numpy())
        print(f'New PTB {split}: {len(frame)} records', flush=True)
    return sha256(hashes_path.read_bytes()).hexdigest()


def prepare_georgia():
    source = georgia_manifest()
    hashes = manifest(source.read_text())
    fetch_checked(GEORGIA + 'LICENSE.txt', DATA / 'Georgia_LICENSE.txt', hashes['LICENSE.txt'])
    names = sorted(n for n in hashes if re.fullmatch(r'training/georgia/g\d+/E\d+\.hea', n))
    if len(names) != 10344:
        raise ValueError(f'Expected 10344 Georgia headers, found {len(names)}')
    checksums, ids, selected, excluded = [], [], [], []
    root = RAW / 'v2' / 'georgia'
    order = np.random.default_rng(SEED).permutation(names).tolist()
    def header(name):
        return fetch_checked(GEORGIA + name, root / name, hashes[name])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(order), 32):
            batch = order[offset:offset + 32]
            heads = list(pool.map(header, batch))
            for name, head in zip(batch, heads):
                checksums.append({'dataset': 'Georgia', 'path': name, 'sha256': hashes[name]})
                tokens = head.read_text().splitlines()[0].split()
                if len(tokens) != 4 or int(tokens[1]) != 12 or float(tokens[2]) != 500:
                    raise ValueError(f'Unexpected Georgia header: {name}')
                if int(tokens[3]) != 5000:
                    excluded.append({'path': name, 'reason': 'Not a 10-second recording'})
                    continue
                base = name[:-4]
                ids.append('Georgia:' + Path(base).name)
                selected.append(base)
                if len(ids) == 600:
                    break
            if len(ids) == 600:
                break
    if len(ids) != 600:
        raise ValueError('Insufficient eligible Georgia records')
    def waveform(base):
        name = base + '.mat'
        fetch_checked(GEORGIA + name, root / name, hashes[name])
        return {'dataset': 'Georgia', 'path': name, 'sha256': hashes[name]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(waveform, selected), 1):
            checksums.append(result)
            if i % 50 == 0:
                print(f'Georgia verified signals: {i}/600', flush=True)
    signals = [read_signal(root / base) for base in selected]
    pd.DataFrame({'record': ids, 'path': selected}).to_csv(DATA / 'georgia_selection.csv', index=False)
    pd.DataFrame(checksums).to_csv(DATA / 'georgia_checksums.csv', index=False)
    np.savez_compressed(DATA / 'georgia.npz', signals=np.stack(signals), ids=np.array(ids))
    return sha256(source.read_bytes()).hexdigest(), excluded


def prepare_ludb():
    root = RAW / 'v2' / 'ludb'
    source = fetch_checked(LUDB + 'SHA256SUMS.txt', root / 'SHA256SUMS.txt')
    hashes = manifest(source.read_text())
    fetch_checked(LUDB + 'LICENSE.txt', DATA / 'LUDB_LICENSE.txt', hashes['LICENSE.txt'])
    names = sorted((n for n in hashes if re.fullmatch(r'data/\d+\.hea', n)),
                   key=lambda n: int(Path(n).stem))
    if len(names) != 200:
        raise ValueError('Expected 200 LUDB records')
    tasks = [name[:-4] + ext for name in names for ext in ['.hea', '.dat']]
    def download(name):
        fetch_checked(LUDB + name, root / name, hashes[name])
        return {'dataset': 'LUDB', 'path': name, 'sha256': hashes[name]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        checksums = list(pool.map(download, tasks))
    signals = np.stack([read_signal(root / name[:-4]) for name in names])
    ids = np.array(['LUDB:' + Path(name).stem for name in names])
    np.savez_compressed(DATA / 'external.npz', signals=signals, ids=ids)
    pd.DataFrame({'record': ids, 'path': [n[:-4] for n in names]}).to_csv(DATA / 'ludb_selection.csv', index=False)
    pd.DataFrame(checksums).to_csv(DATA / 'ludb_checksums.csv', index=False)
    print('LUDB: 200 records verified (no model outcomes inspected)', flush=True)
    return sha256(source.read_bytes()).hexdigest()


def finalize(ptb_manifest, georgia_hash, excluded, ludb_hash):
    pieces, ids = [], []
    with np.load(ROOT / 'data' / 'risk.npz', allow_pickle=False) as pack:
        pieces.append(pack['signals'])
        ids.extend(f'PTB:{i}' for i in pack['ids'])
    for split in ['risk_new', 'georgia']:
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            pieces.append(pack['signals'])
            ids.extend(pack['ids'].tolist())
    np.savez_compressed(DATA / 'risk.npz', signals=np.concatenate(pieces), ids=np.array(ids))
    del pieces
    exact, normalized = {}, {}
    # A duplicate audit is not proof that public sources contain disjoint people.
    for path in [ROOT / 'data' / f'{s}.npz' for s in ['train', 'risk', 'calibration', 'internal', 'external']] + [DATA / f'{s}.npz' for s in ['risk_new', 'georgia', 'validation', 'calibration', 'internal', 'external']]:
        with np.load(path, allow_pickle=False) as pack:
            for record, signal in zip(pack['ids'], pack['signals']):
                label = f'{path.name}:{record}'
                centered = signal.astype(float) - signal.mean(axis=0)
                scale = np.maximum(np.sqrt(np.mean(centered ** 2, axis=0)), 1e-12)
                for table, array in [(exact, signal), (normalized, np.round(centered / scale, 4).astype(np.float32))]:
                    digest = sha256(array.tobytes()).hexdigest()
                    if digest in table:
                        raise ValueError(f'Duplicate recordings: {label} / {table[digest]}')
                    table[digest] = label
    counts = {}
    for split in ['risk', 'validation', 'calibration', 'internal', 'external']:
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            counts[split] = len(pack['ids'])
    if counts != {'risk': 1600, 'validation': 200, 'calibration': 200, 'internal': 300, 'external': 200}:
        raise ValueError(f'Incorrect V2 sizes: {counts}')
    info = {'seed': SEED, 'counts': counts, 'source_manifests_sha256': {
        'PTB': ptb_manifest, 'Georgia': georgia_hash, 'LUDB': ludb_hash},
        'sources': {'PTB-XL': PTB_OFFICIAL, 'Georgia': GEORGIA, 'LUDB': LUDB}, 'exclusions': excluded,
        'ptb_official_manifest_sha256': sha256((RAW / 'v2' / 'ptb' / 'SHA256SUMS.txt').read_bytes()).hexdigest(),
        'ptb_selected_hashes_match_both_manifests': True,
        'license_sha256': {name: sha256((DATA / name).read_bytes()).hexdigest() for name in
                           ['PTB_LICENSE.txt', 'Georgia_LICENSE.txt', 'LUDB_LICENSE.txt']},
        'exact_duplicates': 0, 'normalized_duplicates': 0, 'audited_unique_records': len(exact),
        'patient_overlap_ptb': 0, 'georgia_patient_ids_available': False,
        'prepared_sha256': {f'{split}.npz': sha256((DATA / f'{split}.npz').read_bytes()).hexdigest()
                            for split in ['risk', 'validation', 'calibration', 'internal', 'external']},
        'normalized_hash_definition': 'Per-lead centered/RMS-normalized, rounded to 4 decimals, float32',
        'protocol_sha256': sha256((ROOT / 'PROTOCOL_V2.md').read_bytes()).hexdigest()}
    (DATA / 'provenance.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    protect_original()
    print(json.dumps(info, indent=2), flush=True)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    ptb_hash = prepare_ptb_v2()
    georgia_hash, excluded = prepare_georgia()
    ludb_hash = prepare_ludb()
    finalize(ptb_hash, georgia_hash, excluded, ludb_hash)


if __name__ == '__main__':
    main()
