"""Download pinned mirrors, check hashes, retain official patient splits."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import requests
import wfdb
from remotezip import RemoteZip
from scipy.signal import resample_poly

from ecg_core import SEED, LEADS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RAW = DATA / 'raw'
PTB_REV = 'ef558e84986fa2218f35c93c721fe605f5a02b6a'
PTB_BASE = f'https://huggingface.co/datasets/ThomasTheMaker/ptb-xl-ecg/resolve/{PTB_REV}/'
EXT_REV = 'a99593649572af4fa090e65f7f9122e6a3e9b8f1'
EXT_URL = f'https://huggingface.co/datasets/huseyincavus/physionet-ecg-arrhythmia-1.0.0/resolve/{EXT_REV}/physionet.org.zip'
EXT_PREFIX = 'physionet.org/files/ecg-arrhythmia/1.0.0/'


def fetch(path):
    target = RAW / 'ptb' / path
    if not target.exists():
        for attempt in range(5):
            try:
                response = requests.get(PTB_BASE + path, timeout=(10, 45))
                if response.status_code == 429 and attempt < 4:
                    retry_after = response.headers.get('Retry-After')
                    if retry_after and retry_after.isdigit():
                        delay = float(retry_after) + 1
                    elif retry_after:
                        delay = max(1., (parsedate_to_datetime(retry_after) -
                                          datetime.now(timezone.utc)).total_seconds() + 1)
                    else:
                        reset = re.search(r'(?:^|;)t=(\d+)', response.headers.get('RateLimit', ''))
                        delay = float(reset[1]) + 1 if reset else 301.
                    print(f'Rate limited; respecting reset window ({delay:.0f} s).', flush=True)
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(target.suffix + '.part')
                temp.write_bytes(response.content)
                temp.replace(target)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    return target


def manifest(text):
    return {line.split(maxsplit=1)[1].strip().lstrip('*'): line.split()[0]
            for line in text.splitlines() if len(line.split(maxsplit=1)) == 2}


def verify(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return actual


def archive_index(names):
    index = {}
    # The mirror ZIP contains two partially overlapping saved copies of PhysioNet.
    for prefix in [EXT_PREFIX, 'physionet.org/' + EXT_PREFIX]:
        for name in names:
            relative = name[len(prefix):] if name.startswith(prefix) else ''
            if re.fullmatch(r'WFDBRecords/\d{2}/\d{3}/JS\d+\.(?:hea|mat)', relative):
                index.setdefault(relative, name)
    return index


def select_ptb(meta):
    unique = meta.sort_values('ecg_id').drop_duplicates('patient_id')
    rng = np.random.default_rng(SEED)
    pieces = []
    for split, folds, n in [('train', range(1, 7), 1200), ('risk', [7, 8], 400),
                            ('calibration', [9], 300), ('internal', [10], 400)]:
        pool = unique[unique.strat_fold.isin(folds)]
        chosen = pool.loc[rng.choice(pool.index, n, replace=False)].copy()
        chosen['split'] = split
        pieces.append(chosen)
    selected = pd.concat(pieces).reset_index(drop=True)
    if selected.patient_id.duplicated().any():
        raise ValueError('Patient overlap detected.')
    return selected


def read_signal(path):
    signal, header = wfdb.rdsamp(str(path))
    if [name.upper() for name in header['sig_name']] != [name.upper() for name in LEADS]:
        raise ValueError(f'Unexpected lead order: {path}')
    if header['units'] != ['mV'] * 12 or header['fs'] not in (100, 500):
        raise ValueError(f'Unexpected units/sample rate: {path}')
    if header['fs'] == 500:
        signal = resample_poly(signal, 1, 5, axis=0)
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError(f'Invalid signal: {path}, {signal.shape}')
    return signal.astype(np.float32)


def prepare_ptb():
    meta_path = fetch('ptbxl_database.csv')
    verify(meta_path, '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b')
    hashes_path = fetch('SHA256SUMS.txt')
    hashes = manifest(hashes_path.read_text())
    license_path = fetch('LICENSE.txt')
    verify(license_path, hashes['LICENSE.txt'])
    selected = select_ptb(pd.read_csv(meta_path))
    selected.to_csv(DATA / 'ptb_selection.csv', index=False)
    tasks = [row.filename_lr + ext for row in selected.itertuples() for ext in ('.hea', '.dat')]

    def download(path):
        target = fetch(path)
        return {'dataset': 'PTB-XL', 'path': path, 'sha256': verify(target, hashes[path])}

    provenance = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, record in enumerate(pool.map(download, tasks), 1):
            provenance.append(record)
            if i % 400 == 0:
                print(f'PTB files {i}/{len(tasks)}', flush=True)
    for split, frame in selected.groupby('split', sort=False):
        x = np.stack([read_signal(RAW / 'ptb' / row.filename_lr) for row in frame.itertuples()])
        np.savez_compressed(DATA / f'{split}.npz', signals=x,
                            ids=frame.ecg_id.to_numpy(), patients=frame.patient_id.to_numpy())
        print(f'PTB {split}: {x.shape}', flush=True)
    return provenance, sha256(hashes_path.read_bytes()).hexdigest()


def prepare_external():
    root = RAW / 'external'
    root.mkdir(parents=True, exist_ok=True)
    provenance = []
    with RemoteZip(EXT_URL, timeout=60) as archive:
        index = archive_index(archive.namelist())
        hashes_text = archive.read(EXT_PREFIX + 'SHA256SUMS.txt')
        (root / 'SHA256SUMS.txt').write_bytes(hashes_text)
        hashes = manifest(hashes_text.decode())
        names = sorted(n for n in hashes if re.fullmatch(r'WFDBRecords/\d{2}/\d{3}/JS\d+\.hea', n))
        if len(names) != 45152:
            raise ValueError(f'Expected 45152 records in source manifest, found {len(names)}')
        chosen = np.random.default_rng(SEED).choice(names, 300, replace=False)
        missing = [n for head in chosen for n in [head, head[:-4] + '.mat'] if n not in index]
        if missing:
            raise ValueError(f'Sampled original-source files missing from mirror: {missing}')
        (DATA / 'external_archive_audit.json').write_text(json.dumps({
            'source_manifest_records': len(names),
            'archive_unique_headers': sum(n.endswith('.hea') for n in index),
            'selected_records': len(chosen), 'selected_missing_files': missing,
            'archive_roots': [EXT_PREFIX, 'physionet.org/' + EXT_PREFIX]}, indent=2), encoding='utf-8')
        (root / 'LICENSE.txt').write_bytes(archive.read(EXT_PREFIX + 'LICENSE.txt'))
        verify(root / 'LICENSE.txt', hashes['LICENSE.txt'])
        signals, ids = [], []
        for i, name in enumerate(chosen, 1):
            base = name[:-4]
            for ext in ('.hea', '.mat'):
                relative = base + ext
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    content = archive.read(index[relative])
                    temp = target.with_suffix(ext + '.part')
                    temp.write_bytes(content)
                    temp.replace(target)
                provenance.append({'dataset': 'CSN', 'path': relative,
                                   'archive_member': index[relative],
                                   'sha256': verify(target, hashes[relative])})
            signals.append(read_signal(root / base))
            ids.append(Path(base).name)
            if i % 25 == 0:
                print(f'External records {i}/300', flush=True)
    pd.DataFrame({'record': ids, 'path': [n[:-4] for n in chosen]}).to_csv(
        DATA / 'external_selection.csv', index=False)
    np.savez_compressed(DATA / 'external.npz', signals=np.stack(signals), ids=np.array(ids))
    return provenance, sha256(hashes_text).hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    started = time.time()
    ptb, ptb_hash = prepare_ptb()
    pd.DataFrame(ptb).to_csv(DATA / 'ptb_checksums.csv', index=False)
    external, ext_hash = prepare_external()
    pd.DataFrame(external).to_csv(DATA / 'external_checksums.csv', index=False)
    # Exact duplicate detection is a check, not proof that patients cannot overlap across sources.
    all_hashes = []
    for split in ['train', 'risk', 'calibration', 'internal', 'external']:
        with np.load(DATA / f'{split}.npz', allow_pickle=False) as pack:
            all_hashes.extend(sha256(x.tobytes()).hexdigest() for x in pack['signals'])
    duplicates = len(all_hashes) - len(set(all_hashes))
    if duplicates:
        raise ValueError(f'Exact duplicate recordings found: {duplicates}')
    info = {'seed': SEED, 'ptb_mirror': PTB_BASE, 'external_mirror': EXT_URL,
            'ptb_manifest_sha256': ptb_hash, 'external_manifest_sha256': ext_hash,
            'official_ptb_metadata_sha256_verified': True,
            'manifest_scope': 'Data files checked against manifests from pinned mirrors; PTB metadata digest checked against official PhysioNet listing.',
            'exclusions': [], 'exact_duplicate_signals': duplicates,
            'download_seconds': time.time() - started}
    (DATA / 'provenance.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    main()
