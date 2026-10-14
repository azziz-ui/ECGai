"""Package completed artifacts without raw downloads, personal environment or git history."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parent


def collect_files():
    files = sorted(set(list(ROOT.glob('*.py')) + list(ROOT.glob('*.md')) +
                       list(ROOT.glob('.gitignore')) + list(ROOT.glob('.gitattributes')) +
                       list((ROOT / 'tasks').glob('*.md')) +
                       list(ROOT.glob('requirements.txt')) + list(ROOT.glob('environment.json')) +
                       list((ROOT / 'data').glob('*.csv')) + list((ROOT / 'data').glob('*.json')) +
                       [p for version in ['v2', 'v3'] for p in (ROOT / 'data' / version).glob('*')
                        if p.suffix in ['.csv', '.json', '.txt']] +
                       list((ROOT / 'artifacts').rglob('*')) + list((ROOT / 'reports').glob('*'))))
    return [p for p in files if p.is_file() and p.name != 'PACKAGE_SHA256.json']


def main():
    v3 = (ROOT / 'PROTOCOL_V3.md').is_file()
    required = ['artifacts/summary.json', 'artifacts/models.joblib', 'artifacts/demo.npz',
                'data/provenance.json', 'reports/ECG_Trust_Research_RU.pdf',
                'reports/ECG_Trust_Research_RU.docx', 'requirements.txt']
    if (ROOT / 'artifacts' / 'v2').exists():
        required += ['artifacts/v2/summary.json', 'artifacts/v2/models.joblib', 'artifacts/v2/demo.npz',
                     'artifacts/v2/frozen_before_test.json', 'data/v2/provenance.json',
                     'reports/ECG_Trust_Research_V2_RU.pdf', 'reports/ECG_Trust_Research_V2_RU.docx',
                     'reports/ECG_Trust_Research_V2_RU.md']
        required += [f'reports/ECG_Trust_Findings_V2_RU.{ext}' for ext in ['pdf', 'docx', 'md']]
    if v3:
        required += ['artifacts/v3/summary.json', 'artifacts/v3/models.joblib', 'artifacts/v3/demo.npz',
                     'artifacts/v3/frozen_before_test.json', 'data/v3/provenance.json']
        required += [f'reports/ECG_Trust_Research_V3_RU.{ext}' for ext in ['pdf', 'docx', 'md']]
    for name in required:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f'Cannot package unfinished project: {name}')
    files = collect_files()
    manifest = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p.read_bytes()).hexdigest() for p in files}
    manifest_path = ROOT / 'PACKAGE_SHA256.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    destination = ROOT.parent / ('ECG_Trust_Research_V3.zip' if v3 else 'ECG_Trust_Research.zip')
    temporary = destination.with_suffix('.zip.part')
    with ZipFile(temporary, 'w', ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files + [manifest_path]:
            archive.write(path, str(Path(ROOT.name) / path.relative_to(ROOT)))
    with ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'ZIP verification failed: {bad}')
        for relative, expected in manifest.items():
            if sha256(archive.read(f'{ROOT.name}/{relative}')).hexdigest() != expected:
                raise ValueError(f'Archive checksum mismatch: {relative}')
        assert not any('/raw/' in n or '/.venv/' in n or '/.git/' in n for n in archive.namelist())
        assert f'{ROOT.name}/.gitignore' in archive.namelist()
        assert not any(('/data/v2/' in n or '/data/v3/' in n) and n.endswith('.npz') for n in archive.namelist())
    temporary.replace(destination)
    print(f'{destination}: {destination.stat().st_size:,} bytes, {len(files) + 1} files; CRC and SHA256 verified')


if __name__ == '__main__':
    main()
