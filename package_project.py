"""Package completed artifacts without raw downloads, personal environment or git history."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parent


def main():
    required = ['artifacts/summary.json', 'artifacts/models.joblib', 'artifacts/demo.npz',
                'data/provenance.json', 'reports/ECG_Trust_Research_RU.pdf',
                'reports/ECG_Trust_Research_RU.docx', 'requirements.txt']
    for name in required:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f'Cannot package unfinished project: {name}')
    files = sorted(set(list(ROOT.glob('*.py')) + list(ROOT.glob('*.md')) +
                       list(ROOT.glob('.gitignore')) +
                       list(ROOT.glob('requirements.txt')) + list(ROOT.glob('environment.json')) +
                       list((ROOT / 'data').glob('*.csv')) + list((ROOT / 'data').glob('*.json')) +
                       list((ROOT / 'artifacts').glob('*')) + list((ROOT / 'reports').glob('*'))))
    files = [p for p in files if p.is_file() and p.name != 'PACKAGE_SHA256.json']
    manifest = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p.read_bytes()).hexdigest() for p in files}
    manifest_path = ROOT / 'PACKAGE_SHA256.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    destination = ROOT.parent / 'ECG_Trust_Research.zip'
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
    temporary.replace(destination)
    print(f'{destination}: {destination.stat().st_size:,} bytes, {len(files) + 1} files; CRC and SHA256 verified')


if __name__ == '__main__':
    main()
