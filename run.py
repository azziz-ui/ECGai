"""Run the packaged ECGai model with the current Python interpreter."""

import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ARCHIVE = Path(__file__).resolve().parent / "models/ptbxl-98.33/ECGai-98.33-inference.zip"


def main():
    checksum = ARCHIVE.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0]
    with ARCHIVE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise SystemExit("Archive checksum mismatch. Download a clean copy of ECGai.")
        with TemporaryDirectory(prefix="ecgai-") as folder:
            with ZipFile(stream) as bundle:
                bundle.extractall(folder)
            # Keep the caller's working directory for relative input and output paths.
            return subprocess.call([sys.executable, "-I", Path(folder) / "run.py", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
