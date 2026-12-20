"""Prepare a workspace-local Tesseract engine and English and Hindi models."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from vaidh.ocr import LANGUAGES, NODE_PACKAGE, OCR_HOME, TESSDATA, native_executable


TESSDATA_RELEASE = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0'
TESSERACT_JS = 'tesseract.js@7.0.0'


def install_model(code: str) -> None:
    destination = TESSDATA / f'{code}.traineddata'
    if destination.is_file():
        return
    temporary_path = None
    try:
        with urlopen(f'{TESSDATA_RELEASE}/{destination.name}', timeout=20) as response:
            with NamedTemporaryFile(dir=TESSDATA, delete=False) as output:
                temporary_path = Path(output.name)
                shutil.copyfileobj(response, output)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    try:
        TESSDATA.mkdir(parents=True, exist_ok=True)
        for code in LANGUAGES.values():
            install_model(code)
        if not native_executable():
            if not shutil.which('node'):
                raise OSError('Install Node.js or make native Tesseract available on PATH.')
            if not NODE_PACKAGE.is_file():
                npm = shutil.which('npm.cmd' if os.name == 'nt' else 'npm')
                if not npm:
                    raise OSError('npm is required to install the project-local Tesseract.js engine.')
                subprocess.run([npm, 'install', '--prefix', str(OCR_HOME), '--save-exact', '--no-audit',
                                '--no-fund', TESSERACT_JS], check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        print(f'OCR setup did not finish: {error}', file=sys.stderr)
        print(f'Expected language files: {TESSDATA}', file=sys.stderr)
        return 1
    print(f'OCR runtime and language files are present in the local setup. Models: {TESSDATA}')
    print('Run python -m vaidh.evaluate_intake --ocr to verify the English and Hindi scans.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
