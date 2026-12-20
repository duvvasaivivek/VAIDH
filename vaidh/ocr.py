"""Run OCR locally using native Tesseract or the project-local Node runtime."""

import os
import shutil
import subprocess
from pathlib import Path


OCR_HOME = Path(__file__).resolve().parents[1] / '.vaidh' / 'ocr'
TESSDATA = OCR_HOME / 'tessdata'
NODE_PACKAGE = OCR_HOME / 'node_modules' / 'tesseract.js' / 'package.json'
LANGUAGES = {'en': 'eng', 'hi': 'hin'}


class OcrError(RuntimeError):
    pass


def native_executable() -> str | None:
    return os.environ.get('VAIDH_TESSERACT') or shutil.which('tesseract')


def recognize_png(image: bytes, language: str) -> str:
    code = LANGUAGES[language]
    local_data = (TESSDATA / f'{code}.traineddata').is_file()
    recognition_languages = code
    if code == 'hin' and local_data and (TESSDATA / 'eng.traineddata').is_file():
        recognition_languages = 'hin+eng'
    tesseract = native_executable()
    if tesseract:
        command = [tesseract, 'stdin', 'stdout', '-l', recognition_languages, '--dpi', '300']
        if local_data:
            command.extend(['--tessdata-dir', str(TESSDATA)])
    else:
        node = shutil.which('node')
        if not node or not NODE_PACKAGE.is_file():
            raise OcrError('No OCR engine is available. Run python -m vaidh.setup_ocr.')
        if not local_data:
            raise OcrError(f'{code}.traineddata is missing. Run python -m vaidh.setup_ocr.')
        command = [node, str(Path(__file__).with_name('tesseract.cjs')), str(OCR_HOME), recognition_languages]

    try:
        result = subprocess.run(command, input=image, capture_output=True, timeout=45, check=False)
    except subprocess.TimeoutExpired as error:
        raise OcrError('Tesseract timed out reading this page.') from error
    except OSError as error:
        raise OcrError('Tesseract could not start. Check the configured executable.') from error
    if result.returncode:
        raise OcrError(f'Tesseract exited with code {result.returncode}. Check the {code} language data.')
    try:
        text = result.stdout.decode('utf-8').strip()
    except UnicodeDecodeError as error:
        raise OcrError('Tesseract returned invalid UTF-8 text.') from error
    if not text:
        raise OcrError('Tesseract returned no text for this page.')
    return text
