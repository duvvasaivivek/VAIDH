"""Extract and render physical PDF pages, with optional local OCR."""

import os
import shutil
import subprocess
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from threading import RLock

import pypdfium2 as pdfium

from vaidh.documents import Document, DocumentKey


# PDFium's API is not thread-safe, including calls on separate documents.
_PDFIUM_LOCK = RLock()


class OcrError(RuntimeError):
    pass


@dataclass(frozen=True)
class PageText:
    key: DocumentKey
    page: int
    method: str
    text: str
    warning: str = ''


@dataclass(frozen=True)
class SourceSpan:
    page: PageText
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.page.text[self.start:self.end]


def page_count(content: bytes) -> int:
    with _PDFIUM_LOCK, pdfium.PdfDocument(content) as pdf:
        return len(pdf)


def _check_page(document: Document, page: int) -> None:
    if page not in document.pages:
        raise ValueError('This physical page was not selected for processing.')


def render_page(document: Document, page: int, dpi: int = 144) -> bytes:
    _check_page(document, page)
    with _PDFIUM_LOCK, pdfium.PdfDocument(document.content) as pdf:
        with closing(pdf[page - 1]) as physical_page:
            width, height = physical_page.get_size()
            scale = min(dpi / 72, 4200 / max(width, height))
            with closing(physical_page.render(scale=scale)) as bitmap:
                png = BytesIO()
                bitmap.to_pil().save(png, format='PNG')
                return png.getvalue()


def _native_text(document: Document, page: int) -> str:
    _check_page(document, page)
    with _PDFIUM_LOCK, pdfium.PdfDocument(document.content) as pdf:
        with closing(pdf[page - 1]) as physical_page, closing(physical_page.get_textpage()) as text_page:
            return text_page.get_text_bounded().replace('\r\n', '\n')


def _ocr(document: Document, page: int) -> str:
    tesseract = os.environ.get('VAIDH_TESSERACT') or shutil.which('tesseract')
    if not tesseract:
        raise OcrError('Tesseract was not found. Install it or set VAIDH_TESSERACT to its executable.')
    language = {'en': 'eng', 'hi': 'hin'}[document.language]
    try:
        result = subprocess.run(
            [tesseract, 'stdin', 'stdout', '-l', language],
            input=render_page(document, page, dpi=300),
            capture_output=True,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise OcrError('Tesseract timed out reading this page.') from error
    except OSError as error:
        raise OcrError('Tesseract could not start. Check the configured executable.') from error
    if result.returncode:
        raise OcrError(f'Tesseract exited with code {result.returncode}. Check the {language} language data.')
    text = result.stdout.decode('utf-8', errors='replace').strip()
    if not text:
        raise OcrError('Tesseract returned no text for this page.')
    return text


def _native_warning(text: str, language: str) -> str:
    if not text.strip():
        return 'No native text was found.'
    if '\ufffd' in text or (
        language == 'hi' and any(unicodedata.category(token[0]).startswith('M') for token in text.split())
    ):
        return 'Native text may contain damaged characters. Compare it with the page image.'
    return ''


def extract_page(document: Document, page: int, mode: str = 'Automatic') -> PageText:
    if mode == 'OCR':
        return PageText(document.key, page, 'OCR', _ocr(document, page))
    text = _native_text(document, page)
    warning = _native_warning(text, document.language)
    if mode == 'Automatic' and warning:
        try:
            return PageText(document.key, page, 'OCR', _ocr(document, page))
        except OcrError as error:
            warning = f'{warning} {error}'
    return PageText(document.key, page, 'Native', text, warning)
