import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from vaidh.documents import Catalog, DocumentKey
from vaidh.evidence import payment_claim
from vaidh.pdf import extract_page, render_page


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / 'data/document_manifest.json').is_file(), 'requires local assessment data')
class IntakeTest(unittest.TestCase):
    def setUp(self):
        from isolation import isolate
        isolate(self)

    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(ROOT)

    def test_payment_citations_target_the_selected_version(self):
        a = 'matter-a'
        petition = self.catalog.get(DocumentKey(a, 'matter-a-petition', 'v1'), a)
        original = self.catalog.get(DocumentKey(a, 'matter-a-response', 'v1'), a)
        revised = self.catalog.get(DocumentKey(a, 'matter-a-response', 'v2'), a)
        first, old, new = (payment_claim(extract_page(document, 1)) for document in (petition, original, revised))

        self.assertEqual(first.amount.value, 'INR 80,000')
        self.assertIsNone(first.date.value)
        self.assertEqual(old.date.value, '28 March 2026')
        self.assertEqual(new.date.value, '30 March 2026')
        self.assertIn('28 March 2026', old.date.source.text)
        self.assertEqual(old.date.source.page.key, original.key)
        self.assertEqual(self.catalog.newer_versions(old.date.source.page.key, a), [revised])
        with self.assertRaises(PermissionError):
            self.catalog.get(old.date.source.page.key, 'matter-b')

    def test_duplicate_registration_preserves_scope_and_source_identity(self):
        original = self.catalog.get(DocumentKey(None, 'statute-contract-source-hi', 'download-snapshot'), None)
        alias = self.catalog.required['duplicate_check']['alias']
        content = self.catalog.read_input(alias)
        document, duplicate = self.catalog.import_upload(Path(alias).name, content, None, 'hi', 41)
        self.assertTrue(duplicate)
        self.assertIs(document, original)
        self.assertEqual(document.pages, (2,))
        self.assertIn(Path(alias).name, document.aliases)

        private_document, duplicate = self.catalog.import_upload('private.pdf', content, 'matter-b', 'hi', 41)
        self.assertFalse(duplicate)
        with self.assertRaises(PermissionError):
            self.catalog.get(private_document.key, 'matter-a')

    def test_scans_render_and_automatic_extraction_uses_ocr(self):
        for language in ('en', 'hi'):
            with self.subTest(language=language):
                scan = self.catalog.get(DocumentKey(None, f'controlled-ocr-{language}', 'v1'), None)
                self.assertEqual(extract_page(scan, 1, 'Native').text, '')
                self.assertTrue(render_page(scan, 1).startswith(b'\x89PNG'))
                with patch('vaidh.pdf._ocr', return_value='OCR output') as mock_ocr:
                    result = extract_page(scan, 1)
                    mock_ocr.assert_called_once_with(scan, 1)
                    self.assertEqual((result.method, result.text), ('OCR', 'OCR output'))

    def test_ui_opens_old_citation_then_removes_it_when_switching_matter(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button(key='right-date').label, '28 March 2026')
        app.selectbox(key='reply_version').select('v2').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button(key='right-date').label, '30 March 2026')
        next(button for button in app.button if button.label == 'Open original reply citation').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('Newer copy available' in message.value for message in app.info))
        self.assertTrue(any('28 March 2026' in passage.value for passage in app.text))
        app.sidebar.radio[0].set_value('Client B').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button(key='right-date').label, '7 April 2026')
        self.assertFalse(any('A-CEDAR-741' in passage.value for passage in app.text))
        self.assertNotIn('source_span', app.session_state)


if __name__ == '__main__':
    unittest.main()
