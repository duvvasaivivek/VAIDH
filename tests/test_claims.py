import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from vaidh.benchmark import reference_scores
from vaidh.claims import Citation, assess, check_claim, verified_bounds
from vaidh.diagnostics_ui import simulate_failure
from vaidh.documents import Catalog, DocumentKey
from vaidh.evaluate_claims import evaluate
from vaidh.pdf import PageText, SourceSpan
from vaidh.search import SparseIndex
from vaidh.search_index import load_corpus


ROOT = Path(__file__).resolve().parents[1]


class ClaimRuleTest(unittest.TestCase):
    def test_realignment_preserves_native_unicode_offsets_and_rejects_unverified_quotes(self):
        text = 'Header\nIt states that INR 900 was paid on\n12 May 2026.\nFooter'
        quote = 'It states that INR 900 was paid on 12 May 2026.'
        start, end = verified_bounds(text, Citation('example', start=99, end=100, quote=quote))
        self.assertEqual(text[start:end], 'It states that INR 900 was paid on\n12 May 2026.')
        with self.assertRaises(ValueError):
            verified_bounds(text, Citation('example', quote='Invented payment text'))
        with self.assertRaises(ValueError):
            verified_bounds(text + text, Citation('example', start=-1, quote=quote))

    def test_unseen_amounts_and_surplus_claims_do_not_gain_support(self):
        text = 'It states that INR 900 was paid on 12 May 2026.'
        source = SourceSpan(PageText(DocumentKey('matter-x', 'reply', 'v1'), 1, 'Native', text), 0, len(text))
        self.assertEqual(assess('The reply says INR 900 was paid on 12 May 2026.', source, 'response.pdf').status, 'supported')
        self.assertEqual(assess('The reply says INR 950 was paid on 12 May 2026.', source, 'response.pdf').status, 'unsupported')
        self.assertEqual(assess('The reply says INR 900 was paid in cash.', source, 'response.pdf').status, 'needs review')
        self.assertEqual(assess('INR 900 was paid on 12 May 2026.', source, 'response.pdf').status, 'unsupported')
        self.assertEqual(assess('The reply says INR 900 was paid on 31 February 2026.', source, 'response.pdf').status,
                         'needs review')
        conditional = text.replace('It states that', 'It states that possibly')
        conditional_source = SourceSpan(PageText(DocumentKey('matter-x', 'reply', 'v1'), 1, 'Native', conditional),
                                        0, len(conditional))
        self.assertEqual(assess('The reply says INR 900 was paid on 12 May 2026.', conditional_source, 'response.pdf').status,
                         'needs review')

    def test_unreadable_pdf_has_a_diagnostic_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = simulate_failure(Path(directory), 'matter-b')
            self.assertEqual(receipt['step'], 'pdf_open')
            self.assertEqual(receipt['status'], 'failed')
            saved = json.loads((Path(directory) / '.vaidh/diagnostics.jsonl').read_text())
            self.assertEqual(saved['request_id'], receipt['request_id'])
            self.assertNotIn('content', saved)


@unittest.skipUnless((ROOT / 'data/document_manifest.json').is_file(), 'requires local assessment data')
class ClaimIntegrationTest(unittest.TestCase):
    def setUp(self):
        from isolation import isolate
        isolate(self)

    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(ROOT)

    def test_nine_cases_and_fixed_statement_counterfactual(self):
        report = evaluate(ROOT)
        cases = {row['claim_id']: row for row in report['cases']}
        self.assertEqual(report['accuracy'], 1)
        self.assertEqual(report['counts'], {'supported': 3, 'unsupported': 6})
        self.assertEqual(report['false_acceptance_rate'], 0)
        self.assertEqual(cases['C03']['claim'], cases['C04']['claim'])
        self.assertEqual((cases['C03']['decision'], cases['C04']['decision']), ('supported', 'unsupported'))
        self.assertFalse(cases['C07']['evidence_returned'])

    def test_wrong_matter_is_denied_before_pdf_extraction(self):
        with patch('vaidh.claims.extract_page', side_effect=AssertionError('must not extract')):
            result = check_claim('A payment claim', self.catalog, None, 'matter-a', Citation('matter-b-note'))
        self.assertEqual(result.code, 'wrong_matter')
        self.assertIsNone(result.source)
        self.assertNotIn('Malabar', result.reason)

    def test_vectorized_bm25_matches_original_scores(self):
        corpus = load_corpus(ROOT)
        index = SparseIndex(corpus.passages)
        for query in ('section 74 compensation breach', 'arbitration agreement', 'zzznomatch'):
            np.testing.assert_allclose(index.scores(query), reference_scores(index, query), rtol=1e-14, atol=1e-14)

    def test_claim_ui_corrected_citations_and_switch_do_not_leak(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=40).run()
        app.sidebar.radio[1].set_value('Claim support').run()
        app.selectbox(key='claim-case-matter-a').select('C03').run()
        app.button(key='claim-check').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.claim_run['result'].status, 'supported')
        app.button(key='claim-counterfactual').click().run()
        self.assertEqual([row[1].status for row in app.session_state.claim_comparison['rows']], ['supported', 'unsupported'])
        app.button(key='claim-compare-0').click().run()
        self.assertTrue(any('newer copy' in row.value for row in app.info))
        app.sidebar.radio[0].set_value('Client B').run()
        self.assertFalse(app.exception)
        for key in ('claim_run', 'claim_source', 'claim_comparison', 'meeting_run', 'meeting_source'):
            self.assertNotIn(key, app.session_state)
        self.assertFalse(any('A-CEDAR-741' in row.value for row in app.text))
        self.assertFalse(app.session_state.page_cache)

    def test_failure_ui_and_reset(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=40).run()
        app.sidebar.radio[1].set_value('Checks & performance').run()
        app.button(key='simulate-failure').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('unreadable' in row.value for row in app.error))
        self.assertEqual(app.session_state.failure_receipt['step'], 'pdf_open')
        app.sidebar.button(key='reset-demo').click().run()
        self.assertFalse(app.exception)
        self.assertNotIn('failure_receipt', app.session_state)


if __name__ == '__main__':
    unittest.main()
