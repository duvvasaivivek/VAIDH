import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from vaidh.answers import cited_answer, petition_question
from vaidh.documents import Catalog, DocumentKey
from vaidh.evaluate_search import score
from vaidh.legal_graph import LegalGraph
from vaidh.pdf import extract_page
from vaidh.search import Filters, Hit, Passage, SearchIndex
from vaidh.search_index import load_corpus


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / 'data/clean_corpus/documents.jsonl').is_file(), 'requires local assessment data')
class SearchTest(unittest.TestCase):
    def setUp(self):
        from isolation import isolate
        isolate(self)

    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(ROOT)
        cls.corpus = load_corpus(ROOT)
        cls.index = SearchIndex(cls.corpus)
        cls.queries = {row['query_id']: row for row in map(json.loads, cls.catalog.read_input(
            'data/evaluation/retrieval_queries.jsonl').splitlines())}

    def test_corpus_coverage_and_pdf_mapping(self):
        self.assertEqual((len(self.corpus.records), self.corpus.words), (244, 1_000_000))
        self.assertEqual(set(self.corpus.by_document), set(self.corpus.records))
        document = self.corpus.records['statute-contract-extract']
        passage = Passage(document, 11960, 12512)
        self.assertIn('Compensation for breach', passage.text)
        self.assertEqual(passage.pages, (31,))
        self.assertIn(31, self.catalog.reference_pdf(document.pdf_digest).pages)

    def test_filtering_and_graph_evidence(self):
        row = self.queries['Q09']
        filters = Filters.from_query(row)
        sparse = self.index.rank(row['question'], filters, ('Sparse',))['Sparse']
        self.assertTrue(sparse)
        expanded, paths = LegalGraph(self.corpus).expand(row['question'], filters, sparse)
        self.assertTrue(paths)
        self.assertTrue(all(hit.passage.record.document_type == 'statutory_extract' for hit in expanded))
        self.assertTrue(all(path.destination.evidence.record.court is None for path in paths))
        deadline = self.queries['Q01']
        filters = Filters.from_query(deadline)
        matches = self.index.rank(deadline['question'], filters, ('Sparse',))['Sparse']
        self.assertTrue(matches)
        self.assertTrue(all(hit.passage.record.decision_date <= '2005-12-31' for hit in matches))
        self.assertTrue(all(hit.passage.record.court == 'Supreme Court of India' for hit in matches))

    def test_passage_overlap_prevents_false_matches_and_double_counting(self):
        record = self.corpus.records['statute-contract-extract']
        reference = {'document_id': record.document_id, 'text_sha256': record.text_sha256,
                     'offset_start': 11960, 'offset_end': 12512}
        tiny = Hit(Passage(record, 11958, 11980), 1)
        match = Hit(Passage(record, 11960, 12520), 0.5)
        self.assertEqual(score([tiny, match, match], [reference]), {'recall_at_5': 1, 'mrr_at_5': 0.5})
        self.assertEqual(score([match], [dict(reference, text_sha256='wrong')]),
                         {'recall_at_5': 0, 'mrr_at_5': 0})

    def test_questions_and_answers_use_permitted_sources(self):
        key = DocumentKey('matter-a', 'matter-a-petition', 'v1')
        question = petition_question(extract_page(self.catalog.get(key, 'matter-a'), 1).text)
        self.assertIn('no-dues certificate', question)
        self.assertNotIn('A-CEDAR-741', question)
        row = self.queries['Q09']
        hits = self.index.rank(row['question'], Filters.from_query(row), ('Sparse',))['Sparse']
        answers = cited_answer(row['question'], hits, self.index.sparse)
        self.assertTrue(answers)
        self.assertTrue(all(part.evidence.record.document_id in self.corpus.records for part in answers))
        self.assertFalse(cited_answer('zzzznonexistent topic', hits, self.index.sparse))

    def test_research_ui_opens_a_statute_citation(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=25).run()
        app.sidebar.radio[1].set_value('Legal research').run()
        app.radio(key='legal-input-matter-a').set_value('Evaluation question').run()
        app.selectbox[0].select('Q09')
        app.selectbox[1].select('Sparse')
        next(button for button in app.button if button.label == 'Search').click().run()
        self.assertFalse(app.exception)
        app.button(key='hit-1').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(header.value == 'Cited source' for header in app.subheader))
        self.assertTrue(any('statute-contract-extract' in caption.value for caption in app.caption))
        app.sidebar.radio[0].set_value('Client B').run()
        self.assertNotIn('legal_run', app.session_state)
        self.assertNotIn('legal_source', app.session_state)
        self.assertNotIn('Client A petition', app.radio(key='legal-input-matter-b').options)


if __name__ == '__main__':
    unittest.main()
