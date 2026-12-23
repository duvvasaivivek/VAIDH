import unittest
from pathlib import Path

import numpy as np

from vaidh.relevance import read_pairs
from vaidh.reranker import POOL_SIZE, VARIANTS, RelevanceFeatures, RelevanceModel, rerank
from vaidh.retrieval_refinement import blend
from vaidh.search import Hit, SearchIndex
from vaidh.search_index import load_corpus
from vaidh.short_windows import WINDOW_WORDS, _windows
from vaidh.train_reranker import dataset_summary


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / 'data/clean_corpus/documents.jsonl').is_file(), 'requires local assessment data')
class RerankerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus(ROOT)

    def test_checked_pairs_hold_out_complete_families(self):
        pairs = read_pairs(ROOT, self.corpus)
        summary = dataset_summary(pairs)
        self.assertEqual(len(pairs), 60)
        self.assertEqual((summary['train']['pairs'], summary['validation']['pairs']), (45, 15))
        self.assertEqual((summary['train']['questions'], summary['validation']['questions']), (15, 5))
        self.assertTrue(set(summary['train']['families']).isdisjoint(summary['validation']['families']))
        self.assertEqual(len({(pair.question_id, pair.passage.key) for pair in pairs}), len(pairs))

    def test_both_rerankers_only_reorder_the_supplied_pool(self):
        passages = self.corpus.passages[:POOL_SIZE]
        pool = [Hit(passage, 1 / rank) for rank, passage in enumerate(passages, 1)]
        index = SearchIndex(self.corpus)
        lexical = RelevanceFeatures(index).matrix('Which expenses did the court consider?', passages, dense=False)
        similarity = np.linspace(-0.5, 0.5, len(pool))
        matrix = np.column_stack((lexical, similarity))
        first = RelevanceModel(VARIANTS['lexical'], (1.0, 0.0, 0.0), 0.0)
        second = RelevanceModel(VARIANTS['lexical_dense'], (0.0, 0.0, 0.0, 1.0), 0.0)
        for model in (first, second):
            hits = rerank(pool, model, matrix)
            self.assertCountEqual([hit.passage.key for hit in hits], [hit.passage.key for hit in pool])
            self.assertEqual([hit.score for hit in hits], sorted((hit.score for hit in hits), reverse=True))
        self.assertEqual(rerank(pool, second, matrix)[0].passage.key, passages[-1].key)

    def test_short_windows_keep_original_source_bounds(self):
        windows, parents, children = _windows(self.corpus)
        parent_index = next(i for i, p in enumerate(self.corpus.passages) if len(p.text.split()) > WINDOW_WORDS)
        passage = self.corpus.passages[parent_index]
        excerpts = [windows[index] for index in children[parents == parent_index]]
        self.assertGreater(len(excerpts), 1)
        self.assertEqual(excerpts[0].start, passage.start)
        self.assertEqual(excerpts[-1].end, passage.end)
        self.assertTrue(all(p.record is passage.record and len(p.text.split()) <= WINDOW_WORDS for p in excerpts))
        self.assertTrue(all(left.end >= right.start for left, right in zip(excerpts, excerpts[1:])))

    def test_rank_blend_never_changes_the_candidate_pool(self):
        pool = [Hit(passage, 1 / rank) for rank, passage in enumerate(self.corpus.passages[:POOL_SIZE], 1)]
        reordered = pool[::-1]
        self.assertEqual(blend(pool, reordered, 0), pool)
        self.assertEqual(blend(pool, reordered, 1), reordered)
        weighted = blend(pool, reordered, 0.75)
        self.assertCountEqual([hit.passage.key for hit in weighted], [hit.passage.key for hit in pool])
        self.assertEqual(weighted[0].passage.key, reordered[0].passage.key)


if __name__ == '__main__':
    unittest.main()
