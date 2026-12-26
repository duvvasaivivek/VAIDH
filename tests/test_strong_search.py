import unittest
from vaidh.search import Record, Passage, Hit
from vaidh.strong_search import semantic_order


class SemanticOrderTest(unittest.TestCase):
    def test_scores_reorder_only_supplied_candidates_and_ties_are_stable(self):
        record = Record('test','Title','judgment',None,None,'abc def ghi','hash')
        pool = [Hit(Passage(record,0,3),1),Hit(Passage(record,4,7),0.5)]
        scores = {pool[0].passage.key:0.1,pool[1].passage.key:0.9,('outside','hash',0,1):100}
        ordered = semantic_order(pool,scores)
        self.assertEqual(ordered[0].passage.key,pool[1].passage.key)
        self.assertCountEqual([h.passage.key for h in ordered],[h.passage.key for h in pool])
        with self.assertRaises(ValueError):
            semantic_order(pool,{pool[0].passage.key:1})
        self.assertEqual(semantic_order([],{}),[])


if __name__=='__main__':
    unittest.main()
