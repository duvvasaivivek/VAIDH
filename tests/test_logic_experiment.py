import unittest
from vaidh.search import Record,Passage,Hit
from vaidh.logic_experiment import evidence_windows,diversify


class LogicExperimentTest(unittest.TestCase):
    def test_windows_are_verbatim_and_include_tail(self):
        text=' '.join(f'word{i}' for i in range(180))
        windows=evidence_windows(text)
        self.assertTrue(all(w in text and len(w.split())<=80 for w in windows))
        self.assertTrue(windows[-1].endswith('word179'))
        self.assertEqual(evidence_windows(''),[])

    def test_suppression_reorders_the_same_pool(self):
        a=Record('a','A','judgment',None,None,'x'*500,'hash')
        b=Record('b','B','judgment',None,None,'y'*500,'other')
        hits=[Hit(Passage(a,0,180),4),Hit(Passage(a,120,300),3),Hit(Passage(a,240,420),2),Hit(Passage(b,0,180),1)]
        for options in ({'overlap':0.2},{'per_document':2}):
            new=diversify(hits,**options)
            self.assertCountEqual([h.passage.key for h in new],[h.passage.key for h in hits])
            self.assertEqual(new[0],hits[0])
        self.assertEqual(diversify(hits),hits)
