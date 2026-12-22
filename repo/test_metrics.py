import unittest
import numpy as np
from detection import merge,match
from metrics import ap,flags,IOU,nms,score,summary
from evaluate import MODES,locations

class MetricsTests(unittest.TestCase):
    def test_thresholds(self):
        gt=[(0,0,20,20,0)]
        pred=[(0,0,10,20,.9,0),(0,0,20,20,.8,0)]
        result=ap(flags(gt,pred),1)
        self.assertEqual(result['map50'],1)
        self.assertAlmostEqual(result['map50_95'],.55)
        self.assertEqual(result['ap'][1:],[.5]*9)

    def test_nodetections(self):
        self.assertEqual(ap([],1)['map50_95'],0)
        self.assertIsNone(ap([],0)['map50'])
        self.assertAlmostEqual(ap([(.9,1023)],2)['map50'],51/101)

    def test_no_double_count(self):
        gt=[(0,0,20,20,0)]
        pred=[(0,0,20,20,.9,0),(0,0,20,20,.8,0)]
        self.assertEqual(list(flags(gt,pred)),[(.9,1023),(.8,0)])

    def test_nms_equivalence(self):
        rng=np.random.default_rng(1234)
        xy=rng.integers(0,60,(150,2))
        xy2=xy+rng.integers(1,50,(150,2))
        data=np.column_stack([xy,xy2,rng.random(150),rng.integers(0,2,150)]).tolist()
        self.assertEqual(nms(data),merge(data)[:100])
        self.assertEqual(nms([]),[])

    def test_working(self):
        gt=[(0,0,10,10,0)]
        exact=[(0,0,10,10,.99,0)]
        rows=[dict(ms=ms,**score(gt,exact if ms==1 else [])) for ms in [1,2,9]]
        result=summary(rows)
        self.assertEqual(result['fps'],250)
        self.assertEqual(result['median_ms'],2)
        self.assertEqual(result['recall'],1/3)

    def test_modes(self):
        rank=[4,1,5,7,6,2,0,3]
        self.assertEqual([len(locations(m,rank)) for m in MODES],[1,1,8,4,4,5,5])
        self.assertEqual(len(set(tuple(sorted(locations(m,rank))) for m in MODES)),6)
