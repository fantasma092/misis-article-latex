import unittest
from detection import merge, match, shift

class DetectionTests(unittest.TestCase):
    def test_edge(self):
        a=shift([(600,600,640,640,.91,0)],(1280,440,1920,1080))
        self.assertEqual(a[0][:4],(1880,1040,1920,1080))
    def test_overlap(self):
        a=shift([(500,500,520,520,.9,0)],(0,0,640,640))
        b=shift([(73,60,93,80,.8,0)],(427,440,1067,1080))
        self.assertEqual(merge(a+b),a)
    def test_assignment(self):
        gt=[(0,0,32,32,0),(40,0,50,10,0)]
        pred=[(0,0,32,32,.9,0),(0,0,32,32,.8,0),(40,0,45,10,.7,1)]
        self.assertEqual(match(gt,pred),([0],[1],[1,2]))
        self.assertEqual(match(gt,[(40,0,45,10,.7,0)]),([1],[0],[]))
    def test_small_cut_after_match(self):
        from evaluate import score,summary
        gt=[(0,0,32,32,0),(0,0,31,32,0)]
        r=score(gt,[(0,0,32,32,.9,0)])
        self.assertEqual((r['small'],r['hit'],r['tp']),(1,0,1))
        self.assertEqual(summary([dict(ms=1,**r)])['precision'],1)
    def test_empty(self):
        from evaluate import score
        self.assertEqual(score([],[(1,2,3,4,.5,0)])['false_positives'],[0])
