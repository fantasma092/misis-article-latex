import unittest
import numpy as np
from roi_study import indicators,draw,hits,mask,groups

class StudyTests(unittest.TestCase):
    def test_right_edge(self):
        full,center,touch=indicators([[630,100,20,12],[620,100,20,12],[640,100,10,10]])
        self.assertEqual(hits(full,1).tolist(),[False,True,False])
        self.assertEqual(hits(center,1).tolist(),[False,True,False])
        self.assertEqual(hits(touch,1).tolist(),[True,True,False])

    def test_double_coverage(self):
        full,_,_=indicators([[500,500,10,12]])
        self.assertEqual(full[0],mask([0,1,4,5]))
        self.assertEqual(hits(full,mask([0,1,4,5])).sum(),1)

    def test_whole_clusters(self):
        g=groups(['a','a','b','c','c','d'])
        for replace in [False,True]:
            w=draw(np.random.default_rng(42),g,4,replace,100)
            self.assertTrue((w@np.array([2,1,2,1])==4).all())
            if not replace: self.assertLessEqual(w.max(),1)

    def test_coverage_gain(self):
        from compare_roi import best
        # First two positions cover the same two boxes, last covers another.
        self.assertEqual(best(np.array([3,3,4]),2),(0,2))

    def test_paired_visibility(self):
        from paired_validation import visible,locations,paired
        boxes=locations('bottom',[])
        gt=[(0,440,5,445,0),(0,435,5,441,0),(0,410,5,440,0),(0,0,32,32,0)]
        self.assertEqual([visible(g,boxes) for g in gt[:3]],['inside','partial','outside'])
        frame={'name':'same','truth':gt}
        self.assertEqual(paired(dict(frame,misses=[1]),dict(frame,misses=[0,3])),({0},{1},3))
