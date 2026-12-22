import unittest
from tiles import grid, frequencies, select

class GridTests(unittest.TestCase):
    def test_coverage(self):
        for w,h in [(1920,1080),(1921,1081),(640,640),(222,1000)]:
            boxes = grid(w,h)
            self.assertEqual(len(set(boxes)), len(boxes))
            for axis, end in enumerate([w,h]):
                intervals=sorted(set((box[axis],box[axis+2]) for box in boxes))
                self.assertEqual(intervals[0][0],0)
                self.assertEqual(intervals[-1][1],end)
                for left,right in zip(intervals,intervals[1:]):
                    self.assertGreaterEqual(left[1]-right[0],128)
    def test_shape(self):
        self.assertEqual(len(grid(1920,1080)),8)
    def test_votes(self):
        votes=frequencies([[0,0,2],[2],[]],3)
        self.assertEqual(votes,[1/3,0,2/3])
        self.assertEqual(select(votes,2),[2,0])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            frequencies([[-1]],4)
        with self.assertRaises(ValueError):
            select([1],0)
        with self.assertRaises(ValueError):
            grid(5,10,4,1)
