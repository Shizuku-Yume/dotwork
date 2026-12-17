import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import cut_review


class CutReviewTests(unittest.TestCase):
    def test_same_cut_retriangulated_still_flags_other_candidate(self):
        p = np.array([[-.2,.7,0],[.2,.7,0],[.2,1.,0],[-.2,1.,0]])
        plain = cut_review.silhouette(p,[[0,1,2],[2,3,0]])
        rerouted = cut_review.silhouette(p,[[1,2,3],[3,0,1]])
        changed = p.copy()
        changed[:2,2] += .3
        flare = cut_review.silhouette(changed,[[0,1,2],[2,3,0]])
        self.assertLess(cut_review.score(plain,flare),.9)
        with tempfile.TemporaryDirectory() as tmp:
            result = cut_review.compare({'A':plain,'B':rerouted},
                                        {'A':plain,'B':flare,'C':flare},Path(tmp))
        self.assertEqual(result['A']['nearest'],'B')
        self.assertEqual(result['B']['nearest'],'A')
        self.assertTrue(result['B']['review'])
        self.assertEqual(result['A']['baseline_iou'],1.)
        self.assertEqual(result['A']['nearest_iou'],1.)
