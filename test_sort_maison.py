"""Tests de comportements utiles : mouvement, perte, expiration, affectation."""
import unittest
import numpy as np
from sort_maison import SortMaison, iou_matrix

class TrackingTests(unittest.TestCase):
    def test_motion_and_short_occlusion(self):
        tracker = SortMaison(min_hits=2,max_age=3)
        ids=[]
        for x in range(0,12,2):
            result=tracker.step([[x,0,x+20,40]])
            if result: ids.append(result[0].id)
        self.assertEqual(set(ids),{1})
        self.assertEqual(tracker.step([]),[])
        self.assertEqual(tracker.step([[14,0,34,40]])[0].id,1)
        self.assertTrue(np.isfinite(tracker.tracks[0].P).all())
        self.assertGreaterEqual(np.linalg.eigvalsh(tracker.tracks[0].P).min(),-1e-8)

    def test_expired_track_new_id(self):
        t=SortMaison(min_hits=1,max_age=1)
        self.assertEqual(t.step([[0,0,20,20]])[0].id,1)
        t.step([]);t.step([])
        self.assertEqual(t.step([[0,0,20,20]])[0].id,2)

    def test_detection_order_changes(self):
        t=SortMaison(min_hits=1)
        a,b=[0,0,20,40],[100,0,120,40]
        t.step([a,b])
        r=t.step([b,a])
        self.assertLess(next(x for x in r if x.id==1).x[0],50)
        self.assertGreater(next(x for x in r if x.id==2).x[0],50)

    def test_gate_and_confirmation(self):
        t=SortMaison(min_hits=2)
        self.assertEqual(t.step([[0,0,20,20]]),[])
        self.assertEqual(t.step([[100,100,120,120]]),[])
        self.assertEqual(t.step([[100,100,120,120]])[0].id,2)

    def test_empty_and_invalid(self):
        t=SortMaison()
        self.assertEqual(t.step([]),[])
        with self.assertRaises(ValueError):t.step([[0,0,0,3]])
        np.testing.assert_allclose(iou_matrix([[0,0,10,10]],[[0,0,10,10],[20,20,30,30]]),[[1,0]])

if __name__=='__main__':unittest.main()
