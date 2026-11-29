import unittest
import numpy as np
from scripts.experiments.gp_event_20261130.acquisition_study import information_batch,conditioned_mean


class GPAcquisitionStudyTest(unittest.TestCase):
    def test_batch_information_avoids_correlated_duplicate(self):
        cov=np.array([[1,.9,0],[.9,1,0],[0,0,1.]])
        selected=information_batch(cov,np.arange(3),2,.1)
        self.assertEqual(selected.tolist(),[0,2])
        pointwise=information_batch(cov,np.arange(3),2,.1,conditional=False)
        self.assertEqual(pointwise.tolist(),[0,1])

    def test_gt_conditioning_changes_only_correlated_points(self):
        cov=np.array([[1,.9,0],[.9,1,0],[0,0,1.]])
        mean,n=conditioned_mean(np.zeros(3),cov,[0],np.array([1.,0,0]),np.ones(3,bool),1.)
        self.assertEqual(n,1)
        np.testing.assert_allclose(mean,[.5,.45,0])
        unchanged,n=conditioned_mean(np.zeros(3),cov,[0],np.ones(3),np.zeros(3,bool),1.)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(unchanged,np.zeros(3))


if __name__=='__main__':unittest.main()
