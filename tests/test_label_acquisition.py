import unittest
import numpy as np
from quality_estimation.label_acquisition import conditional_label_information, AuditTrigger


class LabelAcquisitionTest(unittest.TestCase):
    def test_correlated_pending_label_reduces_information(self):
        single=conditional_label_information([[1.]],.1)['information_gain_nats']
        duplicate=conditional_label_information([[1.,1.],[1.,1.]],.1)['information_gain_nats']
        independent=conditional_label_information([[1.,0.],[0.,1.]],.1)['information_gain_nats']
        self.assertLess(duplicate,single)
        self.assertAlmostEqual(independent,single)
        self.assertGreater(duplicate,0)

    def test_non_psd_and_bad_noise_rejected(self):
        for cov,noise in [([[1,2],[2,1]],.1),([[1]],0),([[float('nan')]],.1)]:
            with self.subTest(cov=cov,noise=noise),self.assertRaises(ValueError):
                conditional_label_information(cov,noise)

    def test_audit_is_independent_of_failure_and_enforces_quota(self):
        gate=AuditTrigger(dict(information_gain_threshold_nats=.2,cooldown_seconds=10,
                              maximum_requests_per_period=1,quota_period_seconds=60))
        self.assertFalse(gate.offer('a',.3,0))
        self.assertTrue(gate.offer('b',.3,1))
        # A refused recorder must not consume a label quota.
        self.assertTrue(gate.offer('c',.3,2))
        gate.recorded(2)
        self.assertFalse(gate.offer('d',.3,20))
        self.assertFalse(gate.offer('e',.3,21))
        self.assertFalse(gate.offer('f',.3,63))
        self.assertTrue(gate.offer('g',.3,64))

    def test_repeated_or_stale_sources_do_not_create_consecutive_hits(self):
        gate=AuditTrigger(dict(information_gain_threshold_nats=.2))
        self.assertFalse(gate.offer('a',.3,0))
        self.assertFalse(gate.offer('a',.3,1))
        self.assertFalse(gate.offer('b',.3,10))
        self.assertTrue(gate.offer('c',.3,11))


if __name__=='__main__':unittest.main()
