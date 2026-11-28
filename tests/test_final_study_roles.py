import unittest
import numpy as np
from scripts.experiments.final_cycle_20261129.select_balanced_banks import reserve_quality,balanced_old_rows


class FinalStudyRoleTests(unittest.TestCase):
    def test_quality_reservations_remain_outside_every_neural_eligible_pool(self):
        source={('a',0,5):list(range(37)),('b',1,13):list(range(37,75))}
        eligible,held=reserve_quality(source)
        self.assertEqual(len(held),12)
        self.assertEqual(len(set(held)),12)
        self.assertFalse(set(held)&set(i for values in eligible.values()for i in values))
        self.assertEqual(set(held)|set(i for values in eligible.values()for i in values),set(range(75)))
        self.assertTrue(all(len(values)>=16 for values in eligible.values()))
    def test_too_few_frames_cannot_silently_reuse_a_reserved_sample(self):
        with self.assertRaises(ValueError):reserve_quality({('a',0,5):list(range(21))})
    def test_old_fit_balancing_caps_small_strata_without_duplicates(self):
        rows=[dict(site='a',weather=0,hour=13)]+[dict(site='b',weather=1,hour=5)for _ in range(9)]
        first=balanced_old_rows(rows,6);second=balanced_old_rows(rows,6)
        np.testing.assert_array_equal(first,second)
        self.assertIn(0,first);self.assertEqual(len(np.unique(first)),6)
        with self.assertRaises(ValueError):balanced_old_rows(rows,11)


if __name__=='__main__':unittest.main()
