import unittest
from . import core as c


class ProtocolTests(unittest.TestCase):
    def test_partial_duplicate_budget_results_rejected(self):
        spec = {"sample_seeds": [48,49,50], "samples_per_target":25}
        good = [dict(method=m, train_seed=42, sample_seed=s, generated_count=600) for m in c.METHODS for s in spec["sample_seeds"]]
        c.validate_grid(good, spec)
        for bad in (good[:-1], good+[good[0]], [dict(r, generated_count=599) for r in good]):
            with self.assertRaises(ValueError):
                c.validate_grid(bad, spec)

    def test_qualified_count_deduplicates_across_targets(self):
        rows = [dict(sequence=s, target_id=t, strict_novel=n, train_exact=1-n, sequence_condition_hit=h,
                     AP_proxy_hit=1, AP_proxy_absolute_error=.01, five_descriptor_MAE=.02)
                for s,t,n,h in [("AAAAA","T1",1,0),("CCCCC","T1",0,1),("AAAAA","T2",1,1),("GGGGG","T2",1,1)]]
        result = c.pool_metrics(rows)
        self.assertEqual(result["strict_novel_joint_condition_AP_count"],2)
        self.assertEqual(result["uniqueness"],.75)
        self.assertEqual(result["unique_strict_novel_fraction"],2/3)
        self.assertEqual(result["within_target_pairwise_ned_mean"],1.)

    def test_ned_and_target_quota(self):
        self.assertEqual(c.ned("AAAAA","AAAAC"),.2)
        self.assertEqual(c.ned("AAA","AAAA"),.25)
        self.assertEqual(c.ned("AAA","AAA"),0)
        with self.assertRaises(ValueError):
            c.quotas([{"target_id":"a"}],[{"target_id":"a"},{"target_id":"b"}],1)


if __name__ == "__main__":
    unittest.main()
