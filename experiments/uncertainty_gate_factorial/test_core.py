import unittest
from . import core as c


class CoreTests(unittest.TestCase):
    def test_factorial_arms_are_distinct(self):
        self.assertEqual(c.CONFIG["shuffled_dynamic"], ("shuffled", "dynamic"))
        self.assertEqual(c.CONFIG["posterior_static"], ("posterior", "static"))
        self.assertEqual(c.CONFIG["shuffled_static"], ("shuffled", "static"))
        self.assertEqual(len(set(c.METHODS)), 6)

    def test_tolerance_metrics_deduplicate(self):
        rows = [
            {"sequence": "AAAA", "strict_novel": "1", "sequence_condition_hit": "1", "AP_proxy_absolute_error": "0.02"},
            {"sequence": "AAAA", "strict_novel": "1", "sequence_condition_hit": "1", "AP_proxy_absolute_error": "0.03"},
            {"sequence": "CCCC", "strict_novel": "1", "sequence_condition_hit": "0", "AP_proxy_absolute_error": "0.01"},
        ]
        hit, count = c.tolerance_metrics(rows, 0.025)
        self.assertAlmostEqual(hit, 2/3)
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
