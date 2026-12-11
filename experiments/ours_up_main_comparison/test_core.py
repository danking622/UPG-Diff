import unittest

from . import core as c


class MainComparisonTests(unittest.TestCase):
    def test_method_order_has_ours_last(self):
        self.assertEqual(c.METHODS[-1], "ours_up")
        self.assertEqual(len(c.METHODS), len(set(c.METHODS)))

    def test_grid_rejects_missing_pool(self):
        spec = {"sample_seeds": [51], "target_count": 24, "samples_per_target": 2}
        rows = [{"method": m, "sample_seed": 51, "generated_count": 48} for m in c.METHODS]
        c.validate_grid(rows, spec)
        with self.assertRaises(ValueError):
            c.validate_grid(rows[:-1], spec)

    def test_checkpoint_mapping_is_complete(self):
        self.assertEqual(set(c.METHODS), {m for m in c.METHODS if c.checkpoint(m).name == "best.pt"})


if __name__ == "__main__":
    unittest.main()

