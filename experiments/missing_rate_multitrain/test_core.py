"""Tensor-free tests for the multitraining missing-rate aggregation."""
import unittest

from . import core as c


class CoreTest(unittest.TestCase):
    def test_hierarchical_summary_uses_training_seeds(self):
        spec = {
            "rates": [30, 70],
            "train_seeds": [42, 123, 2026],
            "sample_seeds": [51, 52, 53],
            "target_count": 24,
            "samples_per_target": 25,
        }
        rows = []
        for rate in spec["rates"]:
            for method in c.METHODS:
                for train_seed in spec["train_seeds"]:
                    for sample_seed in spec["sample_seeds"]:
                        rows.append({
                            "missing_percent": rate,
                            "method": method,
                            "train_seed": train_seed,
                            "sample_seed": sample_seed,
                            "generated_count": 600,
                            "score": rate + train_seed / 10000 + sample_seed / 100000,
                        })
        per_seed, aggregate, fields = c.hierarchical_summary(rows, spec)
        self.assertEqual(fields, ["score"])
        self.assertEqual(len(per_seed), 2 * 2 * 3)
        self.assertEqual(len(aggregate), 2 * 2)
        self.assertTrue(all(row["n_training_seeds"] == 3 for row in aggregate))

    def test_grid_rejects_missing_pool(self):
        spec = {"rates": [30], "train_seeds": [42], "sample_seeds": [51],
                "target_count": 24, "samples_per_target": 25}
        with self.assertRaises(ValueError):
            c.validate_grid([], spec)


if __name__ == "__main__":
    unittest.main()
