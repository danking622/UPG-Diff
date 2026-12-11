import unittest

from . import core as c


class FinalPepMorphTests(unittest.TestCase):
    def test_hierarchical_statistics_use_training_seed(self):
        spec = {"train_seeds": [42, 123, 2026], "sample_seeds": [51, 52, 53],
                "target_count": 1, "samples_per_target": 1}
        rows = []
        for method_index, method in enumerate(c.METHODS):
            for train_index, train_seed in enumerate(spec["train_seeds"]):
                for sample_index, sample_seed in enumerate(spec["sample_seeds"]):
                    rows.append({"method": method, "train_seed": train_seed,
                                 "sample_seed": sample_seed, "generated_count": 1,
                                 "score": 100 * method_index + 10 * train_index + sample_index})
        per_seed, aggregate, fields = c.hierarchical_summary(rows, spec)
        self.assertEqual(fields, ["score"])
        ours = next(row for row in aggregate if row["method"] == "ours_up")
        self.assertEqual(ours["mean"], 411)
        self.assertEqual(ours["SD_between_training_seeds"], 10)
        self.assertEqual(len(per_seed), len(c.METHODS) * 3)

    def test_primary_method_order(self):
        self.assertEqual(c.METHODS[-1], "ours_up")
        self.assertIn("pepmorph_adapted", c.METHODS)
        self.assertEqual(len(c.METHODS), 5)


if __name__ == "__main__":
    unittest.main()

