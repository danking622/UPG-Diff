import unittest

from . import core as c


class KeyAblationCoreTests(unittest.TestCase):
    def test_design_is_the_prespecified_four_arm_comparison(self):
        self.assertEqual(c.METHODS, ("mean_gate", "ours_up", "shuffled_dynamic", "posterior_static"))
        self.assertEqual(c.CONFIG["shuffled_dynamic"], ("shuffled", "dynamic"))
        self.assertEqual(c.CONFIG["posterior_static"], ("posterior", "static"))
        self.assertEqual(c.TRAIN_SEEDS, (42, 123, 2026))
        self.assertEqual(c.SAMPLE_SEEDS, (51, 52, 53))

    def test_hierarchy_averages_sampling_before_training_seeds(self):
        spec = {"train_seeds": [42, 123, 2026], "sample_seeds": [51, 52, 53],
                "target_count": 1, "samples_per_target": 2}
        rows = []
        for method_index, method in enumerate(c.METHODS):
            for train_seed in spec["train_seeds"]:
                for sample_seed in spec["sample_seeds"]:
                    rows.append({"method": method, "train_seed": train_seed,
                                 "sample_seed": sample_seed, "generated_count": 2,
                                 "score": method_index + train_seed + sample_seed / 100.0})
        per_seed, aggregate, fields = c.hierarchical_summary(rows, spec)
        self.assertEqual(fields, ["score"])
        self.assertEqual(len(per_seed), 12)
        self.assertEqual(len(aggregate), 4)
        row = next(x for x in per_seed if x["method"] == "ours_up" and x["train_seed"] == 42)
        self.assertAlmostEqual(row["score"], 43.52)


if __name__ == "__main__":
    unittest.main()

