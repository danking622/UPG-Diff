import unittest

from . import core as c


class MultiTrainCoreTests(unittest.TestCase):
    def spec(self):
        return {
            "train_seeds": [42, 123, 2026],
            "sample_seeds": [51, 52],
            "target_count": 1,
            "samples_per_target": 2,
        }

    def rows(self):
        rows = []
        for method_index, method in enumerate(c.METHODS):
            for train_seed in self.spec()["train_seeds"]:
                for sample_seed in self.spec()["sample_seeds"]:
                    rows.append({
                        "method": method,
                        "train_seed": train_seed,
                        "sample_seed": sample_seed,
                        "generated_count": 2,
                        "score": method_index + train_seed / 10000 + sample_seed / 100000,
                    })
        return rows

    def test_seed_pairing_is_unique(self):
        self.assertEqual(set(c.TRAIN_SEEDS), set(c.POSTERIOR_SEEDS))
        self.assertEqual(len(set(c.POSTERIOR_SEEDS.values())), 3)

    def test_grid_requires_every_training_and_sampling_seed(self):
        c.validate_grid(self.rows(), self.spec())
        with self.assertRaises(ValueError):
            c.validate_grid(self.rows()[:-1], self.spec())

    def test_hierarchy_averages_sampling_before_training(self):
        per_seed, aggregate, fields = c.hierarchical_summary(self.rows(), self.spec())
        self.assertEqual(fields, ["score"])
        self.assertEqual(len(per_seed), 9)
        hard = next(row for row in aggregate if row["method"] == "hard")
        seed_means = [row["score"] for row in per_seed if row["method"] == "hard"]
        self.assertAlmostEqual(hard["mean"], sum(seed_means) / 3)
        self.assertEqual(hard["n_training_seeds"], 3)
        self.assertEqual(hard["n_sampling_seeds_per_training_seed"], 2)


if __name__ == "__main__":
    unittest.main()
