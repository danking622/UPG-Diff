import unittest

from . import core as c


class FiveMethodExternalSATests(unittest.TestCase):
    def test_grid_has_five_by_three_by_three_pools(self):
        specs = c.pool_specs()
        self.assertEqual(len(specs), 45)
        self.assertEqual(len({(row["method"], row["train_seed"], row["sample_seed"])
                              for row in specs}), 45)

    def test_training_seed_is_summary_unit(self):
        rows = []
        for method in c.METHODS:
            for train_seed in c.TRAIN_SEEDS:
                for sample_seed in c.SAMPLE_SEEDS:
                    row = {"method": method, "train_seed": train_seed,
                           "sample_seed": sample_seed}
                    row.update({field: float(train_seed) for field in c.METRIC_FIELDS})
                    rows.append(row)
        per_seed = c.summarize_sampling_within_training(rows)
        aggregate = c.aggregate_training_seeds(per_seed)
        ours = next(row for row in aggregate if row["method"] == "ours_up")
        self.assertAlmostEqual(ours["external_sa_probability_mean_mean"],
                               sum(c.TRAIN_SEEDS) / len(c.TRAIN_SEEDS))
        self.assertEqual(ours["n_training_seeds"], 3)


if __name__ == "__main__":
    unittest.main()

