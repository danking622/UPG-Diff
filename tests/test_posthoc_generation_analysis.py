import math
import unittest

import pandas as pd
from rapidfuzz.distance import Levenshtein

from experiments.posthoc_generation_analysis import core as c


class PosthocGenerationAnalysisTests(unittest.TestCase):
    def test_descriptor_values_have_known_endpoints(self):
        alanine = c.descriptor_values("AAAA")
        self.assertEqual(alanine["aromatic_ratio"], 0.0)
        self.assertEqual(alanine["hydrophobic_ratio"], 1.0)
        self.assertEqual(alanine["net_charge_norm"], 0.5)
        self.assertAlmostEqual(alanine["beta_propensity_norm"], (0.83 - 0.37) / 1.33)
        self.assertEqual(alanine["beta_amphiphilicity_norm"], 0.0)

    def test_strict_novel_excludes_exact_and_one_substitution(self):
        training = {"AAAA", "CCCCC"}
        self.assertFalse(c.strict_novel("AAAA", training))
        self.assertFalse(c.strict_novel("AAAC", training))
        self.assertTrue(c.strict_novel("AACC", training))
        self.assertTrue(c.strict_novel("AAAAA", training))

    def test_exact_nearest_search_can_choose_outside_plus_minus_one_length(self):
        query = "AAAA"
        training = {"CCCC", "CCCCCC", "AAAAAAA"}
        result = c.nearest_training_ned([query], training, workers=1)[query]
        expected = min((Levenshtein.normalized_distance(query, item), item) for item in training)
        self.assertAlmostEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])
        self.assertEqual(result[1], "AAAAAAA")

    def test_within_target_uses_all_raw_pairs(self):
        result = c.within_target_statistics(["AAAA", "AAAA", "AAAC"])
        self.assertEqual(result["within_target_pair_count"], 3)
        self.assertAlmostEqual(result["within_target_pairwise_ned_mean"], (0.0 + 0.25 + 0.25) / 3)
        self.assertAlmostEqual(result["within_target_duplicate_pair_rate"], 1 / 3)
        self.assertAlmostEqual(result["within_target_exact_match_rate"], 1 / 3)

    def test_threshold_boundary_is_inclusive_only_with_numerical_epsilon(self):
        values = pd.Series([0.1, 0.1 + c.EPSILON / 2, 0.1 + c.EPSILON * 2])
        hits = values.le(0.1 + c.EPSILON)
        self.assertEqual(hits.tolist(), [True, True, False])

    def test_training_seed_is_the_repetition_unit(self):
        rows = []
        for train_seed, base in ((1, 1.0), (2, 3.0), (3, 5.0)):
            for sample_seed in (10, 11):
                rows.append({"method": "m", "train_seed": train_seed, "sample_seed": sample_seed, "score": base})
        per_seed, summary = c.mean_sd_by_training_seed(pd.DataFrame(rows), ["score"], ["method"])
        self.assertEqual(len(per_seed), 3)
        row = summary.iloc[0]
        self.assertEqual(row["n_training_seeds"], 3)
        self.assertEqual(row["mean"], 3.0)
        self.assertEqual(row["SD_between_training_seeds"], 2.0)


if __name__ == "__main__":
    unittest.main()

