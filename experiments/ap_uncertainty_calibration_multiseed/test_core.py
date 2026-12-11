from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from . import core as c


class CalibrationStatisticsTests(unittest.TestCase):
    def test_rank_correlation_handles_ties(self):
        left = np.array([1.0, 1.0, 2.0, 3.0])
        right = np.array([2.0, 2.0, 4.0, 6.0])
        self.assertAlmostEqual(c.rank_correlation(left, right), 1.0, places=12)

    def test_deciles_are_equal_count_and_ordered(self):
        n = 103
        std = np.linspace(0.01, 0.11, n)
        target = np.full(n, 0.5)
        mean = target + 0.5 * std
        frame = pd.DataFrame({
            "ap_target": target,
            "ap_mean_raw": mean,
            "ap_mean_clipped": np.clip(mean, 0.0, 1.0),
            "ap_std": std,
            "ap_confidence": np.exp(-std),
        })
        summary, bins, coverage, quartiles = c.summarize_predictions(frame, 42, 7, 10)
        self.assertEqual(int(bins["samples"].sum()), n)
        self.assertLessEqual(int(bins["samples"].max()) - int(bins["samples"].min()), 1)
        self.assertTrue(np.all(np.diff(bins["mean_ap_std"]) > 0))
        self.assertGreater(summary["std_error_spearman"], 0.99)
        self.assertEqual(len(coverage), 4)
        self.assertEqual(set(quartiles["uncertainty_group"]), {"low_uncertainty", "high_uncertainty"})
        self.assertGreater(summary["high_uncertainty_quartile_mae"], summary["low_uncertainty_quartile_mae"])

    def test_aggregate_uses_sample_sd_across_training_seeds(self):
        frame = pd.DataFrame({
            "train_seed": [42, 123, 2026],
            "posterior_seed": [1, 2, 3],
            "samples": [10, 10, 10],
            "ap_mae_raw": [0.02, 0.03, 0.04],
        })
        aggregate = c.aggregate_summary(frame)
        row = aggregate.loc[aggregate["metric"] == "ap_mae_raw"].iloc[0]
        self.assertAlmostEqual(row["mean"], 0.03)
        self.assertAlmostEqual(row["sd_between_training_seeds"], 0.01)
        self.assertEqual(int(row["n_training_seeds"]), 3)

    def test_rejects_nonpositive_predictive_scale(self):
        frame = pd.DataFrame({
            "ap_target": [0.5],
            "ap_mean_raw": [0.5],
            "ap_mean_clipped": [0.5],
            "ap_std": [0.0],
            "ap_confidence": [1.0],
        })
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            c.summarize_predictions(frame, 42, 7)

    def test_figure_source_contains_all_panels(self):
        from .evaluation import _figure_source_data
        bins = pd.DataFrame([
            {"train_seed": seed, "mean_ap_std": 0.01 + index / 1000,
             "ap_mae_raw": 0.01 + index / 2000, "uncertainty_bin": index, "samples": 10}
            for seed in c.TRAIN_SEEDS for index in range(1, c.BIN_COUNT + 1)
        ])
        coverage = pd.DataFrame([
            {"train_seed": seed, "nominal_coverage": nominal,
             "empirical_coverage": nominal - 0.01, "samples": 100}
            for seed in c.TRAIN_SEEDS for nominal in c.NORMAL_INTERVALS
        ])
        quartiles = pd.DataFrame([
            {"train_seed": seed, "uncertainty_group": label,
             "ap_mae_raw": 0.01 if label == "low_uncertainty" else 0.03, "samples": 25}
            for seed in c.TRAIN_SEEDS for label in ("low_uncertainty", "high_uncertainty")
        ])
        identity = pd.DataFrame([
            {"train_seed": seed, "method": method,
             "method_label": "Correct uncertainty" if method == "ours_up" else "Shuffled uncertainty",
             "n_sampling_seeds": 3, "AP_proxy_MAE": 0.03,
             "strict_novel_joint_condition_AP_count": 200.0}
            for seed in c.TRAIN_SEEDS for method in ("ours_up", "shuffled_dynamic")
        ])
        source = _figure_source_data(bins, coverage, quartiles, identity)
        self.assertEqual(set(source["panel"]), {"a", "b", "c", "d", "e"})
        self.assertEqual(set(source["train_seed"]), set(c.TRAIN_SEEDS))



if __name__ == "__main__":
    unittest.main()
