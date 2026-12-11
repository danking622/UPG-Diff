"""Small protocol checks that do not train a model."""
from __future__ import annotations

import math
import unittest

import torch

from experiments.ap_uncertainty_pilot.training import matched_sigma, perturb
from experiments.ours_up_multitrain.training import unit_reliability
from . import core, evaluation


class FixedSigmaContractTest(unittest.TestCase):
    def test_matched_variance_and_missing_only_sampling(self):
        source = {
            "ap_mean": torch.tensor([0.2, 0.4, 0.6]),
            "ap_std": torch.tensor([0.9, 0.1, 0.3]),
            "ap_confidence": torch.tensor([0.8, 0.2, 0.3]),
            "has_ap": torch.tensor([True, False, False]),
        }
        data = unit_reliability(source)
        sigma = matched_sigma(data)
        self.assertTrue(math.isclose(sigma * sigma, (0.1**2 + 0.3**2) / 2,
                                     rel_tol=1e-6))
        sampled, audit = perturb(data, "constant_noise", sigma, 2026)
        rng = torch.Generator(device="cpu").manual_seed(2026)
        epsilon = torch.randn((2,), generator=rng, dtype=data["ap_mean"].dtype)
        expected = (data["ap_mean"][1:] + sigma * epsilon).clamp(0, 1)
        self.assertTrue(torch.equal(sampled["ap_mean"][:1], data["ap_mean"][:1]))
        self.assertTrue(torch.allclose(sampled["ap_mean"][1:], expected))
        self.assertEqual(audit["missing_n"], 2)
        self.assertTrue(torch.equal(sampled["ap_confidence"], data["ap_confidence"]))
        again, _ = perturb(data, "constant_noise", sigma, 2026)
        self.assertTrue(torch.equal(sampled["ap_mean"], again["ap_mean"]))

    def test_joint_hit_and_deduplication(self):
        base = {"train_exact": 0, "five_descriptor_MAE": 0.02,
                "AP_proxy_absolute_error": 0.04, "target_id": "L5_P1"}
        rows = [
            {**base, "sequence": "AAAAA", "AP_proxy_hit": 1,
             "sequence_condition_hit": 1, "strict_novel": 1},
            {**base, "sequence": "AAAAA", "AP_proxy_hit": 1,
             "sequence_condition_hit": 1, "strict_novel": 1},
            {**base, "sequence": "CCCCC", "AP_proxy_absolute_error": 0.15,
             "AP_proxy_hit": 0,
             "sequence_condition_hit": 1, "strict_novel": 1},
        ]
        result = evaluation.pool_metrics(rows)
        self.assertEqual(result["AP_hit_rate"], 2 / 3)
        self.assertEqual(result["joint_hit_rate"], 2 / 3)
        self.assertEqual(result["joint_raw_count"], 2)
        self.assertEqual(result["joint_strict_novel_raw_count"], 2)
        self.assertEqual(result["strict_novel_joint_condition_AP_count"], 1)

    def test_hierarchy_averages_sampling_before_training(self):
        spec = {"methods": [core.METHOD], "train_seeds": [42, 123],
                "sample_seeds": [51, 52], "target_count": 1,
                "samples_per_target": 2}
        rows = [{"method": core.METHOD, "train_seed": seed, "sample_seed": sample,
                 "generated_count": 2, "joint_hit_rate": value}
                for seed, pair in ((42, (0.0, 1.0)), (123, (1.0, 1.0)))
                for sample, value in zip((51, 52), pair)]
        per_seed, aggregate, _ = core.hierarchical_summary(rows, spec)
        self.assertEqual([r["joint_hit_rate"] for r in per_seed], [0.5, 1.0])
        self.assertEqual(aggregate[0]["mean"], 0.75)
        with self.assertRaises(ValueError):
            core.hierarchical_summary(rows[:-1], spec)


if __name__ == "__main__":
    unittest.main()
