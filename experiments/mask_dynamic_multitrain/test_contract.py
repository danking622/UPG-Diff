"""Protocol tests for the one intentional change: missing AP input state."""
import unittest

from . import core as c


class SummaryContractTests(unittest.TestCase):
    def test_sampling_is_nested_within_training_seed(self):
        spec = {"methods": ["mask_dynamic", "mean_gate", "ours_up"],
                "train_seeds": [42, 123, 2026], "sample_seeds": [51, 52, 53],
                "target_count": 24, "samples_per_target": 25}
        rows = [{"method": method, "train_seed": seed, "sample_seed": sample,
                 "generated_count": 600, "score": seed + sample / 1000}
                for method in spec["methods"] for seed in spec["train_seeds"]
                for sample in spec["sample_seeds"]]
        per_seed, aggregate, _ = c.hierarchical_summary(rows, spec)
        self.assertEqual(len(per_seed), 9)
        self.assertEqual(len(aggregate), 3)
        with self.assertRaises(ValueError):
            c.hierarchical_summary(rows[:-1], spec)


class TensorContractTests(unittest.TestCase):
    def test_missing_AP_is_zero_reliability_unknown_and_observed_is_preserved(self):
        import torch
        from experiments.fixed_missing_labels import engine as e
        from .training import mask_only_conditions

        batch = {"values": torch.tensor([[.8, .0, .2, 0, 0, 0, 0, 0],
                                           [.8, .7, .2, 0, 0, 0, 0, 0]]),
                 "masks": torch.tensor([[1, 0, 1, 0, 0, 0, 0, 0],
                                          [1, 1, 1, 0, 0, 0, 0, 0]]),
                 "has_ap": torch.tensor([False, True]),
                 "ap": torch.tensor([0.0, 0.7])}
        values, reliability, source = mask_only_conditions(batch)
        self.assertEqual((float(values[0, 1]), float(reliability[0, 1]),
                          int(source[0, 1])), (0.0, 0.0, e.SOURCE_UNKNOWN))
        self.assertAlmostEqual(float(values[1, 1]), 0.7)
        self.assertEqual((float(reliability[1, 1]), int(source[1, 1])),
                         (1.0, e.SOURCE_OBSERVED))
        batch["values"][0, 1] = 0.5
        with self.assertRaises(ValueError):
            mask_only_conditions(batch)

    def test_zero_reliability_removes_missing_AP_from_gate(self):
        import torch
        from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser

        model = UncertaintyGatedDiscreteDenoiser(
            max_length=5, hidden_dim=32, num_layers=1, num_heads=4,
            dropout=0.0, condition_dim=8, condition_hidden_dim=16,
        ).eval()
        ids = torch.tensor([[20, 20, 20, 20, 20]])
        time = torch.tensor([50])
        attention = torch.ones((1, 5), dtype=torch.bool)
        values = torch.zeros((1, 8))
        reliability = torch.ones((1, 8))
        reliability[:, 1] = 0.0
        source = torch.ones((1, 8), dtype=torch.long)
        source[:, 1] = 0
        with torch.no_grad():
            a = model(ids, time, attention, values, reliability, source)
            values[:, 1] = 0.93
            b = model(ids, time, attention, values, reliability, source)
        torch.testing.assert_close(a["token_logits"], b["token_logits"])
        self.assertEqual(float(a["condition_gates"][0, 0, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
