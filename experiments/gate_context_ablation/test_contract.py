"""Small tests of the gate-input intervention and aggregation contract."""
import unittest

import torch

from .models import ContextAblatedDenoiser
from experiments.fixed_sigma_multitrain import core as fixed
from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser


class GateContextTests(unittest.TestCase):
    def setUp(self):
        self.kwargs = dict(max_length=8, hidden_dim=24, num_layers=2,
                           num_heads=4, dropout=0.0, timesteps=8,
                           condition_dim=8, condition_hidden_dim=12,
                           descriptor_dim=5)
        self.tokens = torch.randn(3, 8, 12)
        self.reliability = torch.ones(3, 8)
        self.t0 = torch.randn(3, 24)
        self.t1 = torch.randn(3, 24)

    def test_no_time_gate_is_invariant_to_timestep_embedding(self):
        model = ContextAblatedDenoiser(variant="no_time", **self.kwargs).eval()
        _, first = model._gated_condition_embedding(self.tokens, self.reliability, self.t0, 0)
        _, second = model._gated_condition_embedding(self.tokens, self.reliability, self.t1, 0)
        self.assertTrue(torch.equal(first, second))

    def test_no_layer_gate_is_invariant_to_layer_index(self):
        model = ContextAblatedDenoiser(variant="no_layer", **self.kwargs).eval()
        _, first = model._gated_condition_embedding(self.tokens, self.reliability, self.t0, 0)
        _, second = model._gated_condition_embedding(self.tokens, self.reliability, self.t0, 1)
        self.assertTrue(torch.equal(first, second))

    def test_both_variants_keep_identical_parameter_schema(self):
        left = ContextAblatedDenoiser(variant="no_time", **self.kwargs)
        right = ContextAblatedDenoiser(variant="no_layer", **self.kwargs)
        original = UncertaintyGatedDiscreteDenoiser(**self.kwargs)
        self.assertEqual(set(left.state_dict()), set(right.state_dict()))
        self.assertEqual(set(left.state_dict()), set(original.state_dict()))
        self.assertEqual(sum(p.numel() for p in left.parameters()),
                         sum(p.numel() for p in right.parameters()))


class SummaryTests(unittest.TestCase):
    def test_sampling_pools_are_averaged_before_training_sd(self):
        spec = dict(methods=["ours_up", "no_time", "no_layer"],
                    train_seeds=[42, 123, 2026], sample_seeds=[51, 52],
                    target_count=2, samples_per_target=3)
        rows = []
        for method in spec["methods"]:
            for seed, value in ((42, 1), (123, 3), (2026, 5)):
                for sample in spec["sample_seeds"]:
                    rows.append(dict(method=method, train_seed=seed, sample_seed=sample,
                                     generated_count=6, metric=value + (sample - 51)))
        per_seed, aggregate, _ = fixed.hierarchical_summary(rows, spec)
        self.assertEqual(len(per_seed), 9)
        selected = next(r for r in aggregate
                        if r["method"] == "no_time" and r["metric"] == "metric")
        self.assertEqual(selected["mean"], 3.5)
        self.assertEqual(selected["SD_between_training_seeds"], 2.0)


if __name__ == "__main__":
    unittest.main()
