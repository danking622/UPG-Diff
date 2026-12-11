import unittest
import torch
from . import training as t
from .models import StaticConditionGateDenoiser


class TensorTests(unittest.TestCase):
    def data(self):
        return {"ids": torch.arange(6), "has_ap": torch.tensor([False]*6),
                "ap_mean": torch.tensor([.1,.2,.3,.4,.5,.6]),
                "ap_std": torch.tensor([.01,.02,.03,.04,.05,.06]),
                "ap_confidence": torch.ones(6)}

    def test_shuffle_preserves_sigma_multiset_and_observed_inputs(self):
        data = self.data()
        original = data["ap_mean"].clone()
        _, posterior = t.perturb(data, "posterior", .04, 11, 12)
        _, shuffled = t.perturb(data, "shuffled", .04, 11, 12)
        self.assertTrue(torch.equal(data["ap_mean"], original))
        self.assertAlmostEqual(posterior["sigma_mean"], shuffled["sigma_mean"], places=12)
        self.assertAlmostEqual(posterior["sigma_mse"], shuffled["sigma_mse"], places=12)

    def test_static_gate_is_constant_over_time_and_layer(self):
        model = StaticConditionGateDenoiser(max_length=10, hidden_dim=32, num_layers=2,
                                            num_heads=4, condition_hidden_dim=16)
        tokens = torch.randn(3, 8, 16)
        reliability = torch.ones(3, 8)
        time = torch.randn(3, 32)
        _, a = model._gated_condition_embedding(tokens, reliability, time, 0)
        _, b = model._gated_condition_embedding(tokens * 2, reliability, time * 3, 1)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.allclose(a, torch.full_like(a, .5)))


if __name__ == "__main__":
    unittest.main()
