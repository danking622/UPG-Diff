"""Small CPU tensor checks, no checkpoint load; run explicitly in project environment."""
import unittest
import torch

from . import engine as e
from .test_protocol import row
from . import protocol as p


class TensorTests(unittest.TestCase):
    def test_hidden_AP_target_is_zero_and_never_copied_into_condition(self):
        data = e.features([p.sanitize(row(), {"AAAAA"}), p.sanitize(row("CCCCC", ap=.8), set())])
        data.update(ap_mean=torch.tensor([.4, .3]), ap_confidence=torch.tensor([.6, .7]))
        self.assertEqual(float(data["ap"][0]), 0.)
        for method in p.METHODS:
            values, reliability, source = e.conditions(data, method)
            self.assertAlmostEqual(float(values[0, 1]), .4)
            self.assertAlmostEqual(float(values[1, 1]), .8)
            self.assertEqual(int(source[0, 1]), e.SOURCE_IMPUTED)
            self.assertEqual(int(source[1, 1]), e.SOURCE_OBSERVED)
            self.assertEqual(float(reliability[1, 1]), 1.)
            self.assertAlmostEqual(float(reliability[0, 1]), 1. if method == "hard" else .6)

    def test_paired_noise_is_independent_of_global_rng(self):
        data = e.features([p.sanitize(row(), set())])
        a = e.noise(data["ids"], data["attention"], torch.Generator().manual_seed(42))
        torch.rand(200)
        b = e.noise(data["ids"], data["attention"], torch.Generator().manual_seed(42))
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))
        self.assertGreater(int(a[2].sum()), 0)
        self.assertFalse((a[2] & ~data["attention"]).any())

    def test_padding_does_not_enter_token_loss(self):
        data = e.features([p.sanitize(row(), set())])
        data.update(ap_mean=torch.tensor([.2]), ap_confidence=torch.tensor([.7]))
        class Dummy(torch.nn.Module):
            def forward(self, input_ids, **kwargs):
                return {"token_logits": torch.zeros((*input_ids.shape, 20))}
        metrics, records = e.token_epoch(Dummy(), "hard", data, {"batch_size": 1}, torch.device("cpu"), 42, return_rows=True)
        self.assertAlmostEqual(metrics["masked_token_ce"], float(torch.log(torch.tensor(20.))), places=5)
        self.assertLessEqual(records[0]["masked_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
