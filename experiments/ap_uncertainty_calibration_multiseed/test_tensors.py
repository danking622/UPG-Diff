from __future__ import annotations

import unittest

import torch

from experiments.fixed_missing_labels import engine as e
from . import core as c


class FormalPosteriorInferenceTests(unittest.TestCase):
    def test_all_checkpoints_produce_finite_positive_scales(self):
        device = torch.device("cpu")
        for train_seed in c.TRAIN_SEEDS:
            pipeline = c.pipeline_root(train_seed)
            if not (pipeline / "prepared/test.csv").exists():
                self.skipTest("Requires prepared dataset and trained posterior checkpoints under results/")
            data = e.read_features(pipeline / "prepared/test.csv", limit=4, observed_only=True)
            backbone, posterior = e.load_posterior(pipeline, device)
            _, batch = next(e.batches(data, 4, device))
            with torch.inference_mode():
                output = e.posterior_output(backbone, posterior, batch)
            self.assertEqual(tuple(output["ap_mean"].shape), (4,))
            self.assertTrue(torch.isfinite(output["ap_mean"]).all())
            self.assertTrue(torch.isfinite(output["ap_std"]).all())
            self.assertTrue((output["ap_std"] > 0).all())
            del backbone, posterior

    def test_ap_label_is_invariant_to_input_ap_field(self):
        device = torch.device("cpu")
        pipeline = c.pipeline_root(42)
        if not (pipeline / "prepared/test.csv").exists():
            self.skipTest("Requires prepared dataset and trained posterior checkpoints under results/")
        data = e.read_features(pipeline / "prepared/test.csv", limit=4, observed_only=True)
        backbone, posterior = e.load_posterior(pipeline, device)
        _, batch = next(e.batches(data, 4, device))
        changed = {key: value.clone() for key, value in batch.items()}
        changed["values"][:, 1] = torch.tensor([0.0, 0.25, 0.75, 1.0])
        changed["masks"][:, 1] = 1.0
        with torch.inference_mode():
            original = e.posterior_output(backbone, posterior, batch)["ap_mean"]
            altered = e.posterior_output(backbone, posterior, changed)["ap_mean"]
        self.assertTrue(torch.equal(original, altered))


if __name__ == "__main__":
    unittest.main()

