"""User-run CPU checks: upstream parity, causal decoder, masking, and resumability."""
import torch
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from . import core as c, engine as e
from .test_core import row


def small_model():
    return dict(vocab_size=33, latent_dim=4, cond_dim=8, cond_summary_dim=8,
                max_seq_length=12, encoder_hidden_dim=16, decoder_hidden_dim=16,
                num_encoder_layers=1, num_decoder_layers=1, nhead=2, dropout=0.)


def minimal_spec():
    return dict(label_smoothing=.1, lambda_mask=1., lambda_cont=.5, kl_weight=.05,
                augmentation_per_epoch=8, augmentation_length_range=[3, 10], mask_keep_probability=.5,
                batch_size=2, validation_seed=55, validation_mc_draws=2)


class TensorTests(unittest.TestCase):
    def test_feature_adapter_matches_frozen_eight_attribute_interface(self):
        missing = row()
        observed = row()
        observed.update(has_ap="1", ap_norm=".65", has_hydrophobic_moment="1",
                        hydrophobic_moment_norm=".3")
        adapted = e.pack([missing, observed])
        frozen = e.old.features([missing, observed])
        torch.testing.assert_close(adapted["values"], frozen["values"], rtol=0, atol=0)
        torch.testing.assert_close(adapted["masks"], frozen["masks"], rtol=0, atol=0)

    def test_core_logits_match_pinned_official_model(self):
        # Only replace official import-time ESM loading with the identical pad ID.
        fake = types.ModuleType("esm")
        fake.pretrained = types.SimpleNamespace(esm2_t12_35M_UR50D=lambda: (None, types.SimpleNamespace(padding_idx=c.PAD)))
        file = c.HERE/"upstream/src/modeling/masked_cvae/models/cvae_simple_enc.py"
        loader = importlib.util.spec_from_file_location("_pepmorph_official_parity", file)
        module = importlib.util.module_from_spec(loader)
        with patch.dict(sys.modules, {"esm": fake}):
            loader.loader.exec_module(module)
        official = module.CVAESimpleEnc(**small_model()).eval()
        adapted = e.CVAESimpleEnc(**small_model()).eval()
        shared = {k: v for k, v in official.state_dict().items() if not k.startswith("cond_head_cont.")}
        missing = adapted.load_state_dict(shared, strict=False)
        self.assertEqual(set(missing.missing_keys), {"cond_head_cont.weight", "cond_head_cont.bias"})
        self.assertEqual(missing.unexpected_keys, [])
        data = e.pack([row(), row()])
        torch.manual_seed(22)
        with torch.no_grad():
            left = official(data["tokens"], data["values"], data["masks"])
        torch.manual_seed(22)
        with torch.no_grad():
            right = adapted(data["tokens"], data["values"], data["masks"])
        for index in (0, 1, 2, 3, 4, 5, 7):
            torch.testing.assert_close(left[index], right[index], rtol=0, atol=0)

    def test_shifted_targets_and_decoder_causality(self):
        data = e.pack([row(), row()])
        self.assertEqual(data["tokens"][0, 0], c.BOS)
        self.assertEqual(data["target"][0, 0], c.TOKENS.index("A"))
        self.assertEqual(data["target"][0, 5], c.EOS)
        self.assertTrue(data["target"][0, 6:].eq(c.PAD).all())
        model = e.CVAESimpleEnc(**small_model()).eval()
        prefix = data["tokens"][:, :6].clone()
        changed = prefix.clone()
        changed[:, 4:] = c.TOKENS.index("W")
        z, summary = torch.randn(2, 4), torch.randn(2, 8)
        with torch.no_grad():
            first = model.decode(z, prefix, summary)
            second = model.decode(z, changed, summary)
        torch.testing.assert_close(first[:, :4], second[:, :4], rtol=0, atol=0)

    def test_mask_cannot_resurrect_unavailable_labels(self):
        values = torch.randn(100, 8)
        available = torch.zeros(100, 8)
        available[:, 0] = 1
        v, masks = e.mask_conditions(values, available, torch.Generator().manual_seed(1), probability=0.)
        torch.testing.assert_close(masks, available)
        self.assertTrue(v[:, 1:].eq(0).all())

    def test_hidden_value_has_no_summary_or_loss_effect(self):
        data = e.pack([row(), row()])
        model = e.CVAESimpleEnc(**small_model()).eval()
        changed = data["values"].clone()
        changed[:, 1] = 500.
        with torch.no_grad():
            torch.testing.assert_close(model.compute_summary(data["values"], data["masks"]),
                                       model.compute_summary(changed, data["masks"]), rtol=0, atol=0)
        output = model(data["tokens"], data["values"], data["masks"])
        loss1, _ = e.loss_parts(output, data["target"], data["values"], data["masks"], minimal_spec(), .05)
        loss2, _ = e.loss_parts(output, data["target"], changed, data["masks"], minimal_spec(), .05)
        torch.testing.assert_close(loss1, loss2, rtol=0, atol=0)

    def test_augmentation_is_consumed_and_deterministic(self):
        real = e.pack([row(), row()])
        first, order1, audit = e.augmented_epoch(real, minimal_spec(), 42, 1, {"AAA", "VVV"})
        second, order2, _ = e.augmented_epoch(real, minimal_spec(), 42, 1, {"AAA", "VVV"})
        self.assertEqual(len(first["tokens"]), 10)
        self.assertEqual(audit["random_examples"], 8)
        self.assertEqual(set(order1.tolist()), set(range(10)))
        self.assertTrue(first["masks"][2:, 1:].eq(0).all())
        torch.testing.assert_close(order1, order2)
        for key in first:
            torch.testing.assert_close(first[key], second[key])

    def test_validation_preserves_rng_and_repeats(self):
        data = e.pack([row(), row()])
        model = e.CVAESimpleEnc(**small_model())
        before = torch.get_rng_state().clone()
        first = e.validate(model, data, minimal_spec(), torch.device("cpu"))
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        second = e.validate(model, data, minimal_spec(), torch.device("cpu"))
        self.assertEqual(first, second)

    def test_resume_commit_keeps_previous_slot_and_restores_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.manual_seed(56)
            state = dict(epoch=1, rng=e.old.rng_state())
            e.commit_resume(root, state)
            expected = torch.randn(4)
            # Simulate interrupted write to the inactive slot; active pointer stays valid.
            (root/"resume_b.pt").write_bytes(b"incomplete")
            restored = e.read_resume(root)
            e.old.restore_rng(restored["rng"])
            torch.testing.assert_close(torch.randn(4), expected, rtol=0, atol=0)
            e.commit_resume(root, dict(epoch=2, rng=e.old.rng_state()))
            self.assertEqual(e.read_resume(root)["epoch"], 2)

    def test_sampler_uses_prior_without_reference_encoder(self):
        model = e.CVAESimpleEnc(**small_model()).eval()
        with patch.object(model, "encode", side_effect=AssertionError("Reference-sequence encoder called during generation")):
            sequences = e.sample(model, row(), 3, 1., torch.device("cpu"))
        self.assertEqual(len(sequences), 3)
        self.assertTrue(all(len(s)==5 and not set(s)-set(c.p.AA) for s in sequences))


if __name__ == "__main__":
    unittest.main()
