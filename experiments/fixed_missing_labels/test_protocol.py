"""Standard-library safeguards. This suite does not import Torch or train models."""
import tempfile
import unittest
from pathlib import Path

from . import protocol as p


def row(seq="AAAAA", ap=.2, observed=1):
    return dict(peptide=seq, length=len(seq), ap_norm=ap, has_ap=observed,
                ap_raw=99, is_assembled=1, has_sa_label=1, unexpected_label=999,
                hydrophobic_moment_norm="", has_hydrophobic_moment=0,
                aromatic_ratio=0., hydrophobic_ratio=1., net_charge_recomputed_norm=.5,
                beta_propensity=.83, beta_amphiphilicity=0.)


class ProtocolTests(unittest.TestCase):
    def test_hidden_truth_and_alias_changes_do_not_change_trainer_row(self):
        a = row()
        b = dict(a, ap_norm=.9, ap_raw=1234, is_assembled=0, unexpected_label=-2)
        self.assertEqual(p.sanitize(a, {"AAAAA"}), p.sanitize(b, {"AAAAA"}))
        clean = p.sanitize(a, {"AAAAA"})
        self.assertEqual(clean["has_ap"], 0)
        self.assertEqual(clean["ap_norm"], "")
        self.assertEqual(set(clean), set(p.FIELDS))

    def test_naturally_missing_AP_cannot_retain_stale_value(self):
        self.assertEqual(p.sanitize(row(observed=0), set())["ap_norm"], "")

    def test_mask_is_order_independent_sequence_level_and_nested(self):
        rows = [row("AAAA"+a) for a in p.AA]
        small = p.missing_sequences(rows, .3, 17)
        large = p.missing_sequences(rows, .7, 17)
        self.assertEqual(len(small), 6)
        self.assertEqual(len(large), 14)
        self.assertLessEqual(small, large)
        self.assertEqual(large, p.missing_sequences(list(reversed(rows))+rows, .7, 17))

    def test_mask_never_selects_naturally_missing_label(self):
        rows = [row("AAAA"+a, observed=int(i<10)) for i, a in enumerate(p.AA)]
        chosen = p.missing_sequences(rows, .5, 17)
        self.assertEqual(len(chosen), 5)
        self.assertLessEqual(chosen, {r["peptide"] for r in rows if r["has_ap"]})

    def test_no_training_spec_enables_auxiliary_AP_or_SA(self):
        for smoke in (False, True):
            spec = p.study_spec(smoke)
            self.assertFalse(spec["generator_AP_auxiliary_loss"])
            self.assertFalse(spec["SA_supervision"])
            self.assertFalse(spec["generation_guidance"])
            self.assertFalse(spec["repair"])

    def test_smoke_cannot_equal_formal_spec(self):
        smoke, full = p.study_spec(True), p.study_spec(False)
        self.assertNotEqual(smoke, full)
        self.assertEqual(len(full["train_seeds"])*len(full["methods"]), 9)
        self.assertEqual(full["samples_per_target"]*24, 600)

    def test_changed_stage_input_rejects_resume(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            source = base/"input.txt"
            source.write_text("a")
            self.assertTrue(p.stage_begin(base/"stage", [source]))
            source.write_text("b")
            with self.assertRaises(ValueError):
                p.stage_begin(base/"stage", [source])

    def test_incomplete_stage_is_not_a_completed_result(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                p.verified_stage(root)

    def test_modified_output_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            source = base/"input.txt"
            source.write_text("a")
            directory = base/"stage"
            p.stage_begin(directory, [source])
            output = directory/"result.txt"
            output.write_text("ok")
            p.stage_finish(directory, [output])
            self.assertFalse(p.stage_begin(directory, [source]))
            output.write_text("changed")
            with self.assertRaises(ValueError):
                p.stage_begin(directory, [source])

    def test_bad_sequence_and_nonfinite_label_fail(self):
        with self.assertRaises(ValueError):
            p.sanitize(row("AX"), set())
        with self.assertRaises(ValueError):
            p.sanitize(row(ap=float("nan")), set())


if __name__ == "__main__":
    unittest.main()
