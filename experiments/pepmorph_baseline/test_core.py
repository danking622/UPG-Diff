"""Protocol tests; standard library only, uses temporary directories only."""
import copy
import tempfile
import unittest
from pathlib import Path
from . import core as c


def row():
    return dict(peptide="ACDEF", length="5", ap_norm="", has_ap="0",
                hydrophobic_moment_norm="", has_hydrophobic_moment="0",
                aromatic_ratio="0.2", hydrophobic_ratio="0.4", net_charge_recomputed_norm="0.375",
                beta_propensity="1.035", beta_amphiphilicity="4.5")


class ProtocolTests(unittest.TestCase):
    def test_hidden_attributes_are_absent_not_imputed(self):
        values, masks = c.condition(row())
        self.assertEqual(masks, [1, 0, 1, 1, 1, 1, 1, 0])
        self.assertEqual(values[1], 0)
        self.assertEqual(values[-1], 0)
        self.assertAlmostEqual(values[5], .5)
        self.assertAlmostEqual(values[6], .5)
        leaked = row()
        leaked["ap_norm"] = ".7"
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            c.condition(leaked)

    def test_reject_raw_sa_and_hidden_label_recovery(self):
        leaked = row()
        leaked["is_assembled"] = "1"
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            c.validate_rows([leaked])
        leaked = row()
        leaked.update(has_ap="1", ap_norm=".7")
        with self.assertRaisesRegex(ValueError, "Permanently hidden"):
            c.validate_rows([leaked], {"ACDEF"})

    def test_all_seeds_required_before_summary(self):
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            c.aggregate([], ["hard", c.METHOD], [42, 123, 2026], [48, 49, 50], 600)

    def test_sampling_repeats_do_not_inflate_training_repeats(self):
        records = []
        for seed, score in ((42, 1), (123, 2), (2026, 3)):
            for sampling, offset in ((48, -1), (49, 0), (50, 1)):
                records.append(dict(method=c.METHOD, train_seed=seed, sample_seed=sampling,
                                    generated_count=600, **{k: score+offset for k in c.gc.METRICS}))
        per_seed, result = c.aggregate(records, [c.METHOD], [42, 123, 2026], [48, 49, 50], 600)
        self.assertEqual(len(per_seed), 3)
        self.assertEqual(result[0]["n_training_seeds"], 3)
        self.assertEqual(result[0]["mean"], 2)
        self.assertEqual(result[0]["SD_between_training_seeds"], 1)

    def test_protocol_change_and_output_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"study"
            c.bind(root, {"batch_size": 32})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                c.bind(root, {"batch_size": 64})
            arm = root/"stage"
            c.p.stage_begin(arm, [root/"study.json"])
            c.p.dump(arm/"output.json", {"n": 1})
            c.p.stage_finish(arm, [arm/"output.json"])
            c.p.dump(arm/"output.json", {"n": 2})
            with self.assertRaisesRegex(ValueError, "Frozen file changed"):
                c.p.verified_stage(arm)


if __name__ == "__main__":
    unittest.main()
