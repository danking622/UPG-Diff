from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import core as c


def row(sequence, probability, novel=1, descriptor=1):
    return {
        "sequence": sequence,
        "external_sa_probability": probability,
        "external_sa_ge_0p8": int(probability >= 0.8),
        "external_sa_ge_0p9": int(probability >= 0.9),
        "external_sa_ge_0p95": int(probability >= 0.95),
        "strict_novel": novel,
        "sequence_condition_hit": descriptor,
    }


class ExternalSAMetricsTests(unittest.TestCase):
    def test_study_binding_allows_lock_file_created_by_study_lock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run.lock").write_bytes(b"0")
            c.bind_study(root, {"version": "test"})
            self.assertEqual(c.p.read_json(root / "study.json"), {"version": "test"})

    def test_unique_joint_count_is_not_row_count(self):
        rows = [
            row("AAAA", 0.91), row("AAAA", 0.91),
            row("CCCC", 0.96, descriptor=0),
            row("DDDD", 0.89), row("EEEE", 0.99, novel=0),
        ]
        metrics = c.pool_metrics(rows)
        self.assertEqual(metrics["strict_novel_external_sa_ge_0p9_unique_count"], 2)
        self.assertEqual(metrics["strict_novel_descriptor_external_sa_ge_0p9_unique_count"], 1)
        self.assertAlmostEqual(metrics["external_sa_ge_0p9_rate"], 4 / 5)

    def test_attach_scores_uses_frozen_sequence_mapping(self):
        source = [{"sequence": "AAAA", "strict_novel": "1", "sequence_condition_hit": "1"}]
        output = c.attach_scores(source, {"AAAA": 0.925})
        self.assertEqual(output[0]["external_sa_ge_0p9"], 1)
        self.assertEqual(output[0]["external_sa_ge_0p95"], 0)
        self.assertNotIn("external_sa_probability", source[0])

    def test_training_seed_is_aggregation_unit(self):
        rows = []
        for method in c.PRIMARY_METHODS:
            for train_seed in c.TRAIN_SEEDS:
                for sample_seed in c.SAMPLE_SEEDS:
                    item = {"method": method, "train_seed": train_seed, "sample_seed": sample_seed}
                    item.update({field: float(train_seed) for field in c.METRIC_FIELDS})
                    rows.append(item)
        per_seed = c.summarize_sampling_within_training(rows, c.PRIMARY_METHODS, c.TRAIN_SEEDS)
        aggregate = c.aggregate_training_seeds(per_seed, c.PRIMARY_METHODS)
        ours = next(row for row in aggregate if row["method"] == "ours_up")
        self.assertEqual(ours["n_training_seeds"], 3)
        self.assertAlmostEqual(ours["external_sa_probability_mean_mean"], (42 + 123 + 2026) / 3)


if __name__ == "__main__":
    unittest.main()
