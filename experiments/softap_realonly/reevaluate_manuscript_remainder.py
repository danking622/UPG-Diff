"""Rescore the 90 frozen pools missing from the manuscript's RealOnly audit.

Read-only inputs: candidate pools, both SoftAP checkpoints, and the completed
99-pool RealOnly evaluation. Writes only to a new evaluation directory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from experiments.fixed_missing_labels import evaluation as candidate_eval
from experiments.softap_realonly import run as base
from src.models.soft_ap_guide import load_soft_ap_guide


DEST = base.OUT / "evaluation_manuscript_remainder"
EXISTING = base.OUT / "evaluation_all"
BEST = base.OUT / "checkpoints" / "soft_ap_realonly_best.pt"
COMPLETE = base.OUT / "train_completed.json"

# These labels are unique in the merged summary and map to manuscript rows.
ARM_SPECS = {
    "mean_static": ("upg_mechanism_2x2_v1", None, "mean_static"),
    "no_source": ("upg_structural_ablation_v1", None, "no_source"),
    "no_dynamic_gate": ("upg_structural_ablation_v1", None, "no_dynamic_gate"),
    "no_source_no_dynamic_gate": ("upg_structural_ablation_v1", None, "no_source_no_dynamic_gate"),
    **{
        f"{method}_rate{rate}":
            ("ours_up_missing_rate_full_multitrain_v1", f"rate_{rate}", method)
        for rate in (10, 30, 70) for method in ("hard", "ours_up")
    },
}

PAPER_ROWS = {
    "4.3 Table 1": (
        ("Hard completion", "hard"), ("Reliability concat", "concat"),
        ("PepMorph adapted", "pepmorph_adapted"), ("UPG-Diff", "ours_up"),
    ),
    "4.4 Table 2": (
        ("Mean + Static", "mean_static"), ("Mean + Dynamic", "mean_gate"),
        ("UP + Static", "posterior_static"), ("UPG-Diff", "ours_up"),
    ),
    "4.5 Table 3": (
        ("UPG-Diff", "ours_up"), ("w/o Source", "no_source"),
        ("w/o Dynamic Gate", "no_dynamic_gate"),
        ("w/o Both", "no_source_no_dynamic_gate"),
    ),
    "4.6 Figure 3": tuple(
        (f"{method} / {rate}% missing",
         method if rate == 50 else f"{method}_rate{rate}")
        for rate in (10, 30, 50, 70) for method in ("hard", "ours_up")
    ),
    "4.7 Figure 4 d/e": (
        ("Shuffle-sigma + Dynamic", "shuffled_dynamic"),
        ("UPG-Diff", "ours_up"),
    ),
}


def pool_path(arm: str, train_seed: int, sample_seed: int) -> Path:
    study, rate_directory, method = ARM_SPECS[arm]
    folder = base.ROOT / "results" / study / "generation"
    if rate_directory is not None:
        folder /= rate_directory
    return folder / f"{method}_{train_seed}_{sample_seed}" / "candidates.csv"


def _verify_rate_50_duplicate() -> None:
    """The main 50% row must represent the same pools as the rate sweep."""
    keys = ("target_id", "sequence", "target_AP", "predicted_AP",
            "sequence_condition_hit", "strict_novel")
    folder = base.ROOT / "results" / "ours_up_missing_rate_full_multitrain_v1"
    for method in ("hard", "ours_up"):
        for train_seed in base.TRAIN_SEEDS:
            for sample_seed in base.SAMPLE_SEEDS:
                main = base.read_csv(base.candidate_path(method, train_seed, sample_seed))
                rate = base.read_csv(folder / "generation" / "rate_50" /
                                     f"{method}_{train_seed}_{sample_seed}" / "candidates.csv")
                if len(main) != len(rate) or any(
                    tuple(a[k] for k in keys) != tuple(b[k] for k in keys)
                    for a, b in zip(main, rate)
                ):
                    raise ValueError(f"Main and rate-50 pools differ: {method} {train_seed}/{sample_seed}")


def preflight() -> tuple[list[tuple], dict[str, str], dict[str, str]]:
    base.check()  # Verifies the frozen 99-pool study and old SoftAP hash.
    for path in (BEST, COMPLETE, EXISTING / "audit.json", EXISTING / "metrics_summary.csv"):
        if not path.is_file():
            raise FileNotFoundError(f"Required completed RealOnly input is missing: {path}")
    record = json.loads(COMPLETE.read_text(encoding="utf-8"))
    existing_audit = json.loads((EXISTING / "audit.json").read_text(encoding="utf-8"))
    original_hash = base.digest(base.OLD)
    realonly_hash = base.digest(BEST)
    if record["best_sha256"] != realonly_hash or record["study_sha256"] != base.digest(base.OUT / "study.json"):
        raise ValueError("Completed RealOnly checkpoint or study binding changed")
    if existing_audit["scope"] != "all" or existing_audit["pool_count"] != 99:
        raise ValueError("Expected completed 99-pool evaluation_all")
    if (existing_audit["original_softap_sha256_after"] != original_hash or
            existing_audit["realonly_softap_sha256"] != realonly_hash):
        raise ValueError("A SoftAP checkpoint differs from the completed evaluation")
    with base.TARGETS.open(encoding="utf-8") as handle:
        targets = {t["target_id"]: float(t["reference"]["ap_norm"])
                   for t in json.load(handle)}

    _verify_rate_50_duplicate()
    pools, input_hashes = [], {}
    for arm in ARM_SPECS:
        for train_seed in base.TRAIN_SEEDS:
            for sample_seed in base.SAMPLE_SEEDS:
                path = pool_path(arm, train_seed, sample_seed)
                rows = base.read_csv(path)
                base.validate_pool(path, rows, targets)
                recorded = [float(row["predicted_AP"]) for row in rows]
                old = base.metrics(rows, recorded, 0.10)
                saved_path = path.parent / "metrics.json"
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
                for current, historical in (
                    ("AP_proxy_MAE", "AP_proxy_MAE"),
                    ("Condition_hit_rate", "sequence_condition_hit_rate"),
                    ("SN_D_count", "strict_novel_sequence_condition_count"),
                    ("SN_D_plus_AP_count", "strict_novel_joint_condition_AP_count"),
                ):
                    if not math.isclose(float(old[current]), float(saved[historical]), abs_tol=1e-5):
                        raise ValueError(f"Historical metric cannot be reproduced: {path} {current}")
                pools.append((arm, train_seed, sample_seed, path, rows))
                for item in (path, saved_path):
                    input_hashes[str(item.relative_to(base.ROOT))] = base.digest(item)
    if len(pools) != 90:
        raise ValueError(f"Expected exactly 90 missing pools, got {len(pools)}")
    protected = {
        "original_softap": original_hash,
        "realonly_softap": realonly_hash,
        "existing_evaluation_summary": base.digest(EXISTING / "metrics_summary.csv"),
    }
    return pools, input_hashes, protected


def paper_lookup(merged_summary: list[dict]) -> list[dict]:
    index = {(row["arm"], row["evaluator"], row["metric"]): row
             for row in merged_summary}
    expected = 21 * 2 * len(base.METRICS)
    if len(index) != expected:
        raise ValueError(f"Expected {expected} unique merged metric rows, got {len(index)}")
    output = []
    for section, rows in PAPER_ROWS.items():
        for display_name, arm in rows:
            for metric in ("AP_proxy_MAE", "SN_D_plus_AP_count"):
                old = index[(arm, "original", metric)]
                new = index[(arm, "realonly", metric)]
                output.append({
                    "manuscript_location": section, "row_or_curve": display_name,
                    "arm": arm, "metric": metric,
                    "original_mean": old["mean"],
                    "original_SD_between_training_seeds": old["SD_between_training_seeds"],
                    "realonly_mean": new["mean"],
                    "realonly_SD_between_training_seeds": new["SD_between_training_seeds"],
                })
    return output


def evaluate(device: torch.device) -> None:
    pools, input_hashes, protected = preflight()
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {DEST}")
    old_model, _ = load_soft_ap_guide(str(base.OLD), device)
    new_model, _ = load_soft_ap_guide(str(BEST), device)
    sequences = sorted({row["sequence"] for _, _, _, _, rows in pools for row in rows})
    print(f"Scoring {len(sequences):,} unique sequences from 90 frozen pools", flush=True)
    with torch.no_grad():
        old_scores = dict(zip(sequences, candidate_eval.ap_scores(old_model, sequences, device)))
        new_scores = dict(zip(sequences, candidate_eval.ap_scores(new_model, sequences, device)))
    if len(old_scores) != len(sequences) or len(new_scores) != len(sequences):
        raise ValueError("Scoring lost sequences")

    by_pool, rescored, sensitivity = [], [], []
    max_old_drift = 0.0
    for arm, train_seed, sample_seed, path, rows in pools:
        recorded = [float(row["predicted_AP"]) for row in rows]
        for row, old_prediction in zip(rows, recorded):
            sequence = row["sequence"]
            target = float(row["target_AP"])
            drift = abs(old_prediction - old_scores[sequence])
            max_old_drift = max(max_old_drift, drift)
            if drift > 1e-4:
                raise ValueError(f"Frozen original SoftAP differs from candidate score: {path} {drift}")
            new_error = abs(new_scores[sequence] - target)
            rescored.append({
                "arm": arm, "train_seed": train_seed, "sample_seed": sample_seed,
                "target_id": row["target_id"], "sequence": sequence, "target_AP": target,
                "original_predicted_AP": old_prediction,
                "realonly_predicted_AP": new_scores[sequence],
                "original_AP_error": abs(old_prediction - target),
                "realonly_AP_error": new_error,
                "original_AP_hit_0p10": int(abs(old_prediction - target) <= 0.10 + 1e-12),
                "realonly_AP_hit_0p10": int(new_error <= 0.10 + 1e-12),
                "sequence_condition_hit": row["sequence_condition_hit"],
                "strict_novel": row["strict_novel"],
            })
        for evaluator, scores in (("original", recorded), ("realonly", new_scores)):
            primary = base.metrics(rows, scores, 0.10)
            by_pool.append({
                "arm": arm, "cohort": "manuscript_remainder", "evaluator": evaluator,
                "train_seed": train_seed, "sample_seed": sample_seed,
                "source_candidates": str(path.relative_to(base.ROOT)), **primary,
            })
            for tolerance in base.TOLERANCES:
                subset = base.metrics(rows, scores, tolerance)
                sensitivity.append({
                    "arm": arm, "evaluator": evaluator,
                    "train_seed": train_seed, "sample_seed": sample_seed,
                    "AP_tolerance": tolerance,
                    "AP_hit_rate": subset["AP_hit_rate"],
                    "Joint_hit_rate": subset["Joint_hit_rate"],
                    "SN_D_plus_AP_count": subset["SN_D_plus_AP_count"],
                })
        if by_pool[-2]["Condition_hit_rate"] != by_pool[-1]["Condition_hit_rate"]:
            raise ValueError(f"Sequence-only condition score changed: {path}")
        if by_pool[-2]["SN_D_count"] != by_pool[-1]["SN_D_count"]:
            raise ValueError(f"Sequence-only strict novelty score changed: {path}")
        print(f"Validated {arm} {train_seed}/{sample_seed}", flush=True)

    by_seed, overall, paired = base.summarize(by_pool)
    existing_summary = base.read_csv(EXISTING / "metrics_summary.csv")
    merged_summary = existing_summary + overall
    lookup = paper_lookup(merged_summary)
    if (base.digest(base.OLD) != protected["original_softap"] or
            base.digest(BEST) != protected["realonly_softap"] or
            base.digest(EXISTING / "metrics_summary.csv") != protected["existing_evaluation_summary"]):
        raise ValueError("Protected evaluator or prior results changed during this run")
    for relative, expected_hash in input_hashes.items():
        if base.digest(base.ROOT / relative) != expected_hash:
            raise ValueError(f"Frozen candidate input changed during this run: {relative}")

    DEST.mkdir(parents=True)
    base.write_csv(DEST / "candidate_rescored.csv", rescored)
    base.write_csv(DEST / "metrics_by_pool.csv", by_pool)
    base.write_csv(DEST / "metrics_per_training_seed.csv", by_seed)
    base.write_csv(DEST / "metrics_summary.csv", overall)
    base.write_csv(DEST / "paired_change_by_training_seed.csv", paired)
    base.write_csv(DEST / "AP_tolerance_by_pool.csv", sensitivity)
    base.write_csv(DEST / "metrics_summary_all_manuscript.csv", merged_summary)
    base.write_csv(DEST / "manuscript_replacements.csv", lookup)
    base.write_json(DEST / "audit.json", {
        "remainder_pool_count": len(pools),
        "prior_pool_count": 99,
        "total_distinct_study_pools": 189,
        "candidate_rows_rescored": len(rescored),
        "original_score_max_absolute_drift": max_old_drift,
        "protected_input_sha256": protected,
        "candidate_and_metric_input_sha256": input_hashes,
        "scope": "Existing candidate pools only; no generator training or resampling",
        "interpretation": "Evaluator sensitivity; RealOnly remains a proxy for measured AP.",
    })
    print(f"Done. Manuscript lookup: {DEST / 'manuscript_replacements.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "evaluate"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.action == "check":
        pools, _, _ = preflight()
        print(f"CHECK PASS: {len(pools)} existing pools (54,000 rows); no files written.")
        return
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    evaluate(device)


if __name__ == "__main__":
    main()
