"""Frozen protocol and tensor-free statistics for AP uncertainty calibration."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.fixed_missing_labels import protocol as p


NAME = "ap_uncertainty_calibration_multiseed_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / f"{NAME}_smoke"

TRAIN_SEEDS = (42, 123, 2026)
POSTERIOR_SEEDS = {42: 20260910, 123: 20260911, 2026: 20260912}
FIXED = p.ROOT / "results/fixed_missing_labels_v1"
MULTITRAIN = p.ROOT / "results/ours_up_multitrain_v1"
KEY_ABLATION = p.ROOT / "results/key_ablation_multitrain_v1/summary"
TEST = FIXED / "prepared/test.csv"
BIN_COUNT = 10
NORMAL_INTERVALS = {
    0.50: 0.6744897501960817,
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
}


def pipeline_root(train_seed: int) -> Path:
    if train_seed == 42:
        return FIXED
    if train_seed in (123, 2026):
        return MULTITRAIN / "pipelines" / f"train_{train_seed}"
    raise ValueError(f"Unknown train seed: {train_seed}")


def checkpoint(train_seed: int) -> Path:
    return pipeline_root(train_seed) / "posterior/best.pt"


def prediction_path(root: Path, train_seed: int) -> Path:
    return Path(root) / "predictions" / f"seed_{train_seed}" / "predictions.csv"


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Spearman rank correlation with average ranks and no SciPy dependency."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape or left.ndim != 1 or not len(left):
        raise ValueError("Rank-correlation inputs must be non-empty aligned vectors")
    left_rank = pd.Series(left).rank(method="average").to_numpy(dtype=float)
    right_rank = pd.Series(right).rank(method="average").to_numpy(dtype=float)
    left_centered = left_rank - left_rank.mean()
    right_centered = right_rank - right_rank.mean()
    denominator = math.sqrt(
        math.fsum(float(x * x) for x in left_centered)
        * math.fsum(float(x * x) for x in right_centered)
    )
    if denominator <= 0.0:
        return float("nan")
    numerator = math.fsum(float(x * y) for x, y in zip(left_centered, right_centered))
    return numerator / denominator


def _prediction_arrays(frame: pd.DataFrame):
    required = {"ap_target", "ap_mean_raw", "ap_mean_clipped", "ap_std", "ap_confidence"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")
    values = frame[list(required)].to_numpy(dtype=float)
    if frame.empty or not np.isfinite(values).all():
        raise ValueError("Prediction table is empty or contains non-finite values")
    target = frame["ap_target"].to_numpy(dtype=float)
    mean_raw = frame["ap_mean_raw"].to_numpy(dtype=float)
    mean_clipped = frame["ap_mean_clipped"].to_numpy(dtype=float)
    std = frame["ap_std"].to_numpy(dtype=float)
    confidence = frame["ap_confidence"].to_numpy(dtype=float)
    if np.any(std <= 0.0):
        raise ValueError("AP predictive scales must be strictly positive")
    if np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("AP targets must use the inherited normalized [0, 1] scale")
    if np.any((mean_clipped < 0.0) | (mean_clipped > 1.0)):
        raise ValueError("Clipped AP means must lie in [0, 1]")
    return target, mean_raw, mean_clipped, std, confidence


def summarize_predictions(
    frame: pd.DataFrame,
    train_seed: int,
    posterior_seed: int,
    bin_count: int = BIN_COUNT,
):
    """Return one-seed summary, deciles, interval coverage, and uncertainty quartiles."""
    if bin_count < 2:
        raise ValueError("bin_count must be at least 2")
    target, mean_raw, mean_clipped, std, confidence = _prediction_arrays(frame)
    error_raw = mean_raw - target
    error_clipped = mean_clipped - target
    absolute_raw = np.abs(error_raw)
    absolute_clipped = np.abs(error_clipped)
    gaussian_nll = 0.5 * (
        math.log(2.0 * math.pi) + 2.0 * np.log(std) + np.square(error_raw / std)
    )

    summary: dict[str, float | int] = {
        "train_seed": int(train_seed),
        "posterior_seed": int(posterior_seed),
        "samples": int(len(frame)),
        "ap_mae_raw": float(np.mean(absolute_raw)),
        "ap_rmse_raw": float(np.sqrt(np.mean(np.square(error_raw)))),
        "ap_mae_clipped": float(np.mean(absolute_clipped)),
        "ap_rmse_clipped": float(np.sqrt(np.mean(np.square(error_clipped)))),
        "gaussian_nll": float(np.mean(gaussian_nll)),
        "gaussian_nll_without_constant": float(np.mean(gaussian_nll) - 0.5 * math.log(2.0 * math.pi)),
        "mean_ap_std": float(np.mean(std)),
        "median_ap_std": float(np.median(std)),
        "std_error_spearman": rank_correlation(std, absolute_raw),
        "confidence_error_spearman": rank_correlation(confidence, absolute_raw),
        "out_of_range_mean_fraction": float(np.mean((mean_raw < 0.0) | (mean_raw > 1.0))),
    }

    coverage_rows = []
    absolute_gaps = []
    for nominal, z_value in NORMAL_INTERVALS.items():
        empirical = float(np.mean(absolute_raw <= z_value * std))
        gap = empirical - nominal
        coverage_rows.append({
            "train_seed": int(train_seed),
            "posterior_seed": int(posterior_seed),
            "samples": int(len(frame)),
            "nominal_coverage": float(nominal),
            "z_value": float(z_value),
            "empirical_coverage": empirical,
            "coverage_gap": gap,
            "absolute_coverage_gap": abs(gap),
            "mean_interval_width": float(np.mean(2.0 * z_value * std)),
        })
        absolute_gaps.append(abs(gap))
    summary["mean_absolute_coverage_error"] = float(np.mean(absolute_gaps))

    stable_order = np.argsort(std, kind="mergesort")
    bin_rows = []
    for uncertainty_bin, positions in enumerate(np.array_split(stable_order, bin_count), 1):
        if not len(positions):
            continue
        bin_rows.append({
            "train_seed": int(train_seed),
            "posterior_seed": int(posterior_seed),
            "uncertainty_bin": int(uncertainty_bin),
            "samples": int(len(positions)),
            "mean_ap_std": float(np.mean(std[positions])),
            "median_ap_std": float(np.median(std[positions])),
            "ap_mae_raw": float(np.mean(absolute_raw[positions])),
            "ap_rmse_raw": float(np.sqrt(np.mean(np.square(error_raw[positions])))),
            "ap_mae_clipped": float(np.mean(absolute_clipped[positions])),
        })

    quartile_n = max(1, len(stable_order) // 4)
    quartile_rows = []
    for label, positions in (
        ("low_uncertainty", stable_order[:quartile_n]),
        ("high_uncertainty", stable_order[-quartile_n:]),
    ):
        quartile_rows.append({
            "train_seed": int(train_seed),
            "posterior_seed": int(posterior_seed),
            "uncertainty_group": label,
            "samples": int(len(positions)),
            "mean_ap_std": float(np.mean(std[positions])),
            "min_ap_std": float(np.min(std[positions])),
            "max_ap_std": float(np.max(std[positions])),
            "ap_mae_raw": float(np.mean(absolute_raw[positions])),
            "ap_mae_clipped": float(np.mean(absolute_clipped[positions])),
        })

    low_mae = quartile_rows[0]["ap_mae_raw"]
    high_mae = quartile_rows[1]["ap_mae_raw"]
    summary["low_uncertainty_quartile_mae"] = float(low_mae)
    summary["high_uncertainty_quartile_mae"] = float(high_mae)
    summary["high_minus_low_uncertainty_mae"] = float(high_mae - low_mae)
    summary["high_to_low_uncertainty_mae_ratio"] = float(high_mae / low_mae)

    return (
        summary,
        pd.DataFrame(bin_rows),
        pd.DataFrame(coverage_rows),
        pd.DataFrame(quartile_rows),
    )


def aggregate_table(
    frame: pd.DataFrame,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    """Aggregate model-seed repetitions with mean and sample SD."""
    rows: list[dict[str, float | int | str]] = []
    if group_columns:
        grouper = group_columns[0] if len(group_columns) == 1 else group_columns
        grouped = frame.groupby(grouper, sort=True, dropna=False)
    else:
        grouped = [((), frame)]
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, float | int | str] = {
            column: value for column, value in zip(group_columns, keys)
        }
        row["n_training_seeds"] = int(group["train_seed"].nunique())
        for column in value_columns:
            values = group[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite values in aggregate column {column}")
            row[f"{column}_mean"] = float(np.mean(values))
            row[f"{column}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    excluded = {"train_seed", "posterior_seed", "samples"}
    rows = []
    for metric in [column for column in per_seed.columns if column not in excluded]:
        values = per_seed[metric].to_numpy(dtype=float)
        rows.append({
            "metric": metric,
            "n_training_seeds": int(per_seed["train_seed"].nunique()),
            "mean": float(np.mean(values)),
            "sd_between_training_seeds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    """Verify frozen parents and return content bindings plus an audit record."""
    parent = p.read_json(MULTITRAIN / "study.json")
    if parent.get("smoke") or tuple(parent.get("train_seeds", ())) != TRAIN_SEEDS:
        raise ValueError("Unexpected formal multi-training-seed parent study")
    if {int(k): int(v) for k, v in parent["posterior_seeds"].items()} != POSTERIOR_SEEDS:
        raise ValueError("Posterior-seed mapping changed")
    if float(parent["missing_rate"]) != 0.5 or int(parent["mask_seed"]) != 20260909:
        raise ValueError("Frozen missing-AP protocol changed")

    required: list[Path] = [MULTITRAIN / "study.json"]
    test_hashes = {}
    observed_counts = {}
    row_counts = {}
    for train_seed in TRAIN_SEEDS:
        pipeline = pipeline_root(train_seed)
        required += [pipeline / "study.json"]
        required += _manifest_files(pipeline / "prepared")
        required += _manifest_files(pipeline / "posterior")
        test_path = pipeline / "prepared/test.csv"
        rows = p.read_csv(test_path)
        test_hashes[train_seed] = p.digest(test_path)
        row_counts[train_seed] = len(rows)
        observed_counts[train_seed] = sum(int(float(row["has_ap"])) for row in rows)
    if len(set(test_hashes.values())) != 1:
        raise ValueError("The three posterior pipelines do not share an identical held-out test set")
    if len(set(row_counts.values())) != 1 or len(set(observed_counts.values())) != 1:
        raise ValueError("Test row or observed-AP counts differ across pipelines")
    if row_counts[42] != 16109 or observed_counts[42] != 12090:
        raise ValueError("Frozen held-out test cohort changed")

    train_sequences = {row["peptide"] for row in p.read_csv(FIXED / "prepared/train.csv")}
    test_sequences = {row["peptide"] for row in p.read_csv(TEST)}
    if train_sequences & test_sequences:
        raise ValueError("Exact sequence overlap detected between train and held-out test")

    required += _manifest_files(KEY_ABLATION)
    identity_table = KEY_ABLATION / "metrics_per_training_seed.csv"
    identity = pd.read_csv(identity_table)
    expected_identity = {
        (method, seed) for method in ("ours_up", "shuffled_dynamic") for seed in TRAIN_SEEDS
    }
    actual_identity = set(
        zip(identity["method"].astype(str), identity["train_seed"].astype(int))
    )
    if not expected_identity.issubset(actual_identity):
        raise ValueError("Correct-versus-shuffled uncertainty results are incomplete")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [
        p.ROOT / "scripts/run_ap_uncertainty_calibration_multiseed.cmd"
    ]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = [
        p.ROOT / "experiments/fixed_missing_labels/engine.py",
        p.ROOT / "experiments/fixed_missing_labels/protocol.py",
        p.ROOT / "src/models/discrete_diffusion.py",
        p.ROOT / "src/models/condition_posterior.py",
        p.ROOT / "src/data/peptide_dataset.py",
    ]
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    audit = {
        "test_rows": row_counts[42],
        "observed_test_AP": observed_counts[42],
        "test_sha256": test_hashes[42],
        "test_sets_byte_identical_across_three_pipelines": True,
        "exact_train_test_sequence_overlap": 0,
        "AP_hidden_from_posterior_input": True,
        "SA_hidden_from_posterior_input": True,
        "posterior_checkpoints": {
            str(seed): str(checkpoint(seed).resolve()) for seed in TRAIN_SEEDS
        },
    }
    return bindings, code_hashes, audit


def make_spec(bindings: dict, code_hashes: dict, audit: dict, smoke: bool) -> dict:
    return {
        "version": NAME,
        "smoke": bool(smoke),
        "train_seeds": list(TRAIN_SEEDS),
        "posterior_seeds": {str(k): v for k, v in POSTERIOR_SEEDS.items()},
        "split": "held-out test",
        "test_rows": audit["test_rows"],
        "observed_test_AP": audit["observed_test_AP"],
        "smoke_rows": 128 if smoke else None,
        "batch_size": 128 if smoke else 512,
        "uncertainty_bins": BIN_COUNT,
        "nominal_coverages": list(NORMAL_INTERVALS),
        "calibration_mean": "raw posterior mean",
        "deployment_metric": "mean clipped to [0,1] reported separately",
        "quartile_definition": "lowest/highest 25% ranked by ap_std within each model seed",
        "replicate_unit": "independently trained AP posterior checkpoint",
        "aggregation": "mean and sample SD across three posterior checkpoints",
        "test_time_calibration_or_scaling": False,
        "generator_retraining": False,
        "downstream_identity_evidence": "existing paired correct-vs-shuffled uncertainty ablation",
        "protocol_audit": audit,
        "frozen_inputs": bindings,
        "code_hashes": code_hashes,
    }


def bind_study(directory: Path, spec: dict) -> None:
    directory = Path(directory)
    study = directory / "study.json"
    if study.exists():
        if p.read_json(study) != spec:
            raise ValueError(f"Study changed: {directory}")
    else:
        if directory.exists() and any(path.name != "run.lock" for path in directory.iterdir()):
            raise ValueError(f"Unbound nonempty study directory: {directory}")
        p.dump(study, spec)
