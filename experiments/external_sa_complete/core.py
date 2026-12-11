"""Candidate inventories, contracts and statistics for unified SA evaluation."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.external_sa_evaluation import core as old
from experiments.uncertainty_gate_factorial import core as factor
from experiments.ap_uncertainty_pilot import core as pilot


NAME = "external_sa_complete_v1"
ROOT = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
MEAN_STUDY = p.ROOT / "results/mean_gate_vs_ours_multitrain_v1"
MULTI = p.ROOT / "results/ours_up_multitrain_v1"
OLD_EXTERNAL = p.ROOT / "results/external_sa_evaluation_v1"
FACTOR = factor.FULL
PILOT = pilot.FULL
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
FACTOR_SAMPLE_SEEDS = (48, 49, 50)
MAIN_METHODS = ("hard", "concat", "mean_gate", "ours_up")
MAIN_DISPLAY = {
    "hard": "Hard imputation", "concat": "Reliability concat",
    "mean_gate": "Mean-gate", "ours_up": "Ours-UP",
}
FACTOR_METHODS = factor.METHODS
FACTOR_DISPLAY = factor.DISPLAY


def main_source(method: str, train_seed: int, sample_seed: int) -> Path:
    parent = MEAN_STUDY if method == "mean_gate" else MULTI
    return parent / f"generation/{method}_{train_seed}_{sample_seed}"


def factor_source(method: str, sample_seed: int) -> Path:
    parent = PILOT if method in factor.REFERENCE_METHODS else FACTOR
    return parent / f"generation/{method}_42_{sample_seed}"


def pool_specs() -> list[dict]:
    rows = []
    for method in MAIN_METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                rows.append({"cohort": "heldout_test_main", "method": method,
                             "display_name": MAIN_DISPLAY[method], "train_seed": train_seed,
                             "sample_seed": sample_seed,
                             "key": f"main__{method}_{train_seed}_{sample_seed}",
                             "source": main_source(method, train_seed, sample_seed)})
    for method in FACTOR_METHODS:
        for sample_seed in FACTOR_SAMPLE_SEEDS:
            rows.append({"cohort": "validation_factorial", "method": method,
                         "display_name": FACTOR_DISPLAY[method], "train_seed": 42,
                         "sample_seed": sample_seed,
                         "key": f"factor__{method}_42_{sample_seed}",
                         "source": factor_source(method, sample_seed)})
    return rows


def required_files() -> list[Path]:
    files = [MEAN_STUDY / "completed.json", MULTI / "completed.json",
             FACTOR / "completed.json", PILOT / "completed.json",
             OLD_EXTERNAL / "completed.json", OLD_EXTERNAL / "scores/sequence_scores.csv",
             old.PREDICTOR_MODEL, old.PREDICTOR_IMPL, old.SCORER_IMPL, *old.PREDICTOR_FEATURES]
    for spec in pool_specs():
        files.extend((spec["source"] / "completed.json", spec["source"] / "candidates.csv"))
    return files


def validate_pool(rows: list[dict], spec: dict) -> None:
    if len(rows) != 600:
        raise ValueError(f"{spec['key']}: expected 600 rows, found {len(rows)}")
    required = {"method", "train_seed", "sample_seed", "target_id", "sequence",
                "strict_novel", "sequence_condition_hit"}
    if not rows or required - set(rows[0]):
        raise ValueError(f"{spec['key']}: missing required candidate fields")
    for row in rows:
        if (row["method"] != spec["method"] or int(row["train_seed"]) != spec["train_seed"]
                or int(row["sample_seed"]) != spec["sample_seed"]):
            raise ValueError(f"{spec['key']}: pool identity mismatch")
        sequence = row["sequence"].strip().upper()
        if not sequence or set(sequence) - old.AA:
            raise ValueError(f"{spec['key']}: invalid peptide")
    quotas = Counter(r["target_id"] for r in rows)
    if len(quotas) != 24 or set(quotas.values()) != {25}:
        raise ValueError(f"{spec['key']}: expected 24 targets x 25 candidates")


def validate_inputs() -> tuple[list[dict], list[str], dict]:
    missing = [str(path) for path in required_files() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs:\n" + "\n".join(missing))
    specs = pool_specs()
    sequences = set()
    seen = set()
    for spec in specs:
        key = (spec["cohort"], spec["method"], spec["train_seed"], spec["sample_seed"])
        if key in seen:
            raise ValueError("Duplicate pool definition")
        seen.add(key)
        rows = p.read_csv(spec["source"] / "candidates.csv")
        validate_pool(rows, spec)
        sequences.update(r["sequence"].strip().upper() for r in rows)
    bindings = p.fingerprints(required_files())
    return specs, sorted(sequences), bindings


def make_spec(smoke: bool, bindings: dict, code_hashes: dict) -> dict:
    return {
        "version": NAME, "smoke": smoke,
        "predictor_name": "AP_SP_structure",
        "predictor_role": "separately trained frozen auxiliary SA evaluator",
        "predictor_output": "self-assembly probability",
        "data_independence_claimed": False,
        "used_for_training_selection_sampling_repair_or_filtering": False,
        "main_methods": list(MAIN_METHODS), "main_train_seeds": list(TRAIN_SEEDS),
        "main_sample_seeds": list(SAMPLE_SEEDS),
        "factorial_methods": list(FACTOR_METHODS),
        "factorial_train_seed": 42, "factorial_sample_seeds": list(FACTOR_SAMPLE_SEEDS),
        "candidate_budget_per_pool": 600, "targets_per_pool": 24,
        "primary_threshold": old.PRIMARY_THRESHOLD,
        "threshold_sensitivity": list(old.THRESHOLDS),
        "statistics": "sampling seeds averaged within training seed; main table mean/SD across training seeds",
        "frozen_inputs": bindings, "code_hashes": code_hashes,
    }


def bind_study(root: Path, spec: dict) -> None:
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError(f"Study changed: {root}")
    else:
        if root.exists() and any(x.name != "run.lock" for x in root.iterdir()):
            raise ValueError(f"Unbound nonempty directory: {root}")
        p.dump(path, spec)


def summarize_within_training(rows: list[dict], methods) -> list[dict]:
    output = []
    for method in methods:
        for train_seed in TRAIN_SEEDS:
            group = [r for r in rows if r["method"] == method and int(r["train_seed"]) == train_seed]
            if len(group) != 3:
                raise ValueError(f"Expected three sampling pools: {method}/{train_seed}")
            output.append({"method": method, "train_seed": train_seed, "n_sampling_seeds": 3,
                           **{f: statistics.mean(float(r[f]) for r in group)
                              for f in old.METRIC_FIELDS}})
    return output


def aggregate_training(per_seed: list[dict]) -> list[dict]:
    output = []
    for method in MAIN_METHODS:
        group = [r for r in per_seed if r["method"] == method]
        item = {"method": method, "display_name": MAIN_DISPLAY[method],
                "n_training_seeds": 3, "n_sampling_seeds_per_training_seed": 3}
        for field in old.METRIC_FIELDS:
            values = [float(r[field]) for r in group]
            item[field + "_mean"] = statistics.mean(values)
            item[field + "_SD_training"] = statistics.stdev(values)
        output.append(item)
    return output


def aggregate_factorial(rows: list[dict]) -> list[dict]:
    output = []
    for method in FACTOR_METHODS:
        group = [r for r in rows if r["method"] == method]
        if len(group) != 3:
            raise ValueError(f"Expected three A-F sampling pools: {method}")
        item = {"method": method, "display_name": FACTOR_DISPLAY[method],
                "train_seed": 42, "n_sampling_seeds": 3}
        for field in old.METRIC_FIELDS:
            values = [float(r[field]) for r in group]
            item[field + "_mean"] = statistics.mean(values)
            item[field + "_SD_sampling"] = statistics.stdev(values)
        output.append(item)
    return output


def paired_ours_mean(per_seed: list[dict]) -> list[dict]:
    output = []
    for field in old.METRIC_FIELDS:
        deltas = []
        for seed in TRAIN_SEEDS:
            ours = next(r for r in per_seed if r["method"] == "ours_up" and r["train_seed"] == seed)
            mean = next(r for r in per_seed if r["method"] == "mean_gate" and r["train_seed"] == seed)
            deltas.append(float(ours[field]) - float(mean[field]))
        output.append({"contrast": "ours_up_minus_mean_gate", "metric": field,
                       "n_training_seeds": 3, "ours_wins": sum(d > 0 for d in deltas),
                       "mean_delta": statistics.mean(deltas), "min_seed_delta": min(deltas),
                       "max_seed_delta": max(deltas)})
    return output
