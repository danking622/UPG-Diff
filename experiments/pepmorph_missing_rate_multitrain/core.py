"""Immutable bindings for the PepMorph missing-rate completion experiment."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.pepmorph_baseline import core as pep


NAME = "pepmorph_missing_rate_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
RATES = (10, 30, 50, 70)
NEW_RATES = (10, 30, 70)
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
METHOD = "pepmorph_adapted"

BASELINE = p.ROOT / "results/pepmorph_baseline_v1"
FINAL_50 = p.ROOT / "results/pepmorph_final_multitrain_v1"
MISSING = p.ROOT / "results/ours_up_missing_rate_full_multitrain_v1"
REALONLY = p.ROOT / "results/softap_realonly_v1"
REALONLY_CKPT = REALONLY / "checkpoints/soft_ap_realonly_best.pt"
TARGETS = p.ROOT / "results/ours_up_multitrain_v1/protocol/targets.json"
MAIN_REALONLY = REALONLY / "evaluation_all/metrics_summary.csv"
RATE_REALONLY = REALONLY / "evaluation_manuscript_remainder/metrics_summary.csv"


def data_root(rate: int) -> Path:
    return {
        10: p.ROOT / "results/ours_up_missing_rate_v1/rate_10_data/prepared",
        30: p.ROOT / "results/missing_rate_robustness_v1/rate_30/prepared",
        50: p.ROOT / "results/fixed_missing_labels_v1/prepared",
        70: p.ROOT / "results/missing_rate_robustness_v1/rate_70/prepared",
    }[int(rate)]


def model_stage(root: Path, rate: int, train_seed: int) -> Path:
    return Path(root) / "models" / f"rate_{rate}" / f"pepmorph_{train_seed}"


def generation_stage(root: Path, rate: int, train_seed: int, sample_seed: int) -> Path:
    return Path(root) / "generation" / f"rate_{rate}" / f"{METHOD}_{train_seed}_{sample_seed}"


def frozen_50_stage(train_seed: int, sample_seed: int) -> Path:
    return FINAL_50 / f"generation/{METHOD}_{train_seed}_{sample_seed}"


def _stage_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def _expected_mask(rate: int) -> set[str]:
    raw = [row for row in p.read_csv(p.ROOT / "data/processed/train.csv")
           if 1 <= p.number(row, "length") <= 10]
    return p.missing_sequences(raw, rate / 100.0, 20260909)


def verify_inputs():
    base = p.read_json(BASELINE / "study.json")
    final = p.read_json(FINAL_50 / "study.json")
    missing = p.read_json(MISSING / "study.json")
    realonly = p.read_json(REALONLY / "study.json")
    if any(item.get("smoke") for item in (base, final, missing)):
        raise ValueError("A required parent study is a smoke run")
    if base["missing_percent"] != 50 or base["epochs"] != 250:
        raise ValueError("Unexpected final PepMorph training protocol")
    if tuple(base["train_seeds"]) != TRAIN_SEEDS:
        raise ValueError("Expected three PepMorph training seeds")
    if tuple(final["train_seeds"]) != TRAIN_SEEDS or tuple(final["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected frozen 50% PepMorph candidate grid")
    if tuple(missing["rates"]) != RATES or tuple(missing["train_seeds"]) != TRAIN_SEEDS:
        raise ValueError("Unexpected Hard/UPG-Diff missing-rate parent")
    if realonly["generator_training_runs"] != 0 or realonly["generation_runs"] != 0:
        raise ValueError("Unexpected RealOnly evaluator protocol")

    completed = p.read_json(REALONLY / "train_completed.json")
    if p.digest(REALONLY_CKPT) != completed["best_sha256"]:
        raise ValueError("SoftAP-RealOnly checkpoint changed")
    required = [BASELINE / "study.json", BASELINE / "runtime.json",
                FINAL_50 / "study.json", MISSING / "study.json",
                REALONLY / "study.json", REALONLY / "train_completed.json",
                REALONLY_CKPT, TARGETS, MAIN_REALONLY, RATE_REALONLY]
    masks = {}
    for rate in RATES:
        directory = data_root(rate)
        required += _stage_files(directory)
        hidden = {row["peptide"] for row in p.read_csv(directory / "hidden_sequences.csv")}
        if hidden != _expected_mask(rate):
            raise ValueError(f"The frozen {rate}% AP mask differs from the common nested protocol")
        masks[rate] = hidden
        train = p.read_csv(directory / "train.csv")
        valid = p.read_csv(directory / "valid.csv")
        train_ids, visible = pep.validate_rows(train, hidden)
        valid_ids, _ = pep.validate_rows(valid)
        test_ids = {row["peptide"] for row in p.read_csv(directory / "test.csv")}
        if train_ids & valid_ids or train_ids & test_ids or valid_ids & test_ids:
            raise ValueError(f"Exact split overlap at {rate}%")
        expected_visible = 97409 - len(hidden)
        if len(train) != 128871 or visible != expected_visible:
            raise ValueError(f"Unexpected training counts at {rate}%")
    if not (masks[10] <= masks[30] <= masks[50] <= masks[70]):
        raise ValueError("The four AP masks are not nested")

    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [item["target_id"] for item in targets] != expected_ids:
        raise ValueError("Unexpected held-out target bank")
    all_train_ids = {row["peptide"] for row in p.read_csv(data_root(50) / "train.csv")}
    if {item["reference"]["peptide"] for item in targets} & all_train_ids:
        raise ValueError("Held-out target reference overlaps training")

    for seed in TRAIN_SEEDS:
        required += _stage_files(BASELINE / f"models/pepmorph_{seed}")
        for sample in SAMPLE_SEEDS:
            required += _stage_files(frozen_50_stage(seed, sample))

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_pepmorph_missing_rate_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("fixed_missing_labels", "pepmorph_baseline", "ours_up_multitrain",
                    "ap_uncertainty_pilot", "softap_realonly"):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    dependencies += [p.ROOT / "src/models/soft_ap_guide.py"]
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    audit = {
        "train_rows": 128871,
        "originally_observed_train_AP": 97409,
        "hidden_counts": {str(rate): len(masks[rate]) for rate in RATES},
        "visible_AP_counts": {str(rate): 97409 - len(masks[rate]) for rate in RATES},
        "nested_masks": True,
        "held_out_target_count": 24,
        "exact_target_train_overlap": 0,
    }
    return base, bindings, code_hashes, audit


def make_spec(base: dict, bindings: dict, code_hashes: dict, audit: dict,
              smoke: bool, batch_size: int | None = None) -> dict:
    formal_batch = int(base["batch_size"] if batch_size is None else batch_size)
    spec = {
        "version": NAME,
        "smoke": bool(smoke),
        "rates": [10] if smoke else list(RATES),
        "new_training_rates": [10] if smoke else list(NEW_RATES),
        "reused_training_rates": [] if smoke else [50],
        "method": METHOD,
        "train_seeds": [42] if smoke else list(TRAIN_SEEDS),
        "sample_seeds": [51] if smoke else list(SAMPLE_SEEDS),
        "epochs": 1 if smoke else int(base["epochs"]),
        "batch_size": 32 if smoke else formal_batch,
        "smoke_rows": 128 if smoke else None,
        "samples_per_target": 2 if smoke else 25,
        "temperature": float(base["temperature"]),
        "target_tolerance": float(base["target_tolerance"]),
        "AP_tolerance_sensitivity": [0.025, 0.05, 0.10],
        "learning_rate": float(base["learning_rate"]),
        "weight_decay": float(base["weight_decay"]),
        "kl_weight": float(base["kl_weight"]),
        "kl_cycles": int(base["kl_cycles"]),
        "scheduler_warmup": int(base["scheduler_warmup"]),
        "mask_keep_probability": float(base["mask_keep_probability"]),
        "lambda_mask": float(base["lambda_mask"]),
        "lambda_cont": float(base["lambda_cont"]),
        "label_smoothing": float(base["label_smoothing"]),
        "augmentation_per_epoch": 32 if smoke else int(base["augmentation_per_epoch"]),
        "augmentation_length_range": list(base["augmentation_length_range"]),
        "validation_seed": int(base["validation_seed"]),
        "validation_mc_draws": int(base["validation_mc_draws"]),
        "conditions": list(base["conditions"]),
        "model": base["model"],
        "selection": base["selection"],
        "sampling": base["sampling"],
        "augmentation": base["augmentation"],
        "missing_rate_denominator": "training sequences whose AP was originally observed",
        "hierarchy": "average 3 sampling seeds within each training seed, then mean and sample SD across 3 training seeds",
        "evaluation": "same held-out targets, raw budget, descriptor rules, novelty rule, and frozen SoftAP-RealOnly",
        "new_training_runs": 1 if smoke else 9,
        "new_candidate_pools": 1 if smoke else 27,
        "reused_50_percent_candidate_pools": 0 if smoke else 9,
        "protocol_audit": audit,
        "frozen_inputs": bindings,
        "code_hashes": code_hashes,
    }
    return spec


def bind_study(root: Path, spec: dict) -> None:
    root = Path(root)
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError("Study configuration changed; use a new versioned result directory")
    else:
        if root.exists() and any(item.name != "run.lock" for item in root.iterdir()):
            raise ValueError(f"Refusing to bind nonempty output directory: {root}")
        p.dump(path, spec)


def hierarchical_summary(by_pool: list[dict], spec: dict):
    metrics = ("AP_proxy_MAE", "AP_hit_rate", "Joint_hit_rate",
               "SN_D_plus_AP_count", "Condition_hit_rate", "SN_D_count")
    by_seed, overall = [], []
    expected_samples = set(spec["sample_seeds"])
    for rate in spec["rates"]:
        for seed in spec["train_seeds"]:
            block = [row for row in by_pool
                     if int(row["missing_percent"]) == rate and int(row["train_seed"]) == seed]
            if len(block) != len(expected_samples) or {int(row["sample_seed"]) for row in block} != expected_samples:
                raise ValueError(f"Incomplete PepMorph sampling grid at {rate}% seed={seed}")
            by_seed.append({"missing_percent": rate, "method": METHOD, "train_seed": seed,
                            "n_sampling_seeds": len(block),
                            **{metric: statistics.mean(float(row[metric]) for row in block)
                               for metric in metrics}})
        seeds = [row for row in by_seed if int(row["missing_percent"]) == rate]
        for metric in metrics:
            values = [float(row[metric]) for row in seeds]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite PepMorph metric")
            overall.append({"missing_percent": rate, "method": METHOD,
                            "metric": metric, "n_training_seeds": len(values),
                            "n_sampling_seeds_per_training_seed": len(expected_samples),
                            "mean": statistics.mean(values),
                            "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0})
    return by_seed, overall

