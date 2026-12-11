"""Train an observed-only SoftAP and rescore immutable generated candidates.

All writes are restricted to results/softap_realonly_v1. Existing model weights,
candidate pools, and generator checkpoints are read-only inputs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.fixed_missing_labels import evaluation as candidate_eval
from src.models.soft_ap_guide import SoftAPGuide, load_soft_ap_guide
from src.training import train_soft_ap_guide as original_training


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "softap_realonly_v1"
OLD = ROOT / "checkpoints" / "soft_ap_guide" / "soft_ap_guide_best.pt"
CONFIG = ROOT / "configs" / "soft_ap_guide_config.json"
MAIN_STUDY = ROOT / "results" / "pepmorph_final_multitrain_v1" / "study.json"
TARGETS = ROOT / "results" / "ours_up_multitrain_v1" / "protocol" / "targets.json"
DATA = ROOT / "data" / "processed" / "baseline_conditions"
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
MAIN_ARMS = {
    "hard": "ours_up_multitrain_v1",
    "concat": "ours_up_multitrain_v1",
    "mean_gate": "mean_gate_vs_ours_multitrain_v1",
    "pepmorph_adapted": "pepmorph_final_multitrain_v1",
    "ours_up": "ours_up_multitrain_v1",
}
EXTRA_ARMS = {
    "mask_dynamic": "mask_dynamic_multitrain_v1",
    "fixed_sigma": "fixed_sigma_multitrain_v1",
    "shuffled_dynamic": "key_ablation_multitrain_v1",
    "posterior_static": "key_ablation_multitrain_v1",
    "no_time": "gate_context_ablation_v1",
    "no_layer": "gate_context_ablation_v1",
}
METRICS = (
    "AP_proxy_MAE", "AP_hit_rate", "Joint_hit_rate", "SN_D_plus_AP_count",
    "Condition_hit_rate", "SN_D_count",
)
TOLERANCES = (0.025, 0.05, 0.10)
EXPECTED = {"train": (128871, 97409), "valid": (16109, 12122), "test": (16109, 12090)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fields or (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def candidate_path(arm: str, train_seed: int, sample_seed: int) -> Path:
    study = (MAIN_ARMS | EXTRA_ARMS)[arm]
    return ROOT / "results" / study / "generation" / f"{arm}_{train_seed}_{sample_seed}" / "candidates.csv"


def source_paths() -> list[Path]:
    files = [OLD, CONFIG, MAIN_STUDY, TARGETS]
    files += [DATA / f"{split}.csv" for split in EXPECTED]
    for arm in MAIN_ARMS | EXTRA_ARMS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                candidate = candidate_path(arm, train_seed, sample_seed)
                files.extend((candidate, candidate.parent / "metrics.json"))
    return files


def protocol() -> dict:
    missing = [str(path) for path in source_paths() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen input(s):\n" + "\n".join(missing))
    with MAIN_STUDY.open(encoding="utf-8") as handle:
        parent = json.load(handle)
    if parent["smoke"] or tuple(parent["methods"]) != tuple(MAIN_ARMS):
        raise ValueError("Formal main comparison is missing or changed")
    if tuple(parent["train_seeds"]) != TRAIN_SEEDS or tuple(parent["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("The frozen 3-by-3 seed grid changed")
    old_hash = digest(OLD)
    if parent["frozen_inputs"].get(str(OLD)) != old_hash:
        raise ValueError("Original SoftAP checkpoint no longer matches the paper's frozen study")
    counts = {}
    for split, expected in EXPECTED.items():
        with (DATA / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
            observed = Counter(row["ap_source"] for row in csv.DictReader(handle))
        total = sum(observed.values())
        if (total, observed["observed"]) != expected or set(observed) != {"observed", "posterior_imputed"}:
            raise ValueError(f"Unexpected {split} AP-source counts: {total}, {dict(observed)}")
        counts[split] = dict(observed)
    return {
        "version": "softap_realonly_v1",
        "question": "Does removing imputed AP labels alter AP-proxy accuracy or generation rankings?",
        "training_change": "Only observed AP rows enter SoftAP training; original architecture, augmentation, loss, optimizer and selection rule are reused.",
        "generator_training_runs": 0,
        "generation_runs": 0,
        "original_checkpoint_write": False,
        "train_seeds": list(TRAIN_SEEDS),
        "sample_seeds": list(SAMPLE_SEEDS),
        "candidate_budget_per_pool": 600,
        "main_arms": MAIN_ARMS,
        "extra_arms": EXTRA_ARMS,
        "ap_tolerances": list(TOLERANCES),
        "ap_source_counts": counts,
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in source_paths()},
    }


def check() -> None:
    current = protocol()
    if (OUT / "study.json").exists():
        saved = json.loads((OUT / "study.json").read_text(encoding="utf-8"))
        if saved != current:
            raise ValueError("Frozen inputs changed since the RealOnly run was bound")
    print("CHECK PASS: observed training labels=97,409; imputed labels excluded from training.")
    print("Candidate pools: 5 main + 6 additional arms, each with 3 x 3 frozen pools.")
    print(f"Original SoftAP SHA256: {current['input_sha256'][str(OLD.relative_to(ROOT))]}")
    print("No files were written by check.")


def bind() -> dict:
    current = protocol()
    path = OUT / "study.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != current:
            raise ValueError("Existing RealOnly study has different frozen inputs")
    else:
        if OUT.exists() and any(OUT.iterdir()):
            raise ValueError(f"Refusing to bind a nonempty result directory: {OUT}")
        write_json(path, current)
    return current


def train(device: torch.device) -> None:
    spec = bind()
    complete = OUT / "train_completed.json"
    best = OUT / "checkpoints" / "soft_ap_realonly_best.pt"
    if complete.exists():
        record = json.loads(complete.read_text(encoding="utf-8"))
        if not best.exists() or digest(best) != record["best_sha256"]:
            raise ValueError("The completed RealOnly checkpoint changed")
        print(f"Training already complete: {best}")
        return
    if best.exists():
        raise ValueError(f"Partial prior training exists at {best}; inspect before rerunning")

    source = torch.load(OLD, map_location="cpu", weights_only=False)
    config = copy.deepcopy(source["training_config"])
    if config["data"]["train_csv"] != "data/processed/baseline_conditions/train.csv":
        raise ValueError("Original SoftAP used an unexpected training split")
    if source["model_config"] != config["model"]:
        raise ValueError("Original SoftAP model configuration is inconsistent")
    original_training.set_seed(int(config["training"]["seed"]))
    max_length = int(config["data"]["max_length"])
    train_data = original_training.APGuideDataset(DATA / "train.csv", max_length)
    observed_ids = np.flatnonzero(train_data.is_observed).tolist()
    if len(observed_ids) != EXPECTED["train"][1]:
        raise ValueError("Observed-label training subset changed")
    valid_data = original_training.APGuideDataset(DATA / "valid.csv", max_length)
    valid_observed_ids = np.flatnonzero(valid_data.is_observed).tolist()
    if len(valid_observed_ids) != EXPECTED["valid"][1]:
        raise ValueError("Observed-label validation subset changed")
    train_loader = DataLoader(Subset(train_data, observed_ids), batch_size=int(config["training"]["batch_size"]),
                              shuffle=True, num_workers=int(config["training"]["num_workers"]),
                              pin_memory=device.type == "cuda")
    valid_loader = DataLoader(Subset(valid_data, valid_observed_ids),
                              batch_size=int(config["training"]["batch_size"]),
                              shuffle=False, num_workers=int(config["training"]["num_workers"]),
                              pin_memory=device.type == "cuda")
    model = SoftAPGuide(**source["model_config"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["training"]["learning_rate"]),
                                   weight_decay=float(config["training"]["weight_decay"]))
    best_metric = math.inf
    patience_left = int(config["training"]["patience"])
    history = []
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        loss = original_training.train_epoch(model, train_loader, optimizer, device, config, None)
        metrics = original_training.evaluate(model, valid_loader, device, config, None)
        value = float(metrics["observed_soft_rmse"])
        history.append({"epoch": epoch, "train_loss": loss, "valid": metrics})
        write_json(OUT / "train_history.json", {"epochs": history})
        print(f"epoch={epoch} loss={loss:.6f} observed_soft_rmse={value:.6f}", flush=True)
        if value < best_metric:
            best_metric = value
            patience_left = int(config["training"]["patience"])
            state = {"model_state_dict": model.state_dict(), "model_config": source["model_config"],
                     "training_config": config, "epoch": epoch, "valid_metrics": metrics,
                     "model_type": "soft_ap_guide", "protocol": "observed_AP_only",
                     "study_sha256": digest(OUT / "study.json")}
            best.parent.mkdir(parents=True, exist_ok=True)
            temporary = best.with_name(best.name + ".tmp")
            torch.save(state, temporary)
            os.replace(temporary, best)
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    write_json(complete, {"epoch": torch.load(best, map_location="cpu", weights_only=False)["epoch"],
                          "best_observed_soft_rmse": best_metric, "best_sha256": digest(best),
                          "study_sha256": digest(OUT / "study.json"),
                          "training_rows": len(observed_ids), "validation_rows": len(valid_observed_ids),
                          "original_softap_sha256": spec["input_sha256"][str(OLD.relative_to(ROOT))]})
    print(f"RealOnly training complete: {best}")


def validate_pool(path: Path, rows: list[dict], expected_targets: dict[str, float]) -> None:
    if len(rows) != 600:
        raise ValueError(f"Expected 600 raw candidates, got {len(rows)}: {path}")
    target_counts = Counter(row["target_id"] for row in rows)
    if len(target_counts) != 24 or set(target_counts.values()) != {25}:
        raise ValueError(f"Expected 24 targets x 25 candidates: {path}")
    for row in rows:
        target = row["target_id"]
        if target not in expected_targets or not math.isclose(float(row["target_AP"]), expected_targets[target], abs_tol=1e-8):
            raise ValueError(f"Changed target AP in {path}: {target}")
        for key in ("sequence_condition_hit", "strict_novel", "AP_proxy_hit"):
            if row[key] not in ("0", "1"):
                raise ValueError(f"Invalid {key} in {path}")
        error = abs(float(row["predicted_AP"]) - float(row["target_AP"]))
        if not math.isclose(error, float(row["AP_proxy_absolute_error"]), abs_tol=1e-6):
            raise ValueError(f"Existing AP error is inconsistent in {path}")
        if int(row["AP_proxy_hit"]) != int(error <= 0.10 + 1e-12):
            raise ValueError(f"Existing AP hit is inconsistent in {path}")


def metrics(rows: list[dict], predictions: dict[str, float] | list[float], tolerance: float) -> dict[str, float]:
    # Historical scores are read row by row, so published pool metrics can be
    # reproduced exactly even if repeated sequences differ by floating-point noise.
    values = ([predictions[row["sequence"]] for row in rows]
              if isinstance(predictions, dict) else predictions)
    if len(values) != len(rows):
        raise ValueError("Prediction count differs from candidate count")
    errors = [abs(prediction - float(row["target_AP"])) for row, prediction in zip(rows, values)]
    ap_hits = [error <= tolerance + 1e-12 for error in errors]
    descriptor = [row["sequence_condition_hit"] == "1" for row in rows]
    strict = [row["strict_novel"] == "1" for row in rows]
    return {
        "AP_proxy_MAE": statistics.mean(errors),
        "AP_hit_rate": sum(ap_hits) / len(rows),
        "Joint_hit_rate": sum(a and d for a, d in zip(ap_hits, descriptor)) / len(rows),
        "SN_D_plus_AP_count": len({row["sequence"] for row, a, d, s in zip(rows, ap_hits, descriptor, strict) if a and d and s}),
        "Condition_hit_rate": sum(descriptor) / len(rows),
        "SN_D_count": len({row["sequence"] for row, d, s in zip(rows, descriptor, strict) if d and s}),
    }


def summarize(by_pool: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    by_seed, overall, paired = [], [], []
    groups = sorted({(row["arm"], row["evaluator"], row["train_seed"]) for row in by_pool})
    for arm, evaluator, train_seed in groups:
        block = [row for row in by_pool if (row["arm"], row["evaluator"], row["train_seed"]) == (arm, evaluator, train_seed)]
        if len(block) != 3 or {r["sample_seed"] for r in block} != set(SAMPLE_SEEDS):
            raise ValueError(f"Incomplete sampling grid: {arm} {evaluator} {train_seed}")
        by_seed.append({"arm": arm, "evaluator": evaluator, "train_seed": train_seed,
                        **{metric: statistics.mean(float(row[metric]) for row in block) for metric in METRICS}})
    for arm in sorted({r["arm"] for r in by_seed}):
        for evaluator in ("original", "realonly"):
            block = [r for r in by_seed if r["arm"] == arm and r["evaluator"] == evaluator]
            if len(block) != 3 or {r["train_seed"] for r in block} != set(TRAIN_SEEDS):
                raise ValueError(f"Incomplete training grid: {arm} {evaluator}")
            for metric in METRICS:
                values = [float(r[metric]) for r in block]
                overall.append({"arm": arm, "evaluator": evaluator, "metric": metric,
                                "n_training_seeds": 3, "n_sampling_seeds_per_training_seed": 3,
                                "mean": statistics.mean(values), "SD_between_training_seeds": statistics.stdev(values)})
        old = {r["train_seed"]: r for r in by_seed if r["arm"] == arm and r["evaluator"] == "original"}
        new = {r["train_seed"]: r for r in by_seed if r["arm"] == arm and r["evaluator"] == "realonly"}
        for seed in TRAIN_SEEDS:
            for metric in METRICS:
                paired.append({"arm": arm, "train_seed": seed, "metric": metric,
                               "realonly_minus_original": float(new[seed][metric]) - float(old[seed][metric])})
    return by_seed, overall, paired


def evaluate(scope: str, device: torch.device) -> None:
    spec = bind()
    best = OUT / "checkpoints" / "soft_ap_realonly_best.pt"
    completion = OUT / "train_completed.json"
    if not best.is_file() or not completion.is_file():
        raise FileNotFoundError("Run train first; no RealOnly checkpoint is available")
    record = json.loads(completion.read_text(encoding="utf-8"))
    if digest(best) != record["best_sha256"] or digest(OUT / "study.json") != record["study_sha256"]:
        raise ValueError("RealOnly checkpoint or protocol changed")
    destination = OUT / f"evaluation_{scope}"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing evaluation: {destination}")
    old_model, _ = load_soft_ap_guide(str(OLD), device)
    new_model, _ = load_soft_ap_guide(str(best), device)
    arms = MAIN_ARMS if scope == "main" else (MAIN_ARMS | EXTRA_ARMS)
    with TARGETS.open(encoding="utf-8") as handle:
        expected_targets = {t["target_id"]: float(t["reference"]["ap_norm"]) for t in json.load(handle)}
    pools = []
    all_sequences = set()
    for arm in arms:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                path = candidate_path(arm, train_seed, sample_seed)
                rows = read_csv(path)
                validate_pool(path, rows, expected_targets)
                pools.append((arm, train_seed, sample_seed, path, rows))
                all_sequences.update(row["sequence"] for row in rows)
    test = [row for row in read_csv(DATA / "test.csv") if row["ap_source"] == "observed"]
    if len(test) != EXPECTED["test"][1]:
        raise ValueError("Observed AP test set changed")
    train = [row for row in read_csv(DATA / "train.csv") if row["ap_source"] == "observed"]
    if {row["peptide"] for row in test} & {row["peptide"] for row in train}:
        raise ValueError("Observed AP test/train sequences overlap exactly")
    all_sequences.update(row["peptide"] for row in test)
    sequences = sorted(all_sequences)
    print(f"Scoring {len(sequences):,} unique sequences with each frozen SoftAP model", flush=True)
    with torch.no_grad():
        old_scores = dict(zip(sequences, candidate_eval.ap_scores(old_model, sequences, device)))
        new_scores = dict(zip(sequences, candidate_eval.ap_scores(new_model, sequences, device)))
    if len(old_scores) != len(sequences) or len(new_scores) != len(sequences):
        raise ValueError("Scoring lost sequences")

    test_rows, test_stats = [], []
    quartiles = np.quantile([float(row["condition_ap_norm"]) for row in train], [0.25, 0.5, 0.75])
    for row in test:
        sequence = row["peptide"]
        target = float(row["condition_ap_norm"])
        q = 1 + int(np.searchsorted(quartiles, target, side="right"))
        test_rows.append({"sequence": sequence, "AP_target": target, "train_AP_quartile": q,
                          "original_predicted_AP": old_scores[sequence], "realonly_predicted_AP": new_scores[sequence],
                          "original_absolute_error": abs(old_scores[sequence] - target),
                          "realonly_absolute_error": abs(new_scores[sequence] - target)})
    for evaluator in ("original", "realonly"):
        for group in ("all", "Q1", "Q2", "Q3", "Q4"):
            block = test_rows if group == "all" else [r for r in test_rows if r["train_AP_quartile"] == int(group[1])]
            errors = [r[f"{evaluator}_absolute_error"] for r in block]
            test_stats.append({"evaluator": evaluator, "group": group, "n": len(block),
                               "AP_MAE": statistics.mean(errors),
                               "AP_RMSE": math.sqrt(statistics.mean(error * error for error in errors))})

    by_pool, rescored, sensitivity = [], [], []
    max_old_drift = 0.0
    for arm, train_seed, sample_seed, path, rows in pools:
        recorded = [float(row["predicted_AP"]) for row in rows]
        for row, old_prediction in zip(rows, recorded):
            drift = abs(old_prediction - old_scores[row["sequence"]])
            max_old_drift = max(max_old_drift, drift)
            if drift > 1e-4:
                raise ValueError(f"Original evaluator disagrees with frozen candidate score in {path}: {drift}")
            sequence = row["sequence"]
            target = float(row["target_AP"])
            ap_error = abs(new_scores[sequence] - target)
            rescored.append({"arm": arm, "train_seed": train_seed, "sample_seed": sample_seed,
                             "target_id": row["target_id"], "sequence": sequence, "target_AP": target,
                             "original_predicted_AP": old_prediction, "realonly_predicted_AP": new_scores[sequence],
                             "original_AP_error": abs(old_prediction - target), "realonly_AP_error": ap_error,
                             "original_AP_hit_0p10": int(abs(old_prediction - target) <= 0.10 + 1e-12),
                             "realonly_AP_hit_0p10": int(ap_error <= 0.10 + 1e-12),
                             "sequence_condition_hit": row["sequence_condition_hit"], "strict_novel": row["strict_novel"]})
        for evaluator, scores in (("original", recorded), ("realonly", new_scores)):
            primary = metrics(rows, scores, 0.10)
            by_pool.append({"arm": arm, "cohort": "main" if arm in MAIN_ARMS else "additional",
                            "evaluator": evaluator, "train_seed": train_seed, "sample_seed": sample_seed,
                            "source_candidates": str(path.relative_to(ROOT)), **primary})
            for tolerance in TOLERANCES:
                subset = metrics(rows, scores, tolerance)
                sensitivity.append({"arm": arm, "evaluator": evaluator,
                                    "train_seed": train_seed, "sample_seed": sample_seed, "AP_tolerance": tolerance,
                                    "AP_hit_rate": subset["AP_hit_rate"], "Joint_hit_rate": subset["Joint_hit_rate"],
                                    "SN_D_plus_AP_count": subset["SN_D_plus_AP_count"]})
        old = by_pool[-2]
        saved = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
        for current, previous in (("AP_proxy_MAE", "AP_proxy_MAE"),
                                  ("Condition_hit_rate", "sequence_condition_hit_rate"),
                                  ("SN_D_count", "strict_novel_sequence_condition_count"),
                                  ("SN_D_plus_AP_count", "strict_novel_joint_condition_AP_count")):
            if not math.isclose(float(old[current]), float(saved[previous]), abs_tol=1e-5):
                raise ValueError(f"Original pool metric cannot be reproduced: {path} {current}")
        print(f"Validated {arm} {train_seed}/{sample_seed}", flush=True)

    by_seed, overall, paired = summarize(by_pool)
    destination.mkdir(parents=True)
    write_csv(destination / "test_predictions.csv", test_rows)
    write_csv(destination / "test_metrics.csv", test_stats)
    write_csv(destination / "candidate_rescored.csv", rescored)
    write_csv(destination / "metrics_by_pool.csv", by_pool)
    write_csv(destination / "metrics_per_training_seed.csv", by_seed)
    write_csv(destination / "metrics_summary.csv", overall)
    write_csv(destination / "paired_change_by_training_seed.csv", paired)
    write_csv(destination / "AP_tolerance_by_pool.csv", sensitivity)
    write_json(destination / "audit.json", {"scope": scope, "pool_count": len(pools),
               "candidate_rows": len(rescored), "test_observed_AP_n": len(test_rows),
               "original_score_max_absolute_drift": max_old_drift,
               "AP_quartile_cutpoints_from_observed_training_only": quartiles.tolist(),
               "original_softap_sha256_before": spec["input_sha256"][str(OLD.relative_to(ROOT))],
               "original_softap_sha256_after": digest(OLD), "realonly_softap_sha256": digest(best),
               "candidate_input_sha256": {str(path.relative_to(ROOT)): digest(path) for _, _, _, path, _ in pools},
               "interpretation": "Cross-evaluator robustness only; neither proxy proves measured AP of generated peptides."})
    if digest(OLD) != spec["input_sha256"][str(OLD.relative_to(ROOT))]:
        raise ValueError("Original SoftAP checkpoint changed during evaluation")
    print(f"Evaluation complete: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "evaluate", "full"))
    parser.add_argument("--scope", choices=("main", "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.action == "check":
        check()
        return
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.action in ("train", "full"):
        train(device)
    if args.action in ("evaluate", "full"):
        evaluate(args.scope, device)


if __name__ == "__main__":
    main()
