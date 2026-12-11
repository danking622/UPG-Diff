"""Frozen inputs and hierarchical statistics for five-method external SA evaluation."""
from __future__ import annotations

import hashlib
import statistics
from pathlib import Path

from experiments.external_sa_evaluation import core as base


p = base.p
ROOT = base.ROOT
NAME = "external_sa_five_method_v1"
FULL = ROOT / "results" / NAME
SMOKE = ROOT / "results" / (NAME + "_smoke")
OURS = ROOT / "results/ours_up_multitrain_v1"
MEAN = ROOT / "results/mean_gate_vs_ours_multitrain_v1"
PEPMORPH = ROOT / "results/pepmorph_final_multitrain_v1"
LEGACY = ROOT / "results/external_sa_evaluation_v1"

METHODS = ("hard", "concat", "mean_gate", "pepmorph_adapted", "ours_up")
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
DISPLAY = {
    "hard": "Hard imputation",
    "concat": "Reliability concat",
    "mean_gate": "Mean-gate",
    "pepmorph_adapted": "PepMorph (adapted)",
    "ours_up": "Ours-UP",
}
THRESHOLDS = base.THRESHOLDS
PRIMARY_THRESHOLD = base.PRIMARY_THRESHOLD
METRIC_FIELDS = base.METRIC_FIELDS

PREDICTOR_PROJECT = base.PREDICTOR_PROJECT
PREDICTOR_SRC = base.PREDICTOR_SRC
PREDICTOR_IMPL = base.PREDICTOR_IMPL
PREDICTOR_MODEL = base.PREDICTOR_MODEL
PREDICTOR_DATA = base.PREDICTOR_DATA
PREDICTOR_FEATURES = base.PREDICTOR_FEATURES
SCORER_IMPL = base.SCORER_IMPL
LEGACY_SCORE_CACHE = LEGACY / "scores/sequence_scores.csv"


def pool_key(method: str, train_seed: int, sample_seed: int) -> str:
    return f"{method}_{train_seed}_{sample_seed}"


def source_root(method: str) -> Path:
    if method in ("hard", "concat", "ours_up"):
        return OURS
    if method == "mean_gate":
        return MEAN
    if method == "pepmorph_adapted":
        return PEPMORPH
    raise KeyError(method)


def pool_specs() -> list[dict]:
    output = []
    for method in METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                key = pool_key(method, train_seed, sample_seed)
                output.append({"method": method, "train_seed": train_seed,
                               "sample_seed": sample_seed, "key": key,
                               "source": source_root(method) / "generation" / key})
    return output


def required_files() -> list[Path]:
    paths = [OURS / "completed.json", MEAN / "completed.json", PEPMORPH / "completed.json",
             LEGACY / "completed.json", LEGACY_SCORE_CACHE, PREDICTOR_MODEL,
             PREDICTOR_IMPL, SCORER_IMPL, *PREDICTOR_FEATURES]
    for spec in pool_specs():
        paths.extend((spec["source"] / "completed.json", spec["source"] / "candidates.csv"))
    return paths


def validate_all_sources() -> tuple[list[dict], list[str]]:
    missing = [str(path) for path in required_files() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen external-SA inputs:\n" + "\n".join(missing))
    specs = pool_specs()
    seen, sequences = set(), set()
    for spec in specs:
        identity = (spec["method"], spec["train_seed"], spec["sample_seed"])
        if identity in seen:
            raise ValueError(f"Duplicate candidate pool: {identity}")
        seen.add(identity)
        rows = p.read_csv(spec["source"] / "candidates.csv")
        base.validate_pool(rows, spec)
        sequences.update(row["sequence"].strip().upper() for row in rows)
    expected = {(method, seed, sample) for method in METHODS
                for seed in TRAIN_SEEDS for sample in SAMPLE_SEEDS}
    if seen != expected or len(specs) != 45:
        raise ValueError("Incomplete five-method 5 x 3 x 3 candidate grid")
    return specs, sorted(sequences)


def make_spec(smoke: bool) -> dict:
    _specs, sequences = validate_all_sources()
    legacy_scores = p.read_csv(LEGACY_SCORE_CACHE)
    legacy_sequences = {row["sequence"] for row in legacy_scores}
    reusable = len(set(sequences) & legacy_sequences)
    return {
        "version": NAME,
        "smoke": bool(smoke),
        "predictor_name": "AP_SP_structure",
        "predictor_output": "self-assembly probability",
        "predictor_model": str(PREDICTOR_MODEL),
        "predictor_model_sha256": p.digest(PREDICTOR_MODEL),
        "methods": list(METHODS),
        "display_names": DISPLAY,
        "train_seeds": list(TRAIN_SEEDS),
        "sample_seeds": list(SAMPLE_SEEDS),
        "candidate_pool_count": 45,
        "candidate_budget_per_pool": 600,
        "target_count": 24,
        "samples_per_target": 25,
        "primary_threshold": PRIMARY_THRESHOLD,
        "threshold_sensitivity": list(THRESHOLDS),
        "evaluator_role": "post-generation evaluation only",
        "used_for_training_selection_sampling_or_repair": False,
        "statistics": "average sampling seeds within training seed, then mean and SD across training seeds",
        "legacy_unique_scores_reusable": reusable,
        "unique_sequences_in_final_grid": len(sequences),
        "input_hashes": p.fingerprints(required_files()),
    }


def bind_study(root: Path, spec: dict) -> None:
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError(f"Study definition changed: {root}. Use a new versioned directory.")
    else:
        if root.exists() and any(item.name != "run.lock" for item in root.iterdir()):
            raise ValueError(f"Unbound nonempty study directory: {root}")
        p.dump(path, spec)


def summarize_sampling_within_training(rows: list[dict]) -> list[dict]:
    result = []
    for method in METHODS:
        for train_seed in TRAIN_SEEDS:
            group = [row for row in rows if row["method"] == method
                     and int(row["train_seed"]) == train_seed]
            if len(group) != len(SAMPLE_SEEDS):
                raise ValueError(f"Expected three sampling repeats for {method}/{train_seed}")
            result.append({"method": method, "train_seed": train_seed,
                           "n_sampling_seeds": len(group),
                           **{field: statistics.mean(float(row[field]) for row in group)
                              for field in METRIC_FIELDS}})
    return result


def aggregate_training_seeds(per_seed: list[dict]) -> list[dict]:
    output = []
    for method in METHODS:
        group = [row for row in per_seed if row["method"] == method]
        if len(group) != len(TRAIN_SEEDS):
            raise ValueError(f"Expected three training seeds for {method}")
        item = {"method": method, "display_name": DISPLAY[method],
                "n_training_seeds": len(group),
                "n_sampling_seeds_per_training_seed": len(SAMPLE_SEEDS)}
        for field in METRIC_FIELDS:
            values = [float(row[field]) for row in group]
            item[field + "_mean"] = statistics.mean(values)
            item[field + "_SD_training"] = statistics.stdev(values)
        output.append(item)
    return output


def deterministic_smoke_sequences(sequences: list[str], count: int = 48) -> list[str]:
    ordered = sorted(sequences, key=lambda sequence:
                     (hashlib.sha256(sequence.encode()).hexdigest(), sequence))
    return ordered[:min(count, len(ordered))]

