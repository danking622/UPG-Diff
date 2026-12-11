"""Pure-Python contracts and statistics for external SA evaluation."""
from __future__ import annotations

import hashlib
import math
import os
import statistics
from collections import Counter
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "results" / "ours_up_multitrain_v1"
EXTENDED_PARENT = ROOT / "results" / "ours_up_main_comparison_v1"
FULL = ROOT / "results" / "external_sa_evaluation_v1"
SMOKE = ROOT / "results" / "external_sa_evaluation_v1_smoke"

PREDICTOR_PROJECT = Path(
    os.environ.get("SA_PREDICTOR_DIR", str(ROOT / "external" / "ml_peptide_self_assembly"))
).expanduser()
PREDICTOR_SRC = PREDICTOR_PROJECT / "scratch" / "pepmorph_migration" / "src" / "modeling"
PREDICTOR_IMPL = PREDICTOR_SRC / "apsp_structure_predictor" / "predictor.py"
PREDICTOR_MODEL = PREDICTOR_PROJECT / "SA_ML_predictive" / "models" / "AP_SP_structure.h5"
PREDICTOR_DATA = PREDICTOR_PROJECT / "SA_ML_predictive" / "data"
PREDICTOR_FEATURES = tuple(
    PREDICTOR_DATA / name
    for name in ("amino_acids_AP.npy", "dipeptides_AP.npy", "tripeptides_AP.npy")
)
SCORER_IMPL = ROOT / "src" / "evaluation" / "score_with_sa_predictor.py"

PRIMARY_METHODS = ("hard", "concat", "ours_up")
EXTENDED_METHODS = ("mask_only", "hard", "concat", "pepmorph_adapted", "ours_up")
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
DISPLAY = {
    "mask_only": "Mask-only",
    "hard": "Hard imputation",
    "concat": "Reliability concat",
    "pepmorph_adapted": "PepMorph (adapted)",
    "ours_up": "Ours-UP",
}
THRESHOLDS = (0.8, 0.9, 0.95)
PRIMARY_THRESHOLD = 0.9
AA = set("ACDEFGHIKLMNPQRSTVWY")

METRIC_FIELDS = (
    "external_sa_probability_mean",
    "external_sa_probability_median",
    "external_sa_ge_0p8_rate",
    "external_sa_ge_0p9_rate",
    "external_sa_ge_0p95_rate",
    "strict_novel_external_sa_ge_0p9_unique_count",
    "strict_novel_descriptor_external_sa_ge_0p9_unique_count",
)


def pool_key(method: str, train_seed: int, sample_seed: int) -> str:
    return f"{method}_{train_seed}_{sample_seed}"


def pool_specs() -> list[dict]:
    rows: list[dict] = []
    for method in PRIMARY_METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                key = pool_key(method, train_seed, sample_seed)
                rows.append({
                    "method": method,
                    "train_seed": train_seed,
                    "sample_seed": sample_seed,
                    "key": key,
                    "source": PARENT / "generation" / key,
                    "primary": True,
                    "extended_seed42": train_seed == 42,
                })
    for method in ("mask_only", "pepmorph_adapted"):
        for sample_seed in SAMPLE_SEEDS:
            key = pool_key(method, 42, sample_seed)
            rows.append({
                "method": method,
                "train_seed": 42,
                "sample_seed": sample_seed,
                "key": key,
                "source": EXTENDED_PARENT / "generation" / key,
                "primary": False,
                "extended_seed42": True,
            })
    return rows


def required_files() -> list[Path]:
    paths = [
        PARENT / "completed.json",
        EXTENDED_PARENT / "completed.json",
        PREDICTOR_MODEL,
        PREDICTOR_IMPL,
        SCORER_IMPL,
        *PREDICTOR_FEATURES,
    ]
    for spec in pool_specs():
        paths.extend((spec["source"] / "completed.json", spec["source"] / "candidates.csv"))
    return paths


def validate_paths() -> None:
    missing = [str(path) for path in required_files() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen external-SA inputs:\n" + "\n".join(missing))


def validate_pool(rows: list[dict], spec: dict, expected_count: int = 600) -> None:
    if len(rows) != expected_count:
        raise ValueError(f"{spec['key']}: expected {expected_count} candidates, found {len(rows)}")
    required = {
        "method", "train_seed", "sample_seed", "target_id", "sequence",
        "strict_novel", "sequence_condition_hit",
    }
    if not rows or required - set(rows[0]):
        raise ValueError(f"{spec['key']}: missing candidate fields {sorted(required - set(rows[0]) if rows else required)}")
    for row in rows:
        if row["method"] != spec["method"]:
            raise ValueError(f"{spec['key']}: method identity mismatch")
        if int(row["train_seed"]) != spec["train_seed"] or int(row["sample_seed"]) != spec["sample_seed"]:
            raise ValueError(f"{spec['key']}: seed identity mismatch")
        sequence = row["sequence"].strip().upper()
        if not sequence or set(sequence) - AA:
            raise ValueError(f"{spec['key']}: invalid peptide {sequence!r}")
        for field in ("strict_novel", "sequence_condition_hit"):
            if int(float(row[field])) not in (0, 1):
                raise ValueError(f"{spec['key']}: invalid flag {field}")
    quotas = Counter(row["target_id"] for row in rows)
    if len(quotas) != 24 or set(quotas.values()) != {25}:
        raise ValueError(f"{spec['key']}: expected 24 targets x 25 candidates")


def validate_all_sources() -> tuple[list[dict], list[str]]:
    validate_paths()
    specs = pool_specs()
    seen = set()
    sequences = set()
    primary = set()
    extended = set()
    for spec in specs:
        key = (spec["method"], spec["train_seed"], spec["sample_seed"])
        if key in seen:
            raise ValueError(f"Duplicate pool definition: {key}")
        seen.add(key)
        rows = p.read_csv(spec["source"] / "candidates.csv")
        validate_pool(rows, spec)
        sequences.update(row["sequence"].strip().upper() for row in rows)
        if spec["primary"]:
            primary.add(key)
        if spec["extended_seed42"]:
            extended.add(key)
    expected_primary = {
        (method, train_seed, sample_seed)
        for method in PRIMARY_METHODS for train_seed in TRAIN_SEEDS for sample_seed in SAMPLE_SEEDS
    }
    expected_extended = {
        (method, 42, sample_seed)
        for method in EXTENDED_METHODS for sample_seed in SAMPLE_SEEDS
    }
    if primary != expected_primary:
        raise ValueError("Incomplete primary 3 x 3 x 3 grid")
    if extended != expected_extended:
        raise ValueError("Incomplete extended five-method seed-42 grid")
    return specs, sorted(sequences)


def make_spec(smoke: bool) -> dict:
    validate_all_sources()
    return {
        "version": "external_sa_evaluation_v1",
        "smoke": smoke,
        "predictor_name": "AP_SP_structure",
        "predictor_output": "self-assembly probability",
        "predictor_model": str(PREDICTOR_MODEL),
        "predictor_model_sha256": p.digest(PREDICTOR_MODEL),
        "primary_methods": list(PRIMARY_METHODS),
        "extended_methods": list(EXTENDED_METHODS),
        "train_seeds": list(TRAIN_SEEDS),
        "sample_seeds": list(SAMPLE_SEEDS),
        "primary_threshold": PRIMARY_THRESHOLD,
        "threshold_sensitivity": list(THRESHOLDS),
        "candidate_budget_per_pool": 600,
        "target_count": 24,
        "samples_per_target": 25,
        "evaluator_role": "post-generation evaluation only",
        "used_for_training_selection_sampling_or_repair": False,
        "statistics": "average sampling seeds within training seed, then mean and SD across training seeds",
        "input_hashes": p.fingerprints(required_files()),
    }


def bind_study(root: Path, spec: dict) -> None:
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError(f"Study definition changed: {root}. Use a new versioned directory.")
    else:
        # study_lock creates run.lock before this binding is written.
        if root.exists() and any(item.name != "run.lock" for item in root.iterdir()):
            raise ValueError(f"Unbound nonempty result directory: {root}")
        p.dump(path, spec)


def _threshold_label(threshold: float) -> str:
    return str(threshold).replace(".", "p")


def attach_scores(rows: list[dict], scores: dict[str, float]) -> list[dict]:
    output = []
    for source in rows:
        row = dict(source)
        sequence = row["sequence"].strip().upper()
        if sequence not in scores:
            raise ValueError(f"Missing external SA score for {sequence}")
        probability = float(scores[sequence])
        if not math.isfinite(probability) or not -1e-7 <= probability <= 1.0 + 1e-7:
            raise ValueError(f"Invalid external SA probability for {sequence}: {probability}")
        probability = min(1.0, max(0.0, probability))
        row["external_sa_probability"] = probability
        for threshold in THRESHOLDS:
            row[f"external_sa_ge_{_threshold_label(threshold)}"] = int(probability >= threshold)
        output.append(row)
    return output


def pool_metrics(rows: list[dict]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("Empty external-SA candidate pool")
    probabilities = [float(row["external_sa_probability"]) for row in rows]
    primary_flag = f"external_sa_ge_{_threshold_label(PRIMARY_THRESHOLD)}"
    strict_sa = {
        row["sequence"] for row in rows
        if int(float(row["strict_novel"])) and int(float(row[primary_flag]))
    }
    strict_descriptor_sa = {
        row["sequence"] for row in rows
        if int(float(row["strict_novel"]))
        and int(float(row["sequence_condition_hit"]))
        and int(float(row[primary_flag]))
    }
    values: dict[str, float | int] = {
        "generated_count": len(rows),
        "external_sa_probability_mean": statistics.mean(probabilities),
        "external_sa_probability_median": statistics.median(probabilities),
        "strict_novel_external_sa_ge_0p9_unique_count": len(strict_sa),
        "strict_novel_descriptor_external_sa_ge_0p9_unique_count": len(strict_descriptor_sa),
    }
    for threshold in THRESHOLDS:
        label = _threshold_label(threshold)
        values[f"external_sa_ge_{label}_rate"] = statistics.mean(
            int(float(row[f"external_sa_ge_{label}"])) for row in rows
        )
    if not all(math.isfinite(float(value)) for value in values.values()):
        raise ValueError("Nonfinite external-SA metric")
    return values


def threshold_metrics(rows: list[dict], threshold: float) -> dict[str, float | int]:
    flag = f"external_sa_ge_{_threshold_label(threshold)}"
    strict = {
        row["sequence"] for row in rows
        if int(float(row["strict_novel"])) and int(float(row[flag]))
    }
    joint = {
        row["sequence"] for row in rows
        if int(float(row["strict_novel"]))
        and int(float(row["sequence_condition_hit"]))
        and int(float(row[flag]))
    }
    return {
        "external_sa_hit_rate": statistics.mean(int(float(row[flag])) for row in rows),
        "strict_novel_external_sa_unique_count": len(strict),
        "strict_novel_descriptor_external_sa_unique_count": len(joint),
    }


def summarize_sampling_within_training(rows: list[dict], methods, train_seeds) -> list[dict]:
    result = []
    for method in methods:
        for train_seed in train_seeds:
            group = [row for row in rows if row["method"] == method and int(row["train_seed"]) == train_seed]
            if len(group) != len(SAMPLE_SEEDS):
                raise ValueError(f"Expected three sampling repeats for {method}/{train_seed}")
            result.append({
                "method": method,
                "train_seed": train_seed,
                "n_sampling_seeds": len(group),
                **{
                    field: statistics.mean(float(row[field]) for row in group)
                    for field in METRIC_FIELDS
                },
            })
    return result


def aggregate_training_seeds(per_seed: list[dict], methods) -> list[dict]:
    output = []
    for method in methods:
        group = [row for row in per_seed if row["method"] == method]
        if len(group) != len(TRAIN_SEEDS):
            raise ValueError(f"Expected three independent training seeds for {method}")
        item = {
            "method": method,
            "display_name": DISPLAY[method],
            "n_training_seeds": len(group),
            "n_sampling_seeds_per_training_seed": len(SAMPLE_SEEDS),
        }
        for field in METRIC_FIELDS:
            values = [float(row[field]) for row in group]
            item[field + "_mean"] = statistics.mean(values)
            item[field + "_SD_training"] = statistics.stdev(values)
        output.append(item)
    return output


def extended_seed42_summary(rows: list[dict]) -> list[dict]:
    output = []
    for method in EXTENDED_METHODS:
        group = [row for row in rows if row["method"] == method and int(row["train_seed"]) == 42]
        if len(group) != len(SAMPLE_SEEDS):
            raise ValueError(f"Incomplete extended seed-42 rows for {method}")
        item = {
            "method": method,
            "display_name": DISPLAY[method],
            "train_seed": 42,
            "n_sampling_seeds": len(group),
        }
        for field in METRIC_FIELDS:
            values = [float(row[field]) for row in group]
            item[field + "_mean"] = statistics.mean(values)
            item[field + "_SD_sampling"] = statistics.stdev(values)
        output.append(item)
    return output


def deterministic_smoke_sequences(sequences: list[str], count: int = 48) -> list[str]:
    ordered = sorted(sequences, key=lambda sequence: (hashlib.sha256(sequence.encode()).hexdigest(), sequence))
    return ordered[: min(count, len(ordered))]
