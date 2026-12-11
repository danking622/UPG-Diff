"""Frozen protocol and standard-library reporting helpers."""
from collections import Counter
from pathlib import Path
import math
import statistics

from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as old

REFERENCE_METHODS = ("mean", "posterior", "constant_noise")
NEW_METHODS = ("shuffled_dynamic", "posterior_static", "shuffled_static")
METHODS = REFERENCE_METHODS + NEW_METHODS
DISPLAY = {
    "mean": "A: mean + dynamic gate",
    "posterior": "B: sample uncertainty + dynamic gate (Ours-UP)",
    "constant_noise": "C: constant noise + dynamic gate",
    "shuffled_dynamic": "D: shuffled uncertainty + dynamic gate",
    "posterior_static": "E: sample uncertainty + static gate",
    "shuffled_static": "F: shuffled uncertainty + static gate",
}
CONFIG = {
    "shuffled_dynamic": ("shuffled", "dynamic"),
    "posterior_static": ("posterior", "static"),
    "shuffled_static": ("shuffled", "static"),
}
SEED = 42
FULL = p.ROOT / "results/uncertainty_gate_factorial_v1"
SMOKE = p.ROOT / "results/uncertainty_gate_factorial_v1_smoke"


def reference_root(smoke):
    return old.SMOKE if smoke else old.FULL


def verify_inputs(smoke=False):
    original, historical_hashes = old.verify_inputs()
    reference = reference_root(smoke)
    study = p.read_json(reference / "study.json")
    if bool(study["smoke"]) != bool(smoke) or tuple(study["methods"]) != old.METHODS:
        raise ValueError("Wrong completed A/B/C reference study")
    if study["frozen_inputs"] != historical_hashes:
        raise ValueError("A/B/C source or frozen inputs differ from the completed study")
    p.verified_stage(reference / "prepared")
    p.verified_stage(reference / "models/posterior_42")
    p.verified_stage(reference / "validation_tokens")
    for method in REFERENCE_METHODS:
        for sample_seed in study["sample_seeds"]:
            p.verified_stage(reference / f"generation/{method}_42_{sample_seed}")
    p.verified_stage(reference / "summary")
    p.verify_hashes(p.read_json(reference / "completed.json")["summary"])

    own = list(Path(__file__).parent.glob("*.py"))
    own += [p.ROOT / "scripts/run_uncertainty_gate_factorial.cmd"]
    code_hashes = p.fingerprints(own)
    consumed = [
        reference / "study.json", reference / "runtime.json", reference / "completed.json",
        reference / "prepared/targets.json", reference / "prepared/noise_scale.json",
        old.R1 / "cache/train.pt", old.R1 / "cache/valid.pt",
        p.ROOT / original["pretrain"], p.ROOT / original["AP_evaluator"],
    ]
    for method in REFERENCE_METHODS:
        for sample_seed in study["sample_seeds"]:
            directory = reference / f"generation/{method}_42_{sample_seed}"
            consumed += [directory / "completed.json", directory / "candidates.csv", directory / "metrics.json"]
    hashes = {**p.fingerprints(consumed), **code_hashes}
    return original, study, hashes, code_hashes


def make_spec(original, reference_study, hashes, code_hashes, smoke):
    spec = {k: v for k, v in original.items() if k != "frozen_inputs"}
    spec.update(
        version="uncertainty_gate_factorial_v1", smoke=smoke,
        methods=list(METHODS), reference_methods=list(REFERENCE_METHODS),
        new_methods=list(NEW_METHODS), train_seeds=[SEED],
        sample_seeds=list(reference_study["sample_seeds"]),
        generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else original["batch_size"],
        smoke_rows=128 if smoke else None,
        samples_per_target=reference_study["samples_per_target"],
        condition_noise_seed_base=730000000,
        uncertainty_permutation_seed_base=740000000,
        static_gate="one learned sigmoid scalar per condition; independent of sample, value, source, timestep and layer",
        shuffled_control="within-epoch permutation of missing-sample sigma; exact same sigma multiset and epsilon as posterior arm",
        primary_factorial=["posterior", "shuffled_dynamic", "posterior_static", "shuffled_static"],
        AP_tolerance_sensitivity=[0.025, 0.05, 0.10],
        checkpoint_selection="minimum fixed-noise validation masked-token CE with mean AP input",
        scope="Exploratory one-training-seed validation factorial screen; A/B/C are frozen references; D/E/F are newly trained",
        frozen_inputs=hashes, code_hashes=code_hashes,
    )
    return spec


def validate_grid(rows, spec):
    keys = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    expected = {(m, SEED, s) for m in METHODS for s in spec["sample_seeds"]}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete or duplicate A-F grid; summary refused")
    expected_n = 24 * spec["samples_per_target"]
    if any(int(r["generated_count"]) != expected_n for r in rows):
        raise ValueError("Unequal candidate budgets")


def quotas(rows, targets, count):
    if Counter(r["target_id"] for r in rows) != Counter({t["target_id"]: count for t in targets}):
        raise ValueError("Missing or excess candidates in a target")


def aggregate(metrics, spec):
    fields = [k for k in metrics[0] if k not in ("method", "train_seed", "sample_seed", "generated_count")]
    rows = []
    for method in METHODS:
        pools = [r for r in metrics if r["method"] == method]
        for key in fields:
            values = [float(r[key]) for r in pools]
            rows.append({"method": method, "metric": key, "mean": statistics.mean(values),
                         "SD_between_sampling_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
                         "n_training_seeds": 1, "n_sampling_seeds": len(values)})
    return rows, fields


def tolerance_metrics(rows, tolerance):
    if tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("Invalid AP tolerance")
    hit_rate = statistics.mean(float(r["AP_proxy_absolute_error"]) <= tolerance + 1e-12 for r in rows)
    qualified = {r["sequence"] for r in rows
                 if int(r["strict_novel"]) and int(r["sequence_condition_hit"])
                 and float(r["AP_proxy_absolute_error"]) <= tolerance + 1e-12}
    return hit_rate, len(qualified)
