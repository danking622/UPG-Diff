"""Tensor-free protocol and aggregation helpers."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


NAME = "ours_up_missing_rate_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
RATES = (10, 30, 50, 70)
METHODS = ("hard", "concat", "ours_up")
DISPLAY = {"hard": "Hard imputation", "concat": "Reliability concat", "ours_up": "Ours-UP"}
SEED = 42
SAMPLE_SEEDS = (51, 52, 53)

FIXED = p.ROOT / "results/fixed_missing_labels_v1"
OLD_RATES = p.ROOT / "results/missing_rate_robustness_v1"
PILOT = p.ROOT / "results/ap_uncertainty_pilot_v1"
MAIN = p.ROOT / "results/ours_up_main_comparison_v1"
TEST = p.ROOT / "results/uncertainty_gate_test_v1"
TARGETS = TEST / "prepared/targets.json"
TRAIN = FIXED / "prepared/train.csv"
PRETRAIN = p.ROOT / "checkpoints/pretrain_diffusion.pt"
EVALUATOR = p.ROOT / "checkpoints/soft_ap_guide/soft_ap_guide_best.pt"


def existing_data_root(rate):
    if rate == 50:
        return FIXED
    if rate in (30, 70):
        return OLD_RATES / f"rate_{rate}"
    raise ValueError("Rate 10 data are created inside the new study")


def data_root(root, rate):
    return root / "rate_10_data" if rate == 10 else existing_data_root(rate)


def is_reused_model(rate, method, smoke=False):
    if smoke:
        return False
    return (method == "hard" and rate in (30, 50, 70)) or \
           (method == "concat" and rate == 50) or \
           (method == "ours_up" and rate == 50)


def checkpoint(root, rate, method, smoke=False):
    if is_reused_model(rate, method, smoke):
        if method == "hard" and rate in (30, 70):
            return OLD_RATES / f"rate_{rate}/models/hard_42/best.pt"
        if method in ("hard", "concat") and rate == 50:
            return FIXED / f"models/{method}_42/best.pt"
        if method == "ours_up" and rate == 50:
            return PILOT / "models/posterior_42/best.pt"
    return root / f"models/rate_{rate}/{method}_42/best.pt"


def rates_for_spec(smoke):
    return (10,) if smoke else RATES


def missing_masks():
    raw = [r for r in p.read_csv(p.ROOT / "data/processed/train.csv") if 1 <= p.number(r, "length") <= 10]
    masks = {rate: p.missing_sequences(raw, rate / 100, 20260909) for rate in RATES}
    if not masks[10] <= masks[30] <= masks[50] <= masks[70]:
        raise ValueError("10/30/50/70% masks are not nested")
    return raw, masks


def _manifest_files(stage):
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    fixed = p.read_json(FIXED / "study.json")
    old = p.read_json(OLD_RATES / "study.json")
    pilot = p.read_json(PILOT / "study.json")
    main = p.read_json(MAIN / "study.json")
    test = p.read_json(TEST / "study.json")
    if any(spec["smoke"] for spec in (fixed, old, pilot, main, test)):
        raise ValueError("A required formal parent is a smoke study")
    if fixed["missing_rate"] != .5 or fixed["mask_seed"] != 20260909:
        raise ValueError("Frozen 50% parent protocol changed")
    if tuple(old["rates"]) != (30, 50, 70) or tuple(old["methods"]) != ("hard", "gate_constant"):
        raise ValueError("Unexpected historical missing-rate study")
    if tuple(main["methods"]) != ("mask_only", "hard", "concat", "pepmorph_adapted", "ours_up"):
        raise ValueError("Unexpected completed main comparison")
    if tuple(test["sample_seeds"]) != SAMPLE_SEEDS or test["target_split"] != "test":
        raise ValueError("Independent test protocol changed")
    for spec in (fixed, old, pilot, main, test):
        p.verify_hashes(spec["frozen_inputs"])

    raw, masks = missing_masks()
    historical = {
        30: OLD_RATES / "rate_30/prepared/hidden_sequences.csv",
        50: FIXED / "prepared/hidden_sequences.csv",
        70: OLD_RATES / "rate_70/prepared/hidden_sequences.csv",
    }
    for rate, path in historical.items():
        if {r["peptide"] for r in p.read_csv(path)} != masks[rate]:
            raise ValueError(f"Historical {rate}% mask differs from the nested protocol")

    targets = p.read_json(TARGETS)
    expected = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [x["target_id"] for x in targets] != expected:
        raise ValueError("Unexpected held-out test target bank")
    if {x["reference"]["peptide"] for x in targets} & {r["peptide"] for r in raw}:
        raise ValueError("A held-out test target overlaps training")

    stages = [
        FIXED / "prepared", FIXED / "cache", FIXED / "models/hard_42", FIXED / "models/concat_42",
        OLD_RATES / "rate_30/prepared", OLD_RATES / "rate_30/cache", OLD_RATES / "rate_30/models/hard_42",
        OLD_RATES / "rate_70/prepared", OLD_RATES / "rate_70/cache", OLD_RATES / "rate_70/models/hard_42",
        PILOT / "models/posterior_42", TEST / "prepared",
    ]
    required = [FIXED / "study.json", OLD_RATES / "study.json", PILOT / "study.json",
                MAIN / "study.json", TEST / "study.json", TARGETS, TRAIN, PRETRAIN, EVALUATOR]
    for stage in stages:
        required += _manifest_files(stage)
    for method in METHODS:
        for sample_seed in SAMPLE_SEEDS:
            stage = MAIN / f"generation/{method}_42_{sample_seed}"
            required += _manifest_files(stage)

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_ours_up_missing_rate.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("fixed_missing_labels", "ap_uncertainty_pilot", "uncertainty_gate_factorial"):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    dependencies += [p.ROOT / name for name in p.SOURCE_FILES]
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    audit = {
        "originally_observed_train_AP": sum(int(float(r["has_ap"])) for r in raw),
        "train_rows": len(raw),
        "hidden_counts": {str(rate): len(masks[rate]) for rate in RATES},
        "masks_nested": True,
        "historical_masks_30_50_70_equal": True,
        "held_out_target_count": len(targets),
        "exact_target_train_overlap": 0,
    }
    return fixed, old, pilot, main, test, bindings, code_hashes, audit


def make_spec(parents, bindings, code_hashes, audit, smoke):
    fixed, old, pilot, main, test = parents
    spec = {k: v for k, v in fixed.items() if k not in ("frozen_inputs", "runtime", "methods",
                                                          "train_seeds", "sample_seeds", "missing_rate")}
    spec.update(
        version=NAME, smoke=bool(smoke), rates=list(rates_for_spec(smoke)),
        formal_rates=list(RATES), methods=list(METHODS), display_names=DISPLAY,
        train_seeds=[SEED], sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        posterior_epochs=1 if smoke else 20, generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else 256, smoke_rows=128 if smoke else None,
        samples_per_target=2 if smoke else 25, condition_noise_seed_base=730000000,
        missing_rate_denominator="training sequences whose AP was originally observed",
        nested_masks=True, validation_AP="all originally observed validation AP remains available for checkpoint selection",
        target_split="held-out test", target_count=24,
        evaluation="same frozen test targets, evaluator, raw budget and sampling seeds for every rate/method",
        reused_models={
            "hard": [30, 50, 70], "concat": [50], "ours_up": [50]
        } if not smoke else {},
        new_training_runs=3 if smoke else 7,
        repetition_scope="one training seed (42); SD is across sampling seeds only",
        AP_tolerance_sensitivity=[.025, .05, .1],
        protocol_audit=audit, frozen_inputs=bindings, code_hashes=code_hashes,
    )
    for key in ("mask_seed", "posterior_seed", "pretrain", "AP_evaluator", "temperature",
                "target_tolerance", "validation_noise_seed", "posterior_lr", "generator_lr", "weight_decay"):
        if spec[key] != fixed[key]:
            raise ValueError(f"Parent configuration mismatch: {key}")
    return spec


def bind_study(directory, spec):
    directory = Path(directory)
    if (directory / "study.json").exists():
        if p.read_json(directory / "study.json") != spec:
            raise ValueError(f"Study changed: {directory}")
    else:
        # study_lock creates run.lock before this binding step.  The lock is
        # expected bookkeeping, not evidence of stale experimental output.
        if directory.exists() and any(path.name != "run.lock" for path in directory.iterdir()):
            raise ValueError(f"Unbound nonempty study directory: {directory}")
        p.dump(directory / "study.json", spec)


def validate_grid(rows, spec):
    rates = tuple(spec["rates"])
    actual = [(int(r["missing_percent"]), r["method"], int(r["sample_seed"])) for r in rows]
    expected = [(rate, method, seed) for rate in rates for method in METHODS for seed in spec["sample_seeds"]]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Incomplete or duplicate missing-rate result grid")
    quota = spec["target_count"] * spec["samples_per_target"]
    if any(int(r["generated_count"]) != quota for r in rows):
        raise ValueError("Unequal raw generation budget")


def stats(values):
    values = [float(x) for x in values]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Empty or nonfinite statistics")
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0
