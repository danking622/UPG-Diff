"""Read-only protocol, input binding and summary helpers."""
from __future__ import annotations

import ast
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


NAME = "ours_up_main_comparison_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")

METHODS = ("mask_only", "hard", "concat", "pepmorph_adapted", "ours_up")
DISPLAY = {
    "mask_only": "Mask-only",
    "hard": "Hard imputation",
    "concat": "Reliability concat",
    "pepmorph_adapted": "PepMorph (adapted)",
    "ours_up": "Ours-UP",
}

FIXED = p.ROOT / "results/fixed_missing_labels_v1"
MASK = p.ROOT / "results/baseline_completion_v1"
PEPMORPH = p.ROOT / "results/pepmorph_baseline_v1"
PILOT = p.ROOT / "results/ap_uncertainty_pilot_v1"
TEST = p.ROOT / "results/uncertainty_gate_test_v1"
TARGETS = TEST / "prepared/targets.json"
TRAIN = FIXED / "prepared/train.csv"
EVALUATOR = p.ROOT / "checkpoints/soft_ap_guide/soft_ap_guide_best.pt"
SEED = 42
SAMPLE_SEEDS = (51, 52, 53)


def checkpoint(method):
    if method == "mask_only":
        return MASK / "models/mask_only_42/best.pt"
    if method in ("hard", "concat"):
        return FIXED / f"models/{method}_42/best.pt"
    if method == "pepmorph_adapted":
        return PEPMORPH / "models/pepmorph_42/best.pt"
    if method == "ours_up":
        return PILOT / "models/posterior_42/best.pt"
    raise KeyError(method)


def verify_inputs():
    """Verify that every checkpoint and the test protocol were frozen already."""
    # These calls recursively verify the original frozen contracts.
    from experiments.uncertainty_gate_test import core as test_core
    test_core.verify_inputs()

    fixed_spec = p.read_json(FIXED / "study.json")
    mask_spec = p.read_json(MASK / "study.json")
    pep_spec = p.read_json(PEPMORPH / "study.json")
    pilot_spec = p.read_json(PILOT / "study.json")
    test_spec = p.read_json(TEST / "study.json")
    if fixed_spec["smoke"] or mask_spec["smoke"] or pep_spec["smoke"] or pilot_spec["smoke"] or test_spec["smoke"]:
        raise ValueError("A formal parent study was replaced by a smoke study")
    if fixed_spec["missing_rate"] != .5 or any(SEED not in s["train_seeds"] for s in (fixed_spec, mask_spec, pep_spec, pilot_spec)):
        raise ValueError("Expected the frozen 50% missing-AP seed-42 checkpoints")
    if test_spec["sample_seeds"] != list(SAMPLE_SEEDS) or test_spec["target_split"] != "test":
        raise ValueError("Held-out test protocol changed")
    if test_spec["samples_per_target"] != 25 or test_spec["target_count"] != 24:
        raise ValueError("Held-out test budget changed")
    if tuple(test_spec["AP_tolerance_sensitivity"]) != (.025, .05, .1):
        raise ValueError("AP tolerance protocol changed")

    p.verified_stage(FIXED / "prepared")
    p.verified_stage(MASK / "models/mask_only_42")
    p.verified_stage(FIXED / "models/hard_42")
    p.verified_stage(FIXED / "models/concat_42")
    p.verified_stage(PEPMORPH / "models/pepmorph_42")
    p.verified_stage(PILOT / "models/posterior_42")
    p.verified_stage(TEST / "prepared")
    for sample_seed in SAMPLE_SEEDS:
        p.verified_stage(TEST / f"generation/posterior_42_{sample_seed}")

    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if len(targets) != 24 or [x["target_id"] for x in targets] != expected_ids:
        raise ValueError("Unexpected held-out target bank")
    train_sequences = {r["peptide"] for r in p.read_csv(TRAIN)}
    if {x["reference"]["peptide"] for x in targets} & train_sequences:
        raise ValueError("A held-out target sequence occurs in training")

    required = [
        FIXED / "study.json", MASK / "study.json", PEPMORPH / "study.json",
        PILOT / "study.json", TEST / "study.json", TEST / "completed.json",
        TARGETS, TEST / "prepared/audit.json", TRAIN, EVALUATOR,
        *[checkpoint(m) for m in METHODS],
    ]
    for sample_seed in SAMPLE_SEEDS:
        arm = TEST / f"generation/posterior_42_{sample_seed}"
        required += [arm / "completed.json", arm / "candidates.csv", arm / "metrics.json"]

    own = list(Path(__file__).parent.glob("*.py"))
    own += [p.ROOT / "scripts/run_ours_up_main_comparison.cmd"]
    for path in own:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path)) if path.suffix == ".py" else None
    code_hashes = p.fingerprints(own)
    frozen_inputs = {**p.fingerprints(required), **code_hashes}
    return fixed_spec, mask_spec, pep_spec, pilot_spec, test_spec, frozen_inputs, code_hashes


def make_spec(parent_specs, frozen_inputs, code_hashes, smoke):
    fixed_spec, mask_spec, pep_spec, pilot_spec, test_spec = parent_specs
    return {
        "version": NAME,
        "smoke": bool(smoke),
        "methods": list(METHODS),
        "display_names": DISPLAY,
        "train_seeds": [SEED],
        "sample_seeds": [51] if smoke else list(SAMPLE_SEEDS),
        "samples_per_target": 2 if smoke else 25,
        "target_count": 24,
        "target_split": "held-out test",
        "target_tolerance": .1,
        "AP_tolerance_sensitivity": [.025, .05, .1],
        "temperature": 1.0,
        "missing_rate": .5,
        "guidance": False,
        "repair": False,
        "refill_after_filtering": False,
        "ours_up_formal_pool_policy": "reuse the already frozen uncertainty_gate_test_v1 posterior pools; relabel only for the new table",
        "repetition_unit": "one frozen training seed; mean and SD are across sampling seeds only",
        "checkpoint_epochs": {
            "mask_only": mask_spec["generator_epochs"],
            "hard": fixed_spec["generator_epochs"],
            "concat": fixed_spec["generator_epochs"],
            "pepmorph_adapted": pep_spec["epochs"],
            "ours_up": pilot_spec["generator_epochs"],
        },
        "test_protocol_source": test_spec["version"],
        "frozen_inputs": frozen_inputs,
        "code_hashes": code_hashes,
    }


def validate_grid(rows, spec):
    keys = [(r["method"], int(r["sample_seed"])) for r in rows]
    expected = [(m, s) for m in METHODS for s in spec["sample_seeds"]]
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError("Incomplete or duplicate method-by-sampling-seed grid")
    expected_count = spec["target_count"] * spec["samples_per_target"]
    if any(int(r["generated_count"]) != expected_count for r in rows):
        raise ValueError("Methods do not have equal raw candidate budgets")


def aggregate(rows, spec):
    excluded = {"method", "train_seed", "sample_seed", "generated_count"}
    fields = [key for key in rows[0] if key not in excluded]
    result = []
    for method in METHODS:
        pools = [r for r in rows if r["method"] == method]
        for field in fields:
            values = [float(r[field]) for r in pools]
            result.append({
                "method": method,
                "metric": field,
                "mean": statistics.mean(values),
                "SD_between_sampling_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
                "n_training_seeds": 1,
                "n_sampling_seeds": len(values),
            })
    return result, fields

