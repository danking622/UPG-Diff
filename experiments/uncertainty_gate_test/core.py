"""Protocol, integrity checks and metric helpers for held-out test evaluation."""
from pathlib import Path
import statistics

from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as abc
from experiments.uncertainty_gate_factorial import core as fac

METHODS = fac.METHODS
DISPLAY = fac.DISPLAY
SAMPLE_SEEDS = (51, 52, 53)
FULL = p.ROOT / "results/uncertainty_gate_test_v1"
SMOKE = p.ROOT / "results/uncertainty_gate_test_v1_smoke"


def checkpoint(method):
    if method == "mean":
        return abc.R1 / "models/gate_42/best.pt"
    if method in ("posterior", "constant_noise"):
        return abc.FULL / f"models/{method}_42/best.pt"
    return fac.FULL / f"models/{method}_42/best.pt"


def verify_inputs():
    original, reference_study, _, _ = fac.verify_inputs(False)
    factorial_study = p.read_json(fac.FULL / "study.json")
    if tuple(factorial_study["methods"]) != METHODS or factorial_study["smoke"]:
        raise ValueError("Wrong completed A-F factorial study")
    p.verify_hashes(factorial_study["frozen_inputs"])
    for method in fac.NEW_METHODS:
        p.verified_stage(fac.FULL / f"models/{method}_42")
    p.verified_stage(fac.FULL / "summary")
    p.verify_hashes(p.read_json(fac.FULL / "completed.json")["summary"])
    for method in ("posterior", "constant_noise"):
        p.verified_stage(abc.FULL / f"models/{method}_42")
    p.verified_stage(abc.R1 / "models/gate_42")

    train_csv = abc.PARENT / "prepared/train.csv"
    test_csv = abc.PARENT / "prepared/test.csv"
    validation_summary = fac.FULL / "summary/metrics_mean_sd.csv"
    required = [fac.FULL / "study.json", fac.FULL / "runtime.json", fac.FULL / "completed.json",
                train_csv, test_csv, validation_summary, p.ROOT / original["AP_evaluator"]]
    required += [checkpoint(method) for method in METHODS]
    own = list(Path(__file__).parent.glob("*.py"))
    own += [p.ROOT / "scripts/run_uncertainty_gate_test.cmd"]
    code_hashes = p.fingerprints(own)
    hashes = {**p.fingerprints(required), **code_hashes}
    return original, reference_study, factorial_study, hashes, code_hashes


def make_spec(original, hashes, code_hashes, smoke):
    spec = {k: v for k, v in original.items() if k != "frozen_inputs"}
    spec.update(
        version="uncertainty_gate_test_v1", smoke=smoke,
        methods=list(METHODS), train_seeds=[42],
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        samples_per_target=2 if smoke else 25,
        target_split="test", target_lengths=[5, 6, 7, 8, 9, 10],
        target_AP_quantiles=[0.25, 0.50, 0.75, 0.90], target_count=24,
        AP_tolerance_sensitivity=[0.025, 0.05, 0.10],
        checkpoint_policy="all frozen before reading test targets or results; no training or model selection",
        test_use="test attributes select fixed generation targets and score outputs; test sequences are never supplied to generators",
        generation_guidance=False, repair=False,
        scope="Held-out test-target inference evaluation of one frozen training seed; sampling SD is not training uncertainty",
        frozen_inputs=hashes, code_hashes=code_hashes,
    )
    return spec


def aggregate(metrics):
    fields = [key for key in metrics[0] if key not in ("method", "train_seed", "sample_seed", "generated_count")]
    rows = []
    for method in METHODS:
        pools = [row for row in metrics if row["method"] == method]
        for metric in fields:
            values = [float(row[metric]) for row in pools]
            rows.append({"method": method, "metric": metric,
                         "mean": statistics.mean(values),
                         "SD_between_sampling_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
                         "n_training_seeds": 1, "n_sampling_seeds": len(values)})
    return rows, fields


def validate_grid(metrics, spec):
    actual = [(row["method"], int(row["sample_seed"])) for row in metrics]
    expected = [(method, seed) for method in METHODS for seed in spec["sample_seeds"]]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Incomplete or duplicate frozen A-F test grid")
    expected_n = spec["target_count"] * spec["samples_per_target"]
    if any(int(row["generated_count"]) != expected_n for row in metrics):
        raise ValueError("Unequal candidate budget")
