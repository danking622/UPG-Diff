"""Frozen inputs and training-seed-level statistics for Fixed-sigma + Dynamic."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.key_ablation_multitrain import core as key
from experiments.ours_up_multitrain import core as ours


NAME = "fixed_sigma_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
METHOD = "fixed_sigma"
REFERENCE_METHODS = ("mean_gate", "shuffled_dynamic", "ours_up")
METHODS = ("mean_gate", METHOD, "shuffled_dynamic", "ours_up")
DISPLAY = {
    "mean_gate": "Mean + Dynamic",
    METHOD: "Fixed-sigma + Dynamic",
    "shuffled_dynamic": "Shuffle-sigma + Dynamic",
    "ours_up": "UPG-Diff",
}
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
KEY = key.FULL
OURS = ours.FULL
TARGETS = key.TARGETS
TRAIN = key.TRAIN
PRETRAIN = key.PRETRAIN
EVALUATOR = key.EVALUATOR


def model_stage(root: Path, seed: int) -> Path:
    return Path(root) / "models" / f"{METHOD}_{seed}"


def cache_stage(seed: int) -> Path:
    return key.cache_stage(seed)


def _stage_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *(Path(name) for name in record["outputs"])]


def verify_inputs():
    parent = p.read_json(KEY / "study.json")
    source = p.read_json(OURS / "study.json")
    if parent["smoke"] or source["smoke"]:
        raise ValueError("Formal parent study required")
    if (tuple(parent["train_seeds"]) != TRAIN_SEEDS
            or tuple(parent["sample_seeds"]) != SAMPLE_SEEDS
            or int(parent["target_count"]) != 24
            or int(parent["samples_per_target"]) != 25
            or int(parent["generator_epochs"]) != 100):
        raise ValueError("Unexpected frozen three-seed generation protocol")
    if not set(REFERENCE_METHODS).issubset(parent["methods"]):
        raise ValueError("Mean, shuffled and UPG-Diff references are incomplete")
    for name in ("missing_rate", "mask_seed", "generator_epochs", "batch_size",
                 "generator_lr", "weight_decay", "pretrain", "AP_evaluator",
                 "target_tolerance", "temperature", "validation_noise_seed",
                 "condition_noise_seed_base"):
        if parent[name] != source[name]:
            raise ValueError(f"Parent protocol mismatch: {name}")
    audit = parent["protocol_audit"]
    if (audit["train_rows"] != 128871 or audit["hidden_observed_AP"] != 48704
            or audit["originally_observed_train_AP"] != 97409):
        raise ValueError("Frozen 50% AP-missing split changed")
    p.verify_hashes(parent["frozen_inputs"])
    p.verify_hashes(parent["code_hashes"])

    required = [KEY / "study.json", OURS / "study.json", TARGETS, TRAIN,
                PRETRAIN, EVALUATOR, KEY / "runtime.json"]
    required += _stage_files(OURS / "protocol")
    required += _stage_files(KEY / "summary")
    for seed in TRAIN_SEEDS:
        required += _stage_files(cache_stage(seed))
    for method in REFERENCE_METHODS:
        for seed in TRAIN_SEEDS:
            for sample in SAMPLE_SEEDS:
                required += _stage_files(KEY / f"generation/{method}_{seed}_{sample}")
    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [item["target_id"] for item in targets] != expected_ids:
        raise ValueError("Held-out target bank changed")

    here = Path(__file__).parent
    own = sorted(here.glob("*.py")) + [p.ROOT / "scripts/run_fixed_sigma_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("fixed_missing_labels", "ap_uncertainty_pilot",
                    "ours_up_multitrain", "key_ablation_multitrain",
                    "uncertainty_gate_factorial"):
        dependencies += sorted((p.ROOT / "experiments" / package).glob("*.py"))
    dependencies += [p.ROOT / name for name in p.SOURCE_FILES]
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    return parent, bindings, code_hashes


def make_spec(parent: dict, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    excluded = {"version", "smoke", "methods", "reference_methods", "new_methods",
                "display_names", "train_seeds", "sample_seeds", "smoke_rows",
                "samples_per_target", "frozen_inputs", "code_hashes",
                "new_generator_runs", "reuse_factorial_seed42", "static_gate",
                "shuffled_control", "primary_contrasts"}
    spec = {name: value for name, value in parent.items() if name not in excluded}
    spec.update(
        version=NAME,
        smoke=bool(smoke),
        methods=[METHOD] if smoke else list(METHODS),
        reference_methods=[] if smoke else list(REFERENCE_METHODS),
        display_names=DISPLAY,
        train_seeds=[123] if smoke else list(TRAIN_SEEDS),
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else parent["batch_size"],
        smoke_rows=128 if smoke else None,
        samples_per_target=2 if smoke else 25,
        new_generator_runs=1 if smoke else 3,
        new_posterior_runs=0,
        comparison_question="Does sample-specific posterior scale outperform variance-matched constant AP noise?",
        repetition_scope="three new generator initializations paired with three frozen posterior caches",
        fixed_sigma_definition="sqrt(mean(ap_std**2)) on all training rows with has_ap=False, per posterior seed, before clipping",
        AP_noise_application="training missing AP only; matched epsilon and epoch seed; clip to [0,1]",
        validation_input="posterior mean without perturbation; missing AP reliability=1",
        checkpoint_selection="minimum fixed-noise validation masked-token CE",
        statistical_unit="training seed; average three sampling seeds first",
        evaluation="same held-out targets, SoftAP, strict novelty and raw budget as frozen references",
        frozen_inputs=bindings,
        code_hashes=code_hashes,
    )
    return spec


def bind_study(root: Path, spec: dict) -> None:
    key.bind_study(root, spec)


def hierarchical_summary(rows: list[dict], spec: dict):
    expected = {(method, int(seed), int(sample)) for method in spec["methods"]
                for seed in spec["train_seeds"] for sample in spec["sample_seeds"]}
    actual = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Incomplete or duplicate method/train/sampling grid")
    budget = spec["target_count"] * spec["samples_per_target"]
    if any(int(r["generated_count"]) != budget for r in rows):
        raise ValueError("Unequal raw candidate budget")
    fields = [name for name in rows[0]
              if name not in ("method", "train_seed", "sample_seed", "generated_count")]
    per_seed = []
    for method in spec["methods"]:
        for seed in spec["train_seeds"]:
            pools = [r for r in rows if r["method"] == method and int(r["train_seed"]) == seed]
            per_seed.append({"method": method, "train_seed": seed,
                             "n_sampling_seeds": len(pools),
                             **{name: statistics.mean(float(r[name]) for r in pools)
                                for name in fields}})
    aggregate = []
    for method in spec["methods"]:
        for name in fields:
            values = [float(r[name]) for r in per_seed if r["method"] == method]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite metric")
            aggregate.append({"method": method, "metric": name,
                              "n_training_seeds": len(values),
                              "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                              "mean": statistics.mean(values),
                              "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0})
    return per_seed, aggregate, fields
