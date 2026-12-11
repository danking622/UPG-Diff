"""Frozen bindings and hierarchical statistics for the key UPG-Diff ablation."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import core as ours_core
from experiments.mean_gate_multitrain import core as mean_core
from experiments.uncertainty_gate_factorial import core as factor_core


NAME = "key_ablation_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")

METHODS = ("mean_gate", "ours_up", "shuffled_dynamic", "posterior_static")
REFERENCE_METHODS = ("mean_gate", "ours_up")
NEW_METHODS = ("shuffled_dynamic", "posterior_static")
DISPLAY = {
    "mean_gate": "Mean + dynamic gate",
    "ours_up": "UPG-Diff: correct uncertainty + dynamic gate",
    "shuffled_dynamic": "Shuffled uncertainty + dynamic gate",
    "posterior_static": "Correct uncertainty + static gate",
}
CONFIG = {
    "shuffled_dynamic": ("shuffled", "dynamic"),
    "posterior_static": ("posterior", "static"),
}

TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
SOURCE = mean_core.FULL
OURS_SOURCE = ours_core.FULL
FACTORIAL = factor_core.FULL
TARGETS = OURS_SOURCE / "protocol/targets.json"
TRAIN = ours_core.TRAIN
PRETRAIN = ours_core.PRETRAIN
EVALUATOR = ours_core.EVALUATOR


def model_stage(root: Path, method: str, train_seed: int) -> Path:
    return Path(root) / "models" / f"{method}_{train_seed}"


def reuse_seed42(spec: dict, train_seed: int) -> bool:
    return bool(spec["reuse_factorial_seed42"] and int(train_seed) == 42)


def checkpoint(root: Path, spec: dict, method: str, train_seed: int) -> Path:
    if method not in NEW_METHODS:
        raise KeyError(method)
    if reuse_seed42(spec, train_seed):
        return FACTORIAL / f"models/{method}_42/best.pt"
    return model_stage(root, method, train_seed) / "best.pt"


def cache_stage(train_seed: int) -> Path:
    if int(train_seed) == 42:
        from experiments.ap_uncertainty_pilot import core as pilot_core
        return pilot_core.R1 / "cache"
    return ours_core.pipeline_root(OURS_SOURCE, int(train_seed)) / "cache"


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    source = p.read_json(SOURCE / "study.json")
    ours = p.read_json(OURS_SOURCE / "study.json")
    factorial = p.read_json(FACTORIAL / "study.json")
    if source["smoke"] or ours["smoke"] or factorial["smoke"]:
        raise ValueError("A required parent study is a smoke study")
    if tuple(source["methods"]) != REFERENCE_METHODS:
        raise ValueError("Unexpected Mean-gate/UPG-Diff source methods")
    if tuple(source["train_seeds"]) != TRAIN_SEEDS or tuple(source["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected formal multi-training-seed grid")
    if source["target_split"] != "held-out test" or int(source["target_count"]) != 24:
        raise ValueError("Unexpected held-out target protocol")
    if tuple(factorial["train_seeds"]) != (42,):
        raise ValueError("Seed-42 factorial source changed")
    if not set(NEW_METHODS).issubset(set(factorial["methods"])):
        raise ValueError("Required seed-42 factorial checkpoints are unavailable")
    for key in ("missing_rate", "mask_seed", "generator_epochs", "generator_lr",
                "weight_decay", "pretrain", "target_tolerance", "temperature",
                "validation_noise_seed"):
        if source[key] != factorial[key]:
            raise ValueError(f"Factorial and formal protocol differ: {key}")
    p.verify_hashes(source["frozen_inputs"])
    p.verify_hashes(source["code_hashes"])
    p.verify_hashes(factorial["frozen_inputs"])
    p.verify_hashes(factorial["code_hashes"])

    required = [SOURCE / "study.json", OURS_SOURCE / "study.json", FACTORIAL / "study.json",
                TARGETS, TRAIN, PRETRAIN, EVALUATOR]
    required += _manifest_files(OURS_SOURCE / "protocol")
    for method in NEW_METHODS:
        required += _manifest_files(FACTORIAL / f"models/{method}_42")
    for train_seed in (123, 2026):
        required += _manifest_files(cache_stage(train_seed))
    for method in REFERENCE_METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                required += _manifest_files(SOURCE / f"generation/{method}_{train_seed}_{sample_seed}")

    targets = p.read_json(TARGETS)
    if len(targets) != 24:
        raise ValueError("Held-out target bank must contain 24 targets")
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [item["target_id"] for item in targets] != expected_ids:
        raise ValueError("Held-out target IDs changed")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_key_ablation_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("ours_up_multitrain", "mean_gate_multitrain", "uncertainty_gate_factorial"):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    return source, factorial, bindings, code_hashes


def make_spec(source: dict, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    excluded = {"version", "smoke", "methods", "display_names", "train_seeds",
                "sample_seeds", "smoke_rows", "samples_per_target", "frozen_inputs",
                "code_hashes", "new_generator_runs", "reuse_frozen_seed42"}
    spec = {key: value for key, value in source.items() if key not in excluded}
    train_seeds = [123] if smoke else list(TRAIN_SEEDS)
    spec.update(
        version=NAME,
        smoke=bool(smoke),
        methods=list(METHODS),
        reference_methods=list(REFERENCE_METHODS),
        new_methods=list(NEW_METHODS),
        display_names=DISPLAY,
        train_seeds=train_seeds,
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else 256,
        smoke_rows=128 if smoke else None,
        samples_per_target=2 if smoke else 25,
        reuse_factorial_seed42=not smoke,
        new_generator_runs=2 if smoke else 4,
        condition_noise_seed_base=730000000,
        uncertainty_permutation_seed_base=740000000,
        static_gate=("one learned scalar per condition, constant over samples, values, "
                     "diffusion timesteps and network layers"),
        shuffled_control=("within-epoch permutation of missing-sample sigma; preserves the exact "
                          "sigma multiset and uses matched epsilon"),
        primary_contrasts=["ours_up_minus_mean_gate", "ours_up_minus_shuffled_dynamic",
                           "ours_up_minus_posterior_static"],
        statistical_unit="training seed; sampling seeds are averaged within training seed",
        hierarchy="average sampling seeds within training seed, then mean and SD across training seeds",
        evaluation=("same fixed split, 50% AP mask, independent posterior per training seed, "
                    "held-out targets, frozen evaluator, raw budget and sampling seeds"),
        frozen_inputs=bindings,
        code_hashes=code_hashes,
    )
    return spec


def bind_study(directory: Path, spec: dict) -> None:
    directory = Path(directory)
    study = directory / "study.json"
    if study.exists():
        if p.read_json(study) != spec:
            raise ValueError(f"Study changed: {directory}")
    else:
        if directory.exists() and any(path.name != "run.lock" for path in directory.iterdir()):
            raise ValueError(f"Unbound nonempty study directory: {directory}")
        p.dump(study, spec)


def hierarchical_summary(rows: list[dict], spec: dict):
    expected = {(method, int(train_seed), int(sample_seed))
                for method in METHODS for train_seed in spec["train_seeds"]
                for sample_seed in spec["sample_seeds"]}
    actual = {(row["method"], int(row["train_seed"]), int(row["sample_seed"])) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate method/train-seed/sample-seed grid")
    quota = int(spec["target_count"]) * int(spec["samples_per_target"])
    if any(int(row["generated_count"]) != quota for row in rows):
        raise ValueError("Unequal raw candidate budget")
    fields = [key for key in rows[0]
              if key not in ("method", "train_seed", "sample_seed", "generated_count")]
    per_seed = []
    for method in METHODS:
        for train_seed in spec["train_seeds"]:
            pools = [row for row in rows
                     if row["method"] == method and int(row["train_seed"]) == int(train_seed)]
            if len(pools) != len(spec["sample_seeds"]):
                raise ValueError("Wrong number of sampling repeats")
            per_seed.append({
                "method": method,
                "train_seed": int(train_seed),
                "n_sampling_seeds": len(pools),
                **{field: statistics.mean(float(row[field]) for row in pools) for field in fields},
            })
    aggregate = []
    for method in METHODS:
        method_rows = [row for row in per_seed if row["method"] == method]
        for field in fields:
            values = [float(row[field]) for row in method_rows]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite hierarchical metric")
            aggregate.append({
                "method": method,
                "metric": field,
                "n_training_seeds": len(values),
                "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                "mean": statistics.mean(values),
                "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
            })
    return per_seed, aggregate, fields

