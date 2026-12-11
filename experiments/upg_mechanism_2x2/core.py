"""Frozen bindings and hierarchical statistics for the UPG-Diff 2x2 ablation."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import core as ours_core
from experiments.mean_gate_multitrain import core as mean_core
from experiments.key_ablation_multitrain import core as key_core


NAME = "upg_mechanism_2x2_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")

METHODS = ("mean_static", "mean_gate", "posterior_static", "ours_up")
REFERENCE_METHODS = ("mean_gate", "posterior_static", "ours_up")
NEW_METHODS = ("mean_static",)
DISPLAY = {
    "mean_static": "Mean + static gate",
    "mean_gate": "Mean + dynamic gate",
    "posterior_static": "UP + static gate",
    "ours_up": "UPG-Diff: UP + dynamic gate",
}
FACTOR_LEVELS = {
    "mean_static": {"UP": False, "gate": "static"},
    "mean_gate": {"UP": False, "gate": "dynamic"},
    "posterior_static": {"UP": True, "gate": "static"},
    "ours_up": {"UP": True, "gate": "dynamic"},
}

TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)
SOURCE = mean_core.FULL
KEY_SOURCE = key_core.FULL
OURS_SOURCE = ours_core.FULL
TARGETS = ours_core.TARGETS
TRAIN = ours_core.TRAIN
PRETRAIN = ours_core.PRETRAIN
EVALUATOR = ours_core.EVALUATOR


def model_stage(root: Path, train_seed: int) -> Path:
    return Path(root) / "models" / f"mean_static_{train_seed}"


def checkpoint(root: Path, train_seed: int) -> Path:
    return model_stage(root, train_seed) / "best.pt"


def cache_stage(train_seed: int) -> Path:
    if int(train_seed) == 42:
        from experiments.ap_uncertainty_pilot import core as pilot_core
        return pilot_core.R1 / "cache"
    return ours_core.pipeline_root(OURS_SOURCE, int(train_seed)) / "cache"


def reference_pool(method: str, train_seed: int, sample_seed: int) -> Path:
    if method in ("mean_gate", "ours_up"):
        return SOURCE / f"generation/{method}_{train_seed}_{sample_seed}"
    if method == "posterior_static":
        return KEY_SOURCE / f"generation/{method}_{train_seed}_{sample_seed}"
    raise KeyError(method)


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    source = p.read_json(SOURCE / "study.json")
    key = p.read_json(KEY_SOURCE / "study.json")
    ours = p.read_json(OURS_SOURCE / "study.json")
    if source["smoke"] or key["smoke"] or ours["smoke"]:
        raise ValueError("A required parent study is a smoke study")
    if tuple(source["methods"]) != ("mean_gate", "ours_up"):
        raise ValueError("Unexpected Mean/Dynamic parent methods")
    if "posterior_static" not in tuple(key["methods"]):
        raise ValueError("UP + static parent is unavailable")
    for parent in (source, key, ours):
        if tuple(parent["train_seeds"]) != TRAIN_SEEDS:
            raise ValueError("Parent training-seed grid changed")
        if tuple(parent["sample_seeds"]) != SAMPLE_SEEDS:
            raise ValueError("Parent sampling-seed grid changed")
        if parent["target_split"] != "held-out test" or int(parent["target_count"]) != 24:
            raise ValueError("Parent held-out target protocol changed")
        p.verify_hashes(parent["frozen_inputs"])
        p.verify_hashes(parent["code_hashes"])
    for field in (
        "missing_rate", "mask_seed", "generator_epochs", "generator_lr",
        "weight_decay", "pretrain", "target_tolerance", "temperature",
        "validation_noise_seed",
    ):
        if not (source[field] == key[field] == ours[field]):
            raise ValueError(f"Parent protocols differ: {field}")

    required = [
        SOURCE / "study.json", KEY_SOURCE / "study.json", OURS_SOURCE / "study.json",
        TARGETS, TRAIN, PRETRAIN, EVALUATOR,
    ]
    required += _manifest_files(OURS_SOURCE / "protocol")
    for train_seed in TRAIN_SEEDS:
        required += _manifest_files(cache_stage(train_seed))
        for sample_seed in SAMPLE_SEEDS:
            for method in REFERENCE_METHODS:
                required += _manifest_files(reference_pool(method, train_seed, sample_seed))

    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if len(targets) != 24 or [row["target_id"] for row in targets] != expected_ids:
        raise ValueError("Held-out targets changed")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_upg_mechanism_2x2.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in (
        "ours_up_multitrain", "mean_gate_multitrain", "key_ablation_multitrain",
        "uncertainty_gate_factorial", "fixed_missing_labels",
    ):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    return source, bindings, code_hashes


def make_spec(source: dict, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    excluded = {
        "version", "smoke", "methods", "display_names", "train_seeds",
        "sample_seeds", "smoke_rows", "samples_per_target", "frozen_inputs",
        "code_hashes", "new_generator_runs", "reuse_frozen_seed42",
    }
    spec = {key: value for key, value in source.items() if key not in excluded}
    train_seeds = [42] if smoke else list(TRAIN_SEEDS)
    spec.update(
        version=NAME,
        smoke=bool(smoke),
        methods=list(METHODS),
        reference_methods=list(REFERENCE_METHODS),
        new_methods=list(NEW_METHODS),
        display_names=DISPLAY,
        factor_levels=FACTOR_LEVELS,
        train_seeds=train_seeds,
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else 256,
        smoke_rows=128 if smoke else None,
        samples_per_target=2 if smoke else 25,
        new_generator_runs=len(train_seeds),
        mean_static_definition=(
            "posterior mean AP with explicit missing reliability=1 and one learned scalar "
            "per condition, constant across samples, values, source, timestep and layer"
        ),
        factorial_design="UP absent/present x static/dynamic gate",
        statistical_unit="training seed; sampling seeds averaged within training seed",
        hierarchy=(
            "average sampling seeds within training seed, then mean and SD across training seeds"
        ),
        evaluation=(
            "same split, fixed 50% AP mask, paired posterior cache, held-out targets, frozen "
            "SoftAP evaluator, raw budget and sampling seeds"
        ),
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
    expected = {
        (method, int(train_seed), int(sample_seed))
        for method in METHODS
        for train_seed in spec["train_seeds"]
        for sample_seed in spec["sample_seeds"]
    }
    actual = {
        (row["method"], int(row["train_seed"]), int(row["sample_seed"])) for row in rows
    }
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate 2x2 grid")
    quota = int(spec["target_count"]) * int(spec["samples_per_target"])
    if any(int(row["generated_count"]) != quota for row in rows):
        raise ValueError("Unequal raw candidate budget")
    fields = [
        key for key in rows[0]
        if key not in ("method", "train_seed", "sample_seed", "generated_count")
    ]
    per_seed = []
    for method in METHODS:
        for train_seed in spec["train_seeds"]:
            pools = [
                row for row in rows
                if row["method"] == method and int(row["train_seed"]) == int(train_seed)
            ]
            if len(pools) != len(spec["sample_seeds"]):
                raise ValueError("Wrong number of sampling repeats")
            per_seed.append({
                "method": method,
                "train_seed": int(train_seed),
                "n_sampling_seeds": len(pools),
                **{
                    field: statistics.mean(float(row[field]) for row in pools)
                    for field in fields
                },
            })
    aggregate = []
    for method in METHODS:
        group = [row for row in per_seed if row["method"] == method]
        for field in fields:
            values = [float(row[field]) for row in group]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite metric")
            aggregate.append({
                "method": method,
                "metric": field,
                "n_training_seeds": len(values),
                "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                "mean": statistics.mean(values),
                "SD_between_training_seeds": (
                    statistics.stdev(values) if len(values) > 1 else 0.0
                ),
            })
    return per_seed, aggregate, fields
