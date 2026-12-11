"""Frozen protocol bindings and hierarchical statistics."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import core as source


NAME = "mean_gate_vs_ours_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
SOURCE = source.FULL
GATE = p.ROOT / "results/gate_r1_v1"
METHODS = ("mean_gate", "ours_up")
DISPLAY = {"mean_gate": "Mean-gate", "ours_up": "Ours-UP"}
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)


def model_stage(root: Path, train_seed: int) -> Path:
    return Path(root) / "models" / f"mean_gate_{train_seed}"


def checkpoint(root: Path, train_seed: int) -> Path:
    if train_seed == 42:
        return GATE / "models/gate_42/best.pt"
    return model_stage(root, train_seed) / "best.pt"


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    src = p.read_json(SOURCE / "study.json")
    gate = p.read_json(GATE / "study.json")
    if src["smoke"] or gate["smoke"]:
        raise ValueError("A required parent is a smoke study")
    if tuple(src["train_seeds"]) != TRAIN_SEEDS or tuple(src["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected frozen multi-training grid")
    if src["target_split"] != "held-out test" or src["target_count"] != 24:
        raise ValueError("Unexpected frozen target protocol")
    for key in ("missing_rate", "mask_seed", "generator_epochs", "batch_size",
                "generator_lr", "weight_decay", "pretrain", "target_tolerance",
                "temperature", "validation_noise_seed"):
        if src[key] != gate[key]:
            raise ValueError(f"Mean-gate seed=42 and multi-seed protocol differ: {key}")
    p.verify_hashes(src["frozen_inputs"])
    p.verify_hashes(src["code_hashes"])
    p.verify_hashes(gate["frozen_inputs"])

    required = [SOURCE / "study.json", GATE / "study.json", source.TARGETS,
                source.TRAIN, source.PRETRAIN, source.EVALUATOR]
    required += _manifest_files(SOURCE / "protocol")
    required += _manifest_files(GATE / "models/gate_42")
    for train_seed in (123, 2026):
        required += _manifest_files(source.pipeline_root(SOURCE, train_seed) / "cache")
    for train_seed in TRAIN_SEEDS:
        for sample_seed in SAMPLE_SEEDS:
            required += _manifest_files(SOURCE / f"generation/ours_up_{train_seed}_{sample_seed}")

    targets = p.read_json(source.TARGETS)
    if len(targets) != 24:
        raise ValueError("Held-out target bank must contain 24 targets")
    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_mean_gate_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    code_hashes = p.fingerprints(own)
    bindings = {**p.fingerprints(required), **code_hashes}
    return src, gate, bindings, code_hashes


def make_spec(src: dict, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    excluded = {"version", "smoke", "methods", "display_names", "train_seeds",
                "sample_seeds", "smoke_rows", "samples_per_target", "frozen_inputs",
                "code_hashes", "new_generator_runs", "reuse_frozen_seed42"}
    spec = {key: value for key, value in src.items() if key not in excluded}
    train_seeds = [123] if smoke else list(TRAIN_SEEDS)
    spec.update(
        version=NAME, smoke=bool(smoke), methods=list(METHODS), display_names=DISPLAY,
        train_seeds=train_seeds, sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        generator_epochs=1 if smoke else 100, batch_size=32 if smoke else 256,
        smoke_rows=128 if smoke else None, samples_per_target=2 if smoke else 25,
        reuse_frozen_seed42=not smoke, new_generator_runs=1 if smoke else 2,
        source_study=str(SOURCE.resolve()),
        comparison_question="Does posterior perturbation improve over posterior mean under the same learned gate?",
        statistical_unit="training seed; sampling seeds are averaged within training seed",
        frozen_inputs=bindings, code_hashes=code_hashes,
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
    expected = {(m, int(t), int(s)) for m in METHODS for t in spec["train_seeds"]
                for s in spec["sample_seeds"]}
    actual = {(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate method/train-seed/sample-seed grid")
    quota = int(spec["target_count"]) * int(spec["samples_per_target"])
    if any(int(r["generated_count"]) != quota for r in rows):
        raise ValueError("Unequal raw generation budget")
    fields = [key for key in rows[0]
              if key not in ("method", "train_seed", "sample_seed", "generated_count")]
    per_seed = []
    for method in METHODS:
        for train_seed in spec["train_seeds"]:
            pools = [r for r in rows if r["method"] == method and int(r["train_seed"]) == train_seed]
            per_seed.append({"method": method, "train_seed": train_seed,
                             "n_sampling_seeds": len(pools),
                             **{f: statistics.mean(float(r[f]) for r in pools) for f in fields}})
    aggregate = []
    for method in METHODS:
        method_rows = [r for r in per_seed if r["method"] == method]
        for field in fields:
            values = [float(r[field]) for r in method_rows]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Nonfinite hierarchical metric")
            aggregate.append({"method": method, "metric": field,
                              "n_training_seeds": len(values),
                              "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                              "mean": statistics.mean(values),
                              "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0})
    return per_seed, aggregate, fields

