"""Frozen protocol for the same-architecture, no-AP-imputation control."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import core as ours

NAME = "mask_dynamic_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / f"{NAME}_smoke"
FIXED = ours.FIXED
OURS = ours.FULL
MEAN = p.ROOT / "results/mean_gate_vs_ours_multitrain_v1"
METHODS = ("mask_dynamic", "mean_gate", "ours_up")
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)


def model_stage(root: Path, seed: int) -> Path:
    return Path(root) / "models" / f"mask_dynamic_{seed}"


def _stage_files(directory: Path) -> list[Path]:
    manifest = p.verified_stage(directory)
    return [directory / "completed.json", *(Path(x) for x in manifest["outputs"])]


def verify_inputs():
    parent = p.read_json(OURS / "study.json")
    comparison = p.read_json(MEAN / "study.json")
    audit = p.read_json(FIXED / "prepared/audit.json")
    if parent["smoke"] or comparison["smoke"]:
        raise ValueError("Formal parent must not be a smoke study")
    if (tuple(parent["train_seeds"]) != TRAIN_SEEDS
            or tuple(parent["sample_seeds"]) != SAMPLE_SEEDS
            or parent["target_count"] != 24 or parent["samples_per_target"] != 25
            or parent["generator_epochs"] != 100):
        raise ValueError("Unexpected frozen Ours-UP training/sampling protocol")
    if comparison["source_study"] != str(OURS.resolve()):
        raise ValueError("Mean-gate comparison has another Ours-UP source")
    for key in ("missing_rate", "mask_seed", "pretrain", "generator_lr", "weight_decay",
                "batch_size", "validation_noise_seed", "target_tolerance", "temperature"):
        if comparison[key] != parent[key]:
            raise ValueError(f"Parent protocol mismatch: {key}")
    if audit["row_counts"]["train"] != 128871 or audit["remaining_visible_train_AP"] != 48705:
        raise ValueError("Unexpected prepared train split or visible AP count")
    p.verify_hashes(parent["code_hashes"])
    p.verify_hashes(comparison["code_hashes"])
    required = [OURS / "study.json", MEAN / "study.json", FIXED / "study.json",
                ours.TARGETS, ours.TRAIN, FIXED / "prepared/valid.csv",
                ours.PRETRAIN, ours.EVALUATOR]
    required += _stage_files(FIXED / "prepared")
    required += _stage_files(OURS / "protocol")
    for arm in ("mean_gate", "ours_up"):
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                required += _stage_files(MEAN / f"generation/{arm}_{train_seed}_{sample_seed}")
    targets = p.read_json(ours.TARGETS)
    if len(targets) != 24 or [x["target_id"] for x in targets] != [
            f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]:
        raise ValueError("Unexpected held-out test targets")
    train = p.read_csv(ours.TRAIN)
    if len(train) != 128871 or sum(int(float(r["has_ap"])) for r in train) != 48705:
        raise ValueError("Prepared training rows differ from frozen mask")
    if any(r["ap_norm"] not in ("", None) for r in train if int(float(r["has_ap"])) == 0):
        raise ValueError("A hidden AP label is still accessible")
    here = Path(__file__).parent
    own = sorted(here.glob("*.py")) + [p.ROOT / "scripts/run_mask_dynamic_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    imported = []
    for package in ("fixed_missing_labels", "ours_up_multitrain", "mean_gate_multitrain",
                    "ap_uncertainty_pilot", "uncertainty_gate_factorial"):
        imported += sorted((p.ROOT / "experiments" / package).glob("*.py"))
    imported += [p.ROOT / name for name in p.SOURCE_FILES]
    code_hashes = p.fingerprints([*own, *imported])
    bindings = {**p.fingerprints(required), **code_hashes}
    return parent, bindings, code_hashes


def make_spec(parent: dict, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    excluded = {"frozen_inputs", "code_hashes", "runtime", "methods", "display_names",
                "train_seeds", "sample_seeds", "posterior_seeds", "pipeline_pairing",
                "reuse_frozen_seed42", "new_posterior_runs", "new_generator_runs",
                "posterior_epochs", "posterior_lr", "condition_noise_seed_base",
                "reliability_permutations", "repetition_scope"}
    spec = {key: value for key, value in parent.items() if key not in excluded}
    spec.update(
        version=NAME, smoke=smoke, methods=["mask_dynamic"] if smoke else list(METHODS),
        train_seeds=[42] if smoke else list(TRAIN_SEEDS),
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        generator_epochs=1 if smoke else 100, batch_size=32 if smoke else parent["batch_size"],
        smoke_rows=128 if smoke else None, samples_per_target=2 if smoke else 25,
        posterior_required=False, new_generator_runs=1 if smoke else 3,
        comparison_question="Does AP completion improve generation under the identical dynamic-gate architecture?",
        missing_AP_condition={"value": 0.0, "reliability": 0.0, "source": "UNKNOWN"},
        observed_AP_condition={"value": "true AP", "reliability": 1.0, "source": "OBSERVED"},
        inference_AP_condition="user target; same observed-source convention as Ours-UP",
        checkpoint_selection="minimum fixed-noise validation masked-token CE",
        hierarchy="average sampling seeds within each training seed, then mean/SD across training seeds",
        repetition_scope="three independently initialized generator training runs; no AP posterior fitted",
        evaluation="same targets, frozen SoftAP, novelty rule and raw budget as parent arms",
        frozen_inputs=bindings, code_hashes=code_hashes,
    )
    return spec


def bind_study(root: Path, spec: dict) -> None:
    root = Path(root)
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError("Study inputs/code changed; use a new result version")
    else:
        if root.exists() and any(x.name != "run.lock" for x in root.iterdir()):
            raise ValueError("Nonempty, unbound result directory")
        p.dump(path, spec)


def hierarchical_summary(rows: list[dict], spec: dict):
    expected = {(m, t, s) for m in spec["methods"] for t in spec["train_seeds"]
                for s in spec["sample_seeds"]}
    actual = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Incomplete or duplicate method/training/sampling grid")
    quota = spec["target_count"] * spec["samples_per_target"]
    if any(int(r["generated_count"]) != quota for r in rows):
        raise ValueError("Unequal raw candidate budget")
    fields = [k for k in rows[0] if k not in ("method", "train_seed", "sample_seed", "generated_count")]
    per_seed = []
    for method in spec["methods"]:
        for seed in spec["train_seeds"]:
            pools = [r for r in rows if r["method"] == method and int(r["train_seed"]) == seed]
            per_seed.append({"method": method, "train_seed": seed,
                             "n_sampling_seeds": len(pools),
                             **{f: statistics.mean(float(r[f]) for r in pools) for f in fields}})
    aggregate = []
    for method in spec["methods"]:
        for field in fields:
            values = [float(r[field]) for r in per_seed if r["method"] == method]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Non-finite metric")
            aggregate.append({"method": method, "metric": field,
                              "n_training_seeds": len(values),
                              "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                              "mean": statistics.mean(values),
                              "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0})
    return per_seed, aggregate, fields
