"""Read-only bindings and hierarchical statistics for the final main comparison."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


NAME = "pepmorph_final_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")

METHODS = ("hard", "concat", "mean_gate", "pepmorph_adapted", "ours_up")
DISPLAY = {
    "hard": "Hard imputation",
    "concat": "Reliability concat",
    "mean_gate": "Mean-gate",
    "pepmorph_adapted": "PepMorph (adapted)",
    "ours_up": "Ours-UP",
}
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)

PEPMORPH = p.ROOT / "results/pepmorph_baseline_v1"
OURS = p.ROOT / "results/ours_up_multitrain_v1"
MEAN = p.ROOT / "results/mean_gate_vs_ours_multitrain_v1"
FIXED = p.ROOT / "results/fixed_missing_labels_v1"
TARGETS = OURS / "protocol/targets.json"
TRAIN = FIXED / "prepared/train.csv"
EVALUATOR = p.ROOT / "checkpoints/soft_ap_guide/soft_ap_guide_best.pt"


def checkpoint(train_seed: int) -> Path:
    return PEPMORPH / f"models/pepmorph_{train_seed}/best.pt"


def source_arm(method: str, train_seed: int, sample_seed: int, root: Path) -> Path:
    if method in ("hard", "concat", "ours_up"):
        return OURS / f"generation/{method}_{train_seed}_{sample_seed}"
    if method == "mean_gate":
        return MEAN / f"generation/{method}_{train_seed}_{sample_seed}"
    if method == "pepmorph_adapted":
        return Path(root) / f"generation/{method}_{train_seed}_{sample_seed}"
    raise KeyError(method)


def _stage_files(directory: Path) -> list[Path]:
    record = p.verified_stage(directory)
    return [directory / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    """Verify formal parents without importing torch or loading a checkpoint."""
    pep = p.read_json(PEPMORPH / "study.json")
    ours = p.read_json(OURS / "study.json")
    mean = p.read_json(MEAN / "study.json")
    if pep["smoke"] or ours["smoke"] or mean["smoke"]:
        raise ValueError("A formal parent study was replaced by a smoke study")
    if tuple(pep["train_seeds"]) != TRAIN_SEEDS or pep["epochs"] != 250:
        raise ValueError("Expected three frozen 250-epoch PepMorph checkpoints")
    if tuple(ours["train_seeds"]) != TRAIN_SEEDS or tuple(ours["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected Ours-UP training/sampling seed grid")
    if tuple(mean["train_seeds"]) != TRAIN_SEEDS or tuple(mean["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected Mean-gate training/sampling seed grid")
    if ours["missing_rate"] != 0.5 or mean["missing_rate"] != 0.5:
        raise ValueError("The final comparison requires the frozen 50% AP mask")
    if ours["target_count"] != 24 or ours["samples_per_target"] != 25:
        raise ValueError("Unexpected held-out target bank or candidate budget")
    if p.digest(TARGETS) != p.digest(MEAN / "protocol/targets.json"):
        raise ValueError("Mean-gate and Ours-UP target banks differ")

    required = [
        PEPMORPH / "study.json", OURS / "study.json", MEAN / "study.json",
        TARGETS, TRAIN, EVALUATOR,
    ]
    for seed in TRAIN_SEEDS:
        required += _stage_files(PEPMORPH / f"models/pepmorph_{seed}")
        for sample_seed in SAMPLE_SEEDS:
            for method in ("hard", "concat", "ours_up"):
                required += _stage_files(OURS / f"generation/{method}_{seed}_{sample_seed}")
            required += _stage_files(MEAN / f"generation/mean_gate_{seed}_{sample_seed}")

    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [item["target_id"] for item in targets] != expected_ids:
        raise ValueError("Unexpected final held-out target IDs")
    train_sequences = {row["peptide"] for row in p.read_csv(TRAIN)}
    if {item["reference"]["peptide"] for item in targets} & train_sequences:
        raise ValueError("A held-out target reference occurs in training")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_pepmorph_final_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("pepmorph_baseline", "ours_up_multitrain", "mean_gate_multitrain",
                    "fixed_missing_labels", "ap_uncertainty_pilot", "uncertainty_gate_factorial"):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    code_hashes = p.fingerprints(own)
    bindings = {**p.fingerprints(required), **p.fingerprints(dependencies), **code_hashes}
    return pep, ours, mean, bindings, code_hashes


def make_spec(parents, bindings: dict, code_hashes: dict, smoke: bool) -> dict:
    pep, ours, _mean = parents
    return {
        "version": NAME,
        "smoke": bool(smoke),
        "methods": list(METHODS),
        "display_names": DISPLAY,
        "train_seeds": [42] if smoke else list(TRAIN_SEEDS),
        "sample_seeds": [51] if smoke else list(SAMPLE_SEEDS),
        "samples_per_target": 2 if smoke else 25,
        "target_count": 24,
        "target_split": "held-out test",
        "missing_rate": 0.5,
        "target_tolerance": float(ours["target_tolerance"]),
        "AP_tolerance_sensitivity": list(ours["AP_tolerance_sensitivity"]),
        "temperature": float(pep["temperature"]),
        "raw_candidates_per_formal_pool": 600,
        "pepmorph_checkpoint_epochs": 250,
        "pepmorph_training": "reuse frozen random-initialized checkpoints; no new training",
        "pepmorph_test_condition": "the same eight target attributes used by the frozen adapted CVAE",
        "sampling": "conditional-prior sampling; exact target length; no guidance, rejection, refill or repair",
        "evaluation": "same 24 targets, sampling seeds, raw budget, SoftAP proxy and novelty rule for all methods",
        "statistical_unit": "training seed; average sampling seeds within each training seed first",
        "architecture_compute_scope": "task-level benchmark; architectures and training compute are not matched",
        "new_training_runs": 0,
        "new_pepmorph_candidate_pools": 1 if smoke else 9,
        "frozen_inputs": bindings,
        "code_hashes": code_hashes,
    }


def bind_study(directory: Path, spec: dict) -> None:
    study = Path(directory) / "study.json"
    if study.exists():
        if p.read_json(study) != spec:
            raise ValueError(f"Study changed: {directory}")
    else:
        if directory.exists() and any(path.name != "run.lock" for path in directory.iterdir()):
            raise ValueError(f"Unbound nonempty study directory: {directory}")
        p.dump(study, spec)


def hierarchical_summary(rows: list[dict], spec: dict):
    expected = {(method, int(seed), int(sample)) for method in METHODS
                for seed in spec["train_seeds"] for sample in spec["sample_seeds"]}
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
            pools = [row for row in rows if row["method"] == method
                     and int(row["train_seed"]) == int(train_seed)]
            per_seed.append({
                "method": method,
                "train_seed": train_seed,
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

