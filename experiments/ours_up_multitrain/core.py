"""Tensor-free protocol checks and hierarchical statistics."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


NAME = "ours_up_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
METHODS = ("hard", "concat", "ours_up")
DISPLAY = {
    "hard": "Hard imputation",
    "concat": "Reliability concat",
    "ours_up": "Ours-UP",
}
TRAIN_SEEDS = (42, 123, 2026)
POSTERIOR_SEEDS = {42: 20260910, 123: 20260911, 2026: 20260912}
SAMPLE_SEEDS = (51, 52, 53)

FIXED = p.ROOT / "results/fixed_missing_labels_v1"
PILOT = p.ROOT / "results/ap_uncertainty_pilot_v1"
MAIN = p.ROOT / "results/ours_up_main_comparison_v1"
TEST = p.ROOT / "results/uncertainty_gate_test_v1"
TARGETS = TEST / "prepared/targets.json"
TRAIN = FIXED / "prepared/train.csv"
PRETRAIN = p.ROOT / "checkpoints/pretrain_diffusion.pt"
EVALUATOR = p.ROOT / "checkpoints/soft_ap_guide/soft_ap_guide_best.pt"


def pipeline_root(root: Path, train_seed: int) -> Path:
    return Path(root) / "pipelines" / f"train_{train_seed}"


def model_stage(root: Path, method: str, train_seed: int) -> Path:
    return Path(root) / "models" / f"{method}_{train_seed}"


def reused_seed42(spec: dict, train_seed: int) -> bool:
    return bool(spec["reuse_frozen_seed42"] and train_seed == 42)


def checkpoint(root: Path, spec: dict, method: str, train_seed: int) -> Path:
    if reused_seed42(spec, train_seed):
        if method in ("hard", "concat"):
            return FIXED / f"models/{method}_42/best.pt"
        if method == "ours_up":
            return PILOT / "models/posterior_42/best.pt"
    return model_stage(root, method, train_seed) / "best.pt"


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def verify_inputs():
    fixed = p.read_json(FIXED / "study.json")
    pilot = p.read_json(PILOT / "study.json")
    main = p.read_json(MAIN / "study.json")
    test = p.read_json(TEST / "study.json")
    if any(spec["smoke"] for spec in (fixed, pilot, main, test)):
        raise ValueError("A required parent is a smoke study")
    if fixed["missing_rate"] != 0.5 or fixed["mask_seed"] != 20260909:
        raise ValueError("Frozen 50% missing-label protocol changed")
    if tuple(main["methods"]) != ("mask_only", "hard", "concat", "pepmorph_adapted", "ours_up"):
        raise ValueError("Unexpected unified main comparison")
    if tuple(main["sample_seeds"]) != SAMPLE_SEEDS or main["target_split"] != "held-out test":
        raise ValueError("Main comparison sampling protocol changed")
    if tuple(test["sample_seeds"]) != SAMPLE_SEEDS or test["target_split"] != "test":
        raise ValueError("Held-out target protocol changed")
    for spec in (fixed, pilot, main, test):
        p.verify_hashes(spec["frozen_inputs"])

    stages = [
        FIXED / "prepared", FIXED / "posterior", FIXED / "cache",
        FIXED / "models/hard_42", FIXED / "models/concat_42",
        PILOT / "models/posterior_42", TEST / "prepared",
    ]
    required = [
        FIXED / "study.json", PILOT / "study.json", MAIN / "study.json", TEST / "study.json",
        TARGETS, TRAIN, PRETRAIN, EVALUATOR,
    ]
    for stage in stages:
        required += _manifest_files(stage)
    for method in METHODS:
        for sample_seed in SAMPLE_SEEDS:
            required += _manifest_files(MAIN / f"generation/{method}_42_{sample_seed}")

    raw = [r for r in p.read_csv(p.ROOT / "data/processed/train.csv")
           if 1 <= p.number(r, "length") <= 10]
    expected_hidden = p.missing_sequences(raw, 0.5, 20260909)
    actual_hidden = {r["peptide"] for r in p.read_csv(FIXED / "prepared/hidden_sequences.csv")}
    if actual_hidden != expected_hidden:
        raise ValueError("Frozen 50% missing-label list changed")
    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [x["target_id"] for x in targets] != expected_ids:
        raise ValueError("Unexpected held-out target bank")
    if {x["reference"]["peptide"] for x in targets} & {r["peptide"] for r in raw}:
        raise ValueError("Held-out reference sequence overlaps training")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_ours_up_multitrain.cmd"]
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
        "train_rows": len(raw),
        "originally_observed_train_AP": sum(int(float(r["has_ap"])) for r in raw),
        "hidden_observed_AP": len(expected_hidden),
        "missing_fraction_of_originally_observed": len(expected_hidden) /
        sum(int(float(r["has_ap"])) for r in raw),
        "mask_is_identical_across_pipeline_repetitions": True,
        "held_out_target_count": len(targets),
        "exact_target_train_overlap": 0,
    }
    return fixed, pilot, main, test, bindings, code_hashes, audit


def make_spec(parents, bindings, code_hashes, audit, smoke: bool) -> dict:
    fixed, _pilot, _main, _test = parents
    excluded = {"frozen_inputs", "runtime", "methods", "train_seeds", "sample_seeds", "posterior_seed"}
    spec = {key: value for key, value in fixed.items() if key not in excluded}
    train_seeds = [42, 123] if smoke else list(TRAIN_SEEDS)
    spec.update(
        version=NAME,
        smoke=bool(smoke),
        methods=list(METHODS),
        display_names=DISPLAY,
        train_seeds=train_seeds,
        posterior_seeds={str(seed): POSTERIOR_SEEDS[seed] for seed in train_seeds},
        sample_seeds=[51] if smoke else list(SAMPLE_SEEDS),
        posterior_epochs=1 if smoke else 20,
        generator_epochs=1 if smoke else 100,
        batch_size=32 if smoke else 256,
        smoke_rows=128 if smoke else None,
        samples_per_target=2 if smoke else 25,
        condition_noise_seed_base=730000000,
        reuse_frozen_seed42=not smoke,
        new_posterior_runs=len(train_seeds) if smoke else 2,
        new_generator_runs=len(train_seeds) * len(METHODS) if smoke else 6,
        target_split="held-out test",
        target_count=24,
        checkpoint_selection="minimum fixed-noise validation masked-token CE",
        hierarchy="average sampling seeds within each training seed, then summarize across training seeds",
        repetition_scope="three paired full-pipeline repetitions; posterior and generator are independently retrained",
        pipeline_pairing=[
            {"train_seed": seed, "posterior_seed": POSTERIOR_SEEDS[seed]}
            for seed in train_seeds
        ],
        evaluation="same split, fixed 50% AP mask, targets, evaluator, budget and sampling seeds for every method",
        AP_tolerance_sensitivity=[0.025, 0.05, 0.10],
        protocol_audit=audit,
        frozen_inputs=bindings,
        code_hashes=code_hashes,
    )
    for key in ("missing_rate", "mask_seed", "pretrain", "AP_evaluator", "temperature",
                "target_tolerance", "validation_noise_seed", "posterior_lr", "generator_lr",
                "weight_decay"):
        if spec[key] != fixed[key]:
            raise ValueError(f"Parent configuration mismatch: {key}")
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


def validate_grid(rows: list[dict], spec: dict) -> None:
    actual = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    expected = [(method, seed, sample) for method in METHODS
                for seed in spec["train_seeds"] for sample in spec["sample_seeds"]]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Incomplete or duplicate train-seed/sample-seed grid")
    quota = spec["target_count"] * spec["samples_per_target"]
    if any(int(r["generated_count"]) != quota for r in rows):
        raise ValueError("Unequal raw generation budget")


def hierarchical_summary(rows: list[dict], spec: dict):
    validate_grid(rows, spec)
    fields = [key for key in rows[0]
              if key not in ("method", "train_seed", "sample_seed", "generated_count")]
    per_seed = []
    for method in METHODS:
        for seed in spec["train_seeds"]:
            pools = [r for r in rows if r["method"] == method and int(r["train_seed"]) == seed]
            if len(pools) != len(spec["sample_seeds"]):
                raise ValueError("Wrong number of sampling repeats within a training seed")
            per_seed.append({
                "method": method,
                "train_seed": seed,
                "n_sampling_seeds": len(pools),
                **{key: statistics.mean(float(r[key]) for r in pools) for key in fields},
            })
    aggregate = []
    for method in METHODS:
        method_rows = [r for r in per_seed if r["method"] == method]
        for key in fields:
            values = [float(r[key]) for r in method_rows]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite hierarchical metric")
            aggregate.append({
                "method": method,
                "metric": key,
                "n_training_seeds": len(values),
                "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                "mean": statistics.mean(values),
                "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
            })
    return per_seed, aggregate, fields
