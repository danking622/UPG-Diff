"""Frozen protocol bindings and hierarchical statistics."""
from __future__ import annotations

import ast
import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p


NAME = "ours_up_missing_rate_multitrain_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
RATES = (30, 50, 70)
METHODS = ("hard", "ours_up")
DISPLAY = {"hard": "Hard imputation", "ours_up": "UPG-Diff"}
TRAIN_SEEDS = (42, 123, 2026)
POSTERIOR_SEEDS = {42: 20260910, 123: 20260911, 2026: 20260912}
SAMPLE_SEEDS = (51, 52, 53)

FIXED = p.ROOT / "results/fixed_missing_labels_v1"
FINAL_MISSING = p.ROOT / "results/ours_up_missing_rate_v1"
MULTITRAIN_50 = p.ROOT / "results/ours_up_multitrain_v1"
TEST = p.ROOT / "results/uncertainty_gate_test_v1"
TARGETS = TEST / "prepared/targets.json"
TRAIN = FIXED / "prepared/train.csv"
PRETRAIN = p.ROOT / "checkpoints/pretrain_diffusion.pt"
EVALUATOR = p.ROOT / "checkpoints/soft_ap_guide/soft_ap_guide_best.pt"


def pipeline_root(root: Path, rate: int, train_seed: int) -> Path:
    return Path(root) / "pipelines" / f"rate_{rate}" / f"train_{train_seed}"


def model_stage(root: Path, rate: int, method: str, train_seed: int) -> Path:
    return Path(root) / "models" / f"rate_{rate}" / f"{method}_{train_seed}"


def generation_stage(root: Path, rate: int, method: str, train_seed: int,
                     sample_seed: int) -> Path:
    return Path(root) / "generation" / f"rate_{rate}" / f"{method}_{train_seed}_{sample_seed}"


def reused_formal_arm(spec: dict, rate: int, train_seed: int) -> bool:
    if spec["smoke"]:
        return False
    return rate == 50 or train_seed == 42


def checkpoint(root: Path, spec: dict, rate: int, method: str, train_seed: int) -> Path:
    if not reused_formal_arm(spec, rate, train_seed):
        return model_stage(root, rate, method, train_seed) / "best.pt"
    if rate == 50:
        from experiments.ours_up_multitrain import core as parent
        parent_spec = p.read_json(MULTITRAIN_50 / "study.json")
        return parent.checkpoint(MULTITRAIN_50, parent_spec, method, train_seed)
    from experiments.final_missing_rate_robustness import core as parent
    return parent.checkpoint(FINAL_MISSING, rate, method, False)


def source_generation(rate: int, method: str, train_seed: int, sample_seed: int) -> Path:
    if rate == 50:
        return MULTITRAIN_50 / f"generation/{method}_{train_seed}_{sample_seed}"
    if train_seed == 42 and rate in (30, 70):
        return FINAL_MISSING / f"generation/rate_{rate}/{method}_42_{sample_seed}"
    raise ValueError("No frozen candidate source for this arm")


def _manifest_files(stage: Path) -> list[Path]:
    record = p.verified_stage(stage)
    return [stage / "completed.json", *map(Path, record["outputs"])]


def _expected_mask(rate: int) -> set[str]:
    raw = [row for row in p.read_csv(p.ROOT / "data/processed/train.csv")
           if 1 <= p.number(row, "length") <= 10]
    return p.missing_sequences(raw, rate / 100.0, 20260909)


def verify_inputs():
    fixed = p.read_json(FIXED / "study.json")
    missing = p.read_json(FINAL_MISSING / "study.json")
    multitrain = p.read_json(MULTITRAIN_50 / "study.json")
    test = p.read_json(TEST / "study.json")
    if any(item["smoke"] for item in (fixed, missing, multitrain, test)):
        raise ValueError("A required parent is a smoke study")
    if fixed["missing_rate"] != 0.5 or fixed["mask_seed"] != 20260909:
        raise ValueError("Frozen base split or mask seed changed")
    if tuple(missing["rates"]) != (10, 30, 50, 70) or tuple(missing["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected seed-42 missing-rate parent")
    if tuple(multitrain["train_seeds"]) != TRAIN_SEEDS or tuple(multitrain["sample_seeds"]) != SAMPLE_SEEDS:
        raise ValueError("Unexpected 50% multitraining parent")
    if tuple(test["sample_seeds"]) != SAMPLE_SEEDS or test["target_split"] != "test":
        raise ValueError("Held-out target protocol changed")
    for item in (fixed, missing, multitrain, test):
        p.verify_hashes(item["frozen_inputs"])

    required = [
        FIXED / "study.json", FINAL_MISSING / "study.json",
        MULTITRAIN_50 / "study.json", TEST / "study.json", TARGETS,
        TRAIN, PRETRAIN, EVALUATOR,
    ]
    for stage in (FIXED / "prepared", TEST / "prepared"):
        required += _manifest_files(stage)
    for rate in (30, 70):
        historical = p.ROOT / f"results/missing_rate_robustness_v1/rate_{rate}/prepared"
        required += _manifest_files(historical)
        if {row["peptide"] for row in p.read_csv(historical / "hidden_sequences.csv")} != _expected_mask(rate):
            raise ValueError(f"Historical {rate}% mask differs from nested frozen mask")
    for rate in RATES:
        for method in METHODS:
            for train_seed in TRAIN_SEEDS:
                if rate != 50 and train_seed != 42:
                    continue
                for sample_seed in SAMPLE_SEEDS:
                    required += _manifest_files(source_generation(rate, method, train_seed, sample_seed))

    targets = p.read_json(TARGETS)
    expected_ids = [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]
    if [item["target_id"] for item in targets] != expected_ids:
        raise ValueError("Unexpected held-out target bank")
    raw = [row for row in p.read_csv(p.ROOT / "data/processed/train.csv")
           if 1 <= p.number(row, "length") <= 10]
    if {item["reference"]["peptide"] for item in targets} & {row["peptide"] for row in raw}:
        raise ValueError("Held-out reference sequence overlaps training")

    here = Path(__file__).parent
    own = list(here.glob("*.py")) + [p.ROOT / "scripts/run_ours_up_missing_rate_multitrain.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    dependencies = []
    for package in ("fixed_missing_labels", "ap_uncertainty_pilot",
                    "uncertainty_gate_factorial", "ours_up_multitrain",
                    "final_missing_rate_robustness"):
        dependencies += list((p.ROOT / "experiments" / package).glob("*.py"))
    dependencies += [p.ROOT / name for name in p.SOURCE_FILES]
    code_hashes = p.fingerprints([*own, *dependencies])
    bindings = {**p.fingerprints(required), **code_hashes}
    audit = {
        "train_rows": len(raw),
        "originally_observed_train_AP": sum(int(float(row["has_ap"])) for row in raw),
        "hidden_counts": {str(rate): len(_expected_mask(rate)) for rate in RATES},
        "nested_masks": _expected_mask(30) <= _expected_mask(50) <= _expected_mask(70),
        "held_out_target_count": len(targets),
        "exact_target_train_overlap": 0,
    }
    if not audit["nested_masks"]:
        raise ValueError("30/50/70% masks are not nested")
    return fixed, missing, multitrain, test, bindings, code_hashes, audit


def make_spec(parents, bindings, code_hashes, audit, smoke: bool) -> dict:
    fixed, _missing, _multitrain, _test = parents
    excluded = {"frozen_inputs", "runtime", "methods", "train_seeds", "sample_seeds",
                "posterior_seed", "missing_rate"}
    spec = {key: value for key, value in fixed.items() if key not in excluded}
    rates = [30] if smoke else list(RATES)
    train_seeds = [123] if smoke else list(TRAIN_SEEDS)
    spec.update(
        version=NAME,
        smoke=bool(smoke),
        rates=rates,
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
        reuse_frozen_arms=not smoke,
        new_posterior_runs=1 if smoke else 4,
        new_generator_runs=2 if smoke else 8,
        target_split="held-out test",
        target_count=24,
        missing_rate_denominator="training sequences whose AP was originally observed",
        checkpoint_selection="minimum fixed-noise validation masked-token CE",
        hierarchy="average sampling seeds within each training seed, then summarize across training seeds",
        repetition_scope="three paired full-pipeline repetitions at each missing rate",
        pipeline_pairing=[{"train_seed": seed, "posterior_seed": POSTERIOR_SEEDS[seed]}
                          for seed in train_seeds],
        evaluation="same split, nested masks, targets, evaluator, budget and sampling seeds",
        AP_tolerance_sensitivity=[0.025, 0.05, 0.10],
        protocol_audit=audit,
        frozen_inputs=bindings,
        code_hashes=code_hashes,
    )
    for key in ("mask_seed", "pretrain", "AP_evaluator", "temperature",
                "target_tolerance", "validation_noise_seed", "posterior_lr",
                "generator_lr", "weight_decay"):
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
    actual = [(int(row["missing_percent"]), row["method"], int(row["train_seed"]),
               int(row["sample_seed"])) for row in rows]
    expected = [(rate, method, train_seed, sample_seed)
                for rate in spec["rates"] for method in METHODS
                for train_seed in spec["train_seeds"] for sample_seed in spec["sample_seeds"]]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Incomplete or duplicate missing-rate/train-seed/sample-seed grid")
    quota = spec["target_count"] * spec["samples_per_target"]
    if any(int(row["generated_count"]) != quota for row in rows):
        raise ValueError("Unequal raw generation budget")


def hierarchical_summary(rows: list[dict], spec: dict):
    validate_grid(rows, spec)
    excluded = {"missing_percent", "method", "train_seed", "sample_seed", "generated_count"}
    fields = [key for key in rows[0] if key not in excluded]
    per_seed = []
    for rate in spec["rates"]:
        for method in METHODS:
            for train_seed in spec["train_seeds"]:
                pools = [row for row in rows if int(row["missing_percent"]) == rate
                         and row["method"] == method and int(row["train_seed"]) == train_seed]
                if len(pools) != len(spec["sample_seeds"]):
                    raise ValueError("Wrong number of sampling repeats within a training seed")
                per_seed.append({
                    "missing_percent": rate,
                    "method": method,
                    "train_seed": train_seed,
                    "n_sampling_seeds": len(pools),
                    **{field: statistics.mean(float(row[field]) for row in pools) for field in fields},
                })
    aggregate = []
    for rate in spec["rates"]:
        for method in METHODS:
            group = [row for row in per_seed if int(row["missing_percent"]) == rate
                     and row["method"] == method]
            for field in fields:
                values = [float(row[field]) for row in group]
                if not values or not all(math.isfinite(value) for value in values):
                    raise ValueError("Nonfinite hierarchical metric")
                aggregate.append({
                    "missing_percent": rate,
                    "method": method,
                    "metric": field,
                    "n_training_seeds": len(values),
                    "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                    "mean": statistics.mean(values),
                    "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
                })
    return per_seed, aggregate, fields
