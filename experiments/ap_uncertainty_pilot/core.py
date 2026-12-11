"""Protocol and reporting helpers. Standard library only."""
from collections import Counter
from pathlib import Path
import math
import statistics

from experiments.fixed_missing_labels import protocol as p

PARENT = p.ROOT / "results/fixed_missing_labels_v1"
R1 = p.ROOT / "results/gate_r1_v1"
FULL = p.ROOT / "results/ap_uncertainty_pilot_v1"
SMOKE = p.ROOT / "results/ap_uncertainty_pilot_v1_smoke"
METHODS = ("mean", "posterior", "constant_noise")
DISPLAY = {"mean": "A: Gate-r1 mean", "posterior": "B: sample-specific noise", "constant_noise": "C: matched constant noise"}
SEED = 42


def verify_inputs():
    original = p.read_json(PARENT / "study.json")
    baseline = p.read_json(R1 / "study.json")
    if original["smoke"] or baseline["smoke"] or baseline["constant_r"] != 1.0:
        raise ValueError("Need formal fixed50 parent and Gate-r1 baseline")
    keys = ("missing_rate", "mask_seed", "generator_epochs", "batch_size", "generator_lr", "weight_decay", "pretrain", "runtime", "validation_noise_seed", "AP_evaluator", "temperature", "target_tolerance")
    for key in keys:
        if original[key] != baseline[key]:
            raise ValueError(f"Baseline/parent protocol differs: {key}")
    if original["missing_rate"] != .5 or original["generator_epochs"] != 100:
        raise ValueError("Pilot requires fixed50, 100-epoch baseline")
    for key in ("generator_AP_auxiliary_loss", "SA_supervision", "generation_guidance", "repair"):
        if original[key] or baseline[key]:
            raise ValueError(f"Unexpected enabled intervention: {key}")
    required = {
        PARENT / "cache/train.pt", R1 / "cache/train.pt", R1 / "cache/valid.pt",
        PARENT / "prepared/train.csv", PARENT / "prepared/valid.csv",
        R1 / "models/gate_42/best.pt", R1 / "models/gate_42/history.json",
        p.ROOT / original["pretrain"], p.ROOT / original["AP_evaluator"],
    }
    # Check historical content bindings for every consumed tensor/data/checkpoint.
    bindings = dict(original["frozen_inputs"])
    bindings.update(baseline["frozen_inputs"])
    manifests = [PARENT / "cache/completed.json", R1 / "cache/completed.json", R1 / "models/gate_42/completed.json"]
    for path in manifests:
        obj = p.read_json(path)
        for name in ("inputs", "outputs"):
            for filename, digest in obj[name].items():
                if filename in bindings and bindings[filename] != digest:
                    raise ValueError(f"Conflicting historical binding: {filename}")
                bindings[filename] = digest
    consumed = {}
    for path in required:
        name = str(path.resolve())
        if name not in bindings:
            raise ValueError(f"Consumed input has no historical binding: {path}")
        consumed[name] = bindings[name]
    sources = [p.ROOT / f for f in p.SOURCE_FILES]
    sources += list((p.ROOT / "experiments/fixed_missing_labels").glob("*.py"))
    for path in sources:
        name = str(path.resolve())
        if name not in bindings:
            raise ValueError(f"Shared source has no historical binding: {path}")
        consumed[name] = bindings[name]
    p.verify_hashes(consumed)
    own = list(Path(__file__).parent.glob("*.py"))
    own += [p.ROOT / "scripts/run_ap_uncertainty_pilot.cmd"]
    hashes = {**consumed, **p.fingerprints([*manifests, PARENT / "study.json", R1 / "study.json", *own])}
    return original, hashes


def make_spec(original, hashes, smoke):
    # Keep the existing generator/sampler configuration; change only training AP inputs.
    spec = {k: v for k, v in original.items() if k != "frozen_inputs"}
    spec.update(version="ap_uncertainty_pilot_v1", smoke=smoke,
                methods=list(METHODS), train_seeds=[SEED], sample_seeds=[48] if smoke else [48, 49, 50],
                generator_epochs=1 if smoke else 100, batch_size=32 if smoke else original["batch_size"],
                smoke_rows=128 if smoke else None, samples_per_target=2 if smoke else 25,
                condition_noise_seed_base=730000000,
                AP_condition_mean="clamp(cached ap_mean,0,1)",
                AP_noise_application="training missing AP only; independent CPU RNG; same epsilon for B and C; final clamp to [0,1]",
                constant_noise_scale="sqrt(mean(train_missing ap_std**2)); matched BEFORE clipping",
                validation_input="mean imputation, reliability=1 for all methods; no condition noise",
                target_source="24 deterministic quantile targets from originally observed validation AP; lengths 5..10",
                baseline_reuse=not smoke, checkpoint_selection="minimum fixed-noise validation masked-token CE",
                scope="Exploratory one-training-seed validation pilot. Reused validation data is not an untouched final test. No test labels, test targets, test sampling, guidance or repair.",
                frozen_inputs=hashes)
    return spec


def validate_grid(rows, spec):
    keys = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    expected = {(m, SEED, s) for m in METHODS for s in spec["sample_seeds"]}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete or duplicate A/B/C grid; no summary is allowed")
    if any(int(r["generated_count"]) != 24 * spec["samples_per_target"] for r in rows):
        raise ValueError("Unequal candidate budgets")


def quotas(rows, targets, count):
    if Counter(r["target_id"] for r in rows) != Counter({t["target_id"]: count for t in targets}):
        raise ValueError("Missing or excess candidates in a target")


def ned(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def pool_metrics(rows):
    if not rows:
        raise ValueError("Empty candidate pool")
    unique = {r["sequence"] for r in rows}
    novelty = {}
    for row in rows:
        for key in ("strict_novel", "train_exact", "sequence_condition_hit", "AP_proxy_hit"):
            if float(row[key]) not in (0., 1.):
                raise ValueError(f"Invalid flag: {key}")
        flag = int(row["strict_novel"])
        if flag and int(row["train_exact"]):
            raise ValueError("Exact training duplicate marked novel")
        if row["sequence"] in novelty and novelty[row["sequence"]] != flag:
            raise ValueError("Inconsistent novelty")
        novelty[row["sequence"]] = flag
    groups = {}
    for row in rows:
        groups.setdefault(row["target_id"], []).append(row["sequence"])
    distances = []
    for sequences in groups.values():
        distances += [ned(a, b) for i, a in enumerate(sequences) for b in sequences[i+1:]]
    descriptor = {r["sequence"] for r in rows if int(r["strict_novel"]) and int(r["sequence_condition_hit"])}
    joint = {r["sequence"] for r in rows if int(r["strict_novel"]) and int(r["sequence_condition_hit"]) and int(r["AP_proxy_hit"])}
    values = dict(generated_count=len(rows), uniqueness=len(unique)/len(rows),
                  unique_strict_novel_fraction=sum(novelty.values())/len(unique),
                  within_target_pairwise_ned_mean=statistics.mean(distances),
                  sequence_condition_hit_rate=statistics.mean(int(r["sequence_condition_hit"]) for r in rows),
                  AP_proxy_MAE=statistics.mean(float(r["AP_proxy_absolute_error"]) for r in rows),
                  five_descriptor_MAE=statistics.mean(float(r["five_descriptor_MAE"]) for r in rows),
                  strict_novel_sequence_condition_count=len(descriptor),
                  strict_novel_joint_condition_AP_count=len(joint))
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite metric")
    return values
