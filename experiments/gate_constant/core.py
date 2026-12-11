"""Lightweight validation and paired aggregation; no tensor runtime imported."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
import statistics

from experiments.fixed_missing_labels import protocol as p

PARENT = p.ROOT/"results/fixed_missing_labels_v1"
FULL = p.ROOT/"results/gate_constant_v1"
SMOKE = p.ROOT/"results/gate_constant_v1_smoke"
METRICS = ("uniqueness", "unique_exact_novel_fraction", "unique_strict_novel_fraction",
           "AP_proxy_MAE", "five_descriptor_MAE", "sequence_condition_hit_rate", "AP_proxy_hit_rate",
           "six_condition_proxy_hit_rate", "strict_novel_sequence_condition_count",
           "strict_novel_six_condition_proxy_count")


def verify_parent():
    spec = p.read_json(PARENT/"study.json")
    done = p.read_json(PARENT/"completed.json")
    if spec["smoke"] or done["smoke"] or done["training_runs"] != 9:
        raise ValueError("Need the completed formal parent study, not smoke output")
    if spec["train_seeds"] != [42, 123, 2026] or spec["sample_seeds"] != [48, 49, 50]:
        raise ValueError("Unexpected parent seed grid")
    if spec["generator_epochs"] != 100 or spec["samples_per_target"] != 25:
        raise ValueError("Unexpected parent training/sampling budget")
    if spec["generator_AP_auxiliary_loss"] or spec["SA_supervision"] or spec["generation_guidance"] or spec["repair"]:
        raise ValueError("Parent protocol does not match this ablation")
    bindings = dict(spec["frozen_inputs"])
    manifests = list(PARENT.rglob("completed.json"))
    for manifest in manifests:
        obj = p.read_json(manifest)
        for name in ("inputs", "outputs", "summary"):
            for path, expected in obj.get(name, {}).items():
                if path in bindings and bindings[path] != expected:
                    raise ValueError("Conflicting parent hash bindings")
                bindings[path] = expected
    p.verify_hashes(bindings)
    for seed in spec["train_seeds"]:
        for method in ("hard", "concat", "gate"):
            if not (PARENT/f"models/{method}_{seed}/completed.json").is_file():
                raise ValueError("Incomplete parent training grid")
    # Bind manifest files themselves as well as all their referenced artifacts.
    files = set(map(Path, bindings)) | set(manifests) | {PARENT/"study.json", PARENT/"diagnostics/interpretation.json"}
    print(f"Parent verified: {len(bindings)} bound files, {len(manifests)} completion manifests", flush=True)
    return spec, p.fingerprints(files)


def make_spec(parent_spec, parent_hashes, smoke):
    spec = dict(parent_spec)
    spec.update(version="gate_constant_v1", smoke=smoke, parent_study=str(PARENT),
                intervention="Replace only imputed AP reliability with the training-missing-sample mean; architecture/source/value unchanged.",
                constant_r=float(p.read_json(PARENT/"diagnostics/interpretation.json")["constant_r"]),
                methods=["gate_constant"], train_seeds=[42] if smoke else parent_spec["train_seeds"],
                sample_seeds=[48] if smoke else parent_spec["sample_seeds"],
                generator_epochs=1 if smoke else parent_spec["generator_epochs"],
                batch_size=32 if smoke else parent_spec["batch_size"],
                smoke_rows=128 if smoke else None, samples_per_target=2 if smoke else 25,
                frozen_inputs={**parent_hashes, **p.fingerprints(Path(__file__).parent.glob("*.py"))})
    if not 0 < spec["constant_r"] <= 1:
        raise ValueError("Invalid constant reliability")
    return spec


def flag(row, key):
    value = float(row[key])
    if value not in (0., 1.):
        raise ValueError(f"Invalid binary field: {key}")
    return int(value)


def arm_metrics(rows):
    if not rows:
        raise ValueError("No candidates")
    unique = {r["sequence"] for r in rows}
    exact, novel = {}, {}
    for r in rows:
        s = r["sequence"]
        a, b = flag(r, "train_exact"), flag(r, "strict_novel")
        if b and a:
            raise ValueError("Exact match cannot be strictly novel")
        if s in exact and (exact[s] != a or novel[s] != b):
            raise ValueError("Inconsistent novelty labels for the same sequence")
        exact[s], novel[s] = a, b
    qualified = {r["sequence"] for r in rows if novel[r["sequence"]] and flag(r, "sequence_condition_hit")}
    proxy = {r["sequence"] for r in rows if novel[r["sequence"]] and flag(r, "sequence_condition_hit") and flag(r, "AP_proxy_hit")}
    return {"generated_count": len(rows), "uniqueness": len(unique)/len(rows),
            "unique_exact_novel_fraction": sum(not exact[s] for s in unique)/len(unique),
            "unique_strict_novel_fraction": sum(novel[s] for s in unique)/len(unique),
            "AP_proxy_MAE": statistics.mean(float(r["AP_proxy_absolute_error"]) for r in rows),
            "five_descriptor_MAE": statistics.mean(float(r["five_descriptor_MAE"]) for r in rows),
            "sequence_condition_hit_rate": statistics.mean(flag(r, "sequence_condition_hit") for r in rows),
            "AP_proxy_hit_rate": statistics.mean(flag(r, "AP_proxy_hit") for r in rows),
            "six_condition_proxy_hit_rate": statistics.mean(flag(r, "sequence_condition_hit")*flag(r, "AP_proxy_hit") for r in rows),
            "strict_novel_sequence_condition_count": len(qualified),
            "strict_novel_six_condition_proxy_count": len(proxy)}


def require_grid(rows, methods, train_seeds, sample_seeds, count):
    keys = [(r["method"], int(r["train_seed"]), int(r["sample_seed"])) for r in rows]
    expected = {(m, t, s) for m in methods for t in train_seeds for s in sample_seeds}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing or duplicate result combinations; refuse partial summary")
    if any(int(r["generated_count"]) != count for r in rows):
        raise ValueError("Candidate budgets differ")


def require_quotas(rows, target_ids, quota):
    if Counter(r["target_id"] for r in rows) != Counter({t: quota for t in target_ids}):
        raise ValueError("Target quotas differ from the frozen target bank")


def paired_summary(rows, seeds):
    methods = ("hard", "concat", "gate", "gate_constant")
    per_seed = []
    for method in methods:
        for seed in seeds:
            group = [r for r in rows if r["method"] == method and int(r["train_seed"]) == seed]
            if not group:
                raise ValueError("Missing training seed")
            per_seed.append({"method": method, "train_seed": seed,
                             **{k: statistics.mean(float(r[k]) for r in group) for k in METRICS}})
    aggregate = []
    for method in methods:
        for k in METRICS:
            v = [r[k] for r in per_seed if r["method"] == method]
            aggregate.append({"method": method, "metric": k, "mean": statistics.mean(v),
                              "SD_between_training_seeds": statistics.stdev(v), "n_training_seeds": len(v)})
    deltas = []
    for seed in seeds:
        dynamic = next(r for r in per_seed if r["method"] == "gate" and r["train_seed"] == seed)
        constant = next(r for r in per_seed if r["method"] == "gate_constant" and r["train_seed"] == seed)
        for k in METRICS:
            deltas.append({"train_seed": seed, "metric": k, "gate_minus_gate_constant": dynamic[k]-constant[k]})
    paired = []
    for k in METRICS:
        v = [r["gate_minus_gate_constant"] for r in deltas if r["metric"] == k]
        paired.append({"metric": k, "mean_delta": statistics.mean(v), "SD_delta": statistics.stdev(v),
                       "min_seed_delta": min(v), "max_seed_delta": max(v), "n_training_seeds": len(v)})
    return per_seed, aggregate, deltas, paired
