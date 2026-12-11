"""Tensor-free contracts, target selection, reference mapping and aggregation."""
from __future__ import annotations

import math
import statistics
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.gate_constant import core as gc
from experiments.gate_r1.core import verify_parent

FULL = p.ROOT / "results/missing_rate_robustness_v1"
SMOKE = p.ROOT / "results/missing_rate_robustness_v1_smoke"
RATES = (30, 50, 70)
NEW_RATES = (30, 70)
METHODS = ("hard", "gate_constant")
TOKEN_METRICS = ("masked_token_ce", "masked_AA_accuracy")
VARIANTS = ("observed_when_available", "all_AP_imputed")


def dependencies():
    paths = list(Path(__file__).parent.glob("*.py"))
    for package in ("fixed_missing_labels", "gate_constant"):
        paths.extend((p.ROOT / "experiments" / package).glob("*.py"))
    paths.append(p.ROOT / "experiments/gate_r1/core.py")
    paths.extend(p.ROOT / name for name in p.SOURCE_FILES)
    paths.append(p.ROOT / "scripts/run_missing_rate_robustness.cmd")
    return paths


def make_spec(parent, bindings, smoke):
    spec = p.study_spec(smoke)
    spec.update(version="missing_rate_robustness_v1", rates=list(RATES),
                new_training_rates=list(NEW_RATES), methods=list(METHODS),
                runtime=parent["runtime"],
                frozen_inputs={**bindings, **p.fingerprints(dependencies())},
                common_target_policy="24 AP-quantile targets from training labels visible at 70%; shared at 30/50/70%; selected before new training.",
                constant_policy="Mean posterior confidence over this rate's missing training rows; never validation/test; smoke uses its reduced cache.",
                fifty_percent_policy="Reuse frozen Hard and Gate-constant checkpoints; re-evaluate on the NEW common targets, never reuse old generation metrics.",
                primary_metric="strict_novel_sequence_condition_count",
                secondary_metric="sequence_condition_hit_rate",
                repetition_scope="3 generator fine-tuning seeds per method, conditional on one split/mask/imputer per rate; not whole-pipeline repetitions.")
    # The parent settings must really match the settings used for new training.
    for key in ("mask_seed", "posterior_seed", "pretrain", "AP_evaluator", "temperature",
                "target_tolerance", "validation_noise_seed", "test_noise_seed",
                "posterior_lr", "generator_lr", "weight_decay"):
        if spec[key] != parent[key]:
            raise ValueError(f"Parent protocol mismatch: {key}")
    if not smoke:
        for key in ("train_seeds", "sample_seeds", "posterior_epochs", "generator_epochs",
                    "batch_size", "samples_per_target"):
            if spec[key] != parent[key]:
                raise ValueError(f"Parent budget mismatch: {key}")
    return spec


def common_targets(rows, seed):
    hidden = p.missing_sequences(rows, .7, seed)
    visible = [p.sanitize(r, hidden) for r in rows
               if int(float(r["has_ap"])) and r["peptide"] not in hidden]
    targets = []
    for length in range(5, 11):
        group = sorted((r for r in visible if int(float(r["length"])) == length),
                       key=lambda r: (float(r["ap_norm"]), r["peptide"]))
        if len(group) < 4:
            raise ValueError(f"Not enough common visible targets at length {length}")
        selected = set()
        for k, q in enumerate((.25, .5, .75, .9), 1):
            desired = round((len(group)-1)*q)
            index = min((j for j in range(len(group)) if j not in selected),
                        key=lambda j: (abs(j-desired), j))
            selected.add(index)
            targets.append({"target_id": f"L{length}_P{k}", "reference": group[index]})
    return targets


def validate_targets(targets, rows, seed):
    expected = {f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)}
    if len(targets) != 24 or {t["target_id"] for t in targets} != expected:
        raise ValueError("Common target bank must contain the complete 24-target grid")
    hidden = p.missing_sequences(rows, .7, seed)
    index = {r["peptide"]: r for r in rows}
    references = set()
    for target in targets:
        ref = target["reference"]
        sequence = ref["peptide"]
        if sequence not in index or sequence in hidden or not int(float(index[sequence]["has_ap"])):
            raise ValueError("Target uses AP hidden at 70%, or a nontraining sequence")
        if ref != p.sanitize(index[sequence], hidden):
            raise ValueError("Target reference differs from its visible sanitized training row")
        if not target["target_id"].startswith(f"L{len(sequence)}_"):
            raise ValueError("Target length ID mismatch")
        references.add(sequence)
    if len(references) != 24:
        raise ValueError("Duplicate target reference sequence")


def inspect_data(spec):
    splits = {}
    for split in ("train", "valid", "test"):
        rows = [r for r in p.read_csv(p.ROOT/f"data/processed/{split}.csv")
                if 1 <= p.number(r, "length") <= 10]
        for row in rows:
            p.sanitize(row, set())
        if len({r["peptide"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate sequences in {split}")
        splits[split] = rows
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if {r["peptide"] for r in splits[a]} & {r["peptide"] for r in splits[b]}:
            raise ValueError(f"Exact split overlap: {a}/{b}")
    train = splits["train"]
    masks = {rate: p.missing_sequences(train, rate/100, spec["mask_seed"]) for rate in RATES}
    if not masks[30] <= masks[50] <= masks[70]:
        raise ValueError("Missing masks are not nested")
    original50 = {r["peptide"] for r in p.read_csv(gc.PARENT/"prepared/hidden_sequences.csv")}
    if masks[50] != original50:
        raise ValueError("50% mask does not match frozen reference models")
    targets = common_targets(train, spec["mask_seed"])
    validate_targets(targets, train, spec["mask_seed"])
    observed = sum(int(float(r["has_ap"])) for r in train)
    audit = {"exact_split_overlap": 0, "masks_nested": True, "original_50_mask_equal": True,
             "target_count": len(targets), "targets_visible_at_all_rates": True,
             "target_selection_uses_validation_or_test": False,
             "originally_observed_train_AP": observed,
             "train_sequences": len(train), "naturally_missing_train_AP": len(train)-observed,
             "rates": [{"missing_percent": rate, "hidden_originally_observed": len(masks[rate]),
                        "remaining_visible": observed-len(masks[rate]),
                        "total_missing_fraction": (len(train)-observed+len(masks[rate]))/len(train)} for rate in RATES]}
    return targets, audit


def bind_spec(directory, spec):
    directory = Path(directory)
    if (directory/"study.json").exists():
        if p.read_json(directory/"study.json") != spec:
            raise ValueError(f"Frozen study changed: {directory}; do not mix outputs")
    else:
        if directory.exists() and any(x.name != "run.lock" for x in directory.iterdir()):
            raise ValueError(f"Unbound nonempty study: {directory}")
        p.dump(directory/"study.json", spec)


def model_location(suite, rate, method):
    if rate not in RATES or method not in METHODS:
        raise ValueError("Unexpected rate or method")
    if rate == 50:
        return (gc.PARENT, "hard") if method == "hard" else (gc.FULL, "gate")
    base = Path(suite)/f"rate_{rate}"
    return (base, "hard") if method == "hard" else (base/"constant", "gate")


def data_location(suite, rate):
    return gc.PARENT if rate == 50 else Path(suite)/f"rate_{rate}"


def verify_completed_tree(root):
    """Used for smoke validation; include every stage, not just report hashes."""
    if not (root/"completed.json").is_file():
        raise RuntimeError(f"Incomplete workflow: {root}")
    bindings = dict(p.read_json(root/"study.json")["frozen_inputs"])
    for path in root.rglob("completed.json"):
        record = p.read_json(path)
        for key in ("inputs", "outputs", "summary"):
            for file, expected in record.get(key, {}).items():
                if file in bindings and bindings[file] != expected:
                    raise ValueError(f"Conflicting hash binding: {file}")
                bindings[file] = expected
    p.verify_hashes(bindings)


def stats(values):
    values = [float(v) for v in values]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Empty/nonfinite aggregate")
    return {"mean": statistics.mean(values), "SD_between_training_seeds": statistics.stdev(values) if len(values)>1 else None,
            "n_training_seeds": len(values), "min_seed_value": min(values), "max_seed_value": max(values)}


def aggregate_generation(rows, spec):
    if any(int(r["missing_percent"]) not in RATES for r in rows):
        raise ValueError("Unexpected missingness rate")
    per_seed, summary, paired = [], [], []
    for rate in RATES:
        group = [r for r in rows if int(r["missing_percent"]) == rate]
        gc.require_grid(group, METHODS, spec["train_seeds"], spec["sample_seeds"], 24*spec["samples_per_target"])
        for method in METHODS:
            for seed in spec["train_seeds"]:
                sample_rows = [r for r in group if r["method"] == method and int(r["train_seed"]) == seed]
                per_seed.append({"missing_percent": rate, "method": method, "train_seed": seed,
                                 **{k: stats(r[k] for r in sample_rows)["mean"] for k in gc.METRICS}})
            for k in gc.METRICS:
                summary.append({"missing_percent": rate, "method": method, "metric": k,
                                **stats(r[k] for r in per_seed if r["missing_percent"] == rate and r["method"] == method)})
        for k in gc.METRICS:
            for seed in spec["train_seeds"]:
                a = next(r for r in per_seed if r["missing_percent"] == rate and r["method"] == "gate_constant" and r["train_seed"] == seed)
                b = next(r for r in per_seed if r["missing_percent"] == rate and r["method"] == "hard" and r["train_seed"] == seed)
                paired.append({"missing_percent": rate, "metric": k, "train_seed": seed, "gate_constant_minus_hard": a[k]-b[k]})
    paired_summary = [{"missing_percent": rate, "metric": k,
                       **stats(r["gate_constant_minus_hard"] for r in paired if r["missing_percent"] == rate and r["metric"] == k)}
                      for rate in RATES for k in gc.METRICS]
    changes = []
    for rate in (50, 70):
        for method in METHODS:
            for k in gc.METRICS:
                for seed in spec["train_seeds"]:
                    a = next(r for r in per_seed if r["missing_percent"] == rate and r["method"] == method and r["train_seed"] == seed)
                    b = next(r for r in per_seed if r["missing_percent"] == 30 and r["method"] == method and r["train_seed"] == seed)
                    changes.append({"missing_percent": rate, "reference_percent": 30, "method": method,
                                    "metric": k, "train_seed": seed, "change_from_30_percent": a[k]-b[k]})
    return per_seed, summary, paired, paired_summary, changes


def aggregate_tokens(rows, spec):
    expected = {(rate, method, seed, variant) for rate in RATES for method in METHODS
                for seed in spec["train_seeds"] for variant in VARIANTS}
    keys = [(int(r["missing_percent"]), r["method"], int(r["train_seed"]), r["variant"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete/duplicate token grid")
    summary, paired = [], []
    for rate in RATES:
        for variant in VARIANTS:
            for method in METHODS:
                for k in TOKEN_METRICS:
                    summary.append({"missing_percent": rate, "variant": variant, "method": method, "metric": k,
                                    **stats(r[k] for r in rows if int(r["missing_percent"]) == rate and r["variant"] == variant and r["method"] == method)})
            for seed in spec["train_seeds"]:
                group = {r["method"]: r for r in rows if int(r["missing_percent"]) == rate and r["variant"] == variant and int(r["train_seed"]) == seed}
                if int(group["hard"]["masked_tokens"]) != int(group["gate_constant"]["masked_tokens"]):
                    raise ValueError("Token evaluation denominators differ")
                for k in TOKEN_METRICS:
                    paired.append({"missing_percent": rate, "variant": variant, "train_seed": seed, "metric": k,
                                   "gate_constant_minus_hard": float(group["gate_constant"][k])-float(group["hard"][k])})
    return summary, paired
