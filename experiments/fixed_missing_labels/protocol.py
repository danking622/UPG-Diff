"""Standard-library protocol, permanent masking and content-bound stage records."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AA = "ACDEFGHIKLMNPQRSTVWY"
METHODS = ("hard", "concat", "gate")
FIELDS = ("peptide", "length", "ap_norm", "has_ap", "hydrophobic_moment_norm",
          "has_hydrophobic_moment", "aromatic_ratio", "hydrophobic_ratio",
          "net_charge_recomputed_norm", "beta_propensity", "beta_amphiphilicity")
SOURCE_FILES = (
    "src/models/discrete_diffusion.py", "src/models/condition_posterior.py",
    "src/models/missing_aware_diffusion.py", "src/models/uncertainty_gated_diffusion.py",
    "src/models/soft_ap_guide.py", "src/data/peptide_dataset.py",
    "src/evaluation/candidate_metrics.py",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def rank_key(sequence, seed):
    return hashlib.sha256(f"{seed}:{sequence}".encode()).hexdigest()


def missing_sequences(rows, rate, seed):
    if not 0 <= rate < 1:
        raise ValueError("Missing rate must be in [0, 1).")
    observed = sorted({r["peptide"] for r in rows if int(float(r["has_ap"])) == 1},
                      key=lambda s: (rank_key(s, seed), s))
    # Exact number of observed sequences, stable and nested across missing rates.
    return set(observed[:int(len(observed) * rate)])


def number(row, key, default=None):
    value = row.get(key, "")
    if value in ("", None):
        if default is None:
            raise ValueError(f"Missing {key} for {row.get('peptide')}")
        return default
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key}")
    return value


def sanitize(row, hidden):
    """Whitelist only sequence-derived fields, AP, and separately observed moment.

    Raw AP, SA, original charge and beta-sheet labels cannot reach a trainer.
    """
    sequence = row["peptide"]
    if not sequence or set(sequence) - set(AA) or number(row, "length") != len(sequence):
        raise ValueError(f"Invalid sequence or length: {sequence!r}")
    has_ap = number(row, "has_ap", 0)
    if has_ap not in (0, 1):
        raise ValueError("has_ap must be 0 or 1")
    if has_ap and not 0 <= number(row, "ap_norm") <= 1:
        raise ValueError("Observed AP outside the inherited normalized [0,1] scale")
    has_moment = number(row, "has_hydrophobic_moment", 0)
    if has_moment not in (0, 1):
        raise ValueError("has_hydrophobic_moment must be 0 or 1")
    out = {k: row.get(k, "") for k in FIELDS}
    out["has_ap"] = int(has_ap and sequence not in hidden)
    out["ap_norm"] = number(row, "ap_norm") if out["has_ap"] else ""
    out["hydrophobic_moment_norm"] = number(row, "hydrophobic_moment_norm") if has_moment else ""
    out["has_hydrophobic_moment"] = int(has_moment)
    for key in FIELDS[6:]:
        number(out, key)
    return out


def fingerprints(paths):
    return {str(Path(p).resolve()): digest(p) for p in sorted(map(Path, paths))}


def verify_hashes(bindings):
    for p, expected in bindings.items():
        if digest(p) != expected:
            raise ValueError(f"Frozen file changed: {p}. Use a new study directory.")


def stage_begin(directory, inputs):
    directory = Path(directory)
    contract = {"inputs": fingerprints(inputs)}
    start = directory / "started.json"
    done = directory / "completed.json"
    if start.exists():
        if read_json(start) != contract:
            raise ValueError(f"Stage inputs changed: {directory}; refuse stale resume.")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Unbound nonempty stage directory: {directory}")
        dump(start, contract)
    if done.exists():
        saved = read_json(done)
        if saved["inputs"] != contract["inputs"]:
            raise ValueError("Completed stage input mismatch")
        verify_hashes(saved["outputs"])
        print(f"Verified completed stage: {directory}", flush=True)
        return False
    return True


def stage_finish(directory, outputs):
    directory = Path(directory)
    contract = read_json(directory / "started.json")
    verify_hashes(contract["inputs"])
    dump(directory / "completed.json", {**contract, "outputs": fingerprints(outputs)})


def verified_stage(directory):
    value = read_json(Path(directory) / "completed.json")
    verify_hashes(value["inputs"])
    verify_hashes(value["outputs"])
    return value


def prepare(study, spec):
    directory = Path(study) / "prepared"
    raw = [ROOT / f"data/processed/{s}.csv" for s in ("train", "valid", "test")]
    if not stage_begin(directory, [Path(study) / "study.json", *raw]):
        return
    split_rows = {}
    for split, path in zip(("train", "valid", "test"), raw):
        rows = [r for r in read_csv(path) if 1 <= number(r, "length") <= 10]
        sequences = [r["peptide"] for r in rows]
        if len(set(sequences)) != len(sequences):
            raise ValueError(f"Duplicate sequences within {split}; resolve before masking.")
        split_rows[split] = rows
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if {r["peptide"] for r in split_rows[a]} & {r["peptide"] for r in split_rows[b]}:
            raise ValueError(f"Exact sequence overlap: {a}/{b}")
    hidden = missing_sequences(split_rows["train"], spec["missing_rate"], spec["mask_seed"])
    observed_count = sum(int(float(r["has_ap"])) for r in split_rows["train"])
    if observed_count - len(hidden) < 24 or len(hidden) == 0:
        raise ValueError("Insufficient visible or hidden training labels for this study")
    outputs = []
    for split, rows in split_rows.items():
        clean = [sanitize(r, hidden if split == "train" else set()) for r in rows]
        path = directory / f"{split}.csv"
        write_csv(path, clean, FIELDS)
        outputs.append(path)
    # Hidden values are NOT exported, even into a truth sidecar.
    mask_path = directory / "hidden_sequences.csv"
    write_csv(mask_path, ({"peptide": s} for s in sorted(hidden)), ["peptide"])
    outputs.append(mask_path)
    audit = {
        "row_counts": {s: len(r) for s, r in split_rows.items()},
        "observed_train_AP_before": observed_count,
        "permanently_hidden_observed_AP": len(hidden),
        "remaining_visible_train_AP": observed_count - len(hidden),
        "missing_fraction_of_originally_observed": len(hidden) / observed_count,
        "exact_split_overlap": 0,
        "SA_and_raw_AP_fields_exported": False,
        "validation_labels": "All originally observed validation labels remain available for model selection only.",
        "normalization": "Inherited dataset AP/moment scales; not a new train-only raw-data normalization audit.",
        "scope": "One fixed sequence split and mask; repeated generator fine-tuning seeds conditional on one newly fitted imputer.",
    }
    dump(directory / "audit.json", audit)
    outputs.append(directory / "audit.json")
    stage_finish(directory, outputs)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


def study_spec(smoke=False):
    return {
        "version": 1, "smoke": smoke, "missing_rate": 0.5, "mask_seed": 20260909,
        "train_seeds": [42] if smoke else [42, 123, 2026],
        "sample_seeds": [48] if smoke else [48, 49, 50],
        "methods": list(METHODS), "posterior_seed": 20260910,
        "posterior_epochs": 1 if smoke else 20, "generator_epochs": 1 if smoke else 100,
        "batch_size": 32 if smoke else 256, "smoke_rows": 128 if smoke else None,
        "samples_per_target": 2 if smoke else 25, "temperature": 1.0,
        "posterior_lr": 0.0003, "generator_lr": 0.0005, "weight_decay": 0.00001,
        "generator_AP_auxiliary_loss": False, "SA_supervision": False,
        "generation_guidance": False, "repair": False,
        "target_tolerance": 0.10, "validation_noise_seed": 991,
        "test_noise_seed": 992, "reliability_permutations": [771, 772, 773],
        "pretrain": "checkpoints/pretrain_diffusion.pt",
        "AP_evaluator": "checkpoints/soft_ap_guide/soft_ap_guide_best.pt",
        "AP_evaluation_scope": "Frozen SoftAP prediction only; evaluator is not newly independent or experimentally validated; never used for training/selection/sampling.",
    }
