"""Read-only preflight and immutable experiment contracts; standard library only."""
from __future__ import annotations

import math
import statistics
from pathlib import Path
from experiments.fixed_missing_labels import protocol as p
from experiments.gate_constant import core as gc

HERE = Path(__file__).resolve().parent
PARENT = p.ROOT / "results/fixed_missing_labels_v1"
REFERENCE = p.ROOT / "results/missing_rate_robustness_v1"
TARGETS = REFERENCE / "protocol/targets.json"
REVISION = "a104ac8fc0377d1de4350e75cb46f31e2213ec13"
METHOD = "pepmorph_adapted"
CONDITIONS = ("length_norm", "AP", "aromatic_ratio", "hydrophobic_ratio",
              "net_charge_norm", "beta_propensity_norm", "beta_amphiphilicity_norm",
              "hydrophobic_moment_norm")
# Official ESM-1b/ESM-2 alphabet, including special tokens. No ESM weights needed.
TOKENS = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E",
          "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
          "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>"]
BOS, PAD, EOS = 0, 1, 2
AA_IDS = [TOKENS.index(a) for a in p.AA]


def condition(row):
    """Exactly the frozen generator's eight feature definitions, without imputation."""
    seq = row["peptide"]
    if not seq or len(seq) > 10 or set(seq) - set(p.AA):
        raise ValueError("Invalid peptide")
    if p.number(row, "length") != len(seq):
        raise ValueError("Sequence length mismatch")
    ap, hm = int(p.number(row, "has_ap")), int(p.number(row, "has_hydrophobic_moment"))
    if p.number(row, "has_ap") not in (0, 1) or p.number(row, "has_hydrophobic_moment") not in (0, 1):
        raise ValueError("Availability must be binary")
    for present, key in ((ap, "ap_norm"), (hm, "hydrophobic_moment_norm")):
        if not present and row.get(key) not in (None, ""):
            raise ValueError(f"Unavailable attribute contains a value: {key}")
    values = [len(seq)/10., p.number(row, "ap_norm") if ap else 0.,
              p.number(row, "aromatic_ratio"), p.number(row, "hydrophobic_ratio"),
              p.number(row, "net_charge_recomputed_norm"),
              min(1., max(0., (p.number(row, "beta_propensity")-.37)/1.33)),
              min(1., max(0., p.number(row, "beta_amphiphilicity")/9.)),
              p.number(row, "hydrophobic_moment_norm") if hm else 0.]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite condition")
    if ap and not 0 <= values[1] <= 1:
        raise ValueError("AP outside inherited [0,1] scale")
    return values, [1, ap, 1, 1, 1, 1, 1, hm]


def validate_rows(rows, hidden=frozenset()):
    seen, observed = set(), 0
    for row in rows:
        if set(row) != set(p.FIELDS):
            raise ValueError("Unexpected columns; only the frozen sanitized schema is allowed")
        seq = row["peptide"]
        if seq in seen:
            raise ValueError("Duplicate peptide within split")
        seen.add(seq)
        _, masks = condition(row)
        if seq in hidden and masks[1]:
            raise ValueError("Permanently hidden AP is visible")
        observed += masks[1]
    return seen, observed


def source_files():
    files = [f for f in HERE.rglob("*") if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"]
    files.append(p.ROOT / "scripts/run_pepmorph_baseline.cmd")
    # Bind transitive local implementation dependencies, never edit them.
    for name in ("fixed_missing_labels", "gate_constant", "gate_r1", "missing_rate_robustness"):
        files += list((p.ROOT / "experiments" / name).glob("*.py"))
    for name in ("models", "data", "evaluation"):
        files += list((p.ROOT / "src" / name).glob("*.py"))
    return sorted(set(files))


def preflight():
    """Reads/hashes only: no torch import, model load, analysis output or writes."""
    upstream = p.read_json(HERE / "upstream_manifest.json")
    if upstream["revision"] != REVISION:
        raise ValueError("Upstream revision mismatch")
    p.verify_hashes({str(HERE / "upstream" / k): v for k, v in upstream["sha256"].items()})
    frozen = p.read_json(REFERENCE / "study.json")
    parent = p.read_json(PARENT / "study.json")
    for s in (frozen, parent):
        if s["smoke"] or s["missing_rate"] != .5 or s["train_seeds"] != [42, 123, 2026] or s["sample_seeds"] != [48, 49, 50]:
            raise ValueError("Unexpected parent protocol")
        if s["samples_per_target"] != 25 or s["temperature"] != 1 or s["target_tolerance"] != .1:
            raise ValueError("Unexpected target/evaluation budget")
    if p.read_json(REFERENCE / "completed.json")["smoke"]:
        raise ValueError("Formal reference suite not complete")
    bindings = {}
    for directory in (PARENT / "prepared", REFERENCE / "protocol"):
        record = p.verified_stage(directory)
        bindings.update(record["inputs"])
        bindings.update(record["outputs"])
        bindings[str(directory / "completed.json")] = p.digest(directory / "completed.json")
    train = p.read_csv(PARENT / "prepared/train.csv")
    valid = p.read_csv(PARENT / "prepared/valid.csv")
    hidden = {r["peptide"] for r in p.read_csv(PARENT / "prepared/hidden_sequences.csv")}
    train_set, visible = validate_rows(train, hidden)
    valid_set, _ = validate_rows(valid)
    # Only sequence IDs from the test split are used for overlap/augmentation exclusion.
    test_set = {r["peptide"] for r in p.read_csv(PARENT / "prepared/test.csv")}
    if train_set & valid_set or train_set & test_set or valid_set & test_set:
        raise ValueError("Exact split overlap")
    if (len(train), len(valid), len(test_set), len(hidden), visible) != (128871, 16109, 16109, 48704, 48705):
        raise ValueError("Unexpected frozen split/missing-label counts")
    if not hidden <= train_set:
        raise ValueError("Hidden-list sequence absent from train")
    targets = p.read_json(TARGETS)
    if {t["target_id"] for t in targets} != {f"L{n}_P{k}" for n in range(5, 11) for k in range(1, 5)} or len(targets) != 24:
        raise ValueError("Expected 24 fixed targets")
    train_map = {r["peptide"]: r for r in train}
    for target in targets:
        ref = target["reference"]
        if ref["peptide"] not in train_map or not condition(ref)[1][1]:
            raise ValueError("Target is not a visible-AP training reference")
        if condition(ref) != condition(train_map[ref["peptide"]]):
            raise ValueError("Target attributes differ from frozen train")
    # Bind verified old metrics, rows and their checkpoints for fair reuse.
    for method in ("hard", "gate_constant"):
        for seed in (42, 123, 2026):
            for sample in (48, 49, 50):
                arm = REFERENCE / f"rate_50/generation/{method}_{seed}_{sample}"
                record = p.verified_stage(arm)
                bindings.update(record["inputs"])
                bindings.update(record["outputs"])
                bindings[str(arm / "completed.json")] = p.digest(arm / "completed.json")
    # Check imported frozen source against historical bindings where recorded.
    dependencies = source_files()
    for path in dependencies:
        expected = frozen.get("frozen_inputs", {}).get(str(path))
        if expected and p.digest(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    bindings.update(p.fingerprints(dependencies))
    bindings.update(p.fingerprints([PARENT / "study.json", REFERENCE / "study.json",
                                    REFERENCE / "completed.json", p.ROOT / frozen["AP_evaluator"]]))
    return frozen, bindings


def specification(parent, bindings, smoke=False, batch_size=None):
    return dict(version="pepmorph_baseline_v1", upstream_revision=REVISION,
        method=METHOD, smoke=smoke, missing_percent=50,
        train_seeds=[42] if smoke else [42, 123, 2026],
        sample_seeds=[48] if smoke else [48, 49, 50],
        epochs=2 if smoke else 250, batch_size=batch_size or (32 if smoke else 2048),
        learning_rate=.001, weight_decay=.0001, kl_weight=.05, kl_cycles=10,
        scheduler_warmup=100, mask_keep_probability=.5, lambda_mask=1., lambda_cont=.5,
        label_smoothing=.1, augmentation_per_epoch=32 if smoke else 15000,
        augmentation_length_range=[3, 10], smoke_rows=128 if smoke else None,
        temperature=parent["temperature"], target_tolerance=parent["target_tolerance"],
        samples_per_target=2 if smoke else 25, conditions=list(CONDITIONS),
        model=dict(vocab_size=len(TOKENS), latent_dim=24, cond_dim=8, cond_summary_dim=64,
                   max_seq_length=12, encoder_hidden_dim=256, num_encoder_layers=2,
                   decoder_hidden_dim=256, num_decoder_layers=2, nhead=8, dropout=.1),
        validation_seed=20260911, validation_mc_draws=2,
        selection="fixed full-observed validation objective: smoothed CE + .05 KL + mask loss + .5 visible continuous MSE; two fixed posterior draws; no random masks/augmentation",
        sampling="conditional-prior latent draw, temperature=1, exact target length, canonical-AA logits only; no rescoring/rejection/refill",
        augmentation="15000 fresh length-only random train examples per epoch, uniform lengths 3..10; exact held-out IDs excluded; shuffled with real rows without label-based weighting",
        AP_evaluator=parent["AP_evaluator"], AP_evaluation_scope=parent["AP_evaluation_scope"],
        inherited_normalization=True, SA_supervision=False, imputation=False,
        pretrained_weights=False, generation_guidance=False, repair=False,
        frozen_inputs=bindings)


def bind(root, spec):
    if spec["batch_size"] <= 0:
        raise ValueError("Batch size must be positive")
    path = root / "study.json"
    if path.exists():
        if p.read_json(path) != spec:
            raise ValueError("Frozen study configuration changed; use a NEW --name")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Refuse unbound nonempty result directory")
        p.dump(path, spec)


def aggregate(rows, methods, seeds, sample_seeds, count):
    gc.require_grid(rows, methods, seeds, sample_seeds, count)
    per_seed, summary = [], []
    for method in methods:
        for seed in seeds:
            group = [r for r in rows if r["method"] == method and int(r["train_seed"]) == seed]
            per_seed.append(dict(method=method, train_seed=seed,
                                 **{k: statistics.mean(float(r[k]) for r in group) for k in gc.METRICS}))
        for metric in gc.METRICS:
            values = [r[metric] for r in per_seed if r["method"] == method]
            summary.append(dict(method=method, metric=metric, mean=statistics.mean(values),
                                SD_between_training_seeds=statistics.stdev(values) if len(values)>1 else None,
                                n_training_seeds=len(values)))
    return per_seed, summary
