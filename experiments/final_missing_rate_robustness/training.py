"""Rate-specific data preparation and resumable seed-42 training."""
from __future__ import annotations

import math

import torch

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels import engine as e
from experiments.ap_uncertainty_pilot.training import perturb
from . import core as c


def prepare_rate10(root, spec, device):
    data = c.data_root(root, 10)
    local = dict(spec, version=c.NAME + "_rate10_data", missing_rate=.10,
                 missing_percent=10, methods=["imputer_cache_only"])
    c.bind_study(data, local)
    p.prepare(data, local)
    e.fit_posterior(data, local, device)
    e.make_cache(data, local, device)
    hidden = {r["peptide"] for r in p.read_csv(data / "prepared/hidden_sequences.csv")}
    _, masks = c.missing_masks()
    if hidden != masks[10]:
        raise ValueError("New 10% mask is not the predeclared nested mask")


def r1_copy(data):
    output = dict(data)
    output["ap_confidence"] = data["ap_confidence"].clone()
    missing = ~data["has_ap"]
    output["ap_confidence"][missing] = 1.0
    if not (output["ap_confidence"][missing] == 1).all():
        raise ValueError("Ours-UP missing reliability must be exactly one")
    return output


def _new_checkpoint_ok(ck, rate, method):
    architecture = "gate" if method == "ours_up" else method
    expected_type = "uncertainty_gated" if method == "ours_up" else "missing_aware"
    return (ck.get("experiment_method") == method and ck.get("missing_percent") == rate and
            ck.get("method") == architecture and ck.get("train_seed") == c.SEED and
            ck.get("model_type") == expected_type and ck.get("config", {}).get("model") == e.MODEL)


def train_one(root, spec, rate, method, device):
    if c.is_reused_model(rate, method, spec["smoke"]):
        print(f"REUSE missing={rate}% method={method} seed=42", flush=True)
        return
    data_root = c.data_root(root, rate)
    p.verified_stage(data_root / "cache")
    directory = root / f"models/rate_{rate}/{method}_42"
    inputs = [root / "study.json", root / "runtime.json", data_root / "cache/train.pt",
              data_root / "cache/valid.pt", c.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return
    architecture = "gate" if method == "ours_up" else method
    e.seed_all(c.SEED)
    state = e.pretrained(spec)
    e.seed_all(c.SEED)
    model = e.new_generator(architecture, state, device)
    train = e.load(data_root / "cache/train.pt")
    valid = e.load(data_root / "cache/valid.pt")
    if method == "ours_up":
        train, valid = r1_copy(train), r1_copy(valid)
        sigma = train["ap_std"][~train["has_ap"]].double().square().mean().sqrt().item()
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("Invalid training uncertainty")
    else:
        sigma = None
    opt = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"], weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if not _new_checkpoint_ok(ck, rate, method):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        e.restore_rng(ck["rng"])
    for epoch in range(start, spec["generator_epochs"] + 1):
        if method == "ours_up":
            epoch_data, noise_audit = perturb(
                train, "posterior", sigma,
                spec["condition_noise_seed_base"] + c.SEED * 100000 + epoch,
            )
        else:
            epoch_data, noise_audit = train, None
        train_metrics, _ = e.token_epoch(model, architecture, epoch_data, spec, device,
                                         c.SEED * 100000 + epoch, opt, c.SEED * 100000 + epoch)
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(model, architecture, valid, spec, device,
                                         spec["validation_noise_seed"])
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        if noise_audit is not None:
            record["AP_noise"] = noise_audit
        history.append(record)
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        ck = {
            "model_state_dict": model.state_dict(), "optimizer": opt.state_dict(),
            "history": history, "epoch": epoch, "best": best, "rng": e.rng_state(),
            "method": architecture, "experiment_method": method, "missing_percent": rate,
            "train_seed": c.SEED, "config": {"model": e.MODEL, "data": {"max_length": 10}},
            "model_type": "uncertainty_gated" if method == "ours_up" else "missing_aware",
        }
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"missing={rate}% method={method} TRAIN_SEED=42 epoch={epoch}/{spec['generator_epochs']} valid_CE={score:.6f}", flush=True)
    p.dump(directory / "training_audit.json", {
        "missing_percent": rate, "method": method, "train_seed": c.SEED,
        "training_rows": len(train["ids"]), "validation_rows": len(valid["ids"]),
        "AP_noise_training_only": method == "ours_up", "validation_uses_mean_AP": True,
        "ours_explicit_reliability": 1.0 if method == "ours_up" else None,
        "checkpoint_selection": "minimum fixed-noise validation masked-token CE",
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    prepare_rate10(root, spec, device)
    jobs = [(rate, method) for rate in spec["rates"] for method in c.METHODS
            if not c.is_reused_model(rate, method, spec["smoke"])]
    for index, (rate, method) in enumerate(jobs, 1):
        print(f"GENERATOR JOB {index}/{len(jobs)}: missing={rate}%, method={method}; this is one TRAIN_SEED=42 run", flush=True)
        train_one(root, spec, rate, method, device)


def verify_training(root, spec):
    p.verified_stage(c.data_root(root, 10) / "cache")
    for rate in spec["rates"]:
        for method in c.METHODS:
            if c.is_reused_model(rate, method, spec["smoke"]):
                if method == "hard" and rate in (30, 70):
                    p.verified_stage(c.OLD_RATES / f"rate_{rate}/models/hard_42")
                elif method in ("hard", "concat"):
                    p.verified_stage(c.FIXED / f"models/{method}_42")
                else:
                    p.verified_stage(c.PILOT / "models/posterior_42")
            else:
                stage = root / f"models/rate_{rate}/{method}_42"
                p.verified_stage(stage)
                history = p.read_json(stage / "history.json")
                if [x["epoch"] for x in history] != list(range(1, spec["generator_epochs"] + 1)):
                    raise ValueError(f"Incomplete training: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, rate, method, device):
    path = c.checkpoint(root, rate, method, spec["smoke"])
    if c.is_reused_model(rate, method, spec["smoke"]):
        if method == "ours_up":
            from experiments.ap_uncertainty_pilot import core as pilot_core
            from experiments.ap_uncertainty_pilot import training as pilot_training
            pilot_spec = p.read_json(c.PILOT / "study.json")
            return pilot_training.load_model(pilot_core.FULL, pilot_spec, "posterior", device)
        parent = c.FIXED if rate == 50 else c.OLD_RATES / f"rate_{rate}"
        return e.load_generator(parent, method, c.SEED, device)
    ck = e.load(path)
    if not _new_checkpoint_ok(ck, rate, method):
        raise ValueError("New checkpoint identity mismatch")
    architecture = "gate" if method == "ours_up" else method
    model = e.new_generator(architecture, None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()

