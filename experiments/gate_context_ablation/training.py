"""Train two gate-context ablations on the frozen UPG-Diff posterior caches."""
from __future__ import annotations

import math

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot.training import matched_sigma, perturb
from experiments.ours_up_multitrain.training import unit_reliability
from . import core as c
from .models import ContextAblatedDenoiser


def new_model(variant, state, device):
    model = ContextAblatedDenoiser(variant=variant, max_length=10, **e.MODEL).to(device)
    if state is not None:
        loaded = model.load_unconditional_weights(state)
        if set(loaded) != set(state):
            raise ValueError("Unconditional pretrained weights were not fully transferred")
    return model


def _checkpoint_ok(ck, variant, seed, posterior_seed):
    return (ck.get("method") == "gate" and ck.get("variant") == variant
            and ck.get("model_type") == "gate_context_ablation"
            and ck.get("train_seed") == seed
            and ck.get("pipeline_posterior_seed") == posterior_seed
            and ck.get("config", {}).get("model") == e.MODEL)


def train_one(root, spec, variant, seed, device):
    seed = int(seed)
    cache = c.key.cache_stage(seed)
    p.verified_stage(cache)
    directory = c.model_stage(root, variant, seed)
    inputs = [root / "study.json", root / "runtime.json", cache / "completed.json",
              cache / "train.pt", cache / "valid.pt", c.fixed.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return
    e.seed_all(seed)
    pretrained = e.pretrained(spec)
    e.seed_all(seed)
    model = new_model(variant, pretrained, device)
    train = unit_reliability(e.load(cache / "train.pt"))
    valid = unit_reliability(e.load(cache / "valid.pt"))
    if spec["smoke_rows"]:
        from experiments.uncertainty_gate_factorial.training import subset
        train = subset(train, spec["smoke_rows"])
        valid = subset(valid, spec["smoke_rows"])
    missing = ~train["has_ap"]
    if not spec["smoke"] and (len(train["ids"]) != 128871
                              or int(missing.sum()) != 80166
                              or int(train["has_ap"].sum()) != 48705):
        raise ValueError("Unexpected 50% AP training population")
    sigma = matched_sigma(train)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid sample-specific posterior scale")
    posterior_seed = int(spec["posterior_seeds"][str(seed)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"],
                                  weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if not _checkpoint_ok(ck, variant, seed, posterior_seed):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        e.restore_rng(ck["rng"])
    for epoch in range(start, int(spec["generator_epochs"]) + 1):
        epoch_data, noise_audit = perturb(
            train, "posterior", sigma,
            int(spec["condition_noise_seed_base"]) + seed * 100000 + epoch)
        train_metrics, _ = e.token_epoch(
            model, "gate", epoch_data, spec, device, seed * 100000 + epoch,
            optimizer, seed * 100000 + epoch)
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(
            model, "gate", valid, spec, device, spec["validation_noise_seed"])
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics,
                  "valid": valid_metrics, "AP_noise": noise_audit}
        history.append(record)
        score = float(valid_metrics["masked_token_ce"])
        improved = score < best
        best = min(best, score)
        ck = {
            "model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "epoch": epoch, "best": best, "rng": e.rng_state(),
            "method": "gate", "variant": variant,
            "train_seed": seed, "pipeline_posterior_seed": posterior_seed,
            "model_type": "gate_context_ablation",
            "config": {"model": e.MODEL, "data": {"max_length": 10}},
        }
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"{variant} seed={seed} epoch={epoch}/{spec['generator_epochs']} "
              f"valid_CE={score:.6f} clip={noise_audit['clip_fraction']:.4%}", flush=True)
    p.dump(directory / "training_audit.json", {
        "variant": variant, "train_seed": seed, "posterior_seed": posterior_seed,
        "training_rows": len(train["ids"]), "validation_rows": len(valid["ids"]),
        "visible_train_AP": int(train["has_ap"].sum()),
        "missing_train_AP": int(missing.sum()),
        "sample_specific_AP_noise_training_only": True,
        "validation_uses_posterior_mean": True,
        "missing_AP_reliability": 1.0,
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    jobs = [(variant, int(seed)) for seed in spec["train_seeds"]
            for variant in spec["new_methods"]]
    for index, (variant, seed) in enumerate(jobs, 1):
        print(f"GATE CONTEXT JOB {index}/{len(jobs)}: {variant}, seed={seed}", flush=True)
        train_one(root, spec, variant, seed, device)


def verify_training(root, spec):
    for seed in spec["train_seeds"]:
        for variant in spec["new_methods"]:
            stage = c.model_stage(root, variant, int(seed))
            p.verified_stage(stage)
            history = p.read_json(stage / "history.json")
            if [int(row["epoch"]) for row in history] != list(range(1, spec["generator_epochs"] + 1)):
                raise ValueError(f"Incomplete training history: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, variant, seed, device):
    ck = e.load(c.model_stage(root, variant, int(seed)) / "best.pt")
    posterior_seed = int(spec["posterior_seeds"][str(seed)])
    if not _checkpoint_ok(ck, variant, int(seed), posterior_seed):
        raise ValueError("Wrong gate-context checkpoint")
    model = new_model(variant, None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()
