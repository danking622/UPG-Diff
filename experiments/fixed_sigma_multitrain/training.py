"""Train only the new fixed-variance dynamic-gate generators."""
from __future__ import annotations

import math

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot.training import matched_sigma, perturb
from experiments.ours_up_multitrain.training import unit_reliability
from . import core as c


def _checkpoint_ok(checkpoint: dict, seed: int, posterior_seed: int, sigma: float | None = None) -> bool:
    valid = (
        checkpoint.get("experiment_method") == c.METHOD
        and checkpoint.get("method") == "gate"
        and checkpoint.get("model_type") == "fixed_sigma_dynamic"
        and checkpoint.get("train_seed") == seed
        and checkpoint.get("pipeline_posterior_seed") == posterior_seed
        and checkpoint.get("config", {}).get("model") == e.MODEL
    )
    if sigma is not None:
        valid = valid and math.isclose(float(checkpoint.get("fixed_sigma", -1)), sigma,
                                       rel_tol=0, abs_tol=1e-12)
    return valid


def train_one(root, spec, seed, device):
    seed = int(seed)
    cache = c.cache_stage(seed)
    p.verified_stage(cache)
    directory = c.model_stage(root, seed)
    inputs = [root / "study.json", root / "runtime.json", cache / "completed.json",
              cache / "train.pt", cache / "valid.pt", c.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return

    # Preserve the parent UPG-Diff initializer order exactly.
    e.seed_all(seed)
    pretrained = e.pretrained(spec)
    e.seed_all(seed)
    model = e.new_generator("gate", pretrained, device)

    train = unit_reliability(e.load(cache / "train.pt"))
    valid = unit_reliability(e.load(cache / "valid.pt"))
    if spec["smoke_rows"]:
        from experiments.uncertainty_gate_factorial.training import subset
        train = subset(train, spec["smoke_rows"])
        valid = subset(valid, spec["smoke_rows"])
    missing = ~train["has_ap"]
    if not missing.any():
        raise ValueError("No missing AP samples in training cache")
    if not spec["smoke"] and (len(train["ids"]) != 128871
                              or int(missing.sum()) != 80166
                              or int(train["has_ap"].sum()) != 48705):
        raise ValueError("Training cache does not match the frozen 50% AP mask")
    sigma = matched_sigma(train)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid training-only matched fixed sigma")
    posterior_seed = int(spec["posterior_seeds"][str(seed)])

    # Match UPG-Diff optimizer, epoch seeds and mean-condition validation.
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"],
                                  weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        checkpoint = e.load(directory / "last.pt")
        if not _checkpoint_ok(checkpoint, seed, posterior_seed, sigma):
            raise ValueError("Resume checkpoint identity or fixed sigma mismatch")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, best, start = checkpoint["history"], checkpoint["best"], checkpoint["epoch"] + 1
        e.restore_rng(checkpoint["rng"])

    for epoch in range(start, int(spec["generator_epochs"]) + 1):
        noise_seed = int(spec["condition_noise_seed_base"]) + seed * 100000 + epoch
        epoch_data, noise_audit = perturb(train, "constant_noise", sigma, noise_seed)
        train_metrics, _ = e.token_epoch(model, "gate", epoch_data, spec, device,
                                         seed * 100000 + epoch, optimizer,
                                         seed * 100000 + epoch)
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(model, "gate", valid, spec, device,
                                         spec["validation_noise_seed"])
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics,
                  "valid": valid_metrics, "AP_noise": noise_audit}
        history.append(record)
        score = float(valid_metrics["masked_token_ce"])
        improved = score < best
        best = min(best, score)
        checkpoint = {
            "model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "epoch": epoch, "best": best, "rng": e.rng_state(),
            "method": "gate", "experiment_method": c.METHOD,
            "train_seed": seed, "pipeline_posterior_seed": posterior_seed,
            "fixed_sigma": sigma,
            "config": {"model": e.MODEL, "data": {"max_length": 10}},
            "model_type": "fixed_sigma_dynamic",
        }
        if improved:
            e.save_torch(directory / "best.pt", checkpoint)
        e.save_torch(directory / "last.pt", checkpoint)
        p.dump(directory / "history.json", history)
        print(f"Fixed-sigma seed={seed} epoch={epoch}/{spec['generator_epochs']} "
              f"sigma={sigma:.6f} valid_CE={score:.6f} "
              f"clip={noise_audit['clip_fraction']:.4%}", flush=True)

    p.dump(directory / "training_audit.json", {
        "method": c.METHOD, "train_seed": seed, "posterior_seed": posterior_seed,
        "training_rows": len(train["ids"]), "validation_rows": len(valid["ids"]),
        "visible_train_AP": int(train["has_ap"].sum()),
        "missing_train_AP": int(missing.sum()),
        "fixed_sigma": sigma, "fixed_variance_before_clipping": sigma * sigma,
        "noise_only_missing_training_AP": True,
        "validation_uses_unperturbed_posterior_mean": True,
        "missing_AP_reliability": 1.0,
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    for seed in spec["train_seeds"]:
        train_one(root, spec, seed, device)


def verify_training(root, spec):
    for seed in spec["train_seeds"]:
        stage = c.model_stage(root, seed)
        p.verified_stage(stage)
        history = p.read_json(stage / "history.json")
        if [int(row["epoch"]) for row in history] != list(range(1, spec["generator_epochs"] + 1)):
            raise ValueError(f"Incomplete epoch history: {stage}")
        audit = p.read_json(stage / "training_audit.json")
        if not spec["smoke"] and (audit["training_rows"] != 128871
                                  or audit["missing_train_AP"] != 80166):
            raise ValueError("Unexpected fixed-sigma training population")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, seed, device):
    seed = int(seed)
    checkpoint = e.load(c.model_stage(root, seed) / "best.pt")
    posterior_seed = int(spec["posterior_seeds"][str(seed)])
    if not _checkpoint_ok(checkpoint, seed, posterior_seed):
        raise ValueError("Wrong Fixed-sigma + Dynamic checkpoint")
    model = e.new_generator("gate", None, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()
