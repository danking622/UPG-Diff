"""Train the missing confirmatory shuffled-dynamic and posterior-static arms."""
from __future__ import annotations

import math
import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot.training import matched_sigma
from experiments.ours_up_multitrain.training import unit_reliability
from experiments.uncertainty_gate_factorial import training as factor_training
from experiments.uncertainty_gate_factorial.models import StaticConditionGateDenoiser
from . import core as c


def new_model(gate_mode: str, state, device):
    if gate_mode == "dynamic":
        return e.new_generator("gate", state, device)
    if gate_mode != "static":
        raise ValueError("Invalid gate mode")
    model = StaticConditionGateDenoiser(max_length=10, **e.MODEL).to(device)
    if state is not None:
        loaded = model.load_unconditional_weights(state)
        if set(loaded) != set(state):
            raise ValueError("Some unconditional pretrained weights were not transferred")
    return model


def _checkpoint_ok(checkpoint: dict, method: str, train_seed: int, spec: dict) -> bool:
    noise_mode, gate_mode = c.CONFIG[method]
    return (
        checkpoint.get("experiment_method") == method
        and checkpoint.get("noise_mode") == noise_mode
        and checkpoint.get("gate_mode") == gate_mode
        and checkpoint.get("method") == "gate"
        and checkpoint.get("train_seed") == int(train_seed)
        and checkpoint.get("pipeline_posterior_seed") == int(spec["posterior_seeds"][str(train_seed)])
        and checkpoint.get("model_type") == "key_ablation_multitrain"
        and checkpoint.get("config", {}).get("model") == e.MODEL
    )


def train_one(root, spec, method: str, train_seed: int, device):
    if method not in c.NEW_METHODS:
        raise KeyError(method)
    if c.reuse_seed42(spec, train_seed):
        print(f"REUSE factorial TRAIN_SEED=42 checkpoint: {method}", flush=True)
        return
    cache = c.cache_stage(train_seed)
    p.verified_stage(cache)
    directory = c.model_stage(root, method, train_seed)
    inputs = [root / "study.json", root / "runtime.json", cache / "completed.json",
              cache / "train.pt", cache / "valid.pt", c.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return

    noise_mode, gate_mode = c.CONFIG[method]
    e.seed_all(int(train_seed))
    pretrained = e.pretrained(spec)
    e.seed_all(int(train_seed))
    model = new_model(gate_mode, pretrained, device)
    train = factor_training.subset(e.load(cache / "train.pt"), spec["smoke_rows"])
    valid = factor_training.subset(e.load(cache / "valid.pt"), spec["smoke_rows"])
    train, valid = unit_reliability(train), unit_reliability(valid)
    sigma = matched_sigma(train)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid posterior uncertainty")
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"],
                                  weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        checkpoint = e.load(directory / "last.pt")
        if not _checkpoint_ok(checkpoint, method, train_seed, spec):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, best, start = checkpoint["history"], checkpoint["best"], checkpoint["epoch"] + 1
        e.restore_rng(checkpoint["rng"])

    posterior_seed = int(spec["posterior_seeds"][str(train_seed)])
    for epoch in range(start, int(spec["generator_epochs"]) + 1):
        epoch_data, noise_audit = factor_training.perturb(
            train,
            noise_mode,
            sigma,
            int(spec["condition_noise_seed_base"]) + int(train_seed) * 100000 + epoch,
            int(spec["uncertainty_permutation_seed_base"]) + int(train_seed) * 100000 + epoch,
        )
        train_metrics, _ = e.token_epoch(
            model, "gate", epoch_data, spec, device,
            int(train_seed) * 100000 + epoch, optimizer, int(train_seed) * 100000 + epoch,
        )
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(
            model, "gate", valid, spec, device, int(spec["validation_noise_seed"])
        )
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics,
                  "AP_noise": noise_audit}
        history.append(record)
        score = float(valid_metrics["masked_token_ce"])
        improved = score < best
        best = min(best, score)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "epoch": epoch,
            "best": best,
            "rng": e.rng_state(),
            "method": "gate",
            "experiment_method": method,
            "noise_mode": noise_mode,
            "gate_mode": gate_mode,
            "train_seed": int(train_seed),
            "pipeline_posterior_seed": posterior_seed,
            "config": {"model": e.MODEL, "data": {"max_length": 10}},
            "model_type": "key_ablation_multitrain",
        }
        if improved:
            e.save_torch(directory / "best.pt", checkpoint)
        e.save_torch(directory / "last.pt", checkpoint)
        p.dump(directory / "history.json", history)
        print(
            f"method={method} TRAIN_SEED={train_seed} epoch={epoch}/{spec['generator_epochs']} "
            f"valid_CE={score:.6f} clip={noise_audit['clip_fraction']:.4%}",
            flush=True,
        )
    p.dump(directory / "training_audit.json", {
        "method": method,
        "train_seed": int(train_seed),
        "posterior_seed": posterior_seed,
        "training_rows": len(train["ids"]),
        "validation_rows": len(valid["ids"]),
        "noise_mode": noise_mode,
        "gate_mode": gate_mode,
        "AP_noise_training_only": True,
        "validation_uses_mean_AP": True,
        "missing_AP_reliability": 1.0,
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    jobs = [(method, int(train_seed)) for train_seed in spec["train_seeds"]
            for method in c.NEW_METHODS if not c.reuse_seed42(spec, int(train_seed))]
    for index, (method, train_seed) in enumerate(jobs, 1):
        print(f"KEY ABLATION JOB {index}/{len(jobs)}: {method}, TRAIN_SEED={train_seed}", flush=True)
        train_one(root, spec, method, train_seed, device)


def verify_training(root, spec):
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        for method in c.NEW_METHODS:
            if c.reuse_seed42(spec, train_seed):
                p.verified_stage(c.FACTORIAL / f"models/{method}_42")
                continue
            stage = c.model_stage(root, method, train_seed)
            p.verified_stage(stage)
            history = p.read_json(stage / "history.json")
            expected = list(range(1, int(spec["generator_epochs"]) + 1))
            if [int(item["epoch"]) for item in history] != expected:
                raise ValueError(f"Incomplete training history: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, method: str, train_seed: int, device):
    if c.reuse_seed42(spec, train_seed):
        return factor_training.load_model(c.FACTORIAL, method, device)
    checkpoint = e.load(c.checkpoint(root, spec, method, train_seed))
    if not _checkpoint_ok(checkpoint, method, train_seed, spec):
        raise ValueError("Checkpoint identity mismatch")
    _noise_mode, gate_mode = c.CONFIG[method]
    model = new_model(gate_mode, None, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()

