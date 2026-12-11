"""Train Mean-gate on the frozen independent AP-imputation pipelines."""
from __future__ import annotations

import math
import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import core as source
from . import core as c


def unit_reliability(data):
    output = dict(data)
    output["ap_confidence"] = data["ap_confidence"].clone()
    output["ap_confidence"][~data["has_ap"]] = 1.0
    return output


def source_cache(train_seed: int):
    if train_seed not in (123, 2026):
        raise ValueError("Only new Mean-gate seeds 123/2026 use multi-seed caches")
    return source.pipeline_root(c.SOURCE, train_seed) / "cache"


def _checkpoint_ok(ck: dict, train_seed: int, spec: dict) -> bool:
    return (ck.get("method") == "gate" and ck.get("experiment_method") == "mean_gate"
            and ck.get("train_seed") == train_seed
            and ck.get("pipeline_posterior_seed") == int(spec["posterior_seeds"][str(train_seed)])
            and ck.get("model_type") == "uncertainty_gated"
            and ck.get("config", {}).get("model") == e.MODEL)


def train_one(root, spec, train_seed, device):
    if train_seed == 42:
        print("REUSE frozen Mean-gate TRAIN_SEED=42 checkpoint", flush=True)
        return
    cache = source_cache(train_seed)
    p.verified_stage(cache)
    directory = c.model_stage(root, train_seed)
    inputs = [root / "study.json", root / "runtime.json", cache / "completed.json",
              cache / "train.pt", cache / "valid.pt", c.SOURCE / "study.json", source.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return
    e.seed_all(train_seed)
    pretrained = e.pretrained(spec)
    e.seed_all(train_seed)
    model = e.new_generator("gate", pretrained, device)
    train = unit_reliability(e.load(cache / "train.pt"))
    valid = unit_reliability(e.load(cache / "valid.pt"))
    if spec["smoke_rows"]:
        n = int(spec["smoke_rows"])
        train = {k: v[:n] for k, v in train.items()}
        valid = {k: v[:n] for k, v in valid.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"],
                                  weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if not _checkpoint_ok(ck, train_seed, spec):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        e.restore_rng(ck["rng"])
    for epoch in range(start, int(spec["generator_epochs"]) + 1):
        train_metrics, _ = e.token_epoch(model, "gate", train, spec, device,
                                         train_seed * 100000 + epoch, optimizer,
                                         train_seed * 100000 + epoch)
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(model, "gate", valid, spec, device,
                                         spec["validation_noise_seed"])
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        history.append(record)
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        ck = {"model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
              "history": history, "epoch": epoch, "best": best, "rng": e.rng_state(),
              "method": "gate", "experiment_method": "mean_gate", "train_seed": train_seed,
              "pipeline_posterior_seed": int(spec["posterior_seeds"][str(train_seed)]),
              "config": {"model": e.MODEL, "data": {"max_length": 10}},
              "model_type": "uncertainty_gated"}
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"Mean-gate TRAIN_SEED={train_seed} epoch={epoch}/{spec['generator_epochs']} "
              f"valid_CE={score:.6f}", flush=True)
    p.dump(directory / "training_audit.json", {
        "method": "mean_gate", "train_seed": train_seed,
        "posterior_seed": int(spec["posterior_seeds"][str(train_seed)]),
        "training_rows": len(train["ids"]), "validation_rows": len(valid["ids"]),
        "missing_AP_uses_posterior_mean": True, "AP_noise_training_only": False,
        "missing_AP_reliability": 1.0, "learned_dynamic_gate": True,
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    for index, train_seed in enumerate(spec["train_seeds"], 1):
        print(f"MEAN-GATE JOB {index}/{len(spec['train_seeds'])}: TRAIN_SEED={train_seed}", flush=True)
        train_one(root, spec, int(train_seed), device)


def verify_training(root, spec):
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        if train_seed == 42:
            p.verified_stage(c.GATE / "models/gate_42")
            continue
        stage = c.model_stage(root, train_seed)
        p.verified_stage(stage)
        history = p.read_json(stage / "history.json")
        if [int(x["epoch"]) for x in history] != list(range(1, int(spec["generator_epochs"]) + 1)):
            raise ValueError(f"Incomplete Mean-gate history: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, train_seed, device):
    train_seed = int(train_seed)
    ck = e.load(c.checkpoint(root, train_seed))
    if train_seed == 42:
        ok = (ck.get("method") == "gate" and ck.get("train_seed") == 42
              and ck.get("model_type") == "uncertainty_gated"
              and ck.get("config", {}).get("model") == e.MODEL)
    else:
        ok = _checkpoint_ok(ck, train_seed, spec)
    if not ok:
        raise ValueError("Mean-gate checkpoint identity mismatch")
    model = e.new_generator("gate", None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()

