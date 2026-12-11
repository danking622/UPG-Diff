"""Train the original dynamic-gate denoiser without fitting an AP posterior."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from . import core as c


def mask_only_conditions(batch):
    """Use only the already-redacted AP column; never infer a missing AP value."""
    values = batch["values"].clone()
    reliability = batch["masks"].clone()
    source = torch.where(reliability > 0.5, e.SOURCE_OBSERVED, e.SOURCE_UNKNOWN).long()
    missing = ~batch["has_ap"]
    if (values[missing, 1] != 0).any() or (batch["ap"][missing] != 0).any():
        raise ValueError("Missing AP value or target is not redacted")
    if (reliability[missing, 1] != 0).any() or (source[missing, 1] != e.SOURCE_UNKNOWN).any():
        raise ValueError("Missing AP must have reliability zero and UNKNOWN source")
    if (reliability[~missing, 1] != 1).any() or (source[~missing, 1] != e.SOURCE_OBSERVED).any():
        raise ValueError("Visible AP must remain an observed condition")
    return values, reliability, source


def token_epoch(model, data, spec, device, noise_seed, optimizer=None, shuffle_seed=None):
    model.train(optimizer is not None)
    generator = torch.Generator().manual_seed(noise_seed)
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for _, batch in e.batches(data, spec["batch_size"], device, shuffle_seed):
        corrupted, time, loss_mask = e.noise(batch["ids"], batch["attention"], generator)
        corrupted, time, loss_mask = corrupted.to(device), time.to(device), loss_mask.to(device)
        values, reliability, source = mask_only_conditions(batch)
        with torch.set_grad_enabled(optimizer is not None):
            logits = e.forward(model, "gate", corrupted, time, batch["attention"],
                               values, reliability, source)["token_logits"]
            per_token = F.cross_entropy(logits.transpose(1, 2), batch["ids"],
                                        reduction="none", ignore_index=20)
            count = loss_mask.sum()
            loss = (per_token * loss_mask).sum() / count
            if not torch.isfinite(loss):
                raise ValueError("Non-finite masked-token loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        correct = (logits.argmax(-1) == batch["ids"]) & loss_mask
        total_loss += float((per_token.detach() * loss_mask).sum())
        total_correct += int(correct.sum())
        total_tokens += int(count)
    if not total_tokens:
        raise ValueError("No masked tokens in epoch")
    return {"masked_token_ce": total_loss / total_tokens,
            "masked_AA_accuracy": total_correct / total_tokens,
            "masked_tokens": total_tokens}


def _checkpoint_ok(ck, seed):
    return (ck.get("method") == "gate"
            and ck.get("experiment_method") == "mask_dynamic"
            and ck.get("train_seed") == seed
            and ck.get("model_type") == "uncertainty_gated"
            and ck.get("config", {}).get("model") == e.MODEL)


def train_one(root, spec, seed, device):
    directory = c.model_stage(root, seed)
    inputs = [root / "study.json", root / "runtime.json", c.FIXED / "prepared/completed.json",
              c.ours.TRAIN, c.FIXED / "prepared/valid.csv", c.ours.PRETRAIN]
    if not p.stage_begin(directory, inputs):
        return
    # Same initializer, pretrained weights, optimizer and noise/shuffle seeds as Ours-UP.
    e.seed_all(seed)
    pretrained = e.pretrained(spec)
    e.seed_all(seed)
    model = e.new_generator("gate", pretrained, device)
    train = e.read_features(c.ours.TRAIN, spec["smoke_rows"])
    valid = e.read_features(c.FIXED / "prepared/valid.csv", spec["smoke_rows"])
    if not spec["smoke"] and len(train["ids"]) != 128871:
        raise ValueError("Training split is incomplete")
    mask_only_conditions(train)
    mask_only_conditions(valid)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"],
                                  weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if not _checkpoint_ok(ck, seed):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        e.restore_rng(ck["rng"])
    for epoch in range(start, int(spec["generator_epochs"]) + 1):
        train_metrics = token_epoch(model, train, spec, device, seed * 100000 + epoch,
                                    optimizer, seed * 100000 + epoch)
        saved_rng = e.rng_state()
        valid_metrics = token_epoch(model, valid, spec, device, spec["validation_noise_seed"])
        e.restore_rng(saved_rng)
        history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics})
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        ck = {"model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
              "history": history, "epoch": epoch, "best": best, "rng": e.rng_state(),
              "method": "gate", "experiment_method": "mask_dynamic", "train_seed": seed,
              "config": {"model": e.MODEL, "data": {"max_length": 10}},
              "model_type": "uncertainty_gated"}
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"Mask+Dynamic seed={seed} epoch={epoch}/{spec['generator_epochs']} "
              f"valid_CE={score:.6f}", flush=True)
    p.dump(directory / "training_audit.json", {
        "method": "mask_dynamic", "train_seed": seed,
        "training_rows": len(train["ids"]), "validation_rows": len(valid["ids"]),
        "visible_train_AP": int(train["has_ap"].sum()),
        "missing_train_AP": int((~train["has_ap"]).sum()),
        "posterior_used": False, "missing_AP_value": 0.0,
        "missing_AP_reliability": 0.0, "missing_AP_source": "UNKNOWN",
        "architecture": "UncertaintyGatedDiscreteDenoiser",
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt",
                               directory / "history.json", directory / "training_audit.json"])


def train_all(root, spec, device):
    p.verified_stage(c.FIXED / "prepared")
    for seed in spec["train_seeds"]:
        train_one(root, spec, int(seed), device)


def verify_training(root, spec):
    for seed in spec["train_seeds"]:
        stage = c.model_stage(root, int(seed))
        p.verified_stage(stage)
        history = p.read_json(stage / "history.json")
        if [int(row["epoch"]) for row in history] != list(range(1, spec["generator_epochs"] + 1)):
            raise ValueError(f"Incomplete epoch history: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, seed, device):
    ck = e.load(c.model_stage(root, int(seed)) / "best.pt")
    if not _checkpoint_ok(ck, int(seed)):
        raise ValueError("Wrong Mask+Dynamic checkpoint")
    model = e.new_generator("gate", None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()
