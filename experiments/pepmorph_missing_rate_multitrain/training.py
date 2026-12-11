"""Resumable PepMorph-adapted training at 10%, 30%, and 70% AP hiding."""
from __future__ import annotations

import math
import time

import torch

from experiments.fixed_missing_labels import protocol as p
from experiments.pepmorph_baseline import engine as e
from experiments.pepmorph_baseline.model import CVAESimpleEnc
from . import core as c


def train_one(root, spec, rate, seed, device, real, valid, heldout):
    directory = c.model_stage(root, rate, seed)
    source = c.data_root(rate)
    inputs = [root / "study.json", root / "runtime.json",
              source / "train.csv", source / "valid.csv", source / "test.csv",
              source / "hidden_sequences.csv"]
    if not p.stage_begin(directory, inputs):
        return
    e.old.seed_all(seed)
    model = CVAESimpleEnc(**spec["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=30, factor=.5)
    start, history, best_score, best_state, best_epoch, seconds = 1, [], math.inf, None, 0, 0.
    if (directory / "resume.json").exists():
        checkpoint = e.read_resume(directory)
        expected_hash = p.digest(root / "study.json")
        if (checkpoint.get("spec_sha256") != expected_hash or checkpoint.get("seed") != seed
                or checkpoint.get("missing_percent") != rate):
            raise ValueError("Resume checkpoint identity mismatch")
        if checkpoint["runtime"] != e.runtime(device):
            raise ValueError("Runtime changed across resume")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        e.old.restore_rng(checkpoint["rng"])
        history, best_state = checkpoint["history"], checkpoint["best_model"]
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        seconds, start = checkpoint["seconds"], checkpoint["epoch"] + 1
        print(f"RESUME missing={rate}% seed={seed} at epoch {start}/{spec['epochs']}", flush=True)
    for epoch in range(start, spec["epochs"] + 1):
        tick = time.perf_counter()
        data, order, audit = e.augmented_epoch(real, spec, seed, epoch, heldout)
        cycle = spec["epochs"] / spec["kl_cycles"]
        beta = spec["kl_weight"] * min(1., (((epoch - 1) % cycle) / cycle) / .5)
        train = e.run_epoch(model, data, spec, device, beta, optimizer, order)
        validation = e.validate(model, valid, spec, device)
        if validation["objective"] < best_score:
            best_score, best_epoch = validation["objective"], epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch > spec["scheduler_warmup"]:
            scheduler.step(validation["objective"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        seconds += elapsed
        history.append({"epoch": epoch, "kl_weight": beta, "train": train,
                        "valid": validation, "lr": optimizer.param_groups[0]["lr"],
                        "seconds": elapsed, **audit})
        e.commit_resume(directory, {
            "epoch": epoch, "seed": seed, "missing_percent": rate,
            "spec_sha256": p.digest(root / "study.json"), "runtime": e.runtime(device),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": e.old.rng_state(),
            "history": history, "best_model": best_state, "best_score": best_score,
            "best_epoch": best_epoch, "seconds": seconds,
        })
        p.dump(directory / "history.json", history)
        print(f"missing={rate}% TRAIN_SEED={seed} epoch={epoch}/{spec['epochs']} "
              f"val_objective={validation['objective']:.6f} best_epoch={best_epoch} "
              f"seconds={elapsed:.1f}", flush=True)
    if [row["epoch"] for row in history] != list(range(1, spec["epochs"] + 1)) or best_state is None:
        raise ValueError("Incomplete training history")
    e.old.save_torch(directory / "best.pt", {
        "model": best_state, "model_config": spec["model"], "seed": seed,
        "missing_percent": rate, "epoch": best_epoch,
        "spec_sha256": p.digest(root / "study.json"),
    })
    p.dump(directory / "training_summary.json", {
        "missing_percent": rate, "seed": seed, "epochs": spec["epochs"],
        "best_epoch": best_epoch, "best_validation_objective": best_score,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "train_validation_seconds": seconds,
        "initialization": "random; no pretrained weights",
        "test_used_for_selection": False, "runtime": e.runtime(device),
    })
    pointer = p.read_json(directory / "resume.json")
    p.stage_finish(directory, [directory / "best.pt", directory / "history.json",
                               directory / "training_summary.json", directory / "resume.json",
                               directory / pointer["slot"]])


def train_all(root, spec, device):
    jobs = [(rate, seed) for rate in spec["new_training_rates"]
            for seed in spec["train_seeds"]]
    for index, (rate, seed) in enumerate(jobs, 1):
        source = c.data_root(rate)
        train_rows = p.read_csv(source / "train.csv")
        valid_rows = p.read_csv(source / "valid.csv")
        heldout = {row["peptide"] for row in valid_rows}
        heldout.update(row["peptide"] for row in p.read_csv(source / "test.csv"))
        if spec["smoke_rows"]:
            train_rows = sorted(train_rows, key=lambda row: p.rank_key(row["peptide"], 981))[:spec["smoke_rows"]]
            valid_rows = sorted(valid_rows, key=lambda row: p.rank_key(row["peptide"], 982))[:spec["smoke_rows"]]
        real, valid = e.pack(train_rows), e.pack(valid_rows)
        print(f"TRAINING JOB {index}/{len(jobs)}: missing={rate}% seed={seed}", flush=True)
        train_one(root, spec, rate, seed, device, real, valid, heldout)


def verify_training(root, spec):
    for rate in spec["new_training_rates"]:
        for seed in spec["train_seeds"]:
            stage = c.model_stage(root, rate, seed)
            p.verified_stage(stage)
            checkpoint = e.old.load(stage / "best.pt")
            if (checkpoint.get("spec_sha256") != p.digest(root / "study.json")
                    or checkpoint.get("missing_percent") != rate
                    or checkpoint.get("seed") != seed
                    or checkpoint.get("model_config") != spec["model"]):
                raise ValueError(f"Checkpoint identity mismatch: {stage}")
            if [row["epoch"] for row in p.read_json(stage / "history.json")] != list(range(1, spec["epochs"] + 1)):
                raise ValueError(f"Incomplete training history: {stage}")


def load_model(root, spec, rate, seed, device):
    checkpoint = e.old.load(c.model_stage(root, rate, seed) / "best.pt")
    if (checkpoint.get("spec_sha256") != p.digest(root / "study.json")
            or checkpoint.get("missing_percent") != rate or checkpoint.get("seed") != seed):
        raise ValueError("Checkpoint identity mismatch")
    model = CVAESimpleEnc(**spec["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()

