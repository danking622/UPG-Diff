"""Resumable rate-specific posterior and generator training."""
from __future__ import annotations

import math

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot.training import perturb
from . import core as c


def unit_reliability(data):
    output = dict(data)
    output["ap_confidence"] = data["ap_confidence"].clone()
    missing = ~data["has_ap"]
    output["ap_confidence"][missing] = 1.0
    if not (output["ap_confidence"][missing] == 1).all():
        raise ValueError("UPG-Diff missing AP reliability must equal one")
    return output


def prepare_pipeline(root, spec, rate: int, train_seed: int, device):
    pipeline = c.pipeline_root(root, rate, train_seed)
    local = dict(spec)
    local.update(
        version=f"{c.NAME}_rate{rate}_pipeline_{train_seed}",
        missing_rate=rate / 100.0,
        missing_percent=rate,
        train_seeds=[train_seed],
        posterior_seed=int(spec["posterior_seeds"][str(train_seed)]),
        pipeline_train_seed=train_seed,
        pipeline_role="independent posterior plus paired Hard and UPG-Diff generators",
    )
    c.bind_study(pipeline, local)
    p.prepare(pipeline, local)
    actual = {row["peptide"] for row in p.read_csv(pipeline / "prepared/hidden_sequences.csv")}
    expected = c._expected_mask(rate)
    if actual != expected:
        raise ValueError(f"Pipeline {rate}% missing-label mask differs from frozen protocol")
    e.fit_posterior(pipeline, local, device)
    e.make_cache(pipeline, local, device)


def _checkpoint_ok(checkpoint: dict, rate: int, method: str, train_seed: int,
                   posterior_seed: int) -> bool:
    architecture = "gate" if method == "ours_up" else method
    expected_type = "uncertainty_gated" if method == "ours_up" else "missing_aware"
    return (
        checkpoint.get("experiment_method") == method
        and checkpoint.get("missing_percent") == rate
        and checkpoint.get("method") == architecture
        and checkpoint.get("train_seed") == train_seed
        and checkpoint.get("pipeline_posterior_seed") == posterior_seed
        and checkpoint.get("model_type") == expected_type
        and checkpoint.get("config", {}).get("model") == e.MODEL
    )


def train_one(root, spec, rate: int, method: str, train_seed: int, device):
    pipeline = c.pipeline_root(root, rate, train_seed)
    p.verified_stage(pipeline / "cache")
    directory = c.model_stage(root, rate, method, train_seed)
    inputs = [
        root / "study.json", root / "runtime.json", pipeline / "study.json",
        pipeline / "posterior/completed.json", pipeline / "cache/train.pt",
        pipeline / "cache/valid.pt", c.PRETRAIN,
    ]
    if not p.stage_begin(directory, inputs):
        return
    architecture = "gate" if method == "ours_up" else method
    posterior_seed = int(spec["posterior_seeds"][str(train_seed)])
    e.seed_all(train_seed)
    pretrained = e.pretrained(spec)
    e.seed_all(train_seed)
    model = e.new_generator(architecture, pretrained, device)
    train = e.load(pipeline / "cache/train.pt")
    valid = e.load(pipeline / "cache/valid.pt")
    if method == "ours_up":
        train, valid = unit_reliability(train), unit_reliability(valid)
        sigma = train["ap_std"][~train["has_ap"]].double().square().mean().sqrt().item()
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("Invalid posterior uncertainty")
    else:
        sigma = None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec["generator_lr"], weight_decay=spec["weight_decay"]
    )
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        checkpoint = e.load(directory / "last.pt")
        if not _checkpoint_ok(checkpoint, rate, method, train_seed, posterior_seed):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, best, start = checkpoint["history"], checkpoint["best"], checkpoint["epoch"] + 1
        e.restore_rng(checkpoint["rng"])

    for epoch in range(start, spec["generator_epochs"] + 1):
        if method == "ours_up":
            epoch_data, noise_audit = perturb(
                train, "posterior", sigma,
                spec["condition_noise_seed_base"] + train_seed * 100000 + epoch,
            )
        else:
            epoch_data, noise_audit = train, None
        train_metrics, _ = e.token_epoch(
            model, architecture, epoch_data, spec, device,
            train_seed * 100000 + epoch, optimizer, train_seed * 100000 + epoch,
        )
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(
            model, architecture, valid, spec, device, spec["validation_noise_seed"]
        )
        e.restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        if noise_audit is not None:
            record["AP_noise"] = noise_audit
        history.append(record)
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "epoch": epoch,
            "best": best,
            "rng": e.rng_state(),
            "method": architecture,
            "experiment_method": method,
            "missing_percent": rate,
            "train_seed": train_seed,
            "pipeline_posterior_seed": posterior_seed,
            "config": {"model": e.MODEL, "data": {"max_length": 10}},
            "model_type": "uncertainty_gated" if method == "ours_up" else "missing_aware",
        }
        if improved:
            e.save_torch(directory / "best.pt", checkpoint)
        e.save_torch(directory / "last.pt", checkpoint)
        p.dump(directory / "history.json", history)
        print(
            f"missing={rate}% method={method} TRAIN_SEED={train_seed} "
            f"POSTERIOR_SEED={posterior_seed} epoch={epoch}/{spec['generator_epochs']} "
            f"valid_CE={score:.6f}", flush=True,
        )
    p.dump(directory / "training_audit.json", {
        "missing_percent": rate,
        "method": method,
        "train_seed": train_seed,
        "posterior_seed": posterior_seed,
        "training_rows": len(train["ids"]),
        "validation_rows": len(valid["ids"]),
        "AP_noise_training_only": method == "ours_up",
        "validation_uses_mean_AP": True,
        "UPG_explicit_missing_AP_reliability": 1.0 if method == "ours_up" else None,
        "checkpoint_selection": spec["checkpoint_selection"],
    })
    p.stage_finish(directory, [
        directory / "best.pt", directory / "last.pt", directory / "history.json",
        directory / "training_audit.json",
    ])


def train_all(root, spec, device):
    jobs = []
    for rate in spec["rates"]:
        for train_seed in spec["train_seeds"]:
            if c.reused_formal_arm(spec, rate, train_seed):
                print(f"REUSE frozen arm missing={rate}% TRAIN_SEED={train_seed}", flush=True)
                continue
            prepare_pipeline(root, spec, rate, train_seed, device)
            jobs.extend((rate, method, train_seed) for method in c.METHODS)
    for index, (rate, method, train_seed) in enumerate(jobs, 1):
        print(
            f"GENERATOR JOB {index}/{len(jobs)}: missing={rate}%, method={method}, "
            f"TRAIN_SEED={train_seed}", flush=True,
        )
        train_one(root, spec, rate, method, train_seed, device)


def verify_training(root, spec):
    for rate in spec["rates"]:
        for train_seed in spec["train_seeds"]:
            if c.reused_formal_arm(spec, rate, train_seed):
                for method in c.METHODS:
                    p.verified_stage(c.source_generation(rate, method, train_seed, spec["sample_seeds"][0]))
                continue
            pipeline = c.pipeline_root(root, rate, train_seed)
            p.verified_stage(pipeline / "posterior")
            p.verified_stage(pipeline / "cache")
            for method in c.METHODS:
                stage = c.model_stage(root, rate, method, train_seed)
                p.verified_stage(stage)
                history = p.read_json(stage / "history.json")
                expected = list(range(1, spec["generator_epochs"] + 1))
                if [int(item["epoch"]) for item in history] != expected:
                    raise ValueError(f"Incomplete training history: {stage}")
    p.verify_hashes(spec["frozen_inputs"])


def load_model(root, spec, rate: int, method: str, train_seed: int, device):
    if c.reused_formal_arm(spec, rate, train_seed):
        raise ValueError("Frozen arms are imported as candidates and must not reload a model")
    checkpoint = e.load(c.checkpoint(root, spec, rate, method, train_seed))
    posterior_seed = int(spec["posterior_seeds"][str(train_seed)])
    if not _checkpoint_ok(checkpoint, rate, method, train_seed, posterior_seed):
        raise ValueError("Checkpoint identity mismatch")
    architecture = "gate" if method == "ours_up" else method
    model = e.new_generator(architecture, None, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()
