"""Perturb only cached missing-AP means; reuse the original token training loop."""
from pathlib import Path
import math

import torch  # Import before NumPy-backed project modules on Windows.
from experiments.fixed_missing_labels import engine as e, protocol as p
from . import core as c


def matched_sigma(data):
    sigma = data["ap_std"][~data["has_ap"]].double()
    if not sigma.numel() or not torch.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("Missing AP std must be finite and nonnegative")
    return sigma.square().mean().sqrt().item()


def perturb(data, method, global_sigma, noise_seed):
    if method not in c.METHODS:
        raise ValueError(f"Unknown arm: {method}")
    if not math.isfinite(global_sigma) or global_sigma < 0:
        raise ValueError("Invalid constant noise scale")
    missing = ~data["has_ap"]
    raw_mean = data["ap_mean"][missing]
    sigma = data["ap_std"][missing]
    if not torch.isfinite(raw_mean).all() or not torch.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("Invalid cached imputation")
    if not (data["ap_confidence"][missing] == 1).all():
        raise ValueError("All arms require missing AP reliability=1")
    base = raw_mean.clamp(0, 1)
    if method == "mean":
        # Preserve exact cached data path for equivalence to the frozen A checkpoint.
        return data, {"missing_n": int(missing.sum()), "noise_seed": noise_seed, "clip_fraction": 0., "preclip_delta_mean": 0., "preclip_delta_mse": 0., "postclip_delta_mean": 0., "postclip_delta_mse": 0.}
    generator = torch.Generator(device="cpu").manual_seed(noise_seed)
    epsilon = torch.randn(base.shape, generator=generator, dtype=base.dtype)
    scale = sigma if method == "posterior" else torch.full_like(sigma, global_sigma)
    delta = scale * epsilon
    proposed = base + delta
    clipped = proposed.clamp(0, 1)
    output = dict(data)
    output["ap_mean"] = data["ap_mean"].clone()
    output["ap_mean"][missing] = clipped
    stats = dict(missing_n=int(missing.sum()), noise_seed=noise_seed,
                 clip_fraction=((proposed < 0) | (proposed > 1)).double().mean().item(),
                 preclip_delta_mean=delta.double().mean().item(), preclip_delta_mse=delta.double().square().mean().item(),
                 postclip_delta_mean=(clipped-base).double().mean().item(), postclip_delta_mse=(clipped-base).double().square().mean().item())
    return output, stats


def data_split(spec, split):
    data = e.load(c.R1 / f"cache/{split}.pt")
    if spec["smoke_rows"]:
        data = {k: v[:spec["smoke_rows"]] for k, v in data.items()}
    return data


def checkpoint(root, spec, method):
    if method == "mean" and spec["baseline_reuse"]:
        return c.R1 / "models/gate_42/best.pt"
    return root / f"models/{method}_42/best.pt"


def load_model(root, spec, method, device):
    ck = e.load(checkpoint(root, spec, method))
    if ck["method"] != "gate" or ck["train_seed"] != 42 or ck["model_type"] != "uncertainty_gated" or ck["config"]["model"] != e.MODEL:
        raise ValueError("Checkpoint identity/config mismatch")
    if not (method == "mean" and spec["baseline_reuse"]) and ck.get("pilot_method") != method:
        raise ValueError("Wrong pilot arm checkpoint")
    model = e.new_generator("gate", None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()


def train(root, spec, method, device):
    if method == "mean" and spec["baseline_reuse"]:
        print("A/mean: reuse frozen Gate-r1 seed=42 checkpoint; no retraining.", flush=True)
        return
    directory = root / f"models/{method}_42"
    inputs = [root / "study.json", root / "runtime.json", root / "prepared/noise_scale.json", c.R1 / "cache/train.pt", c.R1 / "cache/valid.pt", p.ROOT / spec["pretrain"]]
    if not p.stage_begin(directory, inputs):
        return
    sigma = p.read_json(root / "prepared/noise_scale.json")["constant_sigma"]
    seed = c.SEED
    e.seed_all(seed)
    state = e.pretrained(spec)
    e.seed_all(seed)  # Exactly the original Gate-r1 initialization order.
    model = e.new_generator("gate", state, device)
    training, valid = data_split(spec, "train"), data_split(spec, "valid")
    opt = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"], weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if ck.get("pilot_method") != method or ck["train_seed"] != seed:
            raise ValueError("Resume checkpoint belongs to another arm")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"]+1
        e.restore_rng(ck["rng"])
    for epoch in range(start, spec["generator_epochs"]+1):
        # A local RNG prevents changing dropout / sequence masks / batch shuffling.
        epoch_data, audit = perturb(training, method, sigma, spec["condition_noise_seed_base"] + seed*100000 + epoch)
        train_metrics, _ = e.token_epoch(model, "gate", epoch_data, spec, device, seed*100000+epoch,
                                        opt, seed*100000+epoch)
        saved = e.rng_state()
        # Select every checkpoint using exactly the baseline's mean-condition validation.
        valid_metrics, _ = e.token_epoch(model, "gate", valid, spec, device, spec["validation_noise_seed"])
        e.restore_rng(saved)
        history.append(dict(epoch=epoch, train=train_metrics, valid=valid_metrics, AP_noise=audit))
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        ck = {"model_state_dict": model.state_dict(), "optimizer": opt.state_dict(), "history": history,
              "epoch": epoch, "best": best, "rng": e.rng_state(), "method": "gate", "pilot_method": method,
              "train_seed": seed, "config": {"model": e.MODEL, "data": {"max_length": 10}}, "model_type": "uncertainty_gated"}
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"{method} TRAIN_SEED=42 epoch={epoch}/{spec['generator_epochs']} valid_CE={score:.6f} clip={audit['clip_fraction']:.4%}", flush=True)
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt", directory / "history.json"])
