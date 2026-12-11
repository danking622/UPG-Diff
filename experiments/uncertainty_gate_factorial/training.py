"""Train D/E/F with frozen A/B/C data, initialization and validation protocol."""
from pathlib import Path
import math
import torch

from experiments.fixed_missing_labels import engine as e, protocol as p
from experiments.ap_uncertainty_pilot import core as oldc, training as oldt
from . import core as c
from .models import StaticConditionGateDenoiser


def subset(data, limit):
    if limit is None:
        return data
    n = len(data["ids"])
    out = {}
    for key, value in data.items():
        if torch.is_tensor(value):
            out[key] = value[:limit].clone()
        elif isinstance(value, list) and len(value) == n:
            out[key] = list(value[:limit])
        else:
            out[key] = value
    return out


def perturb(data, noise_mode, global_sigma, noise_seed, permutation_seed):
    if noise_mode not in ("posterior", "shuffled"):
        raise ValueError("Invalid uncertainty mode")
    missing = ~data["has_ap"]
    base = data["ap_mean"][missing].clamp(0, 1)
    sigma = data["ap_std"][missing]
    if not base.numel() or not torch.isfinite(base).all() or not torch.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("Invalid cached missing-AP posterior")
    if not (data["ap_confidence"][missing] == 1).all():
        raise ValueError("Factorial arms require explicit reliability=1")
    eps_gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    epsilon = torch.randn(base.shape, generator=eps_gen, dtype=base.dtype)
    fixed_points = int(base.numel())
    if noise_mode == "shuffled":
        perm_gen = torch.Generator(device="cpu").manual_seed(permutation_seed)
        permutation = torch.randperm(base.numel(), generator=perm_gen)
        scale = sigma[permutation]
        fixed_points = int((permutation == torch.arange(base.numel())).sum())
        if not torch.equal(scale.sort().values, sigma.sort().values):
            raise ValueError("Shuffled sigma did not preserve its exact multiset")
    else:
        scale = sigma
    if abs(oldt.matched_sigma(data) - global_sigma) > 1e-12 and len(data["ids"]) > 128:
        raise ValueError("Frozen global sigma mismatch")
    delta = scale * epsilon
    proposed = base + delta
    clipped = proposed.clamp(0, 1)
    output = dict(data)
    output["ap_mean"] = data["ap_mean"].clone()
    output["ap_mean"][missing] = clipped
    stats = {
        "missing_n": int(missing.sum()), "noise_seed": noise_seed,
        "permutation_seed": permutation_seed, "permutation_fixed_points": fixed_points,
        "sigma_mean": scale.double().mean().item(),
        "sigma_mse": scale.double().square().mean().item(),
        "clip_fraction": ((proposed < 0) | (proposed > 1)).double().mean().item(),
        "preclip_delta_mean": delta.double().mean().item(),
        "preclip_delta_mse": delta.double().square().mean().item(),
        "postclip_delta_mean": (clipped-base).double().mean().item(),
        "postclip_delta_mse": (clipped-base).double().square().mean().item(),
    }
    return output, stats


def new_model(gate_mode, state, device):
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


def checkpoint(root, method):
    return root / f"models/{method}_42/best.pt"


def train(root, spec, method, device):
    noise_mode, gate_mode = c.CONFIG[method]
    directory = root / f"models/{method}_42"
    reference = c.reference_root(spec["smoke"])
    inputs = [root / "study.json", root / "runtime.json", reference / "prepared/noise_scale.json",
              oldc.R1 / "cache/train.pt", oldc.R1 / "cache/valid.pt", p.ROOT / spec["pretrain"]]
    if not p.stage_begin(directory, inputs):
        return
    global_sigma = p.read_json(reference / "prepared/noise_scale.json")["constant_sigma"]
    seed = c.SEED
    e.seed_all(seed)
    state = e.pretrained(spec)
    e.seed_all(seed)
    model = new_model(gate_mode, state, device)
    training = subset(e.load(oldc.R1 / "cache/train.pt"), spec["smoke_rows"])
    valid = subset(e.load(oldc.R1 / "cache/valid.pt"), spec["smoke_rows"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"], weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory / "last.pt").exists():
        ck = e.load(directory / "last.pt")
        if ck.get("factorial_method") != method or ck["train_seed"] != seed:
            raise ValueError("Resume checkpoint belongs to another arm")
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        e.restore_rng(ck["rng"])
    for epoch in range(start, spec["generator_epochs"] + 1):
        epoch_data, audit = perturb(
            training, noise_mode, global_sigma,
            spec["condition_noise_seed_base"] + seed * 100000 + epoch,
            spec["uncertainty_permutation_seed_base"] + seed * 100000 + epoch,
        )
        train_metrics, _ = e.token_epoch(model, "gate", epoch_data, spec, device,
                                         seed * 100000 + epoch, optimizer, seed * 100000 + epoch)
        saved = e.rng_state()
        valid_metrics, _ = e.token_epoch(model, "gate", valid, spec, device, spec["validation_noise_seed"])
        e.restore_rng(saved)
        history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics, "AP_noise": audit})
        score = valid_metrics["masked_token_ce"]
        improved, best = score < best, min(best, score)
        ck = {"model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
              "epoch": epoch, "best": best, "rng": e.rng_state(), "method": "gate",
              "factorial_method": method, "noise_mode": noise_mode, "gate_mode": gate_mode,
              "train_seed": seed, "config": {"model": e.MODEL, "data": {"max_length": 10}},
              "model_type": "uncertainty_gate_factorial"}
        if improved:
            e.save_torch(directory / "best.pt", ck)
        e.save_torch(directory / "last.pt", ck)
        p.dump(directory / "history.json", history)
        print(f"{method} seed=42 epoch={epoch}/{spec['generator_epochs']} valid_CE={score:.6f} clip={audit['clip_fraction']:.4%}", flush=True)
    p.stage_finish(directory, [directory / "best.pt", directory / "last.pt", directory / "history.json"])


def load_model(root, method, device):
    ck = e.load(checkpoint(root, method))
    noise_mode, gate_mode = c.CONFIG[method]
    expected = {"factorial_method": method, "noise_mode": noise_mode, "gate_mode": gate_mode,
                "train_seed": 42, "model_type": "uncertainty_gate_factorial"}
    for key, value in expected.items():
        if ck.get(key) != value:
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    model = new_model(gate_mode, None, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()
