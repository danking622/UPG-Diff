"""Training with permanently redacted AP labels and shared cached imputations."""
from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as p
from src.data.peptide_dataset import encode_peptide, MASK_ID
from src.models.discrete_diffusion import UnconditionalDiscreteDenoiser
from src.models.condition_posterior import ConditionPosterior
from src.models.missing_aware_diffusion import MissingAwareDiscreteDenoiser
from src.models.uncertainty_gated_diffusion import (
    UncertaintyGatedDiscreteDenoiser, SOURCE_OBSERVED, SOURCE_IMPUTED, SOURCE_UNKNOWN,
)

BASE = dict(hidden_dim=256, num_layers=4, num_heads=8, dropout=0.1, timesteps=100)
MODEL = dict(**BASE, condition_dim=8, condition_hidden_dim=128, descriptor_dim=5)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def load(path, device="cpu"):
    # Only locally created, content-bound checkpoints are loaded by this study.
    return torch.load(path, map_location=device, weights_only=False)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def features(rows):
    ids, attention, values, masks, labels, has = [], [], [], [], [], []
    for row in rows:
        seq = row["peptide"]
        token, att = encode_peptide(seq, 10)
        ids.append(token)
        attention.append(att)
        observed = int(float(row["has_ap"]))
        ap = p.number(row, "ap_norm") if observed else 0.0
        hm = int(float(row["has_hydrophobic_moment"]))
        values.append([len(seq)/10, ap, p.number(row, "aromatic_ratio"),
                       p.number(row, "hydrophobic_ratio"), p.number(row, "net_charge_recomputed_norm"),
                       min(1., max(0., (p.number(row, "beta_propensity")-.37)/1.33)),
                       min(1., max(0., p.number(row, "beta_amphiphilicity")/9.)),
                       p.number(row, "hydrophobic_moment_norm") if hm else 0.])
        masks.append([1, observed, 1, 1, 1, 1, 1, hm])
        labels.append(ap)
        has.append(bool(observed))
    return {"ids": torch.tensor(ids, dtype=torch.long),
            "attention": torch.tensor(attention, dtype=torch.bool),
            "values": torch.tensor(values, dtype=torch.float32),
            "masks": torch.tensor(masks, dtype=torch.float32),
            "ap": torch.tensor(labels, dtype=torch.float32),
            "has_ap": torch.tensor(has, dtype=torch.bool),
            "sequences": [r["peptide"] for r in rows]}


def read_features(path, limit=None, observed_only=False):
    rows = p.read_csv(path)
    if observed_only:
        rows = [r for r in rows if int(float(r["has_ap"]))]
    if limit:
        rows = sorted(rows, key=lambda r: p.rank_key(r["peptide"], 981))[:limit]
    if not rows:
        raise ValueError(f"No usable rows: {path}")
    return features(rows)


def batches(data, batch_size, device, shuffle_seed=None):
    n = len(data["ids"])
    indices = torch.arange(n)
    if shuffle_seed is not None:
        indices = torch.randperm(n, generator=torch.Generator().manual_seed(shuffle_seed))
    for i in range(0, n, batch_size):
        index = indices[i:i+batch_size]
        yield index, {k: v[index].to(device) for k, v in data.items() if torch.is_tensor(v)}


def pretrained(spec):
    checkpoint = load(p.ROOT / spec["pretrain"])
    cfg = checkpoint["config"]
    if cfg["model"] != BASE or int(cfg["data"]["max_length"]) != 10:
        raise ValueError("Unexpected sequence-only pretrain configuration; do not silently adapt it.")
    for split in ("train", "valid"):
        configured = (p.ROOT / cfg["data"][f"{split}_csv"]).resolve()
        if configured != (p.ROOT / f"data/processed/{split}.csv").resolve():
            raise ValueError("Pretraining split path differs from the fixed study split")
    state = checkpoint["model_state_dict"]
    expected = UnconditionalDiscreteDenoiser(max_length=10, **BASE)
    expected.load_state_dict(state, strict=True)
    # This confirms schema and recorded paths, not historical checkpoint/data provenance.
    return state


def posterior_output(backbone, posterior, batch):
    zero = torch.zeros(len(batch["ids"]), dtype=torch.long, device=batch["ids"].device)
    emb = backbone.masked_mean(backbone.encode(batch["ids"], zero, batch["attention"]), batch["attention"])
    values = batch["values"].clone()
    masks = batch["masks"].clone()
    values[:, 1] = 0
    masks[:, 1] = 0
    # Original posterior schema has AP and SA; SA is always zero and never supervised.
    z = torch.zeros_like(values[:, :1])
    values = torch.cat((values[:, :2], z, values[:, 2:]), dim=1)
    masks = torch.cat((masks[:, :2], z, masks[:, 2:]), dim=1)
    return posterior(emb, values, masks)


def load_posterior(study, device):
    ck = load(Path(study)/"posterior/best.pt")
    backbone = UnconditionalDiscreteDenoiser(max_length=10, **BASE).to(device)
    posterior = ConditionPosterior(sequence_dim=256, condition_dim=9, hidden_dim=256, dropout=.1).to(device)
    backbone.load_state_dict(ck["backbone"])
    posterior.load_state_dict(ck["posterior"])
    backbone.eval()
    posterior.eval()
    return backbone, posterior


def fit_posterior(study, spec, device):
    study = Path(study)
    p.verified_stage(study/"prepared")
    directory = study/"posterior"
    inputs = [study/"study.json", study/"prepared/train.csv", study/"prepared/valid.csv", p.ROOT/spec["pretrain"]]
    if not p.stage_begin(directory, inputs):
        return
    seed_all(spec["posterior_seed"])
    train = read_features(study/"prepared/train.csv", spec["smoke_rows"], True)
    valid = read_features(study/"prepared/valid.csv", spec["smoke_rows"], True)
    backbone = UnconditionalDiscreteDenoiser(max_length=10, **BASE).to(device)
    backbone.load_state_dict(pretrained(spec))
    posterior = ConditionPosterior(sequence_dim=256, condition_dim=9, hidden_dim=256, dropout=.1).to(device)
    parameters = list(backbone.parameters()) + list(posterior.parameters())
    opt = torch.optim.AdamW(parameters, lr=spec["posterior_lr"], weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory/"last.pt").exists():
        ck = load(directory/"last.pt")
        backbone.load_state_dict(ck["backbone"])
        posterior.load_state_dict(ck["posterior"])
        opt.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"]+1
        restore_rng(ck["rng"])
    for epoch in range(start, spec["posterior_epochs"]+1):
        record = {"epoch": epoch}
        for phase, data in (("train", train), ("valid", valid)):
            training = phase == "train"
            backbone.train(training)
            posterior.train(training)
            total, abs_error, n = 0., 0., 0
            for _, batch in batches(data, spec["batch_size"], device, epoch+spec["posterior_seed"] if training else None):
                with torch.set_grad_enabled(training):
                    out = posterior_output(backbone, posterior, batch)
                    error = out["ap_mean"]-batch["ap"]
                    losses = .5*(out["ap_logvar"] + error.square()*torch.exp(-out["ap_logvar"]))
                    loss = losses.mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite posterior loss")
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(parameters, 1.)
                        opt.step()
                total += float(losses.detach().sum())
                abs_error += float(error.detach().abs().sum())
                n += len(error)
            record[phase+"_gaussian_nll_without_constant"] = total/n
            record[phase+"_mae"] = abs_error/n
        score = record["valid_gaussian_nll_without_constant"]
        history.append(record)
        improved = score < best
        best = min(best, score)
        ck = {"backbone": backbone.state_dict(), "posterior": posterior.state_dict(),
              "optimizer": opt.state_dict(), "history": history, "best": best,
              "epoch": epoch, "rng": rng_state()}
        if improved:
            save_torch(directory/"best.pt", ck)
        save_torch(directory/"last.pt", ck)
        p.dump(directory/"history.json", history)
        print(f"Posterior epoch {epoch}/{spec['posterior_epochs']}: {record}", flush=True)
    p.stage_finish(directory, [directory/"best.pt", directory/"last.pt", directory/"history.json"])


@torch.no_grad()
def cache_data(backbone, posterior, data, spec, device):
    predictions = {key: [] for key in ("ap_mean", "ap_std", "ap_confidence")}
    for _, batch in batches(data, spec["batch_size"], device):
        out = posterior_output(backbone, posterior, batch)
        for key in predictions:
            predictions[key].append(out[key].cpu())
    data.update({key: torch.cat(items) for key, items in predictions.items()})
    if not all(torch.isfinite(data[k]).all() for k in predictions):
        raise ValueError("Non-finite cached posterior prediction")
    return data


def make_cache(study, spec, device):
    study = Path(study)
    p.verified_stage(study/"posterior")
    directory = study/"cache"
    inputs = [study/"study.json", study/"posterior/best.pt", study/"prepared/train.csv", study/"prepared/valid.csv"]
    if not p.stage_begin(directory, inputs):
        return
    backbone, posterior = load_posterior(study, device)
    outputs = []
    for split in ("train", "valid"):
        data = read_features(study/f"prepared/{split}.csv", spec["smoke_rows"])
        data = cache_data(backbone, posterior, data, spec, device)
        path = directory/f"{split}.pt"
        save_torch(path, data)
        outputs.append(path)
        print(f"Cached {split}: {len(data['ids'])} sequences", flush=True)
    p.stage_finish(directory, outputs)


def conditions(batch, method, all_imputed=False, override=None):
    values, reliability = batch["values"].clone(), batch["masks"].clone()
    source = torch.where(reliability > .5, SOURCE_OBSERVED, SOURCE_UNKNOWN).long()
    missing = torch.ones_like(batch["has_ap"]) if all_imputed else ~batch["has_ap"]
    values[missing, 1] = batch["ap_mean"][missing].clamp(0, 1)
    r = batch["ap_confidence"] if override is None else override
    reliability[missing, 1] = 1. if method == "hard" else r[missing]
    source[missing, 1] = SOURCE_IMPUTED
    return values, reliability, source


def forward(model, method, ids, time, attention, values, reliability, source):
    args = dict(input_ids=ids, timesteps=time, attention_mask=attention, condition_values=values)
    if method == "gate":
        return model(**args, condition_reliability=reliability, condition_source=source)
    return model(**args, condition_mask=reliability)


def noise(ids, attention, generator):
    # Dedicated CPU RNG: identical sequence order, masks and timesteps across architectures.
    ids, attention = ids.cpu(), attention.cpu()
    time = torch.randint(1, 101, (len(ids),), generator=generator)
    mask = (torch.rand(ids.shape, generator=generator) < time[:, None]/100.) & attention
    empty = ~mask.any(dim=1)
    for row in torch.where(empty)[0].tolist():
        pos = int(torch.randint(int(attention[row].sum()), (1,), generator=generator))
        mask[row, pos] = True
    corrupted = ids.clone()
    corrupted[mask] = MASK_ID
    return corrupted, time, mask


def new_generator(method, state, device):
    cls = UncertaintyGatedDiscreteDenoiser if method == "gate" else MissingAwareDiscreteDenoiser
    model = cls(max_length=10, **MODEL).to(device)
    if state is not None:
        keys = model.load_unconditional_weights(state)
        if set(keys) != set(state):
            raise ValueError("Some pretrained weights were not transferred")
    return model


def token_epoch(model, method, data, spec, device, noise_seed, opt=None,
                shuffle_seed=None, all_imputed=False, overrides=None, return_rows=False):
    model.train(opt is not None)
    generator = torch.Generator().manual_seed(noise_seed)
    total_loss, total_correct, total_tokens = 0., 0, 0
    records = []
    for index, batch in batches(data, spec["batch_size"], device, shuffle_seed):
        corrupted, time, loss_mask = noise(batch["ids"], batch["attention"], generator)
        corrupted, time, loss_mask = corrupted.to(device), time.to(device), loss_mask.to(device)
        override = overrides[index].to(device) if overrides is not None else None
        values, r, source = conditions(batch, method, all_imputed, override)
        with torch.set_grad_enabled(opt is not None):
            logits = forward(model, method, corrupted, time, batch["attention"], values, r, source)["token_logits"]
            # PAD=20 is outside the 20-AA prediction vocabulary; ignore it explicitly.
            per_token = F.cross_entropy(logits.transpose(1, 2), batch["ids"], reduction="none", ignore_index=20)
            count = loss_mask.sum()
            loss = (per_token*loss_mask).sum()/count
            if not torch.isfinite(loss):
                raise ValueError("Non-finite generator loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        correct = (logits.argmax(-1) == batch["ids"]) & loss_mask
        total_loss += float((per_token.detach()*loss_mask).sum())
        total_correct += int(correct.sum())
        total_tokens += int(count)
        if return_rows:
            sums = (per_token.detach()*loss_mask).sum(1).cpu().tolist()
            counts = loss_mask.sum(1).cpu().tolist()
            rights = correct.sum(1).cpu().tolist()
            for j, n, c, s in zip(index.tolist(), counts, rights, sums):
                records.append({"index": j, "sequence": data["sequences"][j],
                                "masked_tokens": n, "correct": c, "loss_sum": s})
    metrics = {"masked_token_ce": total_loss/total_tokens,
               "masked_AA_accuracy": total_correct/total_tokens, "masked_tokens": total_tokens}
    return metrics, records


def train_generator(study, spec, method, seed, device):
    study = Path(study)
    directory = study/f"models/{method}_{seed}"
    inputs = [study/"study.json", study/"cache/train.pt", study/"cache/valid.pt", p.ROOT/spec["pretrain"]]
    if not p.stage_begin(directory, inputs):
        return
    seed_all(seed)
    state = pretrained(spec)
    # Re-seed after checkpoint validation so model initialization has a stable definition.
    seed_all(seed)
    model = new_generator(method, state, device)
    train, valid = load(study/"cache/train.pt"), load(study/"cache/valid.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=spec["generator_lr"], weight_decay=spec["weight_decay"])
    history, best, start = [], math.inf, 1
    if (directory/"last.pt").exists():
        ck = load(directory/"last.pt")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], ck["best"], ck["epoch"]+1
        restore_rng(ck["rng"])
    for epoch in range(start, spec["generator_epochs"]+1):
        train_metrics, _ = token_epoch(model, method, train, spec, device,
                                      seed*100000+epoch, opt, seed*100000+epoch)
        # Validation must not consume training dropout RNG; use the same noise every epoch.
        saved_rng = rng_state()
        valid_metrics, _ = token_epoch(model, method, valid, spec, device, spec["validation_noise_seed"])
        restore_rng(saved_rng)
        record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        history.append(record)
        score = valid_metrics["masked_token_ce"]
        improved = score < best
        best = min(best, score)
        ck = {"model_state_dict": model.state_dict(), "optimizer": opt.state_dict(),
              "history": history, "epoch": epoch, "best": best, "rng": rng_state(),
              "method": method, "train_seed": seed, "parameters": sum(x.numel() for x in model.parameters()),
              "config": {"model": MODEL, "data": {"max_length": 10}},
              "model_type": "uncertainty_gated" if method == "gate" else "missing_aware"}
        if improved:
            save_torch(directory/"best.pt", ck)
        save_torch(directory/"last.pt", ck)
        p.dump(directory/"history.json", history)
        print(f"{method} seed={seed} epoch={epoch}/{spec['generator_epochs']}: {record}", flush=True)
    p.stage_finish(directory, [directory/"best.pt", directory/"last.pt", directory/"history.json"])


def load_generator(study, method, seed, device):
    ck = load(Path(study)/f"models/{method}_{seed}/best.pt")
    if ck["method"] != method or ck["train_seed"] != seed:
        raise ValueError("Wrong generator checkpoint")
    model = new_generator(method, None, device)
    model.load_state_dict(ck["model_state_dict"])
    return model.eval()
