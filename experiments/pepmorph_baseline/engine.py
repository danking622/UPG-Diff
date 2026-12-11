"""Official CVAE training mechanics with explicit, documented protocol adaptations."""
from __future__ import annotations

# Torch first: do not initialize numpy/pandas/ESM before the tensor runtime.
import torch
import torch.nn.functional as F
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from . import core as c
from .model import CVAESimpleEnc
from experiments.fixed_missing_labels import engine as old

p = c.p


def pack(rows):
    sequences = [r["peptide"] for r in rows]
    values_masks = [c.condition(r) for r in rows]
    return tensors(sequences, [v for v, _ in values_masks], [m for _, m in values_masks])


def tensors(sequences, values, masks):
    tokens = torch.full((len(sequences), 12), c.PAD, dtype=torch.long)
    lookup = {aa: c.TOKENS.index(aa) for aa in p.AA}
    for i, seq in enumerate(sequences):
        if not seq or len(seq) > 10 or set(seq)-set(p.AA):
            raise ValueError("Invalid training sequence")
        ids = [c.BOS, *[lookup[a] for a in seq], c.EOS]
        tokens[i, :len(ids)] = torch.tensor(ids)
    target = torch.full_like(tokens, c.PAD)
    target[:, :-1] = tokens[:, 1:]
    return dict(tokens=tokens, target=target, values=torch.tensor(values, dtype=torch.float32),
                masks=torch.tensor(masks, dtype=torch.float32))


def mask_conditions(values, available, generator, probability=.5):
    if not torch.all((available == 0) | (available == 1)):
        raise ValueError("Nonbinary availability")
    keep = (torch.rand(available.shape, generator=generator) < probability).float() * available
    empty = keep.sum(1) == 0
    if empty.any():
        allowed = available[empty]
        if (allowed.sum(1) == 0).any():
            raise ValueError("Cannot retain an originally observed attribute")
        selected = torch.multinomial(allowed, 1, generator=generator)
        keep[empty] = torch.zeros_like(allowed).scatter_(1, selected, 1.)
    if (keep > available).any():
        raise AssertionError("Mask restoration exposed unavailable attributes")
    return values * keep, keep


def augmented_epoch(real, spec, seed, epoch, heldout):
    rng = random.Random(seed*1000003 + epoch)
    n = spec["augmentation_per_epoch"]
    sequences, values, masks = [], [], []
    attempts = 0
    while len(sequences) < n:
        attempts += 1
        if attempts > max(1000, n*100):
            raise ValueError("Could not sample random augmentation without held-out overlap")
        length = rng.randint(*spec["augmentation_length_range"])
        seq = "".join(rng.choices(p.AA, k=length))
        if seq in heldout:
            continue
        sequences.append(seq)
        values.append([length/10.] + [0.]*7)
        masks.append([1.] + [0.]*7)
    extra = tensors(sequences, values, masks)
    data = {k: torch.cat([real[k], extra[k]], 0) for k in real}
    generator = torch.Generator().manual_seed(seed*999983 + epoch)
    data["values"], data["masks"] = mask_conditions(data["values"], data["masks"], generator,
                                                    spec["mask_keep_probability"])
    order = torch.randperm(len(data["tokens"]), generator=generator)
    return data, order, {"real_examples": len(real["tokens"]), "random_examples": n,
                         "random_attempts": attempts, "heldout_exact_overlap": 0}


def loss_parts(output, targets, values, masks, spec, beta):
    logits, mu, logvar, prior_mu, prior_logvar, _, cont, mask_logits = output
    active = targets.ne(c.PAD)
    n_tokens = int(active.sum())
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                         ignore_index=c.PAD, label_smoothing=spec["label_smoothing"])
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=c.PAD)
    kl = .5 * (prior_logvar-logvar+(logvar.exp()+(mu-prior_mu).square())/prior_logvar.exp()-1).sum(1).mean()
    fraction = masks.mean(0).clamp(1e-4, 1-1e-4)
    weights = ((1-fraction)/fraction).clamp(1., 50.)
    mask_loss = F.binary_cross_entropy_with_logits(mask_logits, masks, pos_weight=weights)
    continuous = (((cont-values).square()*masks).sum(1)/masks.sum(1).clamp_min(1.)).mean()
    total = ce + beta*kl + spec["lambda_mask"]*mask_loss + spec["lambda_cont"]*continuous
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite CVAE loss; stop, do not silently skip batches")
    return total, dict(ce=float(ce.detach()), reconstruction_nll=float(nll.detach()),
                      kl=float(kl.detach()), mask_loss=float(mask_loss.detach()),
                      continuous_mse=float(continuous.detach()), tokens=n_tokens,
                      correct=int(((logits.argmax(-1)==targets)&active).sum().detach()))


def run_epoch(model, data, spec, device, beta, optimizer=None, order=None):
    training = optimizer is not None
    model.train(training)
    n = len(data["tokens"])
    if order is None:
        order = torch.arange(n)
    sums = dict(ce=0., reconstruction_nll=0., kl=0., mask_loss=0., continuous_mse=0.)
    tokens = correct = seen = 0
    with torch.set_grad_enabled(training):
        for start in range(0, n, spec["batch_size"]):
            idx = order[start:start+spec["batch_size"]]
            b = {k: v[idx].to(device) for k, v in data.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(b["tokens"], b["values"], b["masks"])
            loss, parts = loss_parts(output, b["target"], b["values"], b["masks"], spec, beta)
            if training:
                loss.backward()
                # Check gradients without changing their magnitude.
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
            count = len(idx)
            for key in sums:
                sums[key] += parts[key] * (parts["tokens"] if key in ("ce", "reconstruction_nll") else count)
            tokens += parts["tokens"]
            correct += parts["correct"]
            seen += count
    result = {k: v/(tokens if k in ("ce", "reconstruction_nll") else seen) for k, v in sums.items()}
    result.update(examples=seen, tokens=tokens, reconstruction_token_accuracy=correct/tokens)
    result["objective"] = result["ce"] + beta*result["kl"] + spec["lambda_mask"]*result["mask_loss"] + spec["lambda_cont"]*result["continuous_mse"]
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Non-finite epoch metric")
    return result


def validate(model, data, spec, device):
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    draws = []
    with torch.random.fork_rng(devices=devices):
        for k in range(spec["validation_mc_draws"]):
            torch.manual_seed(spec["validation_seed"]+k)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(spec["validation_seed"]+k)
            draws.append(run_epoch(model, data, spec, device, spec["kl_weight"]))
    return {key: sum(d[key] for d in draws)/len(draws) for key in draws[0]}


def runtime(device):
    return dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                cuda=torch.version.cuda, device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def commit_resume(directory, state):
    """Two alternating slots + atomic pointer; interrupted writes keep previous epoch usable."""
    pointer = directory/"resume.json"
    previous = p.read_json(pointer)["slot"] if pointer.exists() else "resume_b.pt"
    slot = "resume_a.pt" if previous == "resume_b.pt" else "resume_b.pt"
    old.save_torch(directory/slot, state)
    p.dump(pointer, dict(slot=slot, sha256=p.digest(directory/slot), epoch=state["epoch"]))


def read_resume(directory):
    pointer = p.read_json(directory/"resume.json")
    if pointer["slot"] not in ("resume_a.pt", "resume_b.pt"):
        raise ValueError("Invalid resume slot")
    p.verify_hashes({str(directory/pointer["slot"]): pointer["sha256"]})
    state = old.load(directory/pointer["slot"])
    if state["epoch"] != pointer["epoch"]:
        raise ValueError("Resume epoch mismatch")
    return state


def train_one(root, spec, seed, device, real, valid, heldout):
    directory = root/f"models/pepmorph_{seed}"
    if not p.stage_begin(directory, [root/"study.json", root/"runtime.json",
                                   c.PARENT/"prepared/train.csv", c.PARENT/"prepared/valid.csv"]):
        return
    old.seed_all(seed)
    model = CVAESimpleEnc(**spec["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=30, factor=.5)
    start, history, best_score, best_state, best_epoch, seconds = 1, [], float("inf"), None, 0, 0.
    if (directory/"resume.json").exists():
        ck = read_resume(directory)
        if ck["spec_sha256"] != p.digest(root/"study.json") or ck["seed"] != seed:
            raise ValueError("Resume study/seed mismatch")
        if ck["runtime"] != runtime(device):
            raise ValueError("Runtime changed across resume; use the original environment/device")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        old.restore_rng(ck["rng"])
        history, best_state = ck["history"], ck["best_model"]
        best_score, best_epoch = ck["best_score"], ck["best_epoch"]
        seconds, start = ck["seconds"], ck["epoch"]+1
        print(f"RESUME training seed={seed} at epoch {start}/{spec['epochs']}", flush=True)
    for epoch in range(start, spec["epochs"]+1):
        tick = time.perf_counter()
        data, order, audit = augmented_epoch(real, spec, seed, epoch, heldout)
        cycle = spec["epochs"]/spec["kl_cycles"]
        beta = spec["kl_weight"] * min(1., (((epoch-1)%cycle)/cycle)/.5)
        train = run_epoch(model, data, spec, device, beta, optimizer, order)
        validation = validate(model, valid, spec, device)
        if validation["objective"] < best_score:
            best_score, best_epoch = validation["objective"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch > spec["scheduler_warmup"]:
            scheduler.step(validation["objective"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-tick
        seconds += elapsed
        history.append(dict(epoch=epoch, kl_weight=beta, train=train, valid=validation,
                            lr=optimizer.param_groups[0]["lr"], seconds=elapsed, **audit))
        commit_resume(directory, dict(epoch=epoch, seed=seed, spec_sha256=p.digest(root/"study.json"),
            runtime=runtime(device), model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), rng=old.rng_state(), history=history,
            best_model=best_state, best_score=best_score, best_epoch=best_epoch, seconds=seconds))
        p.dump(directory/"history.json", history)
        print(f"TRAIN_SEED={seed} epoch={epoch}/{spec['epochs']} val_objective={validation['objective']:.6f} best_epoch={best_epoch} seconds={elapsed:.1f}", flush=True)
    if [r["epoch"] for r in history] != list(range(1, spec["epochs"]+1)) or best_state is None:
        raise ValueError("Incomplete training history")
    # Re-write history from committed state, including interrupted completion recovery.
    p.dump(directory/"history.json", history)
    old.save_torch(directory/"best.pt", dict(model=best_state, model_config=spec["model"],
        seed=seed, epoch=best_epoch, spec_sha256=p.digest(root/"study.json")))
    p.dump(directory/"training_summary.json", dict(seed=seed, epochs=spec["epochs"], best_epoch=best_epoch,
        best_validation_objective=best_score, parameter_count=sum(x.numel() for x in model.parameters()),
        train_validation_seconds=seconds, initialization="random; no pretrained weights",
        test_used_for_selection=False, runtime=runtime(device)))
    pointer = p.read_json(directory/"resume.json")
    p.stage_finish(directory, [directory/"best.pt", directory/"history.json", directory/"training_summary.json",
                              directory/"resume.json", directory/pointer["slot"]])


def train_all(root, spec, device):
    rows = {s: p.read_csv(c.PARENT/f"prepared/{s}.csv") for s in ("train", "valid")}
    heldout = {r["peptide"] for r in rows["valid"]}
    heldout.update(r["peptide"] for r in p.read_csv(c.PARENT/"prepared/test.csv"))
    if spec["smoke_rows"]:
        rows = {s: sorted(v, key=lambda r: p.rank_key(r["peptide"], 981))[:spec["smoke_rows"]] for s,v in rows.items()}
    real, valid = pack(rows["train"]), pack(rows["valid"])
    for i, seed in enumerate(spec["train_seeds"], 1):
        print(f"TRAINING JOB {i}/{len(spec['train_seeds'])}: seed={seed}; {spec['epochs']} epochs within this ONE seed", flush=True)
        train_one(root, spec, seed, device, real, valid, heldout)


def verify_training(root, spec):
    for seed in spec["train_seeds"]:
        directory = root/f"models/pepmorph_{seed}"
        p.verified_stage(directory)
        if [r["epoch"] for r in p.read_json(directory/"history.json")] != list(range(1, spec["epochs"]+1)):
            raise ValueError("All training runs must finish before candidate evaluation")


@torch.no_grad()
def sample(model, target, count, temperature, device):
    model.eval()
    values, masks = c.condition(target)
    values = torch.tensor([values]*count, dtype=torch.float32, device=device)
    masks = torch.tensor([masks]*count, dtype=torch.float32, device=device)
    summary = model.compute_summary(values, masks)
    mu, logvar = model.compute_prior(summary)
    z = model.reparameterize(mu, logvar)
    prefix = torch.full((count, 1), c.BOS, dtype=torch.long, device=device)
    aa_ids = torch.tensor(c.AA_IDS, device=device)
    for _ in range(int(float(target["length"]))):
        logits = model.decode(z, prefix, summary)[:, -1, aa_ids] / temperature
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite sampling logits")
        token = aa_ids[torch.multinomial(logits.softmax(-1), 1)]
        prefix = torch.cat([prefix, token], 1)
    return ["".join(c.TOKENS[t] for t in row[1:]) for row in prefix.cpu().tolist()]
