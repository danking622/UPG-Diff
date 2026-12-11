from __future__ import annotations

import argparse
import json
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.peptide_dataset import PeptideSequenceDataset, collate_masked_batch
from src.models.discrete_diffusion import UnconditionalDiscreteDenoiser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def masked_ce_loss(logits: torch.Tensor, target_ids: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    if loss_mask.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[loss_mask], target_ids[loss_mask])


def run_epoch(
    model: UnconditionalDiscreteDenoiser,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    log_every: int,
    phase: str,
    max_steps: int | None = None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    losses: list[float] = []
    for step, batch in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        input_ids = batch.input_ids.to(device)
        target_ids = batch.target_ids.to(device)
        attention_mask = batch.attention_mask.to(device)
        loss_mask = batch.loss_mask.to(device)
        timesteps = batch.timesteps.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(input_ids=input_ids, timesteps=timesteps, attention_mask=attention_mask)
            loss = masked_ce_loss(logits, target_ids, loss_mask)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        losses.append(float(loss.detach().cpu()))
        if is_train and log_every > 0 and step % log_every == 0:
            total_steps = min(len(loader), max_steps) if max_steps is not None else len(loader)
            print(f"{phase} step {step}/{total_steps} loss={np.mean(losses[-log_every:]):.4f}")
    return float(np.mean(losses))


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 unconditional peptide denoising pretraining.")
    parser.add_argument("--config", default="configs/pretrain_config.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-valid-steps", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Resume from a pretraining checkpoint.")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.device is not None:
        train_cfg["device"] = args.device

    set_seed(int(train_cfg["seed"]))
    device = resolve_device(train_cfg["device"])
    print(f"Using device: {device}")

    train_dataset = PeptideSequenceDataset(str(PROJECT_ROOT / data_cfg["train_csv"]), max_length=data_cfg["max_length"])
    valid_dataset = PeptideSequenceDataset(str(PROJECT_ROOT / data_cfg["valid_csv"]), max_length=data_cfg["max_length"])
    collate_fn = partial(collate_masked_batch, total_timesteps=model_cfg["timesteps"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    model = UnconditionalDiscreteDenoiser(max_length=data_cfg["max_length"], **model_cfg).to(device)
    resume_path = PROJECT_ROOT / args.resume if args.resume else None
    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resumed pretrained model from {resume_path}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    save_dir = PROJECT_ROOT / train_cfg["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / train_cfg["save_name"]
    best_valid = float("inf")
    history = []
    start_epoch = 1

    if resume_path is not None:
        history = checkpoint.get("history", [])
        best_valid = min((row["valid_loss"] for row in history), default=float("inf"))
        start_epoch = int(checkpoint.get("epoch", len(history))) + 1
        print(f"Continuing from epoch {start_epoch}; current best valid_loss={best_valid:.4f}")

    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            log_every=train_cfg["log_every"],
            phase=f"epoch {epoch} train",
            max_steps=args.max_train_steps,
        )
        valid_loss = run_epoch(
            model,
            valid_loader,
            device,
            optimizer=None,
            log_every=0,
            phase=f"epoch {epoch} valid",
            max_steps=args.max_valid_steps,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        print(f"epoch {epoch}: train_loss={train_loss:.4f} valid_loss={valid_loss:.4f}")

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": config,
            "history": history,
            "epoch": epoch,
            "valid_loss": valid_loss,
        }
        torch.save(checkpoint, save_dir / "pretrain_last.pt")
        if valid_loss < best_valid:
            best_valid = valid_loss
            torch.save(checkpoint, save_path)
            print(f"saved best checkpoint to {save_path} valid_loss={best_valid:.4f}")

    (save_dir / "pretrain_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done. Best valid loss: {best_valid:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
