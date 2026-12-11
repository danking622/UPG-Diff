"""Train a reliability-weighted differentiable guide for normalized AP."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.peptide_dataset import AA_TO_ID, AMINO_ACIDS, PAD_ID, encode_peptide
from src.models.soft_ap_guide import SoftAPGuide


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class APGuideDataset(Dataset):
    def __init__(self, csv_path: Path, max_length: int) -> None:
        frame = pd.read_csv(
            csv_path,
            usecols=[
                "peptide",
                "length",
                "condition_ap_norm",
                "reliability_ap_norm",
                "ap_source",
            ],
        )
        frame["peptide"] = frame["peptide"].astype(str).str.strip().str.upper()
        valid = frame["peptide"].map(
            lambda sequence: bool(sequence)
            and len(sequence) <= max_length
            and set(sequence).issubset(set(AMINO_ACIDS))
        )
        frame = frame[valid].reset_index(drop=True)
        self.max_length = max_length
        self.token_ids = np.full(
            (len(frame), max_length), PAD_ID, dtype=np.int64
        )
        self.attention_mask = np.zeros(
            (len(frame), max_length), dtype=np.bool_
        )
        for index, sequence in enumerate(frame["peptide"].tolist()):
            encoded = [AA_TO_ID[amino_acid] for amino_acid in sequence]
            self.token_ids[index, : len(encoded)] = encoded
            self.attention_mask[index, : len(encoded)] = True
        self.ap_target = frame["condition_ap_norm"].to_numpy(dtype=np.float32)
        self.reliability = frame["reliability_ap_norm"].to_numpy(dtype=np.float32)
        self.is_observed = frame["ap_source"].eq("observed").to_numpy(dtype=np.bool_)

    def __len__(self) -> int:
        return len(self.ap_target)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "token_ids": torch.from_numpy(self.token_ids[index]),
            "attention_mask": torch.from_numpy(self.attention_mask[index]),
            "ap_target": torch.tensor(self.ap_target[index], dtype=torch.float32),
            "reliability": torch.tensor(self.reliability[index], dtype=torch.float32),
            "is_observed": torch.tensor(self.is_observed[index], dtype=torch.bool),
        }


def hard_probabilities(
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    safe_ids = token_ids.clamp(min=0, max=len(AA_TO_ID) - 1)
    probabilities = F.one_hot(safe_ids, num_classes=len(AA_TO_ID)).float()
    return probabilities * attention_mask.unsqueeze(-1).float()


def random_soften(
    probabilities: torch.Tensor,
    attention_mask: torch.Tensor,
    max_mix_probability: float,
    random_temperature: float,
) -> torch.Tensor:
    batch_size, seq_len, vocab_size = probabilities.shape
    random_distribution = F.softmax(
        torch.randn_like(probabilities) / max(random_temperature, 1e-4), dim=-1
    )
    sample_noise = torch.rand(
        batch_size, 1, 1, device=probabilities.device
    ) * max_mix_probability
    selected = torch.rand(
        batch_size, seq_len, 1, device=probabilities.device
    ) < sample_noise
    strength = torch.rand(
        batch_size, seq_len, 1, device=probabilities.device
    )
    mix = selected.to(probabilities.dtype) * strength
    softened = probabilities * (1.0 - mix) + random_distribution * mix
    uniform = torch.full_like(softened, 1.0 / vocab_size)
    return torch.where(attention_mask.unsqueeze(-1), softened, uniform)


def deterministic_soften(
    probabilities: torch.Tensor,
    attention_mask: torch.Tensor,
    mix: float = 0.5,
) -> torch.Tensor:
    uniform = torch.full_like(probabilities, 1.0 / probabilities.shape[-1])
    softened = probabilities * (1.0 - mix) + uniform * mix
    return torch.where(attention_mask.unsqueeze(-1), softened, uniform)


def target_weights(
    reliability: torch.Tensor,
    is_observed: torch.Tensor,
    imputed_target_scale: float,
) -> torch.Tensor:
    source_scale = torch.where(
        is_observed,
        torch.ones_like(reliability),
        torch.full_like(reliability, imputed_target_scale),
    )
    return reliability.clamp(0.0, 1.0) * source_scale


def weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return ((prediction - target).pow(2) * weight).sum() / weight.sum().clamp_min(1e-8)


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    denominator = float(np.sum((target - target.mean()) ** 2))
    r2 = float(1.0 - np.sum(error**2) / denominator) if denominator > 0 else float("nan")
    target_centered = target - target.mean()
    prediction_centered = prediction - prediction.mean()
    correlation_denominator = float(
        np.sqrt(
            np.sum(target_centered**2) * np.sum(prediction_centered**2)
        )
    )
    pearson = (
        float(np.sum(target_centered * prediction_centered) / correlation_denominator)
        if len(target) > 1 and correlation_denominator > 0
        else float("nan")
    )
    return {"rmse": rmse, "mae": mae, "r2": r2, "pearson": pearson}


def train_epoch(
    model: SoftAPGuide,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict,
    max_steps: int | None,
) -> float:
    model.train()
    losses = []
    for step, batch in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        token_ids = batch["token_ids"].to(device)
        attention = batch["attention_mask"].to(device)
        target = batch["ap_target"].to(device)
        reliability = batch["reliability"].to(device)
        is_observed = batch["is_observed"].to(device)
        hard = hard_probabilities(token_ids, attention)
        soft = random_soften(
            hard,
            attention,
            float(config["augmentation"]["max_mix_probability"]),
            float(config["augmentation"]["random_distribution_temperature"]),
        )
        weight = target_weights(
            reliability,
            is_observed,
            float(config["loss"]["imputed_target_scale"]),
        )
        combined_prediction = model(
            torch.cat([hard, soft], dim=0),
            torch.cat([attention, attention], dim=0),
        )
        clean_prediction, soft_prediction = combined_prediction.chunk(2, dim=0)
        loss = (
            float(config["loss"]["clean_weight"])
            * weighted_mse(clean_prediction, target, weight)
            + float(config["loss"]["soft_weight"])
            * weighted_mse(soft_prediction, target, weight)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        log_every = int(config["training"]["log_every"])
        if log_every and step % log_every == 0:
            print(f"step {step}/{len(loader)} loss={np.mean(losses[-log_every:]):.6f}")
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(
    model: SoftAPGuide,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    max_steps: int | None,
) -> dict[str, float]:
    model.eval()
    records: dict[str, list[np.ndarray]] = {
        "target": [],
        "clean": [],
        "soft": [],
        "observed": [],
        "weight": [],
    }
    for step, batch in enumerate(loader, 1):
        if max_steps is not None and step > max_steps:
            break
        token_ids = batch["token_ids"].to(device)
        attention = batch["attention_mask"].to(device)
        target = batch["ap_target"].to(device)
        reliability = batch["reliability"].to(device)
        is_observed = batch["is_observed"].to(device)
        hard = hard_probabilities(token_ids, attention)
        soft = deterministic_soften(hard, attention, mix=0.5)
        weight = target_weights(
            reliability,
            is_observed,
            float(config["loss"]["imputed_target_scale"]),
        )
        combined_prediction = model(
            torch.cat([hard, soft], dim=0),
            torch.cat([attention, attention], dim=0),
        )
        clean_prediction, soft_prediction = combined_prediction.chunk(2, dim=0)
        records["target"].append(target.cpu().numpy())
        records["clean"].append(clean_prediction.cpu().numpy())
        records["soft"].append(soft_prediction.cpu().numpy())
        records["observed"].append(is_observed.cpu().numpy())
        records["weight"].append(weight.cpu().numpy())

    arrays = {key: np.concatenate(values) for key, values in records.items()}
    observed = arrays["observed"].astype(bool)
    result: dict[str, float] = {}
    for input_name in ("clean", "soft"):
        for subset_name, subset in (("all", np.ones_like(observed)), ("observed", observed)):
            metrics = regression_metrics(
                arrays["target"][subset], arrays[input_name][subset]
            )
            result.update(
                {
                    f"{subset_name}_{input_name}_{metric}": value
                    for metric, value in metrics.items()
                }
            )
    weighted_error = (arrays["soft"] - arrays["target"]) ** 2
    result["weighted_soft_rmse"] = float(
        np.sqrt(np.sum(weighted_error * arrays["weight"]) / np.sum(arrays["weight"]))
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/soft_ap_guide_config.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-valid-steps", type=int, default=None)
    args = parser.parse_args()

    config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    config = copy.deepcopy(config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.device is not None:
        config["training"]["device"] = args.device
    if args.save_dir is not None:
        config["training"]["save_dir"] = args.save_dir

    set_seed(int(config["training"]["seed"]))
    device = resolve_device(config["training"]["device"])
    train_data = APGuideDataset(
        PROJECT_ROOT / config["data"]["train_csv"], config["data"]["max_length"]
    )
    valid_data = APGuideDataset(
        PROJECT_ROOT / config["data"]["valid_csv"], config["data"]["max_length"]
    )
    train_loader = DataLoader(
        train_data,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    model = SoftAPGuide(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    save_dir = PROJECT_ROOT / config["training"]["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / config["training"]["save_name"]
    best_metric = float("inf")
    patience_left = int(config["training"]["patience"])
    history = []
    print(
        f"Using device={device}; train={len(train_data):,}; valid={len(valid_data):,}; "
        "external SA predictor is not used."
    )

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config,
            args.max_train_steps,
        )
        valid_metrics = evaluate(
            model,
            valid_loader,
            device,
            config,
            args.max_valid_steps,
        )
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "valid": valid_metrics}
        )
        selection_metric = valid_metrics["observed_soft_rmse"]
        print(
            f"epoch {epoch}: train={train_loss:.6f} "
            f"observed_clean_rmse={valid_metrics['observed_clean_rmse']:.4f} "
            f"observed_soft_rmse={selection_metric:.4f} "
            f"observed_soft_r2={valid_metrics['observed_soft_r2']:.4f}"
        )
        state = {
            "model_state_dict": model.state_dict(),
            "model_config": config["model"],
            "training_config": config,
            "epoch": epoch,
            "valid_metrics": valid_metrics,
            "model_type": "soft_ap_guide",
        }
        torch.save(state, save_dir / "soft_ap_guide_last.pt")
        if selection_metric < best_metric:
            best_metric = selection_metric
            patience_left = int(config["training"]["patience"])
            torch.save(state, best_path)
            print(f"Saved best checkpoint to {best_path}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping")
                break

    (save_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Done. Best observed soft-input RMSE: {best_metric:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
