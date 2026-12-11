from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import Dataset


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_TOKEN = "<PAD>"
MASK_TOKEN = "<MASK>"

AA_TO_ID = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
PAD_ID = len(AA_TO_ID)
MASK_ID = len(AA_TO_ID) + 1
VOCAB_SIZE = len(AA_TO_ID) + 2
ID_TO_AA = {v: k for k, v in AA_TO_ID.items()}


@dataclass(frozen=True)
class MaskedBatchFields:
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    attention_mask: torch.Tensor
    loss_mask: torch.Tensor
    timesteps: torch.Tensor


def encode_peptide(sequence: str, max_length: int) -> tuple[list[int], list[int]]:
    ids = [AA_TO_ID[aa] for aa in sequence]
    if len(ids) > max_length:
        raise ValueError(f"Sequence length {len(ids)} exceeds max_length={max_length}: {sequence}")
    attention = [1] * len(ids)
    pad = max_length - len(ids)
    ids = ids + [PAD_ID] * pad
    attention = attention + [0] * pad
    return ids, attention


class PeptideSequenceDataset(Dataset):
    def __init__(self, csv_path: str, max_length: int = 10):
        df = pd.read_csv(csv_path, usecols=["peptide", "length"])
        df = df[df["length"].between(1, max_length)].copy()
        self.sequences = df["peptide"].astype(str).tolist()
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids, attention = encode_peptide(self.sequences[idx], self.max_length)
        return {
            "target_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.bool),
        }


def apply_mask_noise(
    target_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    timesteps: torch.Tensor,
    total_timesteps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = target_ids.device
    batch_size, seq_len = target_ids.shape
    mask_prob = timesteps.float().clamp(min=1) / float(total_timesteps)
    mask_prob = mask_prob.view(batch_size, 1).expand(batch_size, seq_len)

    random_values = torch.rand(target_ids.shape, device=device)
    loss_mask = (random_values < mask_prob) & attention_mask

    # Ensure every valid sequence has at least one masked token.
    no_mask = loss_mask.sum(dim=1) == 0
    if no_mask.any():
        valid_lengths = attention_mask[no_mask].sum(dim=1)
        rand_pos = torch.floor(torch.rand(valid_lengths.shape, device=device) * valid_lengths.float()).long()
        rows = torch.nonzero(no_mask, as_tuple=False).flatten()
        loss_mask[rows, rand_pos] = True

    input_ids = target_ids.clone()
    input_ids[loss_mask] = MASK_ID
    input_ids[~attention_mask] = PAD_ID
    return input_ids, loss_mask


def collate_masked_batch(
    batch: list[dict[str, torch.Tensor]],
    total_timesteps: int,
) -> MaskedBatchFields:
    target_ids = torch.stack([item["target_ids"] for item in batch], dim=0)
    attention_mask = torch.stack([item["attention_mask"] for item in batch], dim=0)
    timesteps = torch.randint(1, total_timesteps + 1, (target_ids.shape[0],), dtype=torch.long)
    input_ids, loss_mask = apply_mask_noise(target_ids, attention_mask, timesteps, total_timesteps)
    return MaskedBatchFields(
        input_ids=input_ids,
        target_ids=target_ids,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        timesteps=timesteps,
    )
