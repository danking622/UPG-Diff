"""Differentiable AP guide operating on soft amino-acid probabilities."""

from __future__ import annotations

import math

import torch
from torch import nn


class SoftAPGuide(nn.Module):
    """Predict normalized AP from hard or soft peptide token distributions."""

    def __init__(
        self,
        max_length: int = 10,
        vocab_size: int = 20,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.token_projection = nn.Linear(vocab_size, hidden_dim, bias=False)
        self.position_embedding = nn.Embedding(max_length, hidden_dim)
        self.entropy_projection = nn.Linear(1, hidden_dim)
        self.length_projection = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        probabilities: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if probabilities.ndim != 3 or probabilities.shape[-1] != self.vocab_size:
            raise ValueError(
                f"probabilities must have shape [batch, length, {self.vocab_size}]."
            )
        if attention_mask.shape != probabilities.shape[:2]:
            raise ValueError("attention_mask must match the first two probability dimensions.")

        probabilities = probabilities.clamp_min(0.0)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        entropy = -(probabilities.clamp_min(1e-8).log() * probabilities).sum(
            dim=-1, keepdim=True
        ) / math.log(float(self.vocab_size))
        positions = torch.arange(probabilities.shape[1], device=probabilities.device)
        hidden = (
            self.token_projection(probabilities)
            + self.position_embedding(positions).unsqueeze(0)
            + self.entropy_projection(entropy)
        )
        hidden = self.encoder(hidden, src_key_padding_mask=~attention_mask)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        length = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hidden * mask).sum(dim=1) / length
        length_norm = length / float(self.max_length)
        pooled = pooled + self.length_projection(length_norm)
        return torch.sigmoid(self.output(pooled).squeeze(-1))


def load_soft_ap_guide(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[SoftAPGuide, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = SoftAPGuide(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint
