from __future__ import annotations

import math

import torch
from torch import nn

from src.data.peptide_dataset import PAD_ID, VOCAB_SIZE


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, max_length: int, hidden_dim: int):
        super().__init__()
        pe = torch.zeros(max_length, hidden_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, length: int) -> torch.Tensor:
        return self.pe[:, :length, :]


class UnconditionalDiscreteDenoiser(nn.Module):
    def __init__(
        self,
        max_length: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        timesteps: int = 100,
    ):
        super().__init__()
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.timesteps = timesteps

        self.token_embedding = nn.Embedding(VOCAB_SIZE, hidden_dim, padding_idx=PAD_ID)
        self.position_embedding = SinusoidalPositionEmbedding(max_length, hidden_dim)
        self.timestep_embedding = nn.Embedding(timesteps + 1, hidden_dim)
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
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.token_head = nn.Linear(hidden_dim, VOCAB_SIZE - 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encode(input_ids, timesteps, attention_mask)
        return self.token_head(hidden)

    def encode(
        self,
        input_ids: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a peptide sequence without applying the token prediction head."""
        batch_size, seq_len = input_ids.shape
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(seq_len).to(token_emb.device)
        time_emb = self.timestep_embedding(timesteps).view(batch_size, 1, self.hidden_dim)
        hidden = token_emb + pos_emb + time_emb
        key_padding_mask = ~attention_mask
        hidden = self.encoder(hidden, src_key_padding_mask=key_padding_mask)
        return self.output_norm(hidden)

    @staticmethod
    def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
