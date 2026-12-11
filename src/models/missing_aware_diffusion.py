from __future__ import annotations

import torch
from torch import nn

from src.data.peptide_dataset import PAD_ID, VOCAB_SIZE
from src.models.discrete_diffusion import SinusoidalPositionEmbedding


class MissingAwareDiscreteDenoiser(nn.Module):
    def __init__(
        self,
        max_length: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        timesteps: int = 100,
        condition_dim: int = 9,
        condition_hidden_dim: int = 128,
        descriptor_dim: int = 5,
    ):
        super().__init__()
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.timesteps = timesteps
        self.condition_dim = condition_dim
        self.descriptor_dim = descriptor_dim

        self.token_embedding = nn.Embedding(VOCAB_SIZE, hidden_dim, padding_idx=PAD_ID)
        self.position_embedding = SinusoidalPositionEmbedding(max_length, hidden_dim)
        self.timestep_embedding = nn.Embedding(timesteps + 1, hidden_dim)
        self.condition_mlp = nn.Sequential(
            nn.Linear(condition_dim * 2, condition_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(condition_hidden_dim, hidden_dim),
        )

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
        self.ap_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
        self.sa_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
        self.descriptor_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, descriptor_dim))

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        condition_values: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(seq_len).to(token_emb.device)
        time_emb = self.timestep_embedding(timesteps).view(batch_size, 1, self.hidden_dim)
        condition_input = torch.cat([condition_values, condition_mask], dim=-1)
        condition_emb = self.condition_mlp(condition_input).view(batch_size, 1, self.hidden_dim)

        hidden = token_emb + pos_emb + time_emb + condition_emb
        key_padding_mask = ~attention_mask
        hidden = self.encoder(hidden, src_key_padding_mask=key_padding_mask)
        hidden = self.output_norm(hidden)

        token_logits = self.token_head(hidden)
        pooled = self.masked_mean(hidden, attention_mask)
        return {
            "token_logits": token_logits,
            "ap_pred": self.ap_head(pooled).squeeze(-1),
            "sa_logit": self.sa_head(pooled).squeeze(-1),
            "descriptor_pred": self.descriptor_head(pooled),
        }

    @staticmethod
    def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (hidden * mask).sum(dim=1) / denom

    def load_unconditional_weights(self, state_dict: dict[str, torch.Tensor]) -> list[str]:
        own_state = self.state_dict()
        loaded_keys = []
        for key, value in state_dict.items():
            if key in own_state and own_state[key].shape == value.shape:
                own_state[key].copy_(value)
                loaded_keys.append(key)
        return loaded_keys
