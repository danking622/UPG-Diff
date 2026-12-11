"""Uncertainty-gated conditional denoiser for peptide discrete diffusion.

Each scalar condition is encoded separately. Its contribution is gated by the
condition source, reliability, diffusion timestep, and Transformer layer.
User-specified sampling targets use the same trusted source state as observed
conditions because that state is explicitly learned during training.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.data.peptide_dataset import PAD_ID, VOCAB_SIZE
from src.models.discrete_diffusion import SinusoidalPositionEmbedding


SOURCE_UNKNOWN = 0
SOURCE_OBSERVED = 1
SOURCE_IMPUTED = 2
SOURCE_TARGET = 3  # Reserved for future training with explicit target-source augmentation.
NUM_CONDITION_SOURCES = 4


class UncertaintyGatedDiscreteDenoiser(nn.Module):
    """Discrete denoiser with per-condition, per-layer uncertainty gates."""

    def __init__(
        self,
        max_length: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        timesteps: int = 100,
        condition_dim: int = 8,
        condition_hidden_dim: int = 128,
        descriptor_dim: int = 5,
        num_condition_sources: int = NUM_CONDITION_SOURCES,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.timesteps = timesteps
        self.condition_dim = condition_dim
        self.condition_hidden_dim = condition_hidden_dim
        self.descriptor_dim = descriptor_dim
        self.num_condition_sources = num_condition_sources

        self.token_embedding = nn.Embedding(VOCAB_SIZE, hidden_dim, padding_idx=PAD_ID)
        self.position_embedding = SinusoidalPositionEmbedding(max_length, hidden_dim)
        self.timestep_embedding = nn.Embedding(timesteps + 1, hidden_dim)

        self.condition_id_embedding = nn.Embedding(condition_dim, condition_hidden_dim)
        self.condition_source_embedding = nn.Embedding(num_condition_sources, condition_hidden_dim)
        self.condition_value_projection = nn.Sequential(
            nn.Linear(1, condition_hidden_dim),
            nn.GELU(),
            nn.Linear(condition_hidden_dim, condition_hidden_dim),
        )
        self.condition_time_projection = nn.Linear(hidden_dim, condition_hidden_dim)
        self.condition_layer_embedding = nn.Embedding(num_layers, condition_hidden_dim)
        self.condition_gate = nn.Sequential(
            nn.LayerNorm(condition_hidden_dim * 3 + 1),
            nn.Linear(condition_hidden_dim * 3 + 1, condition_hidden_dim),
            nn.GELU(),
            nn.Linear(condition_hidden_dim, 1),
        )
        self.condition_output = nn.Sequential(
            nn.LayerNorm(condition_hidden_dim),
            nn.Linear(condition_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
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
        self.descriptor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, descriptor_dim)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        condition_values: torch.Tensor,
        condition_reliability: torch.Tensor,
        condition_source: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self._validate_conditions(condition_values, condition_reliability, condition_source)
        batch_size, seq_len = input_ids.shape
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(seq_len).to(token_emb.device)
        time_emb = self.timestep_embedding(timesteps)
        hidden = token_emb + pos_emb + time_emb.view(batch_size, 1, self.hidden_dim)
        key_padding_mask = ~attention_mask

        condition_tokens = self._encode_conditions(condition_values, condition_source)
        layer_gates = []
        for layer_index, layer in enumerate(self.encoder.layers):
            condition_emb, gates = self._gated_condition_embedding(
                condition_tokens=condition_tokens,
                reliability=condition_reliability,
                time_embedding=time_emb,
                layer_index=layer_index,
            )
            hidden = layer(
                hidden + condition_emb.unsqueeze(1),
                src_key_padding_mask=key_padding_mask,
            )
            layer_gates.append(gates)

        hidden = self.output_norm(hidden)
        pooled = self.masked_mean(hidden, attention_mask)
        return {
            "token_logits": self.token_head(hidden),
            "ap_pred": self.ap_head(pooled).squeeze(-1),
            "sa_logit": self.sa_head(pooled).squeeze(-1),
            "descriptor_pred": self.descriptor_head(pooled),
            "condition_gates": torch.stack(layer_gates, dim=1),
        }

    def _encode_conditions(
        self,
        condition_values: torch.Tensor,
        condition_source: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = condition_values.shape[0]
        condition_ids = torch.arange(self.condition_dim, device=condition_values.device)
        condition_ids = condition_ids.view(1, -1).expand(batch_size, -1)
        return (
            self.condition_value_projection(condition_values.unsqueeze(-1))
            + self.condition_id_embedding(condition_ids)
            + self.condition_source_embedding(condition_source)
        )

    def _gated_condition_embedding(
        self,
        condition_tokens: torch.Tensor,
        reliability: torch.Tensor,
        time_embedding: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = condition_tokens.shape[0]
        time_context = self.condition_time_projection(time_embedding).unsqueeze(1)
        time_context = time_context.expand(-1, self.condition_dim, -1)
        layer_ids = torch.full(
            (batch_size, self.condition_dim),
            layer_index,
            dtype=torch.long,
            device=condition_tokens.device,
        )
        layer_context = self.condition_layer_embedding(layer_ids)
        gate_input = torch.cat(
            [condition_tokens, time_context, layer_context, reliability.unsqueeze(-1)],
            dim=-1,
        )
        learned_gate = torch.sigmoid(self.condition_gate(gate_input)).squeeze(-1)
        gates = learned_gate * reliability.clamp(0.0, 1.0)
        weighted = condition_tokens * gates.unsqueeze(-1)
        combined = weighted.sum(dim=1) / math.sqrt(float(self.condition_dim))
        return self.condition_output(combined), gates

    def _validate_conditions(
        self,
        values: torch.Tensor,
        reliability: torch.Tensor,
        source: torch.Tensor,
    ) -> None:
        expected = (values.shape[0], self.condition_dim)
        if values.ndim != 2 or values.shape != expected:
            raise ValueError(f"condition_values must have shape [batch, {self.condition_dim}].")
        if reliability.shape != values.shape:
            raise ValueError("condition_reliability must match condition_values.")
        if source.shape != values.shape or source.dtype != torch.long:
            raise ValueError("condition_source must be a long tensor matching condition_values.")
        if source.numel() and (source.min() < 0 or source.max() >= self.num_condition_sources):
            raise ValueError("condition_source contains an unsupported source identifier.")

    @staticmethod
    def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        denominator = mask.sum(dim=1).clamp(min=1.0)
        return (hidden * mask).sum(dim=1) / denominator

    def load_unconditional_weights(self, state_dict: dict[str, torch.Tensor]) -> list[str]:
        own_state = self.state_dict()
        loaded_keys = []
        for key, value in state_dict.items():
            if key in own_state and own_state[key].shape == value.shape:
                own_state[key].copy_(value)
                loaded_keys.append(key)
        return loaded_keys
