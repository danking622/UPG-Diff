"""A per-layer FiLM control with the same peptide denoising backbone."""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser


class FiLMConditionDenoiser(UncertaintyGatedDiscreteDenoiser):
    """Modulate hidden states using pooled conditions, time, and layer.

    Attribute value, ID, and source encoders and the Transformer backbone are
    inherited unchanged. Unlike UPG-Diff, this control has no attribute-wise
    learned gates. The final FiLM projection starts at zero so that the
    unconditional pretrained model is the exact initial function.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        width = self.condition_hidden_dim
        self.film = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Linear(width, 2 * self.hidden_dim),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        # These modules belong to the inherited dynamic-gate implementation,
        # but are deliberately absent from FiLM's forward computation.
        for module in (self.condition_gate, self.condition_output):
            module.requires_grad_(False)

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

        tokens = self._encode_conditions(condition_values, condition_source)
        reliability = condition_reliability.clamp(0.0, 1.0)
        pooled = (tokens * reliability.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / math.sqrt(float(self.condition_dim))
        time_context = self.condition_time_projection(time_emb)

        for layer_index, layer in enumerate(self.encoder.layers):
            layer_ids = torch.full(
                (batch_size,), layer_index, dtype=torch.long, device=input_ids.device
            )
            layer_context = self.condition_layer_embedding(layer_ids)
            gamma, beta = self.film(
                torch.cat((pooled, time_context, layer_context), dim=-1)
            ).chunk(2, dim=-1)
            hidden = layer(
                hidden * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1),
                src_key_padding_mask=key_padding_mask,
            )

        hidden = self.output_norm(hidden)
        return {"token_logits": self.token_head(hidden)}
