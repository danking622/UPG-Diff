"""Remove one gate context without changing the denoiser or token pathway."""
from __future__ import annotations

import math

import torch

from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser


VARIANTS = ("no_time", "no_layer")


class ContextAblatedDenoiser(UncertaintyGatedDiscreteDenoiser):
    def __init__(self, *, variant: str, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown gate-context ablation: {variant}")
        super().__init__(**kwargs)
        self.variant = variant

    def _gated_condition_embedding(self, condition_tokens, reliability,
                                   time_embedding, layer_index):
        batch_size = condition_tokens.shape[0]
        if self.variant == "no_time":
            time_context = torch.zeros_like(condition_tokens)
        else:
            time_context = self.condition_time_projection(time_embedding).unsqueeze(1)
            time_context = time_context.expand(-1, self.condition_dim, -1)
        if self.variant == "no_layer":
            layer_context = torch.zeros_like(condition_tokens)
        else:
            layer_ids = torch.full((batch_size, self.condition_dim), layer_index,
                                   dtype=torch.long, device=condition_tokens.device)
            layer_context = self.condition_layer_embedding(layer_ids)
        gate_input = torch.cat((condition_tokens, time_context, layer_context,
                                reliability.unsqueeze(-1)), dim=-1)
        learned_gate = torch.sigmoid(self.condition_gate(gate_input)).squeeze(-1)
        gates = learned_gate * reliability.clamp(0.0, 1.0)
        combined = (condition_tokens * gates.unsqueeze(-1)).sum(dim=1)
        combined = combined / math.sqrt(float(self.condition_dim))
        return self.condition_output(combined), gates
