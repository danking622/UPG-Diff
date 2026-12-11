"""Architecture-matched static condition-wise gate control."""
from __future__ import annotations
import math
import torch
from torch import nn

from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser


class StaticConditionGateDenoiser(UncertaintyGatedDiscreteDenoiser):
    """Use one learned scalar per condition, constant over examples, time and layers.

    Source/value encoders and all original modules remain present. The dynamic
    gate modules are bypassed, while eight static logits are learned.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.static_gate_logits = nn.Parameter(torch.zeros(self.condition_dim))

    def _gated_condition_embedding(self, condition_tokens, reliability, time_embedding, layer_index):
        del time_embedding, layer_index
        gates = torch.sigmoid(self.static_gate_logits).view(1, -1).expand(condition_tokens.shape[0], -1)
        gates = gates * reliability.clamp(0.0, 1.0)
        weighted = condition_tokens * gates.unsqueeze(-1)
        combined = weighted.sum(dim=1) / math.sqrt(float(self.condition_dim))
        return self.condition_output(combined), gates
