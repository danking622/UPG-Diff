"""Posterior prediction for partially observed peptide conditions.

This module is intentionally independent from the current diffusion denoiser.
It predicts AP and SA from a sequence representation plus the conditions that
remain visible. During training, the target condition must be hidden from the
input before calling this module; otherwise the prediction would leak its label.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConditionPosterior(nn.Module):
    """Estimate AP and SA with confidence from partially observed conditions.

    Parameters
    ----------
    sequence_dim:
        Dimension of a peptide-level sequence embedding supplied by the caller.
    condition_dim:
        Number of scalar condition fields. It is 9 for the current dataset.
    hidden_dim:
        Width of the posterior MLP.
    """

    def __init__(
        self,
        sequence_dim: int = 256,
        condition_dim: int = 9,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.sequence_dim = sequence_dim
        self.condition_dim = condition_dim

        self.encoder = nn.Sequential(
            nn.LayerNorm(sequence_dim + condition_dim * 2),
            nn.Linear(sequence_dim + condition_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.ap_mean_head = nn.Linear(hidden_dim, 1)
        self.ap_logvar_head = nn.Linear(hidden_dim, 1)
        self.sa_logit_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        sequence_embedding: torch.Tensor,
        condition_values: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return posterior estimates for AP and SA.

        ``condition_mask`` is 1 for an observed value and 0 for a missing or
        intentionally hidden value. The AP/SA target being reconstructed must
        have both its value and mask hidden by the caller.
        """
        self._validate_inputs(sequence_embedding, condition_values, condition_mask)
        features = torch.cat(
            [sequence_embedding, condition_values, condition_mask], dim=-1
        )
        hidden = self.encoder(features)

        ap_mean = self.ap_mean_head(hidden).squeeze(-1)
        # Bounding the variance keeps NLL training numerically stable.
        ap_logvar = self.ap_logvar_head(hidden).squeeze(-1).clamp(-8.0, 4.0)
        ap_std = torch.exp(0.5 * ap_logvar)
        sa_logit = self.sa_logit_head(hidden).squeeze(-1)
        sa_probability = torch.sigmoid(sa_logit)

        return {
            "ap_mean": ap_mean,
            "ap_logvar": ap_logvar,
            "ap_std": ap_std,
            "ap_confidence": ap_confidence_from_std(ap_std),
            "sa_logit": sa_logit,
            "sa_probability": sa_probability,
            "sa_confidence": sa_confidence_from_probability(sa_probability),
        }

    def _validate_inputs(
        self,
        sequence_embedding: torch.Tensor,
        condition_values: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> None:
        if sequence_embedding.ndim != 2:
            raise ValueError("sequence_embedding must have shape [batch, sequence_dim].")
        if condition_values.ndim != 2 or condition_mask.ndim != 2:
            raise ValueError("condition_values and condition_mask must be rank-2 tensors.")
        if sequence_embedding.shape[0] != condition_values.shape[0]:
            raise ValueError("All posterior inputs must have the same batch size.")
        if condition_values.shape != condition_mask.shape:
            raise ValueError("condition_values and condition_mask must have the same shape.")
        if sequence_embedding.shape[1] != self.sequence_dim:
            raise ValueError(f"Expected sequence_dim={self.sequence_dim}.")
        if condition_values.shape[1] != self.condition_dim:
            raise ValueError(f"Expected condition_dim={self.condition_dim}.")


def masked_gaussian_nll(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Gaussian NLL over targets that are available for supervision."""
    loss = 0.5 * (logvar + (target - mean).square() * torch.exp(-logvar))
    valid_mask = valid_mask.to(loss.dtype)
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


def masked_binary_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy over available SA labels."""
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    valid_mask = valid_mask.to(loss.dtype)
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


def ap_confidence_from_std(ap_std: torch.Tensor) -> torch.Tensor:
    """Map AP posterior standard deviation to a conservative confidence in (0, 1]."""
    return torch.exp(-ap_std).clamp(0.0, 1.0)


def sa_confidence_from_probability(probability: torch.Tensor) -> torch.Tensor:
    """Use distance from 0.5 as SA posterior confidence."""
    return (2.0 * probability - 1.0).abs().clamp(0.0, 1.0)
