from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.peptide_dataset import AMINO_ACIDS


AROMATIC = set("FWY")
HYDROPHOBIC = set("AVILMFWY")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
MOTIFS = ["FF", "FY", "YF", "WW", "VV", "II", "LL", "VFF", "LVFF", "KLVFF"]

KYTE_DOOLITTLE = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

CHOU_FASMAN_BETA = {
    "A": 0.83,
    "C": 1.19,
    "D": 0.54,
    "E": 0.37,
    "F": 1.38,
    "G": 0.75,
    "H": 0.87,
    "I": 1.60,
    "K": 0.74,
    "L": 1.30,
    "M": 1.05,
    "N": 0.89,
    "P": 0.55,
    "Q": 1.10,
    "R": 0.93,
    "S": 0.75,
    "T": 1.19,
    "V": 1.70,
    "W": 1.37,
    "Y": 1.47,
}


@dataclass(frozen=True)
class DescriptorValues:
    aromatic_ratio: float
    hydrophobic_ratio: float
    net_charge: float
    net_charge_norm: float
    beta_propensity: float
    beta_propensity_norm: float
    beta_amphiphilicity: float
    beta_amphiphilicity_norm: float


def normalize_charge(charge: float) -> float:
    return float((charge + 8.0) / 16.0)


def normalize_beta_propensity(value: float) -> float:
    return float(np.clip((value - 0.37) / (1.70 - 0.37), 0.0, 1.0))


def normalize_beta_amphiphilicity(value: float) -> float:
    return float(np.clip(value / 9.0, 0.0, 1.0))


def compute_descriptors(sequence: str) -> DescriptorValues:
    length = len(sequence)
    aromatic_ratio = sum(aa in AROMATIC for aa in sequence) / length
    hydrophobic_ratio = sum(aa in HYDROPHOBIC for aa in sequence) / length
    charge = float(sum(aa in POSITIVE for aa in sequence) - sum(aa in NEGATIVE for aa in sequence))
    beta = float(np.mean([CHOU_FASMAN_BETA[aa] for aa in sequence]))
    odd = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(sequence) if i % 2 == 0]
    even = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(sequence) if i % 2 == 1]
    amph = 0.0 if not odd or not even else float(abs(np.mean(odd) - np.mean(even)))
    return DescriptorValues(
        aromatic_ratio=float(aromatic_ratio),
        hydrophobic_ratio=float(hydrophobic_ratio),
        net_charge=charge,
        net_charge_norm=normalize_charge(charge),
        beta_propensity=beta,
        beta_propensity_norm=normalize_beta_propensity(beta),
        beta_amphiphilicity=amph,
        beta_amphiphilicity_norm=normalize_beta_amphiphilicity(amph),
    )


def motif_score(sequence: str) -> int:
    return int(sum(sequence.count(motif) for motif in MOTIFS))


def descriptor_penalty(sequence: str, intervals: dict) -> tuple[float, int, dict[str, float]]:
    values = compute_descriptors(sequence)
    raw = {
        "aromatic_ratio": values.aromatic_ratio,
        "hydrophobic_ratio": values.hydrophobic_ratio,
        "net_charge_recomputed": values.net_charge,
        "net_charge_recomputed_norm": values.net_charge_norm,
        "beta_propensity": values.beta_propensity,
        "beta_amphiphilicity": values.beta_amphiphilicity,
    }
    penalty = 0.0
    reasonable = 0
    used = 0
    for key, value in raw.items():
        info = intervals.get(key)
        if not info:
            continue
        lo, hi = float(info["q10"]), float(info["q90"])
        used += 1
        if lo <= value <= hi:
            reasonable += 1
            continue
        penalty += max(0.0, lo - value) ** 2 + max(0.0, value - hi) ** 2
    reasonable_rate = reasonable / used if used else 0.0
    return float(penalty), int(reasonable == used), {"descriptor_reasonable_rate": reasonable_rate, **raw}
