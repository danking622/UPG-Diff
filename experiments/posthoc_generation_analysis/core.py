from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import math
import os
import statistics
from typing import Iterable

import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


AA = "ACDEFGHIKLMNPQRSTVWY"
AROMATIC = set("FWY")
HYDROPHOBIC = set("AVILMFWY")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
CHOU_FASMAN_BETA = {
    "A": 0.83, "C": 1.19, "D": 0.54, "E": 0.37, "F": 1.38,
    "G": 0.75, "H": 0.87, "I": 1.60, "K": 0.74, "L": 1.30,
    "M": 1.05, "N": 0.89, "P": 0.55, "Q": 1.10, "R": 0.93,
    "S": 0.75, "T": 1.19, "V": 1.70, "W": 1.37, "Y": 1.47,
}
ATTRIBUTES = (
    "aromatic_ratio",
    "hydrophobic_ratio",
    "net_charge_norm",
    "beta_propensity_norm",
    "beta_amphiphilicity_norm",
)
THRESHOLDS = (0.05, 0.075, 0.10, 0.125, 0.15)
EPSILON = 1e-12


def descriptor_values(sequence: str) -> dict[str, float]:
    if not sequence or set(sequence) - set(AA):
        raise ValueError(f"Invalid peptide: {sequence!r}")
    length = len(sequence)
    charge = sum(aa in POSITIVE for aa in sequence) - sum(aa in NEGATIVE for aa in sequence)
    beta = statistics.mean(CHOU_FASMAN_BETA[aa] for aa in sequence)
    odd = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(sequence) if i % 2 == 0]
    even = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(sequence) if i % 2 == 1]
    amph = 0.0 if not even else abs(statistics.mean(odd) - statistics.mean(even))
    return {
        "aromatic_ratio": sum(aa in AROMATIC for aa in sequence) / length,
        "hydrophobic_ratio": sum(aa in HYDROPHOBIC for aa in sequence) / length,
        "net_charge_norm": (charge + 8.0) / 16.0,
        "beta_propensity_norm": min(1.0, max(0.0, (beta - 0.37) / 1.33)),
        "beta_amphiphilicity_norm": min(1.0, max(0.0, amph / 9.0)),
    }


def target_values(target: dict) -> dict[str, float]:
    ref = target["reference"]
    return {
        "length": int(float(ref["length"])),
        "AP": float(ref["ap_norm"]),
        "aromatic_ratio": float(ref["aromatic_ratio"]),
        "hydrophobic_ratio": float(ref["hydrophobic_ratio"]),
        "net_charge_norm": float(ref["net_charge_recomputed_norm"]),
        "beta_propensity_norm": min(1.0, max(0.0, (float(ref["beta_propensity"]) - 0.37) / 1.33)),
        "beta_amphiphilicity_norm": min(1.0, max(0.0, float(ref["beta_amphiphilicity"]) / 9.0)),
    }


def strict_novel(sequence: str, training: set[str]) -> bool:
    if sequence in training:
        return False
    for index, original in enumerate(sequence):
        prefix, suffix = sequence[:index], sequence[index + 1 :]
        for amino_acid in AA:
            if amino_acid != original and prefix + amino_acid + suffix in training:
                return False
    return True


def nearest_training_ned(
    sequences: Iterable[str], training: Iterable[str], workers: int | None = None
) -> dict[str, tuple[float, str]]:
    """Exact nearest normalized Levenshtein distance over the full training set.

    Length groups are pruned only when their theoretical lower bound is already
    larger than the best observed value, so this is exact rather than a +/-1-aa
    search approximation.
    """
    training_by_length: dict[int, tuple[str, ...]] = {}
    for sequence in sorted(set(training)):
        training_by_length.setdefault(len(sequence), []).append(sequence)
    training_by_length = {key: tuple(value) for key, value in training_by_length.items()}
    if not training_by_length:
        raise ValueError("Training reference is empty")
    queries = sorted(set(sequences))

    def one(query: str) -> tuple[str, float, str]:
        qlen = len(query)
        order = sorted(
            training_by_length,
            key=lambda length: (abs(qlen - length) / max(qlen, length), length),
        )
        best_distance = math.inf
        best_match = ""
        for length in order:
            lower_bound = abs(qlen - length) / max(qlen, length)
            if lower_bound > best_distance + EPSILON:
                continue
            result = process.extractOne(
                query,
                training_by_length[length],
                scorer=Levenshtein.normalized_distance,
                processor=None,
                score_cutoff=min(1.0, best_distance),
                score_hint=min(1.0, best_distance) if math.isfinite(best_distance) else None,
            )
            if result is None:
                continue
            match, distance, _ = result
            distance = float(distance)
            if distance < best_distance - EPSILON or (
                abs(distance - best_distance) <= EPSILON and (not best_match or match < best_match)
            ):
                best_distance, best_match = distance, str(match)
                if best_distance == 0.0:
                    break
        if not best_match or not math.isfinite(best_distance):
            raise RuntimeError(f"Nearest-neighbour search failed for {query}")
        return query, best_distance, best_match

    count = max(1, workers or min(8, os.cpu_count() or 1))
    output: dict[str, tuple[float, str]] = {}
    with ThreadPoolExecutor(max_workers=count) as executor:
        for index, (query, distance, match) in enumerate(executor.map(one, queries), 1):
            output[query] = (distance, match)
            if index % 500 == 0 or index == len(queries):
                print(f"Exact nearest-training NED: {index:,}/{len(queries):,}", flush=True)
    return output


def within_target_statistics(sequences: list[str]) -> dict[str, float | int]:
    if len(sequences) < 2:
        return {
            "within_target_pairwise_ned_mean": math.nan,
            "within_target_pairwise_ned_SD": math.nan,
            "within_target_pair_count": 0,
            "within_target_duplicate_pair_rate": math.nan,
            "within_target_exact_match_rate": 1.0 - len(set(sequences)) / len(sequences) if sequences else math.nan,
        }
    distances = [
        float(Levenshtein.normalized_distance(first, second))
        for first, second in combinations(sequences, 2)
    ]
    return {
        "within_target_pairwise_ned_mean": statistics.mean(distances),
        "within_target_pairwise_ned_SD": statistics.pstdev(distances),
        "within_target_pair_count": len(distances),
        "within_target_duplicate_pair_rate": sum(value == 0.0 for value in distances) / len(distances),
        # Matches the prior literature-aligned project definition.
        "within_target_exact_match_rate": 1.0 - len(set(sequences)) / len(sequences),
    }


def validate_quota(frame: pd.DataFrame, target_ids: list[str], quota: int) -> None:
    observed = Counter(frame["target_id"].astype(str))
    expected = Counter({target_id: quota for target_id in target_ids})
    if observed != expected:
        raise ValueError(f"Target quota mismatch: observed={dict(observed)}, expected={dict(expected)}")


def mean_sd_by_training_seed(
    frame: pd.DataFrame, value_columns: list[str], key_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed_keys = [*key_columns, "train_seed"]
    per_seed = frame.groupby(per_seed_keys, sort=True, as_index=False)[value_columns].mean()
    rows: list[dict] = []
    for keys, group in per_seed.groupby(key_columns, sort=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        identity = dict(zip(key_columns, keys))
        for metric in value_columns:
            values = group[metric].astype(float).tolist()
            rows.append({
                **identity,
                "metric": metric,
                "mean": statistics.mean(values),
                "SD_between_training_seeds": statistics.stdev(values) if len(values) > 1 else math.nan,
                "n_training_seeds": len(values),
            })
    return per_seed, pd.DataFrame(rows)


def validate_binary(value: object, name: str) -> int:
    number = float(value)
    if number not in (0.0, 1.0):
        raise ValueError(f"{name} is not binary: {value!r}")
    return int(number)

