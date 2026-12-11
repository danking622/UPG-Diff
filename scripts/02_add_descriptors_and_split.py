from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


AROMATIC = set("FWY")
HYDROPHOBIC = set("AVILMFWY")
POSITIVE = set("KRH")
NEGATIVE = set("DE")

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


def aromatic_ratio(seq: str) -> float:
    return sum(aa in AROMATIC for aa in seq) / len(seq)


def hydrophobic_ratio(seq: str) -> float:
    return sum(aa in HYDROPHOBIC for aa in seq) / len(seq)


def net_charge(seq: str) -> float:
    return float(sum(aa in POSITIVE for aa in seq) - sum(aa in NEGATIVE for aa in seq))


def beta_propensity(seq: str) -> float:
    return float(np.mean([CHOU_FASMAN_BETA[aa] for aa in seq]))


def beta_amphiphilicity(seq: str) -> float:
    odd = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(seq) if i % 2 == 0]
    even = [KYTE_DOOLITTLE[aa] for i, aa in enumerate(seq) if i % 2 == 1]
    if not odd or not even:
        return 0.0
    return float(abs(np.mean(odd) - np.mean(even)))


def add_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["aromatic_ratio"] = out["peptide"].map(aromatic_ratio)
    out["hydrophobic_ratio"] = out["peptide"].map(hydrophobic_ratio)
    out["net_charge_recomputed"] = out["peptide"].map(net_charge)
    out["beta_propensity"] = out["peptide"].map(beta_propensity)
    out["beta_amphiphilicity"] = out["peptide"].map(beta_amphiphilicity)
    return out


def add_condition_masks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["has_length"] = 1
    out["has_ap"] = out["ap_norm"].notna().astype(int) if "ap_norm" in out.columns else 0
    out["has_sa_label"] = out["is_assembled"].notna().astype(int) if "is_assembled" in out.columns else 0
    out["has_hydrophobic_moment"] = (
        out["hydrophobic_moment_norm"].notna().astype(int) if "hydrophobic_moment_norm" in out.columns else 0
    )
    out["has_net_charge_original"] = out["net_charge_norm"].notna().astype(int) if "net_charge_norm" in out.columns else 0
    out["has_beta_sheet_content_label"] = (
        out["has_beta_sheet_content"].notna().astype(int) if "has_beta_sheet_content" in out.columns else 0
    )
    out["has_recomputed_descriptors"] = 1
    return out


def add_normalized_recomputed_charge(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    min_charge = out["net_charge_recomputed"].min()
    max_charge = out["net_charge_recomputed"].max()
    if max_charge == min_charge:
        out["net_charge_recomputed_norm"] = 0.5
    else:
        out["net_charge_recomputed_norm"] = (
            out["net_charge_recomputed"] - min_charge
        ) / (max_charge - min_charge)
    return out


def split_dataset(df: pd.DataFrame, seed: int, train_frac: float, valid_frac: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_train = int(round(len(df) * train_frac))
    n_valid = int(round(len(df) * valid_frac))
    split = np.full(len(df), "test", dtype=object)
    split[idx[:n_train]] = "train"
    split[idx[n_train : n_train + n_valid]] = "valid"
    out = df.copy()
    out["split"] = split
    return out


def quantile_summary(series: pd.Series) -> dict:
    clean = series.dropna()
    if clean.empty:
        return {}
    qs = clean.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "count": int(clean.shape[0]),
        "q10": float(qs.loc[0.10]),
        "q25": float(qs.loc[0.25]),
        "median": float(qs.loc[0.50]),
        "q75": float(qs.loc[0.75]),
        "q90": float(qs.loc[0.90]),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
    }


def compute_positive_intervals(train_df: pd.DataFrame) -> dict:
    positives = train_df[train_df["is_assembled"] == 1].copy()
    descriptor_cols = [
        "ap_norm",
        "ap_raw",
        "aromatic_ratio",
        "hydrophobic_ratio",
        "net_charge_recomputed",
        "net_charge_recomputed_norm",
        "beta_propensity",
        "beta_amphiphilicity",
        "hydrophobic_moment_norm",
        "hydrophobic_moment_raw",
    ]
    return {
        "positive_definition": "train split rows with is_assembled == 1",
        "positive_count": int(len(positives)),
        "interval_source": "Q10-Q90 is recommended for first-pass descriptor-guided sampling.",
        "descriptors": {
            col: quantile_summary(positives[col])
            for col in descriptor_cols
            if col in positives.columns
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Add descriptors, masks, split, and positive intervals.")
    parser.add_argument("--input-csv", default="data/processed/sa_master_dataset.csv")
    parser.add_argument("--output-csv", default="data/processed/sa_master_with_descriptors.csv")
    parser.add_argument("--train-csv", default="data/processed/train.csv")
    parser.add_argument("--valid-csv", default="data/processed/valid.csv")
    parser.add_argument("--test-csv", default="data/processed/test.csv")
    parser.add_argument("--interval-json", default="data/processed/positive_descriptor_intervals.json")
    parser.add_argument("--report-json", default="data/processed/split_descriptor_report.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--valid-frac", type=float, default=0.1)
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = add_descriptors(df)
    df = add_normalized_recomputed_charge(df)
    df = add_condition_masks(df)
    df = split_dataset(df, args.seed, args.train_frac, args.valid_frac)
    df.to_csv(output_path, index=False)

    train = df[df["split"] == "train"].copy()
    valid = df[df["split"] == "valid"].copy()
    test = df[df["split"] == "test"].copy()
    train.to_csv(args.train_csv, index=False)
    valid.to_csv(args.valid_csv, index=False)
    test.to_csv(args.test_csv, index=False)

    intervals = compute_positive_intervals(train)
    Path(args.interval_json).write_text(json.dumps(intervals, indent=2), encoding="utf-8")

    report = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train)),
        "rows_valid": int(len(valid)),
        "rows_test": int(len(test)),
        "missing_counts": {k: int(v) for k, v in df.isna().sum().items()},
        "mask_counts": {
            col: int(df[col].sum())
            for col in [
                "has_length",
                "has_ap",
                "has_sa_label",
                "has_hydrophobic_moment",
                "has_net_charge_original",
                "has_beta_sheet_content_label",
                "has_recomputed_descriptors",
            ]
            if col in df.columns
        },
        "split_sa_counts": {
            split: {
                str(k): int(v)
                for k, v in part["is_assembled"].value_counts(dropna=False).items()
            }
            for split, part in [("train", train), ("valid", valid), ("test", test)]
        },
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {output_path} with {len(df):,} rows.")
    print(f"Wrote train/valid/test: {len(train):,}/{len(valid):,}/{len(test):,}.")
    print(f"Wrote {args.interval_json}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
