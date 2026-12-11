from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(seq: object) -> str:
    return str(seq).upper().replace(" ", "").replace("-", "")


def is_valid_sequence(seq: str) -> bool:
    return bool(seq) and set(seq).issubset(VALID_AA)


def first_non_null(series: pd.Series):
    values = series.dropna()
    if values.empty:
        return pd.NA
    return values.iloc[0]


def conflicting_values(series: pd.Series) -> bool:
    values = series.dropna().unique()
    return len(values) > 1


def deduplicate_by_peptide(df: pd.DataFrame, source_name: str) -> tuple[pd.DataFrame, dict]:
    conflict_report = {}
    value_cols = [c for c in df.columns if c != "peptide"]
    for col in value_cols:
        conflicts = df.groupby("peptide")[col].apply(conflicting_values)
        conflict_report[col] = int(conflicts.sum())

    agg = {col: first_non_null for col in value_cols}
    out = df.groupby("peptide", as_index=False).agg(agg)
    return out, {
        "source": source_name,
        "rows_before_dedup": int(len(df)),
        "rows_after_dedup": int(len(out)),
        "duplicate_rows_removed": int(len(df) - len(out)),
        "conflicting_duplicate_values": conflict_report,
    }


def load_and_clean(path: Path, source_name: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    if "peptide" not in df.columns:
        raise ValueError(f"{path} does not contain a peptide column.")

    raw_rows = len(df)
    df = df.copy()
    df["peptide"] = df["peptide"].map(clean_sequence)
    valid_mask = df["peptide"].map(is_valid_sequence)
    invalid_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    df["length"] = df["peptide"].str.len()

    df, dedup_report = deduplicate_by_peptide(df, source_name)
    report = {
        "source": source_name,
        "raw_rows": int(raw_rows),
        "invalid_sequence_rows_removed": invalid_rows,
        **dedup_report,
    }
    return df, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge normalized and raw PepMorph peptide data.")
    parser.add_argument("--norm-csv", default="data/raw/merged_all.csv")
    parser.add_argument("--raw-csv", default="data/raw/merged_all_no_norm.csv")
    parser.add_argument("--output-csv", default="data/processed/sa_master_dataset.csv")
    parser.add_argument("--report-json", default="data/processed/sa_master_report.json")
    args = parser.parse_args()

    norm_path = Path(args.norm_csv)
    raw_path = Path(args.raw_csv)
    output_path = Path(args.output_csv)
    report_path = Path(args.report_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    norm, norm_report = load_and_clean(norm_path, "normalized")
    raw, raw_report = load_and_clean(raw_path, "raw")

    norm = norm.rename(
        columns={
            "ap": "ap_norm",
            "hydrophobic_moment": "hydrophobic_moment_norm",
            "net_charge": "net_charge_norm",
        }
    )
    raw = raw.rename(
        columns={
            "ap": "ap_raw",
            "hydrophobic_moment": "hydrophobic_moment_raw",
            "net_charge": "net_charge_raw",
        }
    )

    raw_cols = [
        "peptide",
        "ap_raw",
        "hydrophobic_moment_raw",
        "net_charge_raw",
        "length",
    ]
    raw = raw[[c for c in raw_cols if c in raw.columns]]

    master = norm.merge(raw, on="peptide", how="outer", suffixes=("", "_raw_source"))
    if "length_raw_source" in master.columns:
        master["length"] = master["length"].fillna(master["length_raw_source"])
        master = master.drop(columns=["length_raw_source"])
    if "length" not in master.columns:
        master["length"] = master["peptide"].str.len()
    master["length"] = master["length"].astype(int)

    preferred_cols = [
        "peptide",
        "length",
        "ap_norm",
        "ap_raw",
        "is_assembled",
        "hydrophobic_moment_norm",
        "hydrophobic_moment_raw",
        "net_charge_norm",
        "net_charge_raw",
        "has_beta_sheet_content",
    ]
    remaining_cols = [c for c in master.columns if c not in preferred_cols]
    master = master[[c for c in preferred_cols if c in master.columns] + remaining_cols]
    master = master.sort_values(["length", "peptide"]).reset_index(drop=True)
    master.to_csv(output_path, index=False)

    report = {
        "norm": norm_report,
        "raw": raw_report,
        "master_rows": int(len(master)),
        "master_unique_peptides": int(master["peptide"].nunique()),
        "missing_counts": {k: int(v) for k, v in master.isna().sum().items()},
        "length_counts": {str(k): int(v) for k, v in master["length"].value_counts().sort_index().items()},
        "is_assembled_counts": {
            str(k): int(v) for k, v in master["is_assembled"].value_counts(dropna=False).items()
        }
        if "is_assembled" in master.columns
        else {},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {output_path} with {len(master):,} rows.")
    print(f"Wrote {report_path}.")
    print("Missing counts:")
    print(master.isna().sum().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
