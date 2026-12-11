from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTOR_PROJECT = Path(
    os.environ.get("SA_PREDICTOR_DIR", str(PROJECT_ROOT / "external" / "ml_peptide_self_assembly"))
).expanduser()
DEFAULT_PREDICTOR_SRC = DEFAULT_PREDICTOR_PROJECT / "scratch" / "pepmorph_migration" / "src" / "modeling"
DEFAULT_MODEL_PATH = DEFAULT_PREDICTOR_PROJECT / "SA_ML_predictive" / "models" / "AP_SP_structure.h5"
DEFAULT_DATA_DIR = DEFAULT_PREDICTOR_PROJECT / "SA_ML_predictive" / "data"
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score generated peptides with the previous AP_SP_structure predictor.")
    parser.add_argument("--input-csv", default="results/generated/full_model_candidates.csv")
    parser.add_argument("--output-csv", default="results/generated/full_model_candidates_scored.csv")
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--batch-size", type=int, default=600)
    parser.add_argument("--predictor-src", default=str(DEFAULT_PREDICTOR_SRC))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    return parser.parse_args()


def clean_sequence(seq: object) -> str:
    if pd.isna(seq):
        return ""
    return str(seq).strip().upper()


def is_valid_sequence(seq: str) -> bool:
    return bool(seq) and set(seq).issubset(VALID_AA)


def load_predictor(args: argparse.Namespace):
    predictor_src = Path(args.predictor_src).expanduser().resolve()
    if not predictor_src.exists():
        raise FileNotFoundError(f"Predictor source directory not found: {predictor_src}")
    if str(predictor_src) not in sys.path:
        sys.path.insert(0, str(predictor_src))

    from apsp_structure_predictor import APSPStructurePredictor

    return APSPStructurePredictor(
        model_path=Path(args.model_path).expanduser().resolve(),
        data_dir=Path(args.data_dir).expanduser().resolve(),
        batch_size=args.batch_size,
    )


def score_unique_sequences(predictor, sequences: list[str], batch_size: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for start in tqdm(range(0, len(sequences), batch_size), desc="SA predictor scoring"):
        chunk = sequences[start : start + batch_size]
        input_blocks = []
        for sequence in chunk:
            model_inputs = predictor._make_inputs_for_pair(sequence)
            if not input_blocks:
                input_blocks = [[] for _ in model_inputs]
            for idx, arr in enumerate(model_inputs):
                input_blocks[idx].append(arr[0])
        batch_inputs = [np.stack(block, axis=0) for block in input_blocks]
        predictions = predictor.model.predict(batch_inputs, batch_size=batch_size, verbose=0)
        for sequence, prediction in zip(chunk, predictions):
            scores[sequence] = float(prediction[0])
    return scores


def main() -> int:
    args = parse_args()
    input_path = (PROJECT_ROOT / args.input_csv).resolve()
    output_path = (PROJECT_ROOT / args.output_csv).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    if args.sequence_column not in df.columns:
        raise ValueError(f"Missing sequence column: {args.sequence_column}")

    out = df.copy()
    out["sequence"] = out[args.sequence_column].map(clean_sequence)
    out["is_valid_sequence"] = out["sequence"].map(is_valid_sequence)
    unique_valid = sorted(set(out.loc[out["is_valid_sequence"], "sequence"]))
    print(f"Rows: {len(out):,}; unique valid sequences: {len(unique_valid):,}")

    predictor = load_predictor(args)
    scores = score_unique_sequences(predictor, unique_valid, args.batch_size)

    if "sa_probability" in out.columns:
        out["sa_probability_previous"] = out["sa_probability"]
    out["sa_probability"] = out["sequence"].map(scores)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    valid_scores = out["sa_probability"].dropna()
    print(f"Wrote: {output_path}")
    print(f"Scored rows: {len(valid_scores):,}")
    if not valid_scores.empty:
        print(f"mean_sa_probability={valid_scores.mean():.4f}")
        print(f"sa_ge_0.8={(valid_scores >= 0.8).mean():.4f}")
        print(f"sa_ge_0.9={(valid_scores >= 0.9).mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
