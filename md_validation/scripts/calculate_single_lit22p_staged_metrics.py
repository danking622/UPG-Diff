#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from calculate_literature_like_ap_metrics import contact_scores, sasa_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--n-peptides", type=int, required=True)
    parser.add_argument("--beads-per-peptide", type=int, required=True)
    parser.add_argument("--xtc", default="peptide_md_200ns_lit22p_staged.xtc")
    parser.add_argument("--gro", default=None)
    parser.add_argument("--final-window-ns", type=float, default=10.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    work = Path(args.work)
    gro = Path(args.gro) if args.gro else work / f"peptides_{args.n_peptides}.gro"
    xtc = work / args.xtc

    row = {
        "system": args.system,
        "group": args.group,
        "sequence": args.sequence,
        "n_peptides": args.n_peptides,
        "beads_per_peptide": args.beads_per_peptide,
    }
    row.update(sasa_score(work, args.n_peptides, args.final_window_ns))
    row.update(
        contact_scores(
            gro,
            xtc,
            args.n_peptides,
            args.beads_per_peptide,
            args.final_window_ns,
        )
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
