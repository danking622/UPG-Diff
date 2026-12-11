#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
GMXRC = "$HOME/software/gromacs-2026.0-cuda/bin/GMXRC"


def read_xvg(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        if not line or line.startswith(("#", "@")):
            continue
        parts = line.split()
        rows.append((float(parts[0]) / 1000.0, float(parts[1])))
    return pd.DataFrame(rows, columns=["time_ns", "sasa_nm2"])


def run_gmx_sasa_single(work: Path) -> float:
    out = work / "single_peptide_sasa.xvg"
    if not out.exists():
        cmd = (
            f"cd '{work.as_posix()}' && "
            f"source {GMXRC} && "
            "printf '0\\n' | gmx sasa -s peptide_cg.gro -f peptide_cg.gro "
            "-o single_peptide_sasa.xvg -surface System -output System >/tmp/single_sasa.log 2>&1"
        )
        launcher = ["bash", "-lc"] if os.name == "posix" else ["wsl", "bash", "-lc"]
        subprocess.run([*launcher, cmd], check=True)
    df = read_xvg(out)
    return float(df["sasa_nm2"].iloc[0])


def sasa_score(work: Path, n_peptides: int, final_window_ns: float) -> dict[str, float]:
    single = run_gmx_sasa_single(work)
    initial_total = single * n_peptides
    sasa_path = work / "sasa.xvg"
    if not sasa_path.exists():
        raise FileNotFoundError(f"Missing {sasa_path}; run gmx sasa on peptide trajectory first.")
    df = read_xvg(sasa_path)
    initial_system = float(df["sasa_nm2"].iloc[0])
    final_start = float(df["time_ns"].max() - final_window_ns)
    final = df[df["time_ns"] >= final_start]
    final_mean = float(final["sasa_nm2"].mean())
    final_value = float(df["sasa_nm2"].iloc[-1])
    return {
        "single_extended_sasa_nm2": single,
        "initial_total_sasa_nm2": initial_total,
        "initial_system_sasa_nm2": initial_system,
        "final_window_mean_sasa_nm2": final_mean,
        "final_sasa_nm2": final_value,
        "APSASA_literature_like": initial_total / final_mean if final_mean > 0 else float("nan"),
        "APSASA_delta_per_peptide_mean": (initial_system - final_mean) / n_peptides,
        "APSASA_delta_per_peptide_final": (initial_system - final_value) / n_peptides,
        "SASA_ratio_initial_system_to_final_mean": initial_system / final_mean if final_mean > 0 else float("nan"),
    }


def peptide_pair_weights(coords: np.ndarray, box: np.ndarray, n_peptides: int, beads_per_peptide: int) -> np.ndarray:
    coords = coords % box
    tree = cKDTree(coords, boxsize=box)
    pairs = tree.query_pairs(12.0)  # Angstrom
    min_dist = np.full((n_peptides, n_peptides), np.inf, dtype=float)
    for ai, aj in pairs:
        pi = ai // beads_per_peptide
        pj = aj // beads_per_peptide
        if pi == pj:
            continue
        delta = np.abs(coords[ai] - coords[aj])
        delta = np.minimum(delta, box - delta)
        d = float(np.linalg.norm(delta))
        if d < min_dist[pi, pj]:
            min_dist[pi, pj] = min_dist[pj, pi] = d

    weights = np.zeros((n_peptides, n_peptides), dtype=float)
    close = min_dist < 4.0
    mid = (min_dist >= 4.0) & (min_dist <= 12.0)
    weights[close] = 1.0
    weights[mid] = np.exp(-(min_dist[mid] - 4.0))
    np.fill_diagonal(weights, 0.0)
    return weights


def greedy_hamiltonian_score(weights: np.ndarray) -> float:
    n = weights.shape[0]
    best = 0.0
    # Multi-start greedy maximum-weight Hamiltonian path approximation.
    for start in range(n):
        visited = np.zeros(n, dtype=bool)
        cur = start
        visited[cur] = True
        total = 0.0
        for _ in range(n - 1):
            candidates = np.where(~visited)[0]
            nxt = int(candidates[np.argmax(weights[cur, candidates])])
            total += float(weights[cur, nxt])
            visited[nxt] = True
            cur = nxt
        best = max(best, total / (n - 1))
    return best


def contact_scores(
    gro: Path,
    xtc: Path,
    n_peptides: int,
    beads_per_peptide: int,
    final_window_ns: float,
) -> dict[str, float]:
    import MDAnalysis as mda

    u = mda.Universe(gro, xtc)
    final_time = float(u.trajectory[-1].time / 1000.0)
    window_start = final_time - final_window_ns
    final_scores = []
    last_score = float("nan")
    for ts in u.trajectory:
        time_ns = ts.time / 1000.0
        if time_ns < window_start and abs(time_ns - final_time) > 1e-6:
            continue
        weights = peptide_pair_weights(
            u.atoms.positions.copy(),
            ts.dimensions[:3].copy(),
            n_peptides,
            beads_per_peptide,
        )
        score = greedy_hamiltonian_score(weights)
        if time_ns >= window_start:
            final_scores.append(score)
        if abs(time_ns - final_time) < 1e-6:
            last_score = score
    return {
        "APcontact_approx_final": last_score,
        "APcontact_approx_final_window_mean": float(np.mean(final_scores)) if final_scores else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-window-ns", type=float, default=10.0)
    parser.add_argument("--output", default=str(ROOT / "figures" / "md_literature_like_ap_metrics.csv"))
    args = parser.parse_args()

    systems = [
        {
            "system": "MatAP_1",
            "group": "MatAP-Diff",
            "sequence": "VYNLVMSYYLWL",
            "n_peptides": 64,
            "beads_per_peptide": 37,
        },
        {
            "system": "Random_lowSA",
            "group": "Low-SA random",
            "sequence": "MDKP",
            "n_peptides": 64,
            "beads_per_peptide": 9,
        },
        {
            "system": "KLVFF",
            "group": "Positive control",
            "sequence": "KLVFF",
            "n_peptides": 64,
            "beads_per_peptide": 15,
        },
    ]
    rows = []
    for s in systems:
        work = ROOT / "formal" / s["system"] / "rep1"
        row = dict(s)
        row.update(sasa_score(work, s["n_peptides"], args.final_window_ns))
        row.update(
            contact_scores(
                work / f"peptides_{s['n_peptides']}.gro",
                work / "peptide_md_500ns.xtc",
                s["n_peptides"],
                s["beads_per_peptide"],
                args.final_window_ns,
            )
        )
        rows.append(row)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
