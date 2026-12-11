#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def cluster_sizes(self) -> list[int]:
        counts: dict[int, int] = {}
        for i in range(len(self.parent)):
            root = self.find(i)
            counts[root] = counts.get(root, 0) + 1
        return sorted(counts.values(), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gro", required=True)
    parser.add_argument("--xtc", required=True)
    parser.add_argument("--n-peptides", type=int, required=True)
    parser.add_argument("--beads-per-peptide", type=int, required=True)
    parser.add_argument("--cutoff-nm", type=float, default=0.8)
    parser.add_argument("--output-prefix", default="cluster_analysis")
    args = parser.parse_args()

    import MDAnalysis as mda

    u = mda.Universe(args.gro, args.xtc)
    expected = args.n_peptides * args.beads_per_peptide
    if len(u.atoms) != expected:
        raise ValueError(f"Expected {expected} beads, found {len(u.atoms)}.")

    cutoff_angstrom = args.cutoff_nm * 10.0
    records = []
    final_sizes: list[int] = []

    for ts in u.trajectory:
        coords = u.atoms.positions.copy()
        box = ts.dimensions[:3].copy()
        if np.any(box <= 0):
            raise ValueError("Trajectory has no valid periodic box.")
        coords = coords % box

        tree = cKDTree(coords, boxsize=box)
        bead_pairs = tree.query_pairs(cutoff_angstrom)

        uf = UnionFind(args.n_peptides)
        peptide_pairs = set()
        for ai, aj in bead_pairs:
            pi = ai // args.beads_per_peptide
            pj = aj // args.beads_per_peptide
            if pi == pj:
                continue
            if pi > pj:
                pi, pj = pj, pi
            peptide_pairs.add((pi, pj))
            uf.union(pi, pj)

        sizes = uf.cluster_sizes()
        final_sizes = sizes
        records.append(
            {
                "time_ps": ts.time,
                "time_ns": ts.time / 1000.0,
                "max_cluster_size": sizes[0],
                "second_cluster_size": sizes[1] if len(sizes) > 1 else 0,
                "n_clusters": len(sizes),
                "contact_pairs": len(peptide_pairs),
                "max_cluster_fraction": sizes[0] / args.n_peptides,
            }
        )

    df = pd.DataFrame(records)
    prefix = Path(args.output_prefix)
    csv_path = prefix.with_suffix(".csv")
    png_path = prefix.with_suffix(".png")
    final_path = prefix.parent / f"{prefix.name}_final_cluster_sizes.csv"

    df.to_csv(csv_path, index=False)
    pd.DataFrame({"cluster_size": final_sizes}).to_csv(final_path, index=False)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    axes[0].plot(df["time_ns"], df["max_cluster_size"], color="#B64342", linewidth=1.8)
    axes[0].set_xlabel("Time (ns)")
    axes[0].set_ylabel("Largest cluster size")
    axes[0].set_ylim(0, args.n_peptides + 1)

    axes[1].plot(df["time_ns"], df["contact_pairs"], color="#0F4D92", linewidth=1.8)
    axes[1].set_xlabel("Time (ns)")
    axes[1].set_ylabel("Peptide-peptide contacts")

    for ax in axes:
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(png_path, dpi=300)
    print(df.tail())
    print(f"Saved {csv_path}")
    print(f"Saved {png_path}")
    print(f"Saved {final_path}")


if __name__ == "__main__":
    main()
