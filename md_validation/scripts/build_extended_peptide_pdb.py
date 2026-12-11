#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path


AA3 = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}


SIDECHAIN_HEAVY_ATOMS = {
    "ALA": ["CB"],
    "ARG": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["CB", "CG", "OD1", "ND2"],
    "ASP": ["CB", "CG", "OD1", "OD2"],
    "CYS": ["CB", "SG"],
    "GLN": ["CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "HIS": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["CB", "CG1", "CG2", "CD1"],
    "LEU": ["CB", "CG", "CD1", "CD2"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"],
    "MET": ["CB", "CG", "SD", "CE"],
    "PHE": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["CB", "CG", "CD"],
    "SER": ["CB", "OG"],
    "THR": ["CB", "OG1", "CG2"],
    "TRP": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["CB", "CG1", "CG2"],
}


def atom_line(serial: int, name: str, resname: str, resid: int, x: float, y: float, z: float, element: str) -> str:
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} A{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n"
    )


def infer_element(atom_name: str) -> str:
    if atom_name.startswith("CL"):
        return "CL"
    first = atom_name[0]
    return first if first in {"C", "N", "O", "S", "H"} else "C"


def build_extended(sequence: str) -> str:
    lines = []
    serial = 1
    spacing = 3.65
    for i, aa in enumerate(sequence, start=1):
        resname = AA3[aa]
        x0 = (i - 1) * spacing
        sign = 1.0 if i % 2 else -1.0

        backbone = [
            ("N", x0, 0.00, 0.00),
            ("CA", x0 + 1.45, 0.45 * sign, 0.00),
            ("C", x0 + 2.55, -0.20 * sign, 0.00),
            ("O", x0 + 3.25, -1.10 * sign, 0.00),
        ]
        for name, x, y, z in backbone:
            lines.append(atom_line(serial, name, resname, i, x, y, z, infer_element(name)))
            serial += 1

        atoms = SIDECHAIN_HEAVY_ATOMS.get(resname, [])
        for j, name in enumerate(atoms):
            angle = 0.85 * j
            radius = 1.25 + 0.12 * j
            x = x0 + 1.45 + 0.45 * j
            y = sign * (1.35 + radius * math.cos(angle))
            z = radius * math.sin(angle)
            lines.append(atom_line(serial, name, resname, i, x, y, z, infer_element(name)))
            serial += 1

    lines.append("TER\nEND\n")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sequence = args.sequence.strip().upper()
    invalid = sorted(set(sequence) - set(AA3))
    if invalid:
        raise SystemExit(f"Unsupported amino-acid codes: {invalid}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_extended(sequence), encoding="ascii")
    print(f"Wrote {output} for sequence {sequence}")


if __name__ == "__main__":
    main()
