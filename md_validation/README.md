# Coarse-Grained Molecular Dynamics (CG-MD) Validation

This directory contains the GROMACS `.mdp` parameter files, staged Martini 2.2P setup/production scripts, and trajectory analysis scripts used in **Sections 2.7 and 3.7** (`Table 3`, `Figs. 6–7`, and `Table S5`) of the manuscript.

## Force Field & Software Requirements

- **GROMACS**: 2026.0 (CUDA GPU acceleration recommended for production runs)
- **Force field**: Martini 2.2P with polarizable water (`martini_v2.2P.itp`, `martini_v2.2P_aminoacids.itp`, `martinize.py` v2.6, `triple-w.py`, `refPOL.gro`, `pna.gro`, `pcl.gro`, and standard Martini `water.gro`)
  - Obtain official Martini 2.2P files from the [Martini Force Field Portal](http://cgmartini.nl/) and place them in `md_validation/assets/` (or point `MARTINI_ASSETS_DIR` to their directory).
- **Analysis**: Python 3.10+ with `MDAnalysis`, `scipy`, `numpy`, `pandas` (`pip install -r requirements-md.txt`)

## Validated Candidates & Included Source Data (`md_validation/data/`)

All five octapeptides (`GESHPNHD`, `CESGPEHK`, `HSSPHPAA`, `FMQGWGFG`, `WYNYCMVS`) were simulated with **150 chains** in 20 nm initial cubic boxes, and the pentapeptide `MAWCI` with **240 chains**, each across **3 independent 200 ns trajectories** at 310 K and 1 bar (18 trajectories total).

Included CSV source data:
- `selected_md_candidates.csv`: Complete design specifications, SoftAP/descriptor accuracies, and CG-MD aggregation metrics for all 6 candidates (`Table 3` & `Table S5`).
- `md_100ns_per_trajectory.csv`: Per-trajectory 100 ns `AP_SASA` and largest-cluster fraction for all 18 trajectories (`Fig. 6a–b`).
- `octapeptide_150chain_dynamics_mean_sd.csv` & `octapeptide_150chain_dynamics_per_trajectory.csv`: Time-resolved (0–200 ns, every 1 ns) largest-cluster fraction and normalised SASA across all five unified 150-chain octapeptides (`Fig. 7`).

## Running a Simulation

```bash
# 1. Build system and run staged energy minimisation + equilibration
bash md_validation/scripts/setup_martini22p_staged.sh FMQGWGFG FMQGWGFG 1 150 20 E

# 2. Run 200 ns production trajectory (20 fs timestep, Nosé-Hoover + Parrinello-Rahman)
bash md_validation/scripts/run_production.sh FMQGWGFG 1
```

## Computing SASA Ratio (`AP_SASA`) and Clustering Kinetics

```bash
# Compute interchain clustering (0.8 nm cutoff) every 1 ns
python md_validation/scripts/analyze_peptide_clusters.py \
  --gro md_validation/runs/FMQGWGFG/rep1/peptides_150.gro \
  --xtc md_validation/runs/FMQGWGFG/rep1/peptide_md_200ns_lit22p_staged.xtc \
  --n-peptides 150 \
  --beads-per-peptide 21 \
  --cutoff-nm 0.8
```
