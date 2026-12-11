# UPG-Diff

**Official implementation of *"Multi-attribute design of short peptides under incomplete aggregation propensity supervision"***

UPG-Diff is a conditional masked discrete diffusion framework for designing short self-assembling peptides (3–10 residues) when simulation-derived aggregation propensity (AP) annotations are incomplete. It couples:

1. **Probabilistic AP recovery**: heteroscedastic Gaussian regression predicting sequence-dependent AP means and scales $(\mu_i, \sigma_i)$ from pretrained sequence representations and observed physicochemical descriptors while preserving real AP labels.
2. **Source-aware dynamic condition fusion**: per-attribute condition tokens carrying attribute value, identity, and provenance (`observed`, `imputed`, `unavailable`), gated dynamically across denoising timesteps and Transformer layers.

---

## Repository Structure

```text
UPG-Diff/
├── configs/                  # Hyperparameter configurations for pretraining, AP recovery, and diffusion
├── src/
│   ├── data/                 # Short-peptide dataset and tokenisation utilities
│   ├── models/               # Masked diffusion backbone, probabilistic AP recovery, dynamic gate, SoftAP
│   ├── training/             # Pretraining and SoftAP training entry points
│   └── evaluation/           # Candidate metrics and external SA scoring interface
├── scripts/
│   ├── 01_prepare_master_dataset.py   # Deduplication and cleaning of the PepMorph peptide collection
│   ├── 02_add_descriptors_and_split.py # Descriptor computation and disjoint 80/10/10 split (seed 42)
│   └── reproduce_paper.sh             # Full end-to-end command pipeline
├── experiments/              # Modular experiment workflows mapping 1-to-1 to manuscript Tables & Figures
├── md_validation/            # GROMACS 2026.0 + Martini 2.2P staged CG-MD setup, .mdp files, and analysis
├── paper_metadata/           # Fixed 24 generation targets (Table S1), split audit, and MD summary (Table 3/S5)
├── tests/                    # Unit tests
├── requirements.txt          # Core ML dependencies
└── requirements-md.txt       # Optional MDAnalysis trajectory-analysis dependencies
```

---

## Installation

Python 3.10+ and PyTorch (CUDA recommended) are required.

```bash
conda create -n upg-diff python=3.10 -y
conda activate upg-diff
pip install -r requirements.txt
```

For coarse-grained molecular dynamics (CG-MD) trajectory analysis:

```bash
pip install -r requirements-md.txt
```

---

## Data Preparation

UPG-Diff builds on the short-peptide dataset released with **PepMorph** (Costa & Zavadlav, *ACS Nano*, 2026, 20, 13323–13338; MIT License). For immediate reproducibility, the cleaned, descriptor-augmented 80/10/10 splits (161,089 unique 3–10 residue peptides: 128,871 train / 16,109 validation / 16,109 test, split seed `42`) are bundled directly in `data/processed/processed_splits.zip` (4.8 MB).

### Option A: Use the bundled preprocessed splits (Recommended)

```bash
python -m zipfile -e data/processed/processed_splits.zip data/processed/
```

This extracts `train.csv`, `valid.csv`, `test.csv`, `positive_descriptor_intervals.json`, and `split_descriptor_report.json` into `data/processed/`.

### Option B: Rebuild from PepMorph raw CSVs

1. Download `merged_all.csv` and `merged_all_no_norm.csv` from the official PepMorph repository (MIT License) and place them under `data/raw/`.
2. Run deterministic cleaning, descriptor computation, and splitting:

```bash
python scripts/01_prepare_master_dataset.py
python scripts/02_add_descriptors_and_split.py
```

The exact deduplication and split audits are recorded in `paper_metadata/dataset_dedup_report.json` and `paper_metadata/dataset_split_report.json`. Additional lightweight manuscript source data included in this repository:
- `paper_metadata/generation_targets_24.json` — the 24 fixed generation targets (Table S1, ESI).
- `paper_metadata/upg_diff_generated_candidates.zip` — all 5,400 UPG-Diff generated candidates (4,314 unique peptides) across 3 training × 3 sampling seeds with frozen real-only SoftAP scores and per-descriptor errors (Table 1 & Fig. 2).
- `md_validation/data/` — 100 ns per-trajectory metrics for all 6 candidates (Fig. 6) and unified 150-chain 0–200 ns clustering/SASA time series for all 5 octapeptides (Fig. 7, Table 3 & Table S5).

---

## Reproducing Manuscript Results

Each experiment module supports a fast integrity `check` mode as well as `smoke` and `full` runs. See `scripts/reproduce_paper.sh` for the complete sequential pipeline.

| Manuscript Section / Table / Figure | Experiment Module | Command |
| :--- | :--- | :--- |
| **Sec. 2.5** Unconditional pretraining | `src.training.train_pretrain` | `python -m src.training.train_pretrain --config configs/pretrain_config.json` |
| **Sec. 2.6** Frozen real-only SoftAP evaluator | `experiments.softap_realonly` | `python -m experiments.softap_realonly.run full --scope main` |
| **Sec. 2.1 & 2.6** 50% AP withholding & 24 targets | `experiments.fixed_missing_labels` | `python -m experiments.fixed_missing_labels.run full --device cuda` |
| **Table 1 & Sec. 3.1** Main benchmark (3×3 seeds) | `experiments.ours_up_multitrain` & `experiments.pepmorph_final_multitrain` | `python -m experiments.ours_up_multitrain.run full --stage all --device cuda`<br>`python -m experiments.pepmorph_final_multitrain.run full --device cuda` |
| **Fig. 2 & Table S2** Per-attribute control, AA & PCA | `experiments.posthoc_generation_analysis` | `python -m experiments.posthoc_generation_analysis.run run` |
| **Fig. 3 & Sec. 3.3** Missing-rate robustness (10–70%) | `experiments.missing_rate_multitrain`, `missing_rate_10_multitrain`, `pepmorph_missing_rate_multitrain` | `python -m experiments.missing_rate_multitrain.run full --stage all --device cuda` |
| **Table 2 & Sec. 3.4** Recovery & fusion ablations | `experiments.mask_dynamic_multitrain`, `key_ablation_multitrain`, `gate_context_ablation` | `python -m experiments.key_ablation_multitrain.run full --stage all --device cuda`<br>`python -m experiments.gate_context_ablation.run full --stage all --device cuda` |
| **Fig. 4 & Sec. 3.5** Gate inspection & interventions | `experiments.uncertainty_gate_test` | `python -m experiments.uncertainty_gate_test.run full --device cuda` |
| **Fig. 5 & Sec. 3.6** Predicted AP scale & pairing | `experiments.ap_uncertainty_calibration_multiseed` & `fixed_sigma_multitrain` | `python -m experiments.ap_uncertainty_calibration_multiseed.run full`<br>`python -m experiments.fixed_sigma_multitrain.run full --stage all --device cuda` |
| **Sec. 3.7** External AP–SP self-assembly scoring | `experiments.external_sa_five_method` | `SA_PREDICTOR_DIR=/path/to/ml_peptide_self_assembly python -m experiments.external_sa_five_method.run full` |
| **Table 3, Figs. 6–7, Table S5** Martini 2.2P CG-MD | `md_validation/` | See [`md_validation/README.md`](md_validation/README.md) |

### External Self-Assembly Predictor (Optional, Section 2.7 & 3.7)

Post-generation SA scoring uses the frozen structure-augmented AP–SP classifier from Njirjak *et al.* (*Nat. Mach. Intell.*, 2024, 6, 1487–1500). Set the environment variable `SA_PREDICTOR_DIR` to your local clone of that repository (or pass `--predictor-src`, `--model-path`, and `--data-dir` to `src/evaluation/score_with_sa_predictor.py`).

---

## Running Unit Tests

You can verify core contracts, tensor shapes, protocol logic, and statistics without GPU training:

```bash
python -m unittest discover -s experiments -p "test_*.py"
python -m unittest tests.test_posthoc_generation_analysis
```

---

## Large Files & Archived Trajectories

To keep this GitHub repository lightweight, raw datasets, trained model checkpoints (`.pt`), full generation logs, and the 18 Martini 2.2P CG-MD trajectories (`.xtc`) are excluded via `.gitignore` and archived separately (update this link with the Zenodo DOI upon publication).

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{zhong2026upgdiff,
  title   = {Multi-attribute design of short peptides under incomplete aggregation propensity supervision},
  author  = {Zhong, Fangliang and Co-authors},
  journal = {Chemical Science},
  year    = {2026},
  note    = {Manuscript under preparation / submission}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
