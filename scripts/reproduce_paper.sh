#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproduction script for:
# "Multi-attribute design of short peptides under incomplete aggregation propensity supervision"
#
# Prerequisite: place PepMorph merged_all.csv and merged_all_no_norm.csv under data/raw/
# Optional: pass DEVICE=cpu or DEVICE=cuda (default: cuda)

DEVICE="${DEVICE:-cuda}"

echo "==> Step 1: Dataset cleaning, descriptor calculation, and 80/10/10 split (seed 42)"
python scripts/01_prepare_master_dataset.py
python scripts/02_add_descriptors_and_split.py

echo "==> Step 2: Unconditional masked diffusion pretraining (100 epochs)"
python -m src.training.train_pretrain --config configs/pretrain_config.json

echo "==> Step 3: Frozen real-only SoftAP evaluator (97,409 labelled training peptides)"
python -m experiments.softap_realonly.run full --scope main --device "$DEVICE"

echo "==> Step 4: Fixed 50% AP withholding protocol & 24 generation targets (seed 20260909)"
python -m experiments.fixed_missing_labels.run full --device "$DEVICE"

echo "==> Step 5: Main multi-seed comparison (Table 1: UPG-Diff, Hard completion, Reliability concat)"
python -m experiments.ours_up_multitrain.run full --stage all --device "$DEVICE"
python -m experiments.pepmorph_final_multitrain.run full --device "$DEVICE"

echo "==> Step 6: Per-attribute controllability, AA composition & PCA (Fig. 2, Table S2)"
python -m experiments.posthoc_generation_analysis.run run

echo "==> Step 7: Missing-rate robustness at 10%, 30%, 50%, 70% withholding (Fig. 3)"
python -m experiments.missing_rate_multitrain.run full --stage all --device "$DEVICE"
python -m experiments.missing_rate_10_multitrain.run full --stage all --device "$DEVICE"
python -m experiments.pepmorph_missing_rate_multitrain.run full --stage all --device "$DEVICE"

echo "==> Step 8: Mechanism and dynamic-gate ablations (Table 2)"
python -m experiments.mask_dynamic_multitrain.run full --stage all --device "$DEVICE"
python -m experiments.key_ablation_multitrain.run full --stage all --device "$DEVICE"
python -m experiments.gate_context_ablation.run full --stage all --device "$DEVICE"

echo "==> Step 9: Dynamic gate inspection & paired source interventions (Fig. 4)"
python -m experiments.uncertainty_gate_test.run full --device "$DEVICE"

echo "==> Step 10: Predicted AP scale calibration & scale-assignment ablation (Fig. 5)"
python -m experiments.ap_uncertainty_calibration_multiseed.run full
python -m experiments.fixed_sigma_multitrain.run full --stage all --device "$DEVICE"

echo "==> Step 11: Unified frozen real-only SoftAP re-evaluation across all manuscript tables"
python -m experiments.softap_realonly.reevaluate_manuscript_remainder evaluate --device "$DEVICE"

echo "==> Done! See md_validation/README.md for Martini 2.2P CG-MD validation (Table 3, Figs. 6-7)."
