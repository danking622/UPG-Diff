"""Frozen UPG-Diff comparisons and hierarchical experiment protocol."""
from __future__ import annotations

import ast
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_sigma_multitrain import core as fixed
from experiments.key_ablation_multitrain import core as key

NAME = "gate_context_ablation_v1"
FULL = p.ROOT / "results" / NAME
SMOKE = p.ROOT / "results" / (NAME + "_smoke")
NEW = ("no_time", "no_layer")
METHODS = ("ours_up", *NEW)
DISPLAY = {
    "ours_up": "UPG-Diff (time + layer)",
    "no_time": "No timestep context",
    "no_layer": "No layer context",
}
TRAIN_SEEDS = fixed.TRAIN_SEEDS
SAMPLE_SEEDS = fixed.SAMPLE_SEEDS


def model_stage(root: Path, variant: str, seed: int) -> Path:
    return Path(root) / "models" / f"{variant}_{seed}"


def verify_inputs():
    parent, frozen, _ = fixed.verify_inputs()
    completed = p.read_json(fixed.FULL / "completed.json")
    if completed["smoke"] or tuple(completed["train_seeds"]) != TRAIN_SEEDS:
        raise ValueError("Formal fixed-sigma study is incomplete")
    p.verify_hashes(p.read_json(fixed.FULL / "study.json")["code_hashes"])
    p.verified_stage(fixed.FULL / "summary")
    files = [fixed.FULL / "study.json", fixed.FULL / "completed.json",
             fixed.FULL / "summary/main_table.csv"]
    for seed in TRAIN_SEEDS:
        files += [key.cache_stage(seed) / "completed.json"]
    here = Path(__file__).parent
    own = sorted(here.glob("*.py")) + [p.ROOT / "scripts/run_gate_context_ablation.cmd"]
    for path in own:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    code = p.fingerprints(own)
    bindings = {**frozen, **p.fingerprints(files), **code}
    return parent, bindings, code


def make_spec(parent, bindings, code, smoke: bool):
    spec = fixed.make_spec(parent, bindings, code, smoke)
    spec.update(
        version=NAME,
        methods=["no_time"] if smoke else list(METHODS),
        reference_methods=[] if smoke else ["ours_up"],
        new_methods=["no_time"] if smoke else list(NEW),
        display_names=DISPLAY,
        new_generator_runs=1 if smoke else 6,
        new_posterior_runs=0,
        gate_ablation=("No-time sets the gate timestep context to zero; "
                       "no-layer sets the gate layer context to zero. "
                       "The denoiser timestep embedding and layer stack remain intact."),
        train_condition="posterior sample with per-sample sigma, matching UPG-Diff",
        checkpoint_selection="minimum validation masked-token CE with posterior-mean conditions",
        comparison_question="Do timestep and layer context each contribute to the learned condition gate?",
    )
    return spec


def bind_study(root, spec):
    key.bind_study(root, spec)
