"""Paired held-out generation and gate-context summary."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_sigma_multitrain import evaluation as fixed_ev
from experiments.ours_up_multitrain import evaluation as source_ev
from . import core as c
from . import training


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.fixed.TARGETS,
              c.key.OURS_SOURCE / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    p.dump(directory / "targets.json", p.read_json(c.fixed.TARGETS))
    audit = p.read_json(c.key.OURS_SOURCE / "protocol/audit.json")
    audit.update({
        "comparison": "UPG-Diff versus gate without timestep or layer context",
        "new_generator_runs": spec["new_generator_runs"],
        "new_posterior_runs": 0,
        "reference_candidate_pools_reused": not spec["smoke"],
        "training_seed_is_statistical_unit": True,
    })
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.fixed.TRAIN)}
    evaluator = base_ev.load_evaluator(
        {"AP_evaluator": str(c.fixed.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    for seed in spec["train_seeds"]:
        for variant in spec["new_methods"]:
            model = training.load_model(root, spec, variant, int(seed), device)
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{variant}_{seed}_{sample_seed}"
                inputs = [root / "study.json", root / "runtime.json",
                          root / "protocol/targets.json",
                          c.model_stage(root, variant, int(seed)) / "best.pt",
                          c.fixed.TRAIN, c.fixed.EVALUATOR]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    e.seed_all(int(sample_seed) * 1000 + target_index)
                    sequences = base_ev.sample(model, "gate", target["reference"],
                                               spec["samples_per_target"], spec, device)
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    rows += source_ev.candidate_rows(
                        sequences, scores, target, variant, int(seed), int(sample_seed),
                        spec, train_sequences, novelty)
                source_ev.write_arm(directory, inputs, rows, variant, int(seed),
                                    int(sample_seed), targets, spec)
            del model


def _collect(root, method, seed, sample_seed, targets, spec):
    study = c.key.FULL if method == "ours_up" else root
    stage = study / f"generation/{method}_{seed}_{sample_seed}"
    p.verified_stage(stage)
    rows = p.read_csv(stage / "candidates.csv")
    source_ev.validate_rows(rows, method, int(seed), int(sample_seed), targets,
                            spec["samples_per_target"])
    saved = p.read_json(stage / "metrics.json")
    recalculated = fixed_ev.pool_metrics(rows)
    for field in saved:
        if field in ("method", "train_seed", "sample_seed"):
            continue
        if not math.isclose(float(saved[field]), float(recalculated[field]),
                            rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Candidate metric mismatch: {stage}: {field}")
    return {"method": method, "train_seed": int(seed),
            "sample_seed": int(sample_seed), **recalculated}, stage


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    pools, inputs = [], [root / "study.json", root / "protocol/targets.json"]
    for method in spec["methods"]:
        for seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                metrics, stage = _collect(root, method, seed, sample_seed, targets, spec)
                pools.append(metrics)
                inputs += [stage / "completed.json", stage / "candidates.csv",
                           stage / "metrics.json"]
    per_seed, aggregate, fields = c.fixed.hierarchical_summary(pools, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    p.write_csv(output / "metrics_by_pool.csv", pools)
    p.write_csv(output / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(output / "metrics_mean_sd_training.csv", aggregate)
    outputs = [output / name for name in ("metrics_by_pool.csv",
                "metrics_per_training_seed.csv", "metrics_mean_sd_training.csv")]
    if spec["smoke"]:
        (output / "report_zh.md").write_text(
            "# Gate-context smoke passed\n\nOne tiny No-time model and 24 two-candidate target pools completed.\n",
            encoding="utf-8")
        outputs.append(output / "report_zh.md")
        p.stage_finish(output, outputs)
        return

    paired = []
    lower = {"AP_proxy_MAE", "five_descriptor_MAE"}
    for variant in spec["new_methods"]:
        for seed in spec["train_seeds"]:
            ours = next(r for r in per_seed if r["method"] == "ours_up" and r["train_seed"] == seed)
            control = next(r for r in per_seed if r["method"] == variant and r["train_seed"] == seed)
            for field in fields:
                delta = float(ours[field]) - float(control[field])
                paired.append({"contrast": f"ours_up_minus_{variant}",
                               "train_seed": seed, "metric": field, "delta": delta,
                               "ours_wins": int(delta < 0 if field in lower else delta > 0)})
    table = []
    for method in spec["methods"]:
        row = {"method": method, "display_name": c.DISPLAY[method],
               "n_training_seeds": len(spec["train_seeds"]),
               "raw_candidates_per_pool": spec["target_count"] * spec["samples_per_target"]}
        for metric, _label, scale in fixed_ev.SELECTED:
            item = next(r for r in aggregate if r["method"] == method and r["metric"] == metric)
            row[metric + "_mean"] = float(item["mean"]) * scale
            row[metric + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
        table.append(row)
    p.write_csv(output / "paired_deltas_by_training_seed.csv", paired)
    p.write_csv(output / "main_table.csv", table)
    outputs += [output / "paired_deltas_by_training_seed.csv", output / "main_table.csv"]
    lines = ["# Gate context ablation: formal three-seed comparison", "",
             "No-time removes timestep input only from the condition gate; the denoiser still receives its timestep embedding. No-layer removes only the gate layer embedding; all Transformer layers remain.", "",
             "All arms use the same 50% AP mask, seed-specific posterior sampling, 24 held-out targets and 600 raw candidates per pool. Three sampling pools are averaged within each of three independent training seeds.", "",
             "| Model | AP Hit % | Condition Hit % | Joint Hit % | AP proxy MAE | Descriptor MAE | SN-D+AP /600 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        values = [f"{row[metric+'_mean']:.4f} ± {row[metric+'_SD_training']:.4f}"
                  for metric, _label, _scale in fixed_ev.SELECTED]
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += ["", "AP metrics rely on the frozen SoftAP proxy. Three sampling pools are not three independent training repeats.", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs.append(output / "report_zh.md")
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)
