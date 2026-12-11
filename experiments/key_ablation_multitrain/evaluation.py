"""Held-out generation and hierarchical evaluation for the key ablation."""
from __future__ import annotations

import math
import statistics
import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.ours_up_multitrain import evaluation as ours_eval
from experiments.uncertainty_gate_factorial import core as factor_core
from . import core as c
from . import training


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.OURS_SOURCE / "protocol/completed.json",
              c.TARGETS, c.OURS_SOURCE / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    p.dump(directory / "targets.json", p.read_json(c.TARGETS))
    audit = p.read_json(c.OURS_SOURCE / "protocol/audit.json")
    audit.update({
        "comparison": "confirmatory four-arm UPG-Diff key ablation",
        "reference_candidate_pools_reused": not spec["smoke"],
        "factorial_seed42_checkpoints_reused": bool(spec["reuse_factorial_seed42"]),
        "new_training_arms": list(c.NEW_METHODS),
        "same_test_targets_and_raw_budget": True,
    })
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def import_reference_pools(root, spec, targets):
    for method in c.REFERENCE_METHODS:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                source = c.SOURCE / f"generation/{method}_{train_seed}_{sample_seed}"
                p.verified_stage(source)
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                inputs = [root / "study.json", root / "protocol/targets.json",
                          source / "completed.json", source / "candidates.csv", source / "metrics.json"]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = p.read_csv(source / "candidates.csv")
                ours_eval.write_arm(directory, inputs, rows, method, int(train_seed),
                                    int(sample_seed), targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator(
        {"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device
    )
    novelty = {}
    if not spec["smoke"]:
        import_reference_pools(root, spec, targets)
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        for method in c.NEW_METHODS:
            model = training.load_model(root, spec, method, train_seed, device)
            for sample_seed in spec["sample_seeds"]:
                sample_seed = int(sample_seed)
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                inputs = [root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                          c.checkpoint(root, spec, method, train_seed), c.TRAIN, c.EVALUATOR]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    e.seed_all(sample_seed * 1000 + target_index)
                    sequences = base_ev.sample(model, "gate", target["reference"],
                                               spec["samples_per_target"], spec, device)
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    rows += ours_eval.candidate_rows(
                        sequences, scores, target, method, train_seed, sample_seed,
                        spec, train_sequences, novelty,
                    )
                ours_eval.write_arm(directory, inputs, rows, method, train_seed,
                                    sample_seed, targets, spec)
            del model


def _collect_pool(directory, method, train_seed, sample_seed, targets, spec):
    p.verified_stage(directory)
    rows = p.read_csv(directory / "candidates.csv")
    ours_eval.validate_rows(rows, method, int(train_seed), int(sample_seed), targets,
                            spec["samples_per_target"])
    saved = p.read_json(directory / "metrics.json")
    recalculated = pilot_core.pool_metrics(rows)
    if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12)
           for key, value in recalculated.items()):
        raise ValueError("Saved candidate metrics cannot be reproduced")
    return rows, saved


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    output = root / "summary"
    if spec["smoke"]:
        inputs = [root / "study.json", root / "protocol/targets.json"]
        metrics = []
        for method in c.NEW_METHODS:
            for train_seed in spec["train_seeds"]:
                for sample_seed in spec["sample_seeds"]:
                    directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                    _rows, saved = _collect_pool(directory, method, train_seed, sample_seed,
                                                 targets, spec)
                    metrics.append(saved)
                    inputs += [directory / "completed.json", directory / "metrics.json"]
        if not p.stage_begin(output, inputs):
            return
        p.write_csv(output / "smoke_metrics.csv", metrics)
        (output / "report_zh.md").write_text(
            "# 冒烟测试通过\n\nD/E训练、 held-out目标生成和评价链路可以运行。\n",
            encoding="utf-8",
        )
        p.stage_finish(output, [output / "smoke_metrics.csv", output / "report_zh.md"])
        return

    metrics, pools = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json", root / "protocol/audit.json"]
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                rows, saved = _collect_pool(directory, method, train_seed, sample_seed,
                                            targets, spec)
                metrics.append(saved)
                pools[(method, int(train_seed), int(sample_seed))] = rows
                inputs += [directory / "completed.json", directory / "candidates.csv",
                           directory / "metrics.json"]
    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    if not p.stage_begin(output, inputs):
        return

    lower = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired = []
    for baseline in ("mean_gate", "shuffled_dynamic", "posterior_static"):
        for train_seed in spec["train_seeds"]:
            ours = next(row for row in per_seed
                        if row["method"] == "ours_up" and int(row["train_seed"]) == int(train_seed))
            control = next(row for row in per_seed
                           if row["method"] == baseline and int(row["train_seed"]) == int(train_seed))
            for field in fields:
                delta = float(ours[field]) - float(control[field])
                paired.append({
                    "contrast": f"ours_up_minus_{baseline}",
                    "train_seed": int(train_seed),
                    "metric": field,
                    "delta": delta,
                    "ours_wins": int(delta < 0 if field in lower else delta > 0),
                })
    consistency = []
    for baseline in ("mean_gate", "shuffled_dynamic", "posterior_static"):
        contrast = f"ours_up_minus_{baseline}"
        for field in fields:
            rows = [row for row in paired
                    if row["contrast"] == contrast and row["metric"] == field]
            deltas = [float(row["delta"]) for row in rows]
            consistency.append({
                "contrast": contrast,
                "metric": field,
                "n_training_seeds": len(rows),
                "ours_wins": sum(int(row["ours_wins"]) for row in rows),
                "mean_delta": statistics.mean(deltas),
                "min_seed_delta": min(deltas),
                "max_seed_delta": max(deltas),
            })

    tolerance_rows = []
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for tolerance in spec["AP_tolerance_sensitivity"]:
                values = [factor_core.tolerance_metrics(
                    pools[(method, int(train_seed), int(sample_seed))], tolerance
                ) for sample_seed in spec["sample_seeds"]]
                tolerance_rows.append({
                    "method": method,
                    "train_seed": int(train_seed),
                    "AP_tolerance": tolerance,
                    "AP_proxy_hit_rate_mean_over_sampling": statistics.mean(value[0] for value in values),
                    "strict_novel_joint_count_mean_over_sampling": statistics.mean(value[1] for value in values),
                })

    selected = (
        ("sequence_condition_hit_rate", "condition_hit_percent", 100),
        ("AP_proxy_MAE", "AP_proxy_MAE", 1),
        ("five_descriptor_MAE", "five_descriptor_MAE", 1),
        ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
        ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1),
    )
    table = []
    for method in c.METHODS:
        row = {
            "method": method,
            "display_name": c.DISPLAY[method],
            "n_training_seeds": len(spec["train_seeds"]),
            "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
            "raw_candidates_per_pool": int(spec["target_count"]) * int(spec["samples_per_target"]),
        }
        for metric, label, scale in selected:
            item = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            row[label + "_mean"] = float(item["mean"]) * scale
            row[label + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
        table.append(row)

    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(output / "metrics_mean_sd_training.csv", aggregate)
    p.write_csv(output / "paired_deltas_by_training_seed.csv", paired)
    p.write_csv(output / "direction_consistency.csv", consistency)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", tolerance_rows)
    p.write_csv(output / "main_table.csv", table)

    lines = [
        "# UPG-Diff关键机制消融：三独立训练种子", "",
        "四个版本共享固定50% AP缺失名单、独立补全流水线、24个held-out test目标、冻结SoftAP评价器、600条原始预算与采样种子。", "",
        "每个训练seed先平均三个sampling seed，再在三个训练seed间报告mean ± SD。", "",
        "| 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 同目标 NED |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        values = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}"
                  for _metric, label, _scale in selected]
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += ["", "## UPG-Diff逐训练seed方向", "",
              "胜出次数用于判断完整模型相对三个关键对照的方向是否跨初始化一致。", "",
              "| 对比 | 指标 | UPG-Diff胜出次数 | 平均差值 | 最小seed差值 | 最大seed差值 |",
              "|---|---|---:|---:|---:|---:|"]
    preferred = {item[0] for item in selected}
    for row in consistency:
        if row["metric"] in preferred:
            lines.append(
                f"| {row['contrast']} | {row['metric']} | {row['ours_wins']}/{row['n_training_seeds']} | "
                f"{row['mean_delta']:.6f} | {row['min_seed_delta']:.6f} | {row['max_seed_delta']:.6f} |"
            )
    lines += [
        "", "## 解释边界", "",
        "- Mean与UPG-Diff候选池直接复用已冻结的正式三训练种子研究。",
        "- D/E的seed=42复用已冻结A-F检查点，但在本研究的held-out test目标和sampling seed 51/52/53上重新生成。",
        "- D/E的seed=123/2026使用对应独立AP补全器缓存重新训练，正式新增4个生成器训练。",
        "- sampling seed仅降低生成波动，不作为独立训练重复。",
        "- AP指标依赖冻结SoftAP代理，不能替代MD或湿实验。",
        "- 无CFG、无Repair、无拒绝后补采样。", "",
    ]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv", "metrics_mean_sd_training.csv",
        "paired_deltas_by_training_seed.csv", "direction_consistency.csv",
        "AP_tolerance_sensitivity.csv", "main_table.csv", "report_zh.md",
    )]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)

