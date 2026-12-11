"""Use the exact held-out targets, sampler and scoring rules of Ours-UP."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.ours_up_multitrain import evaluation as source_ev
from . import core as c
from . import training


SELECTED = (
    ("sequence_condition_hit_rate", "condition_hit_percent", 100),
    ("AP_proxy_MAE", "AP_proxy_MAE", 1),
    ("five_descriptor_MAE", "five_descriptor_MAE", 1),
    ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
    ("uniqueness", "uniqueness_percent", 100),
    ("unique_strict_novel_fraction", "strict_novelty_percent", 100),
    ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1),
)
DISPLAY = {"mask_dynamic": "Mask-only + Dynamic", "mean_gate": "Mean + Dynamic",
           "ours_up": "UPG-Diff"}


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.ours.TARGETS, c.OURS / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.ours.TARGETS)
    p.dump(directory / "targets.json", targets)
    p.dump(directory / "audit.json", {
        "comparison": "Mask-only+Dynamic, Mean+Dynamic, UPG-Diff",
        "target_count": len(targets), "target_source_sha256": p.digest(c.ours.TARGETS),
        "target_reference_sequences_passed_to_generator": False,
        "training_seed_is_statistical_unit": True,
        "same_frozen_AP_proxy_and_novelty_rule": True,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def import_comparison_pools(root, spec, targets):
    if spec["smoke"]:
        return
    for method in ("mean_gate", "ours_up"):
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                parent = c.MEAN / f"generation/{method}_{train_seed}_{sample_seed}"
                p.verified_stage(parent)
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                inputs = [root / "study.json", root / "protocol/targets.json",
                          parent / "completed.json", parent / "candidates.csv", parent / "metrics.json"]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = p.read_csv(parent / "candidates.csv")
                source_ev.write_arm(directory, inputs, rows, method, int(train_seed),
                                    int(sample_seed), targets, spec)
                saved = p.read_json(parent / "metrics.json")
                current = p.read_json(directory / "metrics.json")
                if saved != current:
                    raise ValueError("Imported comparison pool changed on reevaluation")


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {r["peptide"] for r in p.read_csv(c.ours.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.ours.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        model = training.load_model(root, train_seed, device)
        for sample_seed in spec["sample_seeds"]:
            sample_seed = int(sample_seed)
            directory = root / f"generation/mask_dynamic_{train_seed}_{sample_seed}"
            inputs = [root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                      c.model_stage(root, train_seed) / "best.pt", c.ours.TRAIN, c.ours.EVALUATOR]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for target_index, target in enumerate(targets):
                e.seed_all(sample_seed * 1000 + target_index)
                sequences = base_ev.sample(model, "gate", target["reference"],
                                           spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += source_ev.candidate_rows(sequences, scores, target, "mask_dynamic",
                                                 train_seed, sample_seed, spec,
                                                 train_sequences, novelty)
            source_ev.write_arm(directory, inputs, rows, "mask_dynamic", train_seed,
                                sample_seed, targets, spec)
        del model
    import_comparison_pools(root, spec, targets)


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    metrics = []
    inputs = [root / "study.json", root / "protocol/targets.json"]
    for method in spec["methods"]:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                p.verified_stage(directory)
                rows = p.read_csv(directory / "candidates.csv")
                source_ev.validate_rows(rows, method, int(train_seed), int(sample_seed),
                                        targets, spec["samples_per_target"])
                saved = p.read_json(directory / "metrics.json")
                recalculated = pilot_core.pool_metrics(rows)
                if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12)
                       for key, value in recalculated.items()):
                    raise ValueError("Saved candidate metrics cannot be reproduced")
                metrics.append(saved)
                inputs += [directory / "completed.json", directory / "candidates.csv",
                           directory / "metrics.json"]
    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    directory = root / "summary"
    if not p.stage_begin(directory, inputs):
        return
    p.write_csv(directory / "metrics_by_pool.csv", metrics)
    p.write_csv(directory / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(directory / "metrics_mean_sd_training.csv", aggregate)
    if spec["smoke"]:
        (directory / "report_zh.md").write_text(
            "# 冒烟测试通过\n\nMask-only + Dynamic 的训练、24目标采样和统一评价链路已跑通。"
            "正式三训练种子结果尚未运行。\n", encoding="utf-8")
        p.stage_finish(directory, [directory / "metrics_by_pool.csv",
                                   directory / "metrics_per_training_seed.csv",
                                   directory / "metrics_mean_sd_training.csv",
                                   directory / "report_zh.md"])
        return
    lower = {"AP_proxy_MAE", "five_descriptor_MAE"}
    contrasts = (("mean_gate", "mask_dynamic"), ("ours_up", "mean_gate"),
                 ("ours_up", "mask_dynamic"))
    paired = []
    for treatment, control in contrasts:
        for seed in spec["train_seeds"]:
            a = next(r for r in per_seed if r["method"] == treatment and r["train_seed"] == seed)
            b = next(r for r in per_seed if r["method"] == control and r["train_seed"] == seed)
            for field in fields:
                delta = float(a[field]) - float(b[field])
                paired.append({"contrast": f"{treatment}_minus_{control}",
                               "train_seed": seed, "metric": field, "delta": delta,
                               "treatment_wins": int(delta < 0 if field in lower else delta > 0)})
    consistency = []
    for treatment, control in contrasts:
        contrast = f"{treatment}_minus_{control}"
        for field in fields:
            selected = [r for r in paired if r["contrast"] == contrast and r["metric"] == field]
            deltas = [float(r["delta"]) for r in selected]
            consistency.append({"contrast": contrast, "metric": field,
                                "n_training_seeds": len(selected),
                                "treatment_wins": sum(r["treatment_wins"] for r in selected),
                                "mean_delta": statistics.mean(deltas),
                                "min_seed_delta": min(deltas), "max_seed_delta": max(deltas)})
    table = []
    for method in spec["methods"]:
        row = {"method": method, "display_name": DISPLAY[method],
               "n_training_seeds": len(spec["train_seeds"]),
               "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
               "raw_candidates_per_pool": spec["target_count"] * spec["samples_per_target"]}
        for metric, label, scale in SELECTED:
            item = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            row[label + "_mean"] = float(item["mean"]) * scale
            row[label + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
        table.append(row)
    p.write_csv(directory / "paired_deltas_by_training_seed.csv", paired)
    p.write_csv(directory / "direction_consistency.csv", consistency)
    p.write_csv(directory / "main_table.csv", table)
    lines = ["# Mask-only + Dynamic Gate 对照实验", "",
             "相同动态门控架构、固定 AP 隐藏名单、序列预训练权重、优化器和 100 epoch。"
             "Mask-only 不调用 AP posterior：缺失 AP 的值/可靠度均为零，来源 UNKNOWN；推理使用用户 AP 目标。", "",
             "24 个 held-out test 目标 × 每目标 25 条 = 每池 600 条；每个训练 seed 的 3 个采样池先平均，"
             "再在 3 个独立训练 seed 间计算 mean ± SD。", "",
             "| 方法 | Condition Hit % | AP MAE | 五描述符 MAE | SN-D+AP /600 | Unique % | Strict novel % | 同目标 NED |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        values = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}"
                  for _, label, _ in SELECTED]
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += ["", "## 配对差值（后者从前者相减）", "",
              "Mask-only→Mean 检验引入 AP 均值补全条件的整体作用；Mean→UPG 隔离训练期后验扰动；"
              "Mask-only→UPG 衡量完整 AP 恢复策略的总差异。", "",
              "| 对比 | 指标 | 改进 seed 数 | 平均差值 | 最小差值 | 最大差值 |",
              "|---|---|---:|---:|---:|---:|"]
    preferred = {x[0] for x in SELECTED}
    for row in consistency:
        if row["metric"] in preferred:
            lines.append(f"| {row['contrast']} | {row['metric']} | "
                         f"{row['treatment_wins']}/{row['n_training_seeds']} | "
                         f"{row['mean_delta']:.6f} | {row['min_seed_delta']:.6f} | "
                         f"{row['max_seed_delta']:.6f} |")
    lines += ["", "Condition Hit 只含长度与五项序列描述符；AP 使用冻结 SoftAP 代理单独评价。"
              "SoftAP 结果不等于独立实验自组装验证。采样未使用 CFG、修复、拒绝后补采样。", ""]
    (directory / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [directory / x for x in ("metrics_by_pool.csv", "metrics_per_training_seed.csv",
              "metrics_mean_sd_training.csv", "paired_deltas_by_training_seed.csv",
              "direction_consistency.csv", "main_table.csv", "report_zh.md")]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(directory, outputs)
