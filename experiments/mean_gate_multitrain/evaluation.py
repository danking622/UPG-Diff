"""Held-out generation and paired Mean-gate versus Ours-UP evaluation."""
from __future__ import annotations

import math
import statistics
import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.uncertainty_gate_factorial import core as factorial
from experiments.ours_up_multitrain import core as source_core
from experiments.ours_up_multitrain import evaluation as source_ev
from . import core as c
from . import training


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.SOURCE / "protocol/completed.json",
              c.SOURCE / "protocol/targets.json", c.SOURCE / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    p.dump(directory / "targets.json", p.read_json(c.SOURCE / "protocol/targets.json"))
    audit = p.read_json(c.SOURCE / "protocol/audit.json")
    audit.update({"comparison": "Mean-gate versus Ours-UP",
                  "same_test_targets_and_raw_budget": True,
                  "mean_gate_seed42_checkpoint_reused": not spec["smoke"],
                  "ours_up_candidate_pools_reused": not spec["smoke"]})
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def import_ours(root, spec, targets):
    for train_seed in spec["train_seeds"]:
        for sample_seed in spec["sample_seeds"]:
            source_dir = c.SOURCE / f"generation/ours_up_{train_seed}_{sample_seed}"
            p.verified_stage(source_dir)
            directory = root / f"generation/ours_up_{train_seed}_{sample_seed}"
            inputs = [root / "study.json", root / "protocol/targets.json",
                      source_dir / "completed.json", source_dir / "candidates.csv",
                      source_dir / "metrics.json"]
            if not p.stage_begin(directory, inputs):
                continue
            rows = p.read_csv(source_dir / "candidates.csv")
            source_ev.write_arm(directory, inputs, rows, "ours_up", int(train_seed),
                                int(sample_seed), targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {r["peptide"] for r in p.read_csv(source_core.TRAIN)}
    evaluator = base_ev.load_evaluator(
        {"AP_evaluator": str(source_core.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        model = training.load_model(root, spec, train_seed, device)
        for sample_seed in spec["sample_seeds"]:
            sample_seed = int(sample_seed)
            directory = root / f"generation/mean_gate_{train_seed}_{sample_seed}"
            inputs = [root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                      c.checkpoint(root, train_seed), source_core.TRAIN, source_core.EVALUATOR]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for target_index, target in enumerate(targets):
                e.seed_all(sample_seed * 1000 + target_index)
                sequences = base_ev.sample(model, "gate", target["reference"],
                                           spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += source_ev.candidate_rows(sequences, scores, target, "mean_gate",
                                                 train_seed, sample_seed, spec,
                                                 train_sequences, novelty)
            source_ev.write_arm(directory, inputs, rows, "mean_gate", train_seed,
                                sample_seed, targets, spec)
        del model
    if not spec["smoke"]:
        import_ours(root, spec, targets)


def summarize(root, spec):
    output = root / "summary"
    if spec["smoke"]:
        inputs = [root / "study.json", root / "protocol/targets.json"]
        metrics = []
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/mean_gate_{train_seed}_{sample_seed}"
                p.verified_stage(directory)
                inputs += [directory / "completed.json", directory / "metrics.json"]
                metrics.append(p.read_json(directory / "metrics.json"))
        if not p.stage_begin(output, inputs):
            return
        p.write_csv(output / "smoke_metrics.csv", metrics)
        (output / "report_zh.md").write_text(
            "# 冒烟测试通过\n\nMean-gate 训练、测试目标生成与评价链路均可运行。\n",
            encoding="utf-8")
        p.stage_finish(output, [output / "smoke_metrics.csv", output / "report_zh.md"])
        return

    targets = p.read_json(root / "protocol/targets.json")
    metrics, pools, inputs = [], {}, [root / "study.json", root / "protocol/targets.json"]
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                p.verified_stage(directory)
                rows = p.read_csv(directory / "candidates.csv")
                source_ev.validate_rows(rows, method, int(train_seed), int(sample_seed), targets,
                                        spec["samples_per_target"])
                saved = p.read_json(directory / "metrics.json")
                recalculated = pilot_core.pool_metrics(rows)
                if any(not math.isclose(float(saved[k]), float(v), rel_tol=0, abs_tol=1e-12)
                       for k, v in recalculated.items()):
                    raise ValueError("Saved metrics cannot be reproduced")
                metrics.append(saved)
                pools[(method, int(train_seed), int(sample_seed))] = rows
                inputs += [directory / "completed.json", directory / "candidates.csv",
                           directory / "metrics.json"]
    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    if not p.stage_begin(output, inputs):
        return

    lower = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired = []
    for train_seed in spec["train_seeds"]:
        mean = next(r for r in per_seed if r["method"] == "mean_gate" and int(r["train_seed"]) == train_seed)
        ours = next(r for r in per_seed if r["method"] == "ours_up" and int(r["train_seed"]) == train_seed)
        for field in fields:
            delta = float(ours[field]) - float(mean[field])
            paired.append({"contrast": "ours_up_minus_mean_gate", "train_seed": train_seed,
                           "metric": field, "delta": delta,
                           "ours_wins": int(delta < 0 if field in lower else delta > 0)})
    consistency = []
    for field in fields:
        rows = [r for r in paired if r["metric"] == field]
        deltas = [float(r["delta"]) for r in rows]
        consistency.append({"metric": field, "n_training_seeds": len(rows),
                            "ours_wins": sum(int(r["ours_wins"]) for r in rows),
                            "mean_delta": statistics.mean(deltas),
                            "min_seed_delta": min(deltas), "max_seed_delta": max(deltas)})
    tolerance_rows = []
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for tolerance in spec["AP_tolerance_sensitivity"]:
                values = [factorial.tolerance_metrics(pools[(method, int(train_seed), int(s))], tolerance)
                          for s in spec["sample_seeds"]]
                tolerance_rows.append({"method": method, "train_seed": train_seed,
                                       "AP_tolerance": tolerance,
                                       "AP_proxy_hit_rate_mean_over_sampling": statistics.mean(v[0] for v in values),
                                       "strict_novel_joint_count_mean_over_sampling": statistics.mean(v[1] for v in values)})

    selected = (("sequence_condition_hit_rate", "condition_hit_percent", 100),
                ("AP_proxy_MAE", "AP_proxy_MAE", 1),
                ("five_descriptor_MAE", "five_descriptor_MAE", 1),
                ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
                ("uniqueness", "uniqueness_percent", 100),
                ("unique_strict_novel_fraction", "strict_novelty_percent", 100),
                ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1))
    table = []
    for method in c.METHODS:
        row = {"method": method, "display_name": c.DISPLAY[method], "n_training_seeds": 3,
               "n_sampling_seeds_per_training_seed": 3, "raw_candidates_per_pool": 600}
        for metric, label, scale in selected:
            item = next(r for r in aggregate if r["method"] == method and r["metric"] == metric)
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
    lines = ["# Mean-gate 与 Ours-UP：三独立训练 seed 正式比较", "",
             "同一 50% AP 缺失名单、三条独立 AP 补全流水线、24 个 held-out test 目标、每池 600 条候选与相同采样 seed。每个训练 seed 内先平均三个采样 seed，再在三个训练 seed 间计算 mean ± SD。", "",
             "Mean-gate 使用 AP 后验均值与可学习动态门控；Ours-UP 在此基础上只增加训练期逐样本后验不确定性扰动。", "",
             "| 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        vals = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}"
                for _, label, _ in selected]
        lines.append("| " + row["display_name"] + " | " + " | ".join(vals) + " |")
    lines += ["", "## 逐训练 seed 方向", "",
              "`Ours胜出次数` 用于判断扰动收益是否跨初始化一致。", "",
              "| 指标 | Ours胜出次数 | Ours−Mean平均差值 | 最小差值 | 最大差值 |",
              "|---|---:|---:|---:|---:|"]
    preferred = {x[0] for x in selected}
    for row in consistency:
        if row["metric"] in preferred:
            lines.append(f"| {row['metric']} | {row['ours_wins']}/3 | {row['mean_delta']:.6f} | "
                         f"{row['min_seed_delta']:.6f} | {row['max_seed_delta']:.6f} |")
    lines += ["", "## 解释边界", "",
              "- 该对比隔离了样本不确定性扰动的增量作用；两者使用相同门控结构。",
              "- AP 指标使用冻结 SoftAP 代理，仅作为统一计算评价，不能替代 MD 或湿实验。",
              "- 无 CFG、无 Repair、无拒绝后补采样；所有方法原始预算相同。",
              "- n=3 较小，应报告 mean ± SD 与逐 seed 方向，不把显著性检验作为主要证据。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in ("metrics_by_pool.csv", "metrics_per_training_seed.csv",
               "metrics_mean_sd_training.csv", "paired_deltas_by_training_seed.csv",
               "direction_consistency.csv", "AP_tolerance_sensitivity.csv", "main_table.csv",
               "report_zh.md")]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)

