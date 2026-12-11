"""Held-out generation and rate-by-training-seed aggregation."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.uncertainty_gate_factorial import core as factorial
from experiments.ours_up_multitrain import evaluation as main_ev
from . import core as c
from . import training


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.TARGETS, c.TEST / "prepared/audit.json", c.TRAIN]
    if not p.stage_begin(directory, inputs):
        return
    p.dump(directory / "targets.json", p.read_json(c.TARGETS))
    p.dump(directory / "audit.json", {
        **spec["protocol_audit"],
        "target_source_sha256": p.digest(c.TARGETS),
        "target_reference_sequences_passed_to_generator": False,
        "same_target_values_for_every_rate_pipeline_and_method": True,
        "models_selected_only_on_validation": True,
        "training_seed_is_the_statistical_repetition_unit": True,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def _validate_rows(rows, rate, method, train_seed, sample_seed, targets, quota):
    main_ev.validate_rows(rows, method, train_seed, sample_seed, targets, quota)
    if any(int(row["missing_percent"]) != rate for row in rows):
        raise ValueError("Candidate missing-rate identity mismatch")


def _write_arm(directory, inputs, rows, rate, method, train_seed, sample_seed,
               targets, spec):
    _validate_rows(rows, rate, method, train_seed, sample_seed, targets,
                   spec["samples_per_target"])
    metrics = {
        "missing_percent": rate,
        "method": method,
        "train_seed": train_seed,
        "sample_seed": sample_seed,
        **pilot_core.pool_metrics(rows),
    }
    p.write_csv(directory / "candidates.csv", rows)
    p.dump(directory / "metrics.json", metrics)
    p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
    print(
        f"EVALUATED missing={rate}% method={method} TRAIN_SEED={train_seed} "
        f"SAMPLE_SEED={sample_seed} candidates={len(rows)}", flush=True,
    )


def _import_frozen_arms(root, spec, targets):
    if spec["smoke"]:
        return
    for rate in spec["rates"]:
        for method in c.METHODS:
            for train_seed in spec["train_seeds"]:
                if not c.reused_formal_arm(spec, rate, train_seed):
                    continue
                for sample_seed in spec["sample_seeds"]:
                    source = c.source_generation(rate, method, train_seed, sample_seed)
                    p.verified_stage(source)
                    directory = c.generation_stage(root, rate, method, train_seed, sample_seed)
                    inputs = [
                        root / "study.json", root / "protocol/targets.json",
                        source / "completed.json", source / "candidates.csv", source / "metrics.json",
                    ]
                    if not p.stage_begin(directory, inputs):
                        continue
                    rows = p.read_csv(source / "candidates.csv")
                    for row in rows:
                        row["missing_percent"] = rate
                    _write_arm(directory, inputs, rows, rate, method, train_seed,
                               sample_seed, targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    training.verify_training(root, spec)
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    _import_frozen_arms(root, spec, targets)

    for rate in spec["rates"]:
        for train_seed in spec["train_seeds"]:
            if c.reused_formal_arm(spec, rate, train_seed):
                continue
            for method in c.METHODS:
                model = training.load_model(root, spec, rate, method, train_seed, device)
                architecture = "gate" if method == "ours_up" else method
                for sample_seed in spec["sample_seeds"]:
                    directory = c.generation_stage(root, rate, method, train_seed, sample_seed)
                    inputs = [
                        root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                        c.TRAIN, c.checkpoint(root, spec, rate, method, train_seed), c.EVALUATOR,
                    ]
                    if not p.stage_begin(directory, inputs):
                        continue
                    rows = []
                    for target_index, target in enumerate(targets):
                        e.seed_all(sample_seed * 1000 + target_index)
                        sequences = base_ev.sample(
                            model, architecture, target["reference"],
                            spec["samples_per_target"], spec, device,
                        )
                        scores = base_ev.ap_scores(evaluator, sequences, device)
                        batch = main_ev.candidate_rows(
                            sequences, scores, target, method, train_seed, sample_seed,
                            spec, train_sequences, novelty,
                        )
                        for row in batch:
                            row["missing_percent"] = rate
                        rows += batch
                    _write_arm(directory, inputs, rows, rate, method, train_seed,
                               sample_seed, targets, spec)
                del model


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    metrics, candidate_pools = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json", root / "protocol/audit.json"]
    for rate in spec["rates"]:
        for method in c.METHODS:
            for train_seed in spec["train_seeds"]:
                for sample_seed in spec["sample_seeds"]:
                    directory = c.generation_stage(root, rate, method, train_seed, sample_seed)
                    p.verified_stage(directory)
                    rows = p.read_csv(directory / "candidates.csv")
                    _validate_rows(rows, rate, method, train_seed, sample_seed, targets,
                                   spec["samples_per_target"])
                    saved = p.read_json(directory / "metrics.json")
                    recalculated = pilot_core.pool_metrics(rows)
                    if any(not math.isclose(float(saved[key]), float(value), rel_tol=0,
                                            abs_tol=1e-12)
                           for key, value in recalculated.items()):
                        raise ValueError("Saved candidate metrics cannot be reproduced")
                    metrics.append(saved)
                    candidate_pools[(rate, method, train_seed, sample_seed)] = rows
                    inputs += [directory / "completed.json", directory / "candidates.csv",
                               directory / "metrics.json"]

    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return

    selected = (
        ("sequence_condition_hit_rate", "condition_hit_percent", 100),
        ("AP_proxy_MAE", "AP_proxy_MAE", 1),
        ("five_descriptor_MAE", "five_descriptor_MAE", 1),
        ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
        ("uniqueness", "uniqueness_percent", 100),
        ("unique_strict_novel_fraction", "strict_novelty_percent", 100),
        ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1),
    )
    table = []
    for rate in spec["rates"]:
        for method in c.METHODS:
            row = {
                "missing_percent": rate,
                "method": method,
                "display_name": c.DISPLAY[method],
                "n_training_seeds": len(spec["train_seeds"]),
                "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
                "raw_candidates_per_pool": spec["target_count"] * spec["samples_per_target"],
            }
            for metric, label, scale in selected:
                item = next(x for x in aggregate if int(x["missing_percent"]) == rate
                            and x["method"] == method and x["metric"] == metric)
                row[label + "_mean"] = float(item["mean"]) * scale
                row[label + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
            table.append(row)

    lower_is_better = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired = []
    for rate in spec["rates"]:
        for train_seed in spec["train_seeds"]:
            ours = next(row for row in per_seed if int(row["missing_percent"]) == rate
                        and row["method"] == "ours_up" and int(row["train_seed"]) == train_seed)
            hard = next(row for row in per_seed if int(row["missing_percent"]) == rate
                        and row["method"] == "hard" and int(row["train_seed"]) == train_seed)
            for field in fields:
                delta = float(ours[field]) - float(hard[field])
                paired.append({
                    "missing_percent": rate,
                    "contrast": "ours_up_minus_hard",
                    "train_seed": train_seed,
                    "metric": field,
                    "delta": delta,
                    "ours_wins": int(delta < 0 if field in lower_is_better else delta > 0),
                })
    consistency = []
    for rate in spec["rates"]:
        for field in fields:
            rows = [row for row in paired if int(row["missing_percent"]) == rate
                    and row["metric"] == field]
            deltas = [float(row["delta"]) for row in rows]
            consistency.append({
                "missing_percent": rate,
                "metric": field,
                "n_training_seeds": len(rows),
                "ours_wins": sum(int(row["ours_wins"]) for row in rows),
                "mean_delta": statistics.mean(deltas),
                "min_seed_delta": min(deltas),
                "max_seed_delta": max(deltas),
            })

    tolerance_rows = []
    for rate in spec["rates"]:
        for method in c.METHODS:
            for train_seed in spec["train_seeds"]:
                for tolerance in spec["AP_tolerance_sensitivity"]:
                    values = []
                    for sample_seed in spec["sample_seeds"]:
                        rows = candidate_pools[(rate, method, train_seed, sample_seed)]
                        values.append(factorial.tolerance_metrics(rows, tolerance))
                    tolerance_rows.append({
                        "missing_percent": rate,
                        "method": method,
                        "train_seed": train_seed,
                        "AP_tolerance": tolerance,
                        "AP_proxy_hit_rate_mean_over_sampling": statistics.mean(x[0] for x in values),
                        "strict_novel_joint_count_mean_over_sampling": statistics.mean(x[1] for x in values),
                    })

    degradation = []
    reference_rate = min(spec["rates"])
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for rate in spec["rates"]:
                if rate == reference_rate:
                    continue
                for metric, _label, _scale in selected[:4]:
                    current = next(row[metric] for row in per_seed
                                   if int(row["missing_percent"]) == rate
                                   and row["method"] == method
                                   and int(row["train_seed"]) == train_seed)
                    start = next(row[metric] for row in per_seed
                                 if int(row["missing_percent"]) == reference_rate
                                 and row["method"] == method
                                 and int(row["train_seed"]) == train_seed)
                    degradation.append({
                        "method": method,
                        "train_seed": train_seed,
                        "metric": metric,
                        "missing_percent": rate,
                        "reference_percent": reference_rate,
                        "change_from_reference": float(current) - float(start),
                    })

    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(output / "metrics_mean_sd_training.csv", aggregate)
    p.write_csv(output / "curve_table.csv", table)
    p.write_csv(output / "paired_deltas_by_training_seed.csv", paired)
    p.write_csv(output / "direction_consistency.csv", consistency)
    p.write_csv(output / "degradation_from_30_percent.csv", degradation)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", tolerance_rows)

    lines = [
        "# UPG-Diff 多训练种子 AP 缺失率鲁棒性", "",
        "30%、50% 和 70% 表示从训练集中原本具有 AP 标签的样本中人为隐藏的比例；三档掩码严格嵌套。", "",
        "每个训练 seed 先平均 sampling seeds 51/52/53，再在训练 seeds 42/123/2026 之间计算 mean ± SD。训练 seed 是统计重复单位。", "",
        "| 缺失率 | 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        values = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}"
                  for _metric, label, _scale in selected]
        lines.append(f"| {row['missing_percent']}% | {row['display_name']} | "
                     + " | ".join(values) + " |")
    lines += [
        "", "## 解释边界", "",
        "- 30% 和 70% 的 seed=123/2026 分别重训 AP 后验估计器与生成器；seed=42 复用已冻结结果。",
        "- 50% 的三个训练 seed 全部复用统一主实验候选池，避免同一设置重复训练。",
        "- sampling seed 只用于降低单模型生成随机波动，没有当作独立训练重复。",
        "- 同一批 24 个 held-out test 目标只提供目标属性，参考序列不输入生成器。",
        "- AP 指标来自冻结 SoftAP 代理，不能替代 MD 或湿实验。",
        "- n=3 较小，应报告均值、SD和逐训练 seed 的方向一致性，不依赖显著性检验。", "",
    ]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv",
        "metrics_mean_sd_training.csv", "curve_table.csv",
        "paired_deltas_by_training_seed.csv", "direction_consistency.csv",
        "degradation_from_30_percent.csv", "AP_tolerance_sensitivity.csv",
        "report_zh.md",
    )]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)
