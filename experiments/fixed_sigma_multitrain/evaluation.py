"""Generate Fixed-sigma pools and compare them with frozen paired pools."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot
from experiments.ours_up_multitrain import evaluation as source_ev
from . import core as c
from . import training


SELECTED = (
    ("AP_hit_rate", "AP Hit (%)", 100),
    ("sequence_condition_hit_rate", "Condition Hit (%)", 100),
    ("joint_hit_rate", "Joint Hit (%)", 100),
    ("AP_proxy_MAE", "AP proxy MAE", 1),
    ("five_descriptor_MAE", "Descriptor MAE", 1),
    ("strict_novel_joint_condition_AP_count", "SN-D+AP /600", 1),
)


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.TARGETS, c.OURS / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.TARGETS)
    p.dump(directory / "targets.json", targets)
    audit = p.read_json(c.OURS / "protocol/audit.json")
    audit.update({
        "comparison": "Fixed-sigma + Dynamic versus Mean, Shuffle-sigma and UPG-Diff",
        "frozen_reference_candidate_pools_reused": not spec["smoke"],
        "new_generator_runs": spec["new_generator_runs"],
        "new_posterior_runs": 0,
        "training_seed_is_statistical_unit": True,
    })
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator(
        {"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    for train_seed in spec["train_seeds"]:
        train_seed = int(train_seed)
        model = training.load_model(root, spec, train_seed, device)
        for sample_seed in spec["sample_seeds"]:
            sample_seed = int(sample_seed)
            directory = root / f"generation/{c.METHOD}_{train_seed}_{sample_seed}"
            inputs = [root / "study.json", root / "runtime.json",
                      root / "protocol/targets.json", c.model_stage(root, train_seed) / "best.pt",
                      c.TRAIN, c.EVALUATOR]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for target_index, target in enumerate(targets):
                e.seed_all(sample_seed * 1000 + target_index)
                sequences = base_ev.sample(model, "gate", target["reference"],
                                           spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += source_ev.candidate_rows(
                    sequences, scores, target, c.METHOD, train_seed, sample_seed,
                    spec, train_sequences, novelty)
            source_ev.write_arm(directory, inputs, rows, c.METHOD, train_seed,
                                sample_seed, targets, spec)
        del model


def pool_metrics(rows: list[dict]) -> dict:
    """Add AP/Joint Hit and filter-stage counts to the frozen evaluation rules."""
    metrics = pilot.pool_metrics(rows)
    n = len(rows)
    ap = [row for row in rows if int(row["AP_proxy_hit"])]
    joint = [row for row in ap if int(row["sequence_condition_hit"])]
    novel = [row for row in joint if int(row["strict_novel"])]
    unique = {row["sequence"] for row in novel}
    if len(unique) != int(metrics["strict_novel_joint_condition_AP_count"]):
        raise ValueError("SN-D+AP does not match joint -> strict novelty -> deduplication")
    if len(joint) > min(len(ap), sum(int(row["sequence_condition_hit"]) for row in rows)):
        raise ValueError("Joint Hit exceeds one of its component hits")
    metrics.update({
        "AP_hit_rate": len(ap) / n,
        "joint_hit_rate": len(joint) / n,
        "joint_raw_count": len(joint),
        "joint_strict_novel_raw_count": len(novel),
    })
    return metrics


def _collect_pool(root, method, train_seed, sample_seed, targets, spec):
    study = root if method == c.METHOD else c.KEY
    directory = study / f"generation/{method}_{train_seed}_{sample_seed}"
    p.verified_stage(directory)
    rows = p.read_csv(directory / "candidates.csv")
    source_ev.validate_rows(rows, method, int(train_seed), int(sample_seed),
                            targets, spec["samples_per_target"])
    saved = p.read_json(directory / "metrics.json")
    recalculated = pilot.pool_metrics(rows)
    if set(saved) != {"method", "train_seed", "sample_seed", *recalculated}:
        raise ValueError("Unexpected candidate metrics schema")
    if any(not math.isclose(float(saved[name]), float(value), rel_tol=0, abs_tol=1e-12)
           for name, value in recalculated.items()):
        raise ValueError("Frozen candidate metrics cannot be reproduced")
    return rows, {"method": method, "train_seed": int(train_seed),
                  "sample_seed": int(sample_seed), **pool_metrics(rows)}, directory


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    methods = spec["methods"]
    metrics, pools = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json",
              root / "protocol/audit.json"]
    for method in methods:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                rows, result, directory = _collect_pool(
                    root, method, train_seed, sample_seed, targets, spec)
                metrics.append(result)
                pools[(method, int(train_seed), int(sample_seed))] = rows
                inputs += [directory / "completed.json", directory / "candidates.csv",
                           directory / "metrics.json"]
    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(output / "metrics_mean_sd_training.csv", aggregate)
    if spec["smoke"]:
        (output / "report_zh.md").write_text(
            "# Fixed-σ + Dynamic 冒烟测试通过\n\n仅训练一个小模型并生成 24 个目标的小候选池；正式三种子结果尚未运行。\n",
            encoding="utf-8")
        p.stage_finish(output, [output / name for name in (
            "metrics_by_pool.csv", "metrics_per_training_seed.csv",
            "metrics_mean_sd_training.csv", "report_zh.md")])
        return

    lower_is_better = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired = []
    for baseline in ("mean_gate", c.METHOD, "shuffled_dynamic"):
        for seed in spec["train_seeds"]:
            ours = next(row for row in per_seed
                        if row["method"] == "ours_up" and row["train_seed"] == seed)
            control = next(row for row in per_seed
                           if row["method"] == baseline and row["train_seed"] == seed)
            for field in fields:
                delta = float(ours[field]) - float(control[field])
                paired.append({"contrast": f"ours_up_minus_{baseline}",
                               "train_seed": seed, "metric": field, "delta": delta,
                               "ours_wins": int(delta < 0 if field in lower_is_better else delta > 0)})
    consistency = []
    for baseline in ("mean_gate", c.METHOD, "shuffled_dynamic"):
        contrast = f"ours_up_minus_{baseline}"
        for field in fields:
            values = [row for row in paired
                      if row["contrast"] == contrast and row["metric"] == field]
            deltas = [float(row["delta"]) for row in values]
            consistency.append({"contrast": contrast, "metric": field,
                                "n_training_seeds": len(values),
                                "ours_wins": sum(int(row["ours_wins"]) for row in values),
                                "mean_delta": statistics.mean(deltas),
                                "min_seed_delta": min(deltas),
                                "max_seed_delta": max(deltas)})

    tolerance_rows = []
    for method in methods:
        for seed in spec["train_seeds"]:
            for tolerance in spec["AP_tolerance_sensitivity"]:
                values = []
                for sample in spec["sample_seeds"]:
                    rows = pools[(method, seed, sample)]
                    hit = sum(float(row["AP_proxy_absolute_error"]) <= tolerance + 1e-12
                              for row in rows) / len(rows)
                    values.append(hit)
                tolerance_rows.append({
                    "method": method, "train_seed": seed, "AP_tolerance": tolerance,
                    "AP_hit_rate_mean_over_sampling": statistics.mean(values),
                })

    table = []
    for method in methods:
        row = {"method": method, "display_name": c.DISPLAY[method],
               "n_training_seeds": len(spec["train_seeds"]),
               "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
               "raw_candidates_per_pool": spec["target_count"] * spec["samples_per_target"]}
        for metric, label, scale in SELECTED:
            item = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            row[metric + "_mean"] = float(item["mean"]) * scale
            row[metric + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
        table.append(row)
    p.write_csv(output / "paired_deltas_by_training_seed.csv", paired)
    p.write_csv(output / "direction_consistency.csv", consistency)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", tolerance_rows)
    p.write_csv(output / "main_table.csv", table)

    lines = ["# Fixed-σ + Dynamic：正式三种子对照", "",
             "固定 50% AP 缺失名单；每个种子复用对应后验均值与训练缓存。固定 σ 为训练缺失样本预测尺度的均方根，匹配裁剪前平均扰动方差。", "",
             "24 个独立测试目标 × 每目标 25 条 = 每池 600 条。先平均每个训练种子的三个采样池，再计算三个训练种子的 mean ± SD。", "",
             "| 方法 | AP Hit % | Condition Hit % | Joint Hit % | AP proxy MAE | Descriptor MAE | SN-D+AP /600 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        values = [f"{row[metric + '_mean']:.4f} ± {row[metric + '_SD_training']:.4f}"
                  for metric, _label, _scale in SELECTED]
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += ["", "## UPG-Diff 的逐训练种子配对方向", "",
              "| 对比 | 指标 | UPG 胜出种子数 | 平均差 | 最小差 | 最大差 |",
              "|---|---|---:|---:|---:|---:|"]
    preferred = {item[0] for item in SELECTED}
    for row in consistency:
        if row["metric"] in preferred:
            lines.append(f"| {row['contrast']} | {row['metric']} | "
                         f"{row['ours_wins']}/{row['n_training_seeds']} | "
                         f"{row['mean_delta']:.6f} | {row['min_seed_delta']:.6f} | "
                         f"{row['max_seed_delta']:.6f} |")
    lines += ["", "AP Hit、Joint Hit 与 SN-D+AP 均依赖冻结 SoftAP 代理，不是实验自组装证据。"
              "Condition Hit 仅包含长度与五项描述符；0.05 AP 容差为敏感性分析。"
              "三个采样池不是三个独立训练重复。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, [output / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv",
        "metrics_mean_sd_training.csv", "paired_deltas_by_training_seed.csv",
        "direction_consistency.csv", "AP_tolerance_sensitivity.csv",
        "main_table.csv", "report_zh.md")])
