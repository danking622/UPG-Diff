"""Generate new PepMorph pools, reuse 50%, and build the RealOnly comparison."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import evaluation as descriptor_eval
from experiments.fixed_missing_labels import protocol as p
from experiments.ours_up_multitrain import evaluation as candidate_eval
from experiments.pepmorph_baseline import engine as pep_engine
from experiments.softap_realonly import run as softap
from src.models.soft_ap_guide import load_soft_ap_guide
from . import core as c
from . import training


def load_realonly(device):
    completed = p.read_json(c.REALONLY / "train_completed.json")
    if p.digest(c.REALONLY_CKPT) != completed["best_sha256"]:
        raise ValueError("SoftAP-RealOnly checkpoint changed")
    model, _ = load_soft_ap_guide(str(c.REALONLY_CKPT), device)
    return model.eval()


@torch.no_grad()
def generate(root, spec, device):
    training.verify_training(root, spec)
    targets = p.read_json(c.TARGETS)
    evaluator = load_realonly(device)
    for rate in spec["new_training_rates"]:
        train_sequences = {row["peptide"] for row in p.read_csv(c.data_root(rate) / "train.csv")}
        novelty = {}
        for seed in spec["train_seeds"]:
            model = training.load_model(root, spec, rate, seed, device)
            for sample_seed in spec["sample_seeds"]:
                directory = c.generation_stage(root, rate, seed, sample_seed)
                inputs = [root / "study.json", root / "runtime.json", c.TARGETS,
                          c.data_root(rate) / "train.csv",
                          c.model_stage(root, rate, seed) / "best.pt", c.REALONLY_CKPT]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    pep_engine.old.seed_all(sample_seed * 1000 + target_index)
                    sequences = pep_engine.sample(model, target["reference"],
                                                  spec["samples_per_target"],
                                                  spec["temperature"], device)
                    if len(sequences) != spec["samples_per_target"]:
                        raise ValueError("Raw candidate quota mismatch")
                    scores = descriptor_eval.ap_scores(evaluator, sequences, device)
                    rows += candidate_eval.candidate_rows(
                        sequences, scores, target, c.METHOD, seed, sample_seed,
                        spec, train_sequences, novelty)
                candidate_eval.write_arm(directory, inputs, rows, c.METHOD, seed,
                                         sample_seed, targets, spec)
            del model


def _read_pool(root, spec, rate, seed, sample_seed, targets):
    directory = (c.generation_stage(root, rate, seed, sample_seed)
                 if rate != 50 or spec["smoke"]
                 else c.frozen_50_stage(seed, sample_seed))
    p.verified_stage(directory)
    rows = p.read_csv(directory / "candidates.csv")
    candidate_eval.validate_rows(rows, c.METHOD, seed, sample_seed, targets,
                                 spec["samples_per_target"])
    return directory, rows


def _existing_metric(summary, arm, metric):
    rows = p.read_csv(summary)
    matches = [row for row in rows if row["arm"] == arm
               and row["evaluator"] == "realonly" and row["metric"] == metric]
    if len(matches) != 1:
        raise ValueError(f"Missing/duplicate RealOnly metric: {arm} {metric}")
    row = matches[0]
    if int(row["n_training_seeds"]) != 3 or int(row["n_sampling_seeds_per_training_seed"]) != 3:
        raise ValueError("Unexpected RealOnly repetition grid")
    return row


@torch.no_grad()
def summarize(root, spec, device):
    training.verify_training(root, spec)
    targets = p.read_json(c.TARGETS)
    target_ap = {item["target_id"]: float(item["reference"]["ap_norm"]) for item in targets}
    evaluator = load_realonly(device)
    pools, unique_sequences, inputs = [], set(), [root / "study.json", c.TARGETS, c.REALONLY_CKPT]
    for rate in spec["rates"]:
        for seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory, rows = _read_pool(root, spec, rate, seed, sample_seed, targets)
                if len(rows) != 24 * spec["samples_per_target"]:
                    raise ValueError(f"Wrong candidate count: {directory}")
                for row in rows:
                    if not math.isclose(float(row["target_AP"]), target_ap[row["target_id"]], abs_tol=1e-8):
                        raise ValueError("Target AP changed")
                    unique_sequences.add(row["sequence"])
                pools.append((rate, seed, sample_seed, directory, rows))
                inputs += [directory / "completed.json", directory / "candidates.csv",
                           directory / "metrics.json"]
    scores = dict(zip(sorted(unique_sequences),
                      descriptor_eval.ap_scores(evaluator, sorted(unique_sequences), device)))
    if len(scores) != len(unique_sequences):
        raise ValueError("RealOnly scoring lost sequences")

    by_pool, sensitivity = [], []
    for rate, seed, sample_seed, directory, rows in pools:
        metrics = softap.metrics(rows, scores, 0.10)
        by_pool.append({"missing_percent": rate, "method": c.METHOD,
                        "train_seed": seed, "sample_seed": sample_seed,
                        "source_candidates": str(directory.relative_to(p.ROOT)), **metrics})
        for tolerance in spec["AP_tolerance_sensitivity"]:
            current = softap.metrics(rows, scores, float(tolerance))
            sensitivity.append({"missing_percent": rate, "method": c.METHOD,
                                "train_seed": seed, "sample_seed": sample_seed,
                                "AP_tolerance": tolerance,
                                "AP_hit_rate": current["AP_hit_rate"],
                                "Joint_hit_rate": current["Joint_hit_rate"],
                                "SN_D_plus_AP_count": current["SN_D_plus_AP_count"]})
    by_seed, overall = c.hierarchical_summary(by_pool, spec)

    output = root / "summary"
    if spec["smoke"]:
        if not p.stage_begin(output, inputs):
            return
        p.write_csv(output / "pepmorph_metrics_by_pool.csv", by_pool)
        p.write_csv(output / "pepmorph_metrics_per_training_seed.csv", by_seed)
        p.write_csv(output / "pepmorph_metrics_summary.csv", overall)
        p.write_csv(output / "pepmorph_AP_tolerance_by_pool.csv", sensitivity)
        report = output / "report_zh.md"
        report.write_text(
            "# 冒烟测试通过\n\n"
            "PepMorph 的指定缺失率数据读取、训练、断点、共同目标生成、"
            "SoftAP-RealOnly 评分及指标汇总链路均可运行。该结果不能用于论文。\n",
            encoding="utf-8",
        )
        outputs = [output / name for name in (
            "pepmorph_metrics_by_pool.csv", "pepmorph_metrics_per_training_seed.csv",
            "pepmorph_metrics_summary.csv", "pepmorph_AP_tolerance_by_pool.csv",
            "report_zh.md")]
        p.stage_finish(output, outputs)
        return

    metrics_to_report = ("AP_proxy_MAE", "Joint_hit_rate", "SN_D_plus_AP_count")
    combined = []
    for rate in c.RATES:
        for method, display in (("hard", "Hard completion"),
                                (c.METHOD, "PepMorph adapted"),
                                ("ours_up", "UPG-Diff")):
            for metric in metrics_to_report:
                if method == c.METHOD:
                    row = next(item for item in overall
                               if int(item["missing_percent"]) == rate and item["metric"] == metric)
                else:
                    arm = method if rate == 50 else f"{method}_rate{rate}"
                    source = c.MAIN_REALONLY if rate == 50 else c.RATE_REALONLY
                    row = _existing_metric(source, arm, metric)
                combined.append({"missing_percent": rate, "method": method,
                                 "display_name": display, "metric": metric,
                                 "n_training_seeds": 3,
                                 "n_sampling_seeds_per_training_seed": 3,
                                 "mean": float(row["mean"]),
                                 "SD_between_training_seeds": float(row["SD_between_training_seeds"])})

    inputs += [c.MAIN_REALONLY, c.RATE_REALONLY]
    if not p.stage_begin(output, inputs):
        return
    p.write_csv(output / "pepmorph_metrics_by_pool.csv", by_pool)
    p.write_csv(output / "pepmorph_metrics_per_training_seed.csv", by_seed)
    p.write_csv(output / "pepmorph_metrics_summary.csv", overall)
    p.write_csv(output / "pepmorph_AP_tolerance_by_pool.csv", sensitivity)
    p.write_csv(output / "three_method_curve_table.csv", combined)

    index = {(int(row["missing_percent"]), row["method"], row["metric"]): row for row in combined}
    lines = ["# AP 缺失率下的三方法比较（SoftAP-RealOnly）", "",
             "10%、30%、50%、70% 均指在训练集中原本有 AP 标签的样本中人工隐藏的比例。",
             "每个训练种子先平均 sampling seeds 51/52/53，再在 training seeds 42/123/2026 间计算均值±样本标准差。", "",
             "| 缺失率 | 方法 | AP proxy MAE ↓ | Joint Hit ↑ | SN-D+AP /600 ↑ |",
             "|---:|---|---:|---:|---:|"]
    for rate in c.RATES:
        for method, display in (("hard", "Hard completion"),
                                (c.METHOD, "PepMorph adapted"),
                                ("ours_up", "UPG-Diff")):
            def fmt(metric, scale=1.):
                row = index[(rate, method, metric)]
                return f"{row['mean'] * scale:.4f} ± {row['SD_between_training_seeds'] * scale:.4f}"
            lines.append(f"| {rate}% | {display} | {fmt('AP_proxy_MAE')} | "
                         f"{fmt('Joint_hit_rate', 100)}% | {fmt('SN_D_plus_AP_count')} |")
    lines += ["", "## 解释边界", "",
              "- PepMorph 在10%、30%、70%下分别重新训练；50%复用既有冻结权重和候选池。",
              "- 各方法使用相同24组目标、每组25条、每池600条的原始生成预算，不按属性筛选后补采样。",
              "- AP相关指标统一由冻结 SoftAP-RealOnly 计算，仍属于代理评价。",
              "- PepMorph为随机初始化CVAE、250轮训练；与扩散方法不是等架构或等算力比较。", ""]
    report = output / "report_zh.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in (
        "pepmorph_metrics_by_pool.csv", "pepmorph_metrics_per_training_seed.csv",
        "pepmorph_metrics_summary.csv", "pepmorph_AP_tolerance_by_pool.csv",
        "three_method_curve_table.csv", "report_zh.md")]
    p.stage_finish(output, outputs)

