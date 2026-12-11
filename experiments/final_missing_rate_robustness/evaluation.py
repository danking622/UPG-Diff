"""Common held-out target generation and missing-rate reporting."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.ap_uncertainty_pilot import evaluation as pilot_ev
from experiments.uncertainty_gate_factorial import core as factorial
from . import core as c
from . import training as train


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.TARGETS, c.TEST / "prepared/audit.json", c.TRAIN]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.TARGETS)
    p.dump(directory / "targets.json", targets)
    p.dump(directory / "audit.json", {
        **spec["protocol_audit"],
        "target_source": str(c.TARGETS),
        "target_sha256": p.digest(c.TARGETS),
        "test_target_sequences_passed_to_generator": False,
        "same_target_values_for_all_rates_and_methods": True,
        "models_selected_only_on_validation": True,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def _validate_rows(rows, rate, method, sample_seed, targets, quota):
    factorial.quotas(rows, targets, quota)
    refs = {x["target_id"]: x["reference"] for x in targets}
    for row in rows:
        if int(row["missing_percent"]) != rate or row["method"] != method or \
                int(row["train_seed"]) != c.SEED or int(row["sample_seed"]) != sample_seed:
            raise ValueError("Candidate metadata mismatch")
        ref = refs[row["target_id"]]
        if len(row["sequence"]) != int(float(ref["length"])) or set(row["sequence"]) - set(p.AA):
            raise ValueError("Candidate is invalid or has the wrong target length")


def _finish_arm(directory, rows, rate, method, sample_seed, targets, spec):
    _validate_rows(rows, rate, method, sample_seed, targets, spec["samples_per_target"])
    metrics = {"missing_percent": rate, "method": method, "train_seed": c.SEED,
               "sample_seed": sample_seed, **pilot_core.pool_metrics(rows)}
    p.write_csv(directory / "candidates.csv", rows)
    p.dump(directory / "metrics.json", metrics)
    p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
    print(f"EVALUATED missing={rate}% method={method} sample={sample_seed}: {len(rows)} candidates", flush=True)


def _import_rate50(root, spec, targets):
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            source = c.MAIN / f"generation/{method}_42_{sample_seed}"
            p.verified_stage(source)
            directory = root / f"generation/rate_50/{method}_42_{sample_seed}"
            inputs = [root / "study.json", root / "protocol/targets.json",
                      source / "completed.json", source / "candidates.csv", source / "metrics.json"]
            if not p.stage_begin(directory, inputs):
                continue
            rows = p.read_csv(source / "candidates.csv")
            for row in rows:
                row["missing_percent"] = 50
            _finish_arm(directory, rows, 50, method, sample_seed, targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    train.verify_training(root, spec)
    targets = p.read_json(root / "protocol/targets.json")
    training_sequences = {r["peptide"] for r in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    for rate in spec["rates"]:
        if rate == 50 and not spec["smoke"]:
            continue
        for method in c.METHODS:
            model = train.load_model(root, spec, rate, method, device)
            sampler_method = "gate" if method == "ours_up" else method
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/rate_{rate}/{method}_42_{sample_seed}"
                inputs = [root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                          c.TRAIN, c.checkpoint(root, rate, method, spec["smoke"]), c.EVALUATOR]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for index, target in enumerate(targets):
                    e.seed_all(sample_seed * 1000 + index)
                    sequences = base_ev.sample(model, sampler_method, target["reference"],
                                               spec["samples_per_target"], spec, device)
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    batch = pilot_ev.candidate_rows(sequences, scores, target, method, sample_seed,
                                                    spec, training_sequences, novelty)
                    for row in batch:
                        row["missing_percent"] = rate
                    rows += batch
                _finish_arm(directory, rows, rate, method, sample_seed, targets, spec)
            del model
    if 50 in spec["rates"] and not spec["smoke"]:
        _import_rate50(root, spec, targets)


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    metrics, candidates = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json", root / "protocol/audit.json"]
    for rate in spec["rates"]:
        for method in c.METHODS:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/rate_{rate}/{method}_42_{sample_seed}"
                p.verified_stage(directory)
                rows = p.read_csv(directory / "candidates.csv")
                _validate_rows(rows, rate, method, sample_seed, targets, spec["samples_per_target"])
                saved = p.read_json(directory / "metrics.json")
                recalculated = pilot_core.pool_metrics(rows)
                if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12)
                       for key, value in recalculated.items()):
                    raise ValueError("Saved metrics cannot be reproduced")
                metrics.append(saved)
                candidates[(rate, method, sample_seed)] = rows
                inputs += [directory / "completed.json", directory / "candidates.csv", directory / "metrics.json"]
    c.validate_grid(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return

    excluded = {"missing_percent", "method", "train_seed", "sample_seed", "generated_count"}
    fields = [key for key in metrics[0] if key not in excluded]
    aggregate = []
    for rate in spec["rates"]:
        for method in c.METHODS:
            pools = [r for r in metrics if int(r["missing_percent"]) == rate and r["method"] == method]
            for field in fields:
                mean, sd = c.stats(r[field] for r in pools)
                aggregate.append({"missing_percent": rate, "method": method, "metric": field,
                                  "mean": mean, "SD_between_sampling_seeds": sd,
                                  "n_training_seeds": 1, "n_sampling_seeds": len(pools)})

    selected = (
        ("sequence_condition_hit_rate", "condition_hit_percent", 100),
        ("AP_proxy_MAE", "AP_proxy_MAE", 1),
        ("five_descriptor_MAE", "five_descriptor_MAE", 1),
        ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
        ("uniqueness", "uniqueness_percent", 100),
        ("unique_strict_novel_fraction", "strict_novelty_percent", 100),
        ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1),
    )
    curve = []
    for rate in spec["rates"]:
        for method in c.METHODS:
            row = {"missing_percent": rate, "method": method, "display_name": c.DISPLAY[method],
                   "n_training_seeds": 1, "n_sampling_seeds": len(spec["sample_seeds"])}
            for metric, label, scale in selected:
                item = next(x for x in aggregate if x["missing_percent"] == rate and
                            x["method"] == method and x["metric"] == metric)
                row[label + "_mean"] = item["mean"] * scale
                row[label + "_SD_sampling"] = item["SD_between_sampling_seeds"] * scale
            curve.append(row)

    paired = []
    for rate in spec["rates"]:
        for baseline in ("hard", "concat"):
            for sample_seed in spec["sample_seeds"]:
                ours = next(r for r in metrics if int(r["missing_percent"]) == rate and r["method"] == "ours_up" and int(r["sample_seed"]) == sample_seed)
                control = next(r for r in metrics if int(r["missing_percent"]) == rate and r["method"] == baseline and int(r["sample_seed"]) == sample_seed)
                for field in fields:
                    paired.append({"missing_percent": rate, "contrast": f"ours_up_minus_{baseline}",
                                   "sample_seed": sample_seed, "metric": field,
                                   "delta": float(ours[field]) - float(control[field])})

    degradation = []
    if 10 in spec["rates"]:
        for method in c.METHODS:
            for rate in spec["rates"]:
                if rate == 10:
                    continue
                for metric, _, _ in selected[:4]:
                    current = next(x["mean"] for x in aggregate if x["missing_percent"] == rate and x["method"] == method and x["metric"] == metric)
                    start = next(x["mean"] for x in aggregate if x["missing_percent"] == 10 and x["method"] == method and x["metric"] == metric)
                    degradation.append({"method": method, "metric": metric, "missing_percent": rate,
                                        "reference_percent": 10, "change_from_10_percent": current - start})

    sensitivity = []
    for rate in spec["rates"]:
        for method in c.METHODS:
            for sample_seed in spec["sample_seeds"]:
                rows = candidates[(rate, method, sample_seed)]
                for tolerance in spec["AP_tolerance_sensitivity"]:
                    hit, count = factorial.tolerance_metrics(rows, tolerance)
                    sensitivity.append({"missing_percent": rate, "method": method,
                                        "sample_seed": sample_seed, "AP_tolerance": tolerance,
                                        "AP_proxy_hit_rate": hit, "strict_novel_joint_count": count})

    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_mean_sd.csv", aggregate)
    p.write_csv(output / "curve_table.csv", curve)
    p.write_csv(output / "paired_deltas_vs_ours.csv", paired)
    p.write_csv(output / "degradation_from_10_percent.csv", degradation,
                ["method", "metric", "missing_percent", "reference_percent", "change_from_10_percent"])
    p.write_csv(output / "AP_tolerance_sensitivity.csv", sensitivity)

    lines = ["# Ours-UP 最终 AP 训练标签缺失率鲁棒性", "",
             "横轴表示从训练集中原本有 AP 的样本里人为隐藏的比例，不是推理时隐藏目标条件。四档掩码严格嵌套。", "",
             "所有方法使用训练 seed=42；每个单元格为 sampling seeds 51/52/53 的 mean ± SD。SD 不能解释为跨训练稳定性。", "",
             "| 缺失率 | 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in curve:
        labels = [label for _, label, _ in selected]
        values = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_sampling']:.4f}" for label in labels]
        lines.append(f"| {row['missing_percent']}% | {row['display_name']} | " + " | ".join(values) + " |")
    lines += ["", "## 解释边界", "",
              "- 正式实验新训练 7 个模型：10% 下 Hard/Concat/Ours-UP，30% 和 70% 下 Concat/Ours-UP；其余 checkpoint 复用已冻结权重。",
              "- 50% 行直接复用统一主对比的候选池，保证最终模型主表与缺失率曲线口径一致。",
              "- 同一批 24 个 held-out test 目标仅提供目标属性；参考肽序列不输入生成器。",
              "- AP 指标来自冻结 SoftAP 代理，不能替代 MD 或湿实验。",
              "- 是否‘退化更慢’必须看完整曲线和相对差值，不能只比较 10% 与 70% 两个端点。",
              "- 本轮只有一个训练 seed，因此只能作为最终模型的单 seed 鲁棒性证据。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in ("metrics_by_pool.csv", "metrics_mean_sd.csv", "curve_table.csv",
               "paired_deltas_vs_ours.csv", "degradation_from_10_percent.csv",
               "AP_tolerance_sensitivity.csv", "report_zh.md")]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)

