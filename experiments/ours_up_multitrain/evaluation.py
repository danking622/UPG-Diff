"""Held-out generation and training-seed-level aggregation."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.uncertainty_gate_factorial import core as factorial
from . import core as c
from . import training


DESCRIPTORS = (
    "aromatic_ratio", "hydrophobic_ratio", "net_charge_norm",
    "beta_propensity_norm", "beta_amphiphilicity_norm",
)


def prepare_protocol(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.TARGETS, c.TEST / "prepared/audit.json", c.TRAIN]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.TARGETS)
    p.dump(directory / "targets.json", targets)
    p.dump(directory / "audit.json", {
        **spec["protocol_audit"],
        "target_source_sha256": p.digest(c.TARGETS),
        "target_reference_sequences_passed_to_generator": False,
        "same_target_values_for_every_pipeline_and_method": True,
        "models_selected_only_on_validation": True,
        "training_seed_is_the_statistical_repetition_unit": True,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def candidate_rows(sequences, scores, target, method, train_seed, sample_seed, spec,
                   train_sequences, novelty):
    if len(sequences) != len(scores):
        raise ValueError("Sequence/score count mismatch")
    ref = target["reference"]
    target_values = [
        float(ref["aromatic_ratio"]),
        float(ref["hydrophobic_ratio"]),
        float(ref["net_charge_recomputed_norm"]),
        min(1.0, max(0.0, (float(ref["beta_propensity"]) - 0.37) / 1.33)),
        min(1.0, max(0.0, float(ref["beta_amphiphilicity"]) / 9.0)),
    ]
    rows = []
    for sequence, score in zip(sequences, scores):
        if not sequence or set(sequence) - set(p.AA):
            raise ValueError("Invalid peptide from sampler")
        descriptor = base_ev.compute_descriptors(sequence)
        errors = [abs(getattr(descriptor, name) - value)
                  for name, value in zip(DESCRIPTORS, target_values)]
        ap_error = abs(float(score) - float(ref["ap_norm"]))
        if sequence not in novelty:
            novelty[sequence] = base_ev.strict_novel(sequence, train_sequences)
        row = {
            "method": method,
            "train_seed": train_seed,
            "sample_seed": sample_seed,
            "target_id": target["target_id"],
            "sequence": sequence,
            "target_AP": float(ref["ap_norm"]),
            "predicted_AP": float(score),
            "AP_proxy_absolute_error": ap_error,
            "five_descriptor_MAE": statistics.mean(errors),
            "sequence_condition_hit": int(
                len(sequence) == int(float(ref["length"]))
                and all(error <= spec["target_tolerance"] + 1e-12 for error in errors)
            ),
            "AP_proxy_hit": int(ap_error <= spec["target_tolerance"] + 1e-12),
            "train_exact": int(sequence in train_sequences),
            "strict_novel": int(novelty[sequence]),
        }
        row.update({name + "_error": error for name, error in zip(DESCRIPTORS, errors)})
        rows.append(row)
    return rows


def validate_rows(rows, method, train_seed, sample_seed, targets, quota):
    factorial.quotas(rows, targets, quota)
    references = {item["target_id"]: item["reference"] for item in targets}
    for row in rows:
        if (row["method"] != method or int(row["train_seed"]) != train_seed
                or int(row["sample_seed"]) != sample_seed):
            raise ValueError("Candidate pool identity mismatch")
        ref = references[row["target_id"]]
        if len(row["sequence"]) != int(float(ref["length"])):
            raise ValueError("Candidate length differs from target")
        if not math.isclose(float(row["target_AP"]), float(ref["ap_norm"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError("Candidate AP target differs from frozen target")


def write_arm(directory, inputs, rows, method, train_seed, sample_seed, targets, spec):
    validate_rows(rows, method, train_seed, sample_seed, targets, spec["samples_per_target"])
    metrics = {
        "method": method,
        "train_seed": train_seed,
        "sample_seed": sample_seed,
        **pilot_core.pool_metrics(rows),
    }
    p.write_csv(directory / "candidates.csv", rows)
    p.dump(directory / "metrics.json", metrics)
    p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
    print(
        f"EVALUATED method={method} TRAIN_SEED={train_seed} SAMPLE_SEED={sample_seed} "
        f"candidates={len(rows)}",
        flush=True,
    )


def import_frozen_seed42(root, spec, targets):
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            source = c.MAIN / f"generation/{method}_42_{sample_seed}"
            p.verified_stage(source)
            directory = root / f"generation/{method}_42_{sample_seed}"
            inputs = [
                root / "study.json", root / "protocol/targets.json",
                source / "completed.json", source / "candidates.csv", source / "metrics.json",
            ]
            if not p.stage_begin(directory, inputs):
                continue
            rows = p.read_csv(source / "candidates.csv")
            write_arm(directory, inputs, rows, method, 42, sample_seed, targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    if spec["reuse_frozen_seed42"]:
        import_frozen_seed42(root, spec, targets)

    for train_seed in spec["train_seeds"]:
        if c.reused_seed42(spec, train_seed):
            continue
        for method in c.METHODS:
            model = training.load_model(root, spec, method, train_seed, device)
            architecture = "gate" if method == "ours_up" else method
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                inputs = [
                    root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                    c.TRAIN, c.checkpoint(root, spec, method, train_seed), c.EVALUATOR,
                ]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    e.seed_all(sample_seed * 1000 + target_index)
                    sequences = base_ev.sample(
                        model, architecture, target["reference"], spec["samples_per_target"], spec, device
                    )
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    rows += candidate_rows(
                        sequences, scores, target, method, train_seed, sample_seed,
                        spec, train_sequences, novelty,
                    )
                write_arm(
                    directory, inputs, rows, method, train_seed, sample_seed, targets, spec
                )
            del model


def summarize(root, spec):
    targets = p.read_json(root / "protocol/targets.json")
    metrics, candidate_pools = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json", root / "protocol/audit.json"]
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                directory = root / f"generation/{method}_{train_seed}_{sample_seed}"
                p.verified_stage(directory)
                rows = p.read_csv(directory / "candidates.csv")
                validate_rows(rows, method, train_seed, sample_seed, targets, spec["samples_per_target"])
                saved = p.read_json(directory / "metrics.json")
                recalculated = pilot_core.pool_metrics(rows)
                if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12)
                       for key, value in recalculated.items()):
                    raise ValueError("Saved candidate metrics cannot be reproduced")
                metrics.append(saved)
                candidate_pools[(method, train_seed, sample_seed)] = rows
                inputs += [directory / "completed.json", directory / "candidates.csv", directory / "metrics.json"]

    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return

    lower_is_better = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired = []
    for baseline in ("hard", "concat"):
        for train_seed in spec["train_seeds"]:
            ours = next(r for r in per_seed if r["method"] == "ours_up" and r["train_seed"] == train_seed)
            control = next(r for r in per_seed if r["method"] == baseline and r["train_seed"] == train_seed)
            for field in fields:
                delta = float(ours[field]) - float(control[field])
                paired.append({
                    "contrast": f"ours_up_minus_{baseline}",
                    "train_seed": train_seed,
                    "metric": field,
                    "delta": delta,
                    "ours_wins": int(delta < 0 if field in lower_is_better else delta > 0),
                })
    consistency = []
    for baseline in ("hard", "concat"):
        contrast = f"ours_up_minus_{baseline}"
        for field in fields:
            rows = [r for r in paired if r["contrast"] == contrast and r["metric"] == field]
            deltas = [float(r["delta"]) for r in rows]
            consistency.append({
                "contrast": contrast,
                "metric": field,
                "n_training_seeds": len(rows),
                "ours_wins": sum(int(r["ours_wins"]) for r in rows),
                "mean_delta": statistics.mean(deltas),
                "min_seed_delta": min(deltas),
                "max_seed_delta": max(deltas),
            })

    tolerance_rows = []
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for tolerance in spec["AP_tolerance_sensitivity"]:
                pool_values = []
                for sample_seed in spec["sample_seeds"]:
                    rows = candidate_pools[(method, train_seed, sample_seed)]
                    hit, count = factorial.tolerance_metrics(rows, tolerance)
                    pool_values.append((hit, count))
                tolerance_rows.append({
                    "method": method,
                    "train_seed": train_seed,
                    "AP_tolerance": tolerance,
                    "AP_proxy_hit_rate_mean_over_sampling": statistics.mean(x[0] for x in pool_values),
                    "strict_novel_joint_count_mean_over_sampling": statistics.mean(x[1] for x in pool_values),
                })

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
    for method in c.METHODS:
        row = {
            "method": method,
            "display_name": c.DISPLAY[method],
            "n_training_seeds": len(spec["train_seeds"]),
            "n_sampling_seeds_per_training_seed": len(spec["sample_seeds"]),
            "raw_candidates_per_pool": spec["target_count"] * spec["samples_per_target"],
        }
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

    lines = [
        "# Ours-UP 独立完整流水线多训练种子结果", "",
        "三次重复分别独立训练 AP 概率补全器和生成器；固定同一数据划分、50% AP 缺失名单、24 个 held-out test 目标、原始生成预算与冻结 AP 代理。", "",
        "每个训练 seed 先平均其三个 sampling seed，再在三个训练 seed 之间计算 mean ± SD。训练 seed 是统计重复单位。", "",
        "| 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        values = []
        for _metric, label, _scale in selected:
            values.append(f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}")
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += ["", "## Ours-UP 方向一致性", "",
              "`ours_wins` 表示三个独立训练流水线中 Ours-UP 优于对应基线的次数。", "",
              "| 对比 | 指标 | Ours胜出次数 | 平均差值 | 最小seed差值 | 最大seed差值 |",
              "|---|---|---:|---:|---:|---:|"]
    preferred = {"sequence_condition_hit_rate", "AP_proxy_MAE", "five_descriptor_MAE",
                 "strict_novel_joint_condition_AP_count", "uniqueness",
                 "unique_strict_novel_fraction", "within_target_pairwise_ned_mean"}
    for row in consistency:
        if row["metric"] in preferred:
            lines.append(
                f"| {row['contrast']} | {row['metric']} | {row['ours_wins']}/{row['n_training_seeds']} | "
                f"{row['mean_delta']:.6f} | {row['min_seed_delta']:.6f} | {row['max_seed_delta']:.6f} |"
            )
    lines += [
        "", "## 解释边界", "",
        "- n=3 指独立完整训练流水线；每条流水线包含一个独立补全器和一个对应的独立生成器初始化。",
        "- seed=42 直接复用已冻结主对比候选池；seed=123/2026 使用相同协议新训练并生成。",
        "- sampling seed 仅用于降低单个模型的生成随机波动，没有被当成额外训练重复。",
        "- AP MAE 与联合合格数依赖冻结 SoftAP 代理，不能替代 MD 或湿实验。",
        "- 条件命中只包含长度和五项可计算描述符；不包含结构疏水矩，AP 单独评价。",
        "- n=3 很小，重点解释均值、SD和逐训练seed方向，不依赖显著性检验。",
        "- 无 CFG、无 Repair、无拒绝后补采样。", "",
    ]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv", "metrics_mean_sd_training.csv",
        "paired_deltas_by_training_seed.csv", "direction_consistency.csv",
        "AP_tolerance_sensitivity.csv", "main_table.csv", "report_zh.md",
    )]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)
