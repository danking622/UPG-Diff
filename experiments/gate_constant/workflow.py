"""Reuse frozen Gate training/sampling code; only cache reliability is changed."""
from __future__ import annotations

from pathlib import Path
import statistics

import torch

from . import core as c
from experiments.fixed_missing_labels import protocol as p, engine as e, evaluation as ev


def constant_cache(data, value):
    """New tensor for confidence only; neither original file nor other tensors are modified."""
    out = dict(data)
    out["ap_confidence"] = data["ap_confidence"].clone()
    out["ap_confidence"][~data["has_ap"]] = value
    return out


def prepare_cache(study, spec):
    directory = study/"cache"
    inputs = [study/"study.json", c.PARENT/"cache/train.pt", c.PARENT/"cache/valid.pt"]
    if not p.stage_begin(directory, inputs):
        return
    train = e.load(c.PARENT/"cache/train.pt")
    missing = ~train["has_ap"]
    if not missing.any():
        raise ValueError("Parent training cache has no imputed AP")
    constant = float(train["ap_confidence"][missing].mean())
    if abs(constant-spec["constant_r"]) > 1e-12:
        raise ValueError("Saved constant does not equal full training-missing-sample mean")
    audit = {"constant_r": constant, "computed_from_full_training_cache": True,
             "training_missing_AP_n": int(missing.sum()), "changes": {}}
    for split in ("train", "valid"):
        original = train if split == "train" else e.load(c.PARENT/"cache/valid.pt")
        modified = constant_cache(original, constant)
        for key in original:
            if key == "ap_confidence":
                continue
            if torch.is_tensor(original[key]):
                if not torch.equal(original[key], modified[key]):
                    raise ValueError(f"Non-reliability tensor changed: {key}")
            elif original[key] != modified[key]:
                raise ValueError(f"Cache metadata changed: {key}")
        if not torch.equal(modified["ap_confidence"][original["has_ap"]], original["ap_confidence"][original["has_ap"]]):
            raise ValueError("Observed AP cache confidence changed")
        # Smoke only: deterministic small slice. The constant still uses full train data.
        if spec["smoke_rows"]:
            n = spec["smoke_rows"]
            modified = {k: v[:n] for k, v in modified.items()}
        audit["changes"][split] = {"rows": len(modified["ids"]),
                                    "imputed_AP_rows": int((~modified["has_ap"]).sum()),
                                    "all_other_fields_equal": True}
        e.save_torch(directory/f"{split}.pt", modified)
    p.dump(directory/"intervention_audit.json", audit)
    p.stage_finish(directory, [directory/"train.pt", directory/"valid.pt", directory/"intervention_audit.json"])
    print(f"Constant reliability = {constant:.12f}; source/value/masks preserved", flush=True)


def compatibility(study, spec, device):
    directory = study/"compatibility"
    baseline_arm = c.PARENT/"generation/gate_42_48"
    inputs = [study/"study.json", baseline_arm/"candidates.csv", baseline_arm/"metrics.json",
              c.PARENT/"models/gate_42/best.pt", c.PARENT/"generation/targets.json"]
    if not p.stage_begin(directory, inputs):
        return
    parent_spec = p.read_json(c.PARENT/"study.json")
    old_rows = p.read_csv(baseline_arm/"candidates.csv")
    recalculated = c.arm_metrics(old_rows)
    old_metrics = p.read_json(baseline_arm/"metrics.json")
    for key, value in recalculated.items():
        if abs(value-float(old_metrics[key])) > 1e-12:
            raise ValueError(f"Generation metric implementation drift: {key}")
    target = p.read_json(c.PARENT/"generation/targets.json")[0]
    model = e.load_generator(c.PARENT, "gate", 42, device)
    e.seed_all(48000)
    sequences = ev.sample(model, "gate", target["reference"], 25, parent_spec, device)
    expected = [r["sequence"] for r in old_rows if r["target_id"] == target["target_id"]]
    if sequences != expected:
        raise ValueError("Frozen Gate first-target sampling replay failed. Inspect environment; do not bypass.")
    p.dump(directory/"report.json", {"single_target_sampling_replay": True, "replayed_candidates": 25,
                                     "target_id": target["target_id"], "all_parent_arm_metrics_recomputed": True,
                                     "training_function": "Unmodified fixed_missing_labels.engine.train_generator",
                                     "sampling_function": "Unmodified fixed_missing_labels.evaluation.sample"})
    p.stage_finish(directory, [directory/"report.json"])
    print("PASS: one frozen 25-candidate target replay and all parent-arm metric definitions", flush=True)


def evaluate_tokens(study, spec, device):
    directory = study/"diagnostics"
    inputs = [study/"study.json", c.PARENT/"prepared/test.csv", c.PARENT/"posterior/best.pt"]
    inputs += [study/f"models/gate_{seed}/best.pt" for seed in spec["train_seeds"]]
    if not p.stage_begin(directory, inputs):
        return
    backbone, posterior = e.load_posterior(c.PARENT, device)
    data = e.read_features(c.PARENT/"prepared/test.csv", spec["smoke_rows"])
    data = e.cache_data(backbone, posterior, data, spec, device)
    overrides = torch.full_like(data["ap_confidence"], spec["constant_r"])
    metrics, outputs = [], []
    for seed in spec["train_seeds"]:
        model = e.load_generator(study, "gate", seed, device)
        for variant, all_imputed in (("observed_when_available", False), ("all_AP_imputed", True)):
            result, rows = e.token_epoch(model, "gate", data, spec, device, spec["test_noise_seed"],
                                         all_imputed=all_imputed, overrides=overrides, return_rows=True)
            metrics.append({"method": "gate_constant", "train_seed": seed, "variant": variant, **result})
            file = directory/f"tokens_{seed}_{variant}.csv"
            p.write_csv(file, rows)
            outputs.append(file)
            print(f"Gate-constant tokens seed={seed}, {variant}: {result}", flush=True)
    p.write_csv(directory/"token_metrics.csv", metrics)
    p.stage_finish(directory, [directory/"token_metrics.csv", *outputs])


def generate(study, spec, device):
    directory = study/"generation"
    inputs = [study/"study.json", c.PARENT/"generation/targets.json", c.PARENT/"prepared/train.csv", p.ROOT/spec["AP_evaluator"]]
    inputs += [study/f"models/gate_{s}/best.pt" for s in spec["train_seeds"]]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.PARENT/"generation/targets.json")
    if len(targets) != 24 or len({t["target_id"] for t in targets}) != 24:
        raise ValueError("Unexpected parent target bank")
    train_sequences = {r["peptide"] for r in p.read_csv(c.PARENT/"prepared/train.csv")}
    evaluator = ev.load_evaluator(spec, device)
    novelty = {}
    metrics, outputs = [], []
    desc_names = ("aromatic_ratio", "hydrophobic_ratio", "net_charge_norm", "beta_propensity_norm", "beta_amphiphilicity_norm")
    for seed in spec["train_seeds"]:
        model = e.load_generator(study, "gate", seed, device)
        for sample_seed in spec["sample_seeds"]:
            arm = directory/f"gate_constant_{seed}_{sample_seed}"
            if p.stage_begin(arm, [study/"study.json", c.PARENT/"generation/targets.json", c.PARENT/"prepared/train.csv",
                                   study/f"models/gate_{seed}/best.pt", p.ROOT/spec["AP_evaluator"]]):
                rows = []
                for index, target in enumerate(targets):
                    ref = target["reference"]
                    e.seed_all(sample_seed*1000+index)
                    # User-specified observed generation targets retain reliability=1,
                    # exactly as in the original experiment; no imputation occurs here.
                    sequences = ev.sample(model, "gate", ref, spec["samples_per_target"], spec, device)
                    scores = ev.ap_scores(evaluator, sequences, device)
                    tv = [float(ref["aromatic_ratio"]), float(ref["hydrophobic_ratio"]), float(ref["net_charge_recomputed_norm"]),
                          min(1., max(0., (float(ref["beta_propensity"])-.37)/1.33)),
                          min(1., max(0., float(ref["beta_amphiphilicity"])/9.))]
                    for sequence, score in zip(sequences, scores):
                        descriptor = ev.compute_descriptors(sequence)
                        errors = [abs(getattr(descriptor, name)-value) for name, value in zip(desc_names, tv)]
                        ap_error = abs(score-float(ref["ap_norm"]))
                        if sequence not in novelty:
                            novelty[sequence] = ev.strict_novel(sequence, train_sequences)
                        row = {"method": "gate_constant", "train_seed": seed, "sample_seed": sample_seed,
                               "target_id": target["target_id"], "sequence": sequence, "length": len(sequence),
                               "target_AP": float(ref["ap_norm"]), "predicted_AP": score,
                               "AP_proxy_absolute_error": ap_error, "five_descriptor_MAE": statistics.mean(errors),
                               "sequence_condition_hit": int(len(sequence) == int(ref["length"]) and all(x <= spec["target_tolerance"]+1e-12 for x in errors)),
                               "AP_proxy_hit": int(ap_error <= spec["target_tolerance"]+1e-12),
                               "train_exact": int(sequence in train_sequences), "strict_novel": int(novelty[sequence])}
                        row.update({name+"_error": value for name, value in zip(desc_names, errors)})
                        rows.append(row)
                c.require_quotas(rows, [t["target_id"] for t in targets], spec["samples_per_target"])
                item = {"method": "gate_constant", "train_seed": seed, "sample_seed": sample_seed, **c.arm_metrics(rows)}
                p.write_csv(arm/"candidates.csv", rows)
                p.dump(arm/"metrics.json", item)
                p.stage_finish(arm, [arm/"candidates.csv", arm/"metrics.json"])
            metrics.append(p.read_json(arm/"metrics.json"))
            outputs += [arm/"candidates.csv", arm/"metrics.json", arm/"completed.json"]
            print(f"Gate-constant generation: {metrics[-1]}", flush=True)
    c.require_grid(metrics, ["gate_constant"], spec["train_seeds"], spec["sample_seeds"], 24*spec["samples_per_target"])
    p.write_csv(directory/"metrics.csv", metrics)
    p.stage_finish(directory, [directory/"metrics.csv", *outputs])


def summarize(study, spec):
    for stage in ("generation", "diagnostics"):
        p.verified_stage(study/stage)
    directory = study/"summary"
    inputs = [study/"study.json", study/"generation/metrics.csv", study/"diagnostics/token_metrics.csv",
              c.PARENT/"generation/metrics.csv", c.PARENT/"diagnostics/token_metrics.csv"]
    if not p.stage_begin(directory, inputs):
        return
    if spec["smoke"]:
        file = directory/"report_zh.md"
        file.write_text("# 短流程完成\n\n仅用于验证代码衔接；128 条样本、1 个 epoch、每目标 2 条候选不能与正式 Gate 数值比较。\n下一步运行 full。\n", encoding="utf-8")
        p.stage_finish(directory, [file])
        return
    rows = p.read_csv(c.PARENT/"generation/metrics.csv") + p.read_csv(study/"generation/metrics.csv")
    c.require_grid(rows, ["hard", "concat", "gate", "gate_constant"], spec["train_seeds"], spec["sample_seeds"], 600)
    per_seed, aggregate, deltas, paired = c.paired_summary(rows, spec["train_seeds"])
    files = []
    for name, content in (("generation_per_training_seed.csv", per_seed), ("generation_mean_sd.csv", aggregate),
                          ("paired_deltas_per_training_seed.csv", deltas), ("paired_deltas_summary.csv", paired)):
        p.write_csv(directory/name, content)
        files.append(directory/name)
    old = p.read_csv(c.PARENT/"diagnostics/token_metrics.csv")
    new = p.read_csv(study/"diagnostics/token_metrics.csv")
    token_deltas = []
    for seed in spec["train_seeds"]:
        for variant in ("observed_when_available", "all_AP_imputed"):
            a = [r for r in old if r["method"] == "gate" and int(r["train_seed"]) == seed and r["variant"] == variant]
            b = [r for r in new if r["method"] == "gate_constant" and int(r["train_seed"]) == seed and r["variant"] == variant]
            if len(a) != 1 or len(b) != 1 or int(a[0]["masked_tokens"]) != int(b[0]["masked_tokens"]):
                raise ValueError("Token evaluation grid/count mismatch")
            for metric in ("masked_token_ce", "masked_AA_accuracy"):
                token_deltas.append({"train_seed": seed, "variant": variant, "metric": metric,
                                     "gate": float(a[0][metric]), "gate_constant": float(b[0][metric]),
                                     "gate_minus_gate_constant": float(a[0][metric])-float(b[0][metric])})
    p.write_csv(directory/"paired_token_deltas.csv", token_deltas)
    files.append(directory/"paired_token_deltas.csv")
    lines = ["# Gate 与重训 Gate-constant 对照", "",
             f"补全 AP 的固定可靠度为 {spec['constant_r']:.12f}，取自父实验完整训练缓存中的缺失 AP 样本。",
             "Gate-constant 从相同无条件预训练权重开始独立微调，不从已训练 Gate 继续训练。仅替换补全 AP 可靠度，架构、来源编码、均值与噪声协议相同。",
             "每个模型先平均三个采样 seed，再汇总三个训练 seed。Hard/Concat/Gate 复用已完成且核验过的正式结果。", "",
             "| 方法 | 指标 | Mean | 训练 seed 间 SD |", "|---|---|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {r['method']} | {r['metric']} | {r['mean']:.6f} | {r['SD_between_training_seeds']:.6f} |")
    lines += ["", "## 主要配对差值：Gate − Gate-constant", "",
              "误差/CE 的差值小于 0 表示 Gate 更好；命中率/合格数/准确率大于 0 表示 Gate 更好。", "",
              "| 指标 | 平均差 | 最小 seed 差 | 最大 seed 差 |", "|---|---:|---:|---:|"]
    for r in paired:
        lines.append(f"| {r['metric']} | {r['mean_delta']:.6f} | {r['min_seed_delta']:.6f} | {r['max_seed_delta']:.6f} |")
    lines += ["", "## 解释", "",
              "- 如果原 Gate 在下游指标上稳定优于这个重训对照，才进一步支持样本对应可靠度的增量价值。",
              "- 如果差异很小或 Gate-constant 更好，应如实报告；不要把门控架构的优势全部归因于逐样本不确定性。三次重复接近也不是形式上的等效性证明。",
              "- 测试 AP 全补全的重建诊断使用完整参考序列进行属性补全，不是盲生成未知目标实验。",
              "- 生成时用户给定的观测目标可靠度仍为 1；常数仅用于标为补全的 AP，不将所有条件统一降低权重。",
              "- AP_proxy 是冻结预测器评价；结构疏水矩不在联合评价中。保留父实验数据独立性和归一化边界。",
              "- 本轮只有固定 50% 原有 AP 标签缺失，不是多个训练缺失率的鲁棒性曲线。",
              "- 不进行新 guidance、Repair、阈值筛选或依据测试指标选 checkpoint。"]
    file = directory/"report_zh.md"
    file.write_text("\n".join(lines)+"\n", encoding="utf-8")
    p.stage_finish(directory, [*files, file])
