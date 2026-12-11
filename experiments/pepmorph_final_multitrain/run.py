"""Regenerate PepMorph on the final targets and build the five-method paper table."""
from __future__ import annotations

import argparse
import math
import statistics
import sys

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def runtime(torch, device):
    return {
        "python": sys.version,
        "executable": sys.executable,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def prepare(root, spec):
    directory = root / "protocol"
    inputs = [root / "study.json", c.TARGETS, c.OURS / "protocol/audit.json"]
    if not p.stage_begin(directory, inputs):
        return
    p.dump(directory / "targets.json", p.read_json(c.TARGETS))
    p.dump(directory / "audit.json", {
        "target_source_sha256": p.digest(c.TARGETS),
        "held_out_target_count": 24,
        "exact_target_train_overlap": 0,
        "same_targets_for_all_methods": True,
        "same_raw_budget_for_all_methods": True,
        "same_sampling_seeds_for_all_methods": True,
        "same_SoftAP_proxy_for_all_methods": True,
        "test_references_not_passed_as sequences": True,
        "training_performed_in_this_study": False,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def load_pepmorph(train_seed, device):
    from experiments.fixed_missing_labels import engine as fixed_engine
    from experiments.pepmorph_baseline import model as pep_model

    pep_spec = p.read_json(c.PEPMORPH / "study.json")
    ck = fixed_engine.load(c.checkpoint(train_seed))
    if ck["spec_sha256"] != p.digest(c.PEPMORPH / "study.json"):
        raise ValueError("PepMorph checkpoint/study hash mismatch")
    if int(ck["seed"]) != int(train_seed) or ck["model_config"] != pep_spec["model"]:
        raise ValueError("PepMorph checkpoint identity/config mismatch")
    model = pep_model.CVAESimpleEnc(**pep_spec["model"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def generate(root, spec, device):
    import torch
    from experiments.fixed_missing_labels import engine as fixed_engine
    from experiments.fixed_missing_labels import evaluation as base_ev
    from experiments.ours_up_multitrain import evaluation as source_ev
    from experiments.pepmorph_baseline import engine as pep_engine

    p.verified_stage(root / "protocol")
    targets = p.read_json(root / "protocol/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}
    with torch.no_grad():
        for train_seed in spec["train_seeds"]:
            train_seed = int(train_seed)
            model = load_pepmorph(train_seed, device)
            for sample_seed in spec["sample_seeds"]:
                sample_seed = int(sample_seed)
                directory = root / f"generation/pepmorph_adapted_{train_seed}_{sample_seed}"
                inputs = [root / "study.json", root / "runtime.json", root / "protocol/targets.json",
                          c.TRAIN, c.checkpoint(train_seed), c.EVALUATOR]
                if not p.stage_begin(directory, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    fixed_engine.seed_all(sample_seed * 1000 + target_index)
                    sequences = pep_engine.sample(
                        model, target["reference"], spec["samples_per_target"],
                        spec["temperature"], device,
                    )
                    if len(sequences) != spec["samples_per_target"]:
                        raise ValueError("PepMorph raw generation quota mismatch")
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    rows += source_ev.candidate_rows(
                        sequences, scores, target, "pepmorph_adapted", train_seed,
                        sample_seed, spec, train_sequences, novelty,
                    )
                source_ev.write_arm(
                    directory, inputs, rows, "pepmorph_adapted", train_seed,
                    sample_seed, targets, spec,
                )
            del model


def read_arm(root, spec, method, train_seed, sample_seed, targets):
    from experiments.ap_uncertainty_pilot import core as pilot_core
    from experiments.ours_up_multitrain import evaluation as source_ev

    directory = c.source_arm(method, train_seed, sample_seed, root)
    p.verified_stage(directory)
    rows = p.read_csv(directory / "candidates.csv")
    source_ev.validate_rows(rows, method, int(train_seed), int(sample_seed), targets,
                            spec["samples_per_target"])
    saved = p.read_json(directory / "metrics.json")
    recalculated = pilot_core.pool_metrics(rows)
    if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12)
           for key, value in recalculated.items()):
        raise ValueError(f"Saved metrics cannot be reproduced: {directory}")
    return saved, rows, [directory / "completed.json", directory / "candidates.csv",
                         directory / "metrics.json"]


def summarize_smoke(root, spec):
    output = root / "summary"
    directory = c.source_arm("pepmorph_adapted", 42, 51, root)
    saved, _rows, inputs = read_arm(root, spec, "pepmorph_adapted", 42, 51,
                                    p.read_json(root / "protocol/targets.json"))
    inputs += [root / "study.json", root / "protocol/targets.json"]
    if not p.stage_begin(output, inputs):
        return
    p.write_csv(output / "smoke_metrics.csv", [saved])
    (output / "report_zh.md").write_text(
        "# 冒烟测试通过\n\nPepMorph 冻结权重加载、最终测试目标采样、统一 SoftAP 评价与候选指标链路均可运行。\n",
        encoding="utf-8",
    )
    p.stage_finish(output, [output / "smoke_metrics.csv", output / "report_zh.md"])


def summarize(root, spec):
    if spec["smoke"]:
        summarize_smoke(root, spec)
        return
    from experiments.uncertainty_gate_factorial import core as factorial

    targets = p.read_json(root / "protocol/targets.json")
    metrics, pools = [], {}
    inputs = [root / "study.json", root / "protocol/targets.json", root / "protocol/audit.json"]
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                saved, rows, arm_inputs = read_arm(
                    root, spec, method, int(train_seed), int(sample_seed), targets)
                metrics.append(saved)
                pools[(method, int(train_seed), int(sample_seed))] = rows
                inputs += arm_inputs

    per_seed, aggregate, fields = c.hierarchical_summary(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return

    lower_is_better = {"AP_proxy_MAE", "five_descriptor_MAE"}
    paired, consistency = [], []
    for baseline in c.METHODS[:-1]:
        contrast = f"ours_up_minus_{baseline}"
        for train_seed in spec["train_seeds"]:
            ours = next(row for row in per_seed if row["method"] == "ours_up"
                        and int(row["train_seed"]) == int(train_seed))
            control = next(row for row in per_seed if row["method"] == baseline
                           and int(row["train_seed"]) == int(train_seed))
            for field in fields:
                delta = float(ours[field]) - float(control[field])
                paired.append({"contrast": contrast, "train_seed": train_seed,
                               "metric": field, "delta": delta,
                               "ours_wins": int(delta < 0 if field in lower_is_better else delta > 0)})
        for field in fields:
            rows = [row for row in paired if row["contrast"] == contrast and row["metric"] == field]
            deltas = [float(row["delta"]) for row in rows]
            consistency.append({"contrast": contrast, "metric": field,
                                "n_training_seeds": len(rows),
                                "ours_wins": sum(int(row["ours_wins"]) for row in rows),
                                "mean_delta": statistics.mean(deltas),
                                "min_seed_delta": min(deltas), "max_seed_delta": max(deltas)})

    sensitivity = []
    for method in c.METHODS:
        for train_seed in spec["train_seeds"]:
            for tolerance in spec["AP_tolerance_sensitivity"]:
                values = [factorial.tolerance_metrics(
                    pools[(method, int(train_seed), int(sample_seed))], tolerance)
                    for sample_seed in spec["sample_seeds"]]
                sensitivity.append({
                    "method": method, "train_seed": train_seed, "AP_tolerance": tolerance,
                    "AP_proxy_hit_rate_mean_over_sampling": statistics.mean(value[0] for value in values),
                    "strict_novel_joint_count_mean_over_sampling": statistics.mean(value[1] for value in values),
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
        row = {"method": method, "display_name": c.DISPLAY[method],
               "n_training_seeds": 3, "n_sampling_seeds_per_training_seed": 3,
               "raw_candidates_per_pool": 600}
        for metric, label, scale in selected:
            item = next(entry for entry in aggregate
                        if entry["method"] == method and entry["metric"] == metric)
            row[label + "_mean"] = float(item["mean"]) * scale
            row[label + "_SD_training"] = float(item["SD_between_training_seeds"]) * scale
        table.append(row)

    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(output / "metrics_mean_sd_training.csv", aggregate)
    p.write_csv(output / "paired_deltas_vs_ours_by_training_seed.csv", paired)
    p.write_csv(output / "direction_consistency.csv", consistency)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", sensitivity)
    p.write_csv(output / "main_table.csv", table)

    lines = [
        "# 最终五方法主对比：三独立训练 seed", "",
        "所有方法使用同一固定 50% AP 缺失协议、24 个 held-out test 目标、每池 600 条、sampling seeds 51/52/53、同一冻结 SoftAP 代理和同一新颖性规则。每个训练 seed 内先平均三个采样 seed，再在三个训练 seed 间计算 mean ± SD。", "",
        "| 方法 | 条件命中率 % | AP MAE | 五描述符 MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        values = [f"{row[label + '_mean']:.4f} ± {row[label + '_SD_training']:.4f}"
                  for _metric, label, _scale in selected]
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += [
        "", "## 方法定义", "",
        "- Hard imputation：把 AP 补全均值作为确定条件。",
        "- Reliability concat：补全均值并把可靠度作为额外输入。",
        "- Mean-gate：AP 后验均值加动态可学习门控，不做不确定性扰动。",
        "- PepMorph (adapted)：按公开 PepMorph masked conditional CVAE 结构适配到共同八维条件；三次随机初始化训练 250 epoch。",
        "- Ours-UP：AP 样本不确定性扰动加动态可学习条件门控。",
        "", "## 公平性与解释边界", "",
        "- 公平项：数据划分、50% AP 缺失名单、目标、候选预算、采样 seed、评价器、描述符、新颖性与统计层级一致。",
        "- PepMorph 不使用 AP 补全；其原生缺失属性掩码直接处理缺失值。它在相同缺失数据上从头训练。",
        "- 这是任务级公平对比。PepMorph 与扩散方法的架构、预训练、训练轮数、随机增强和计算量不同，因此不宣称等参数或等算力。",
        "- AP MAE 和 SN-D+AP 依赖冻结 SoftAP 代理，不能替代独立预测器、MD 或湿实验；独立 AP 预测器应另表对全部方法统一评分。",
        "- 应完整报告条件控制、AP 误差、有效候选数、唯一性、新颖性和多样性，不能只保留 Ours-UP 占优的指标。",
        "- Mean-gate 与 Ours-UP 的配对比较负责隔离不确定性扰动的增量作用；PepMorph 负责外部架构基线。", "",
    ]
    report = output / "report_zh.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv", "metrics_mean_sd_training.csv",
        "paired_deltas_vs_ours_by_training_seed.csv", "direction_consistency.csv",
        "AP_tolerance_sensitivity.csv", "main_table.csv", "report_zh.md")]
    p.stage_finish(output, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "generate", "summarize"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    print("Checking frozen PepMorph checkpoints and final Ours-UP comparison inputs...", flush=True)
    pep, ours, mean, bindings, code_hashes = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec((pep, ours, mean), bindings, code_hashes, smoke)
    if args.mode == "check":
        print("PASS: PepMorph checkpoints exist for TRAIN_SEED=42/123/2026.")
        print("Formal new work: 9 PepMorph candidate pools; no model retraining.")
        print("Final table: Hard / Concat / Mean-gate / PepMorph / Ours-UP.")
        return

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    current_runtime = runtime(torch, device)
    source_runtime = p.read_json(c.OURS / "runtime.json")
    for key in ("python", "executable", "torch", "cuda_runtime", "device", "GPU"):
        if current_runtime[key] != source_runtime[key]:
            raise ValueError(f"Runtime differs from Ours-UP parent: {key}")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_pepmorph_final_multitrain.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; remove only the smoke result and rerun smoke")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])

    with study_lock(root):
        c.bind_study(root, spec)
        if (root / "runtime.json").exists():
            if p.read_json(root / "runtime.json") != current_runtime:
                raise ValueError("Runtime changed during this study")
        else:
            p.dump(root / "runtime.json", current_runtime)
        prepare(root, spec)
        if args.stage in ("all", "generate"):
            generate(root, spec, device)
            if args.stage == "generate":
                print("GENERATION COMPLETE. Run the summarize stage.", flush=True)
                return
        summarize(root, spec)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke,
            "train_seeds": spec["train_seeds"],
            "sample_seeds": spec["sample_seeds"],
            "new_training_runs": 0,
            "new_pepmorph_candidate_pools": spec["new_pepmorph_candidate_pools"],
            "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

