"""Generate the missing baseline pools and publish one unified test table."""
from __future__ import annotations

import math
import statistics

import torch

from experiments.fixed_missing_labels import engine as fixed_engine
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.ap_uncertainty_pilot import evaluation as pilot_ev
from experiments.ap_uncertainty_pilot import training as pilot_train
from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.uncertainty_gate_factorial import core as factorial
from experiments.pepmorph_baseline import engine as pep_engine
from experiments.pepmorph_baseline import model as pep_model
from . import core as c


def load_model(method, device):
    if method == "mask_only":
        return fixed_engine.load_generator(c.MASK, "mask_only", c.SEED, device)
    if method in ("hard", "concat"):
        return fixed_engine.load_generator(c.FIXED, method, c.SEED, device)
    if method == "pepmorph_adapted":
        spec = p.read_json(c.PEPMORPH / "study.json")
        ck = fixed_engine.load(c.checkpoint(method))
        if ck["spec_sha256"] != p.digest(c.PEPMORPH / "study.json") or ck["seed"] != c.SEED or ck["model_config"] != spec["model"]:
            raise ValueError("PepMorph checkpoint identity/config mismatch")
        model = pep_model.CVAESimpleEnc(**spec["model"]).to(device)
        model.load_state_dict(ck["model"])
        return model.eval()
    if method == "ours_up":
        spec = p.read_json(c.PILOT / "study.json")
        return pilot_train.load_model(c.PILOT, spec, "posterior", device)
    raise KeyError(method)


def prepare(root, spec):
    directory = root / "prepared"
    inputs = [root / "study.json", c.TARGETS, c.TEST / "prepared/audit.json", c.TRAIN]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(c.TARGETS)
    # Copying the frozen JSON makes every result directory self-contained.
    p.dump(directory / "targets.json", targets)
    p.dump(directory / "audit.json", {
        "source_test_protocol": str(c.TEST),
        "target_file_sha256": p.digest(c.TARGETS),
        "target_count": len(targets),
        "target_sequences_passed_to_generator": False,
        "same_targets_for_every_method": True,
        "model_selection_on_this_comparison": False,
        "training_performed": False,
    })
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def _validate_rows(rows, method, sample_seed, targets, quota):
    factorial.quotas(rows, targets, quota)
    target_map = {x["target_id"]: x["reference"] for x in targets}
    for row in rows:
        if row["method"] != method or int(row["train_seed"]) != c.SEED or int(row["sample_seed"]) != sample_seed:
            raise ValueError("Candidate identity mismatch")
        ref = target_map[row["target_id"]]
        if len(row["sequence"]) != int(float(ref["length"])) or set(row["sequence"]) - set(p.AA):
            raise ValueError("Invalid candidate or wrong target length")
        if not math.isclose(float(row["target_AP"]), float(ref["ap_norm"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError("Candidate target AP mismatch")


def _write_arm(directory, inputs, rows, method, sample_seed, targets, spec):
    _validate_rows(rows, method, sample_seed, targets, spec["samples_per_target"])
    metrics = {"method": method, "train_seed": c.SEED, "sample_seed": sample_seed,
               **pilot_core.pool_metrics(rows)}
    p.write_csv(directory / "candidates.csv", rows)
    p.dump(directory / "metrics.json", metrics)
    p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
    print(f"MAIN TEST {method} sample={sample_seed}: {len(rows)} candidates", flush=True)


def _import_frozen_ours(root, spec, targets):
    """Reuse the exact Ours-UP formal test pools instead of resampling them."""
    for sample_seed in spec["sample_seeds"]:
        source = c.TEST / f"generation/posterior_42_{sample_seed}"
        p.verified_stage(source)
        directory = root / f"generation/ours_up_42_{sample_seed}"
        inputs = [root / "study.json", root / "prepared/targets.json",
                  source / "completed.json", source / "candidates.csv", source / "metrics.json"]
        if not p.stage_begin(directory, inputs):
            continue
        rows = p.read_csv(source / "candidates.csv")
        if len(rows) != spec["target_count"] * spec["samples_per_target"]:
            raise ValueError("Frozen Ours-UP pool budget mismatch")
        for row in rows:
            if row["method"] != "posterior":
                raise ValueError("Frozen Ours-UP source is not the posterior arm")
            row["method"] = "ours_up"
        _write_arm(directory, inputs, rows, "ours_up", sample_seed, targets, spec)


@torch.no_grad()
def generate(root, spec, device):
    p.verified_stage(root / "prepared")
    targets = p.read_json(root / "prepared/targets.json")
    train_sequences = {row["peptide"] for row in p.read_csv(c.TRAIN)}
    evaluator = base_ev.load_evaluator({"AP_evaluator": str(c.EVALUATOR.relative_to(p.ROOT))}, device)
    novelty = {}

    methods_to_sample = c.METHODS if spec["smoke"] else c.METHODS[:-1]
    for method in methods_to_sample:
        model = load_model(method, device)
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            inputs = [root / "study.json", root / "runtime.json", root / "prepared/targets.json",
                      c.TRAIN, c.checkpoint(method), c.EVALUATOR]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for index, target in enumerate(targets):
                fixed_engine.seed_all(sample_seed * 1000 + index)
                if method == "pepmorph_adapted":
                    sequences = pep_engine.sample(model, target["reference"], spec["samples_per_target"], spec["temperature"], device)
                elif method == "ours_up":
                    sequences = base_ev.sample(model, "gate", target["reference"], spec["samples_per_target"], spec, device)
                else:
                    sequences = base_ev.sample(model, method, target["reference"], spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += pilot_ev.candidate_rows(sequences, scores, target, method, sample_seed, spec, train_sequences, novelty)
            _write_arm(directory, inputs, rows, method, sample_seed, targets, spec)
        del model
    if not spec["smoke"]:
        _import_frozen_ours(root, spec, targets)


def summarize(root, spec):
    targets = p.read_json(root / "prepared/targets.json")
    metrics, candidates = [], {}
    inputs = [root / "study.json", root / "prepared/targets.json", root / "prepared/audit.json"]
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            p.verified_stage(directory)
            rows = p.read_csv(directory / "candidates.csv")
            _validate_rows(rows, method, sample_seed, targets, spec["samples_per_target"])
            saved = p.read_json(directory / "metrics.json")
            recalculated = pilot_core.pool_metrics(rows)
            if any(not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12) for key, value in recalculated.items()):
                raise ValueError("Saved metrics cannot be reproduced from candidates")
            metrics.append(saved)
            candidates[(method, sample_seed)] = rows
            inputs += [directory / "completed.json", directory / "candidates.csv", directory / "metrics.json"]
    c.validate_grid(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return

    aggregate, fields = c.aggregate(metrics, spec)
    paired = []
    for baseline in c.METHODS[:-1]:
        for sample_seed in spec["sample_seeds"]:
            ours = next(r for r in metrics if r["method"] == "ours_up" and int(r["sample_seed"]) == sample_seed)
            control = next(r for r in metrics if r["method"] == baseline and int(r["sample_seed"]) == sample_seed)
            for field in fields:
                paired.append({"contrast": f"ours_up_minus_{baseline}", "sample_seed": sample_seed,
                               "metric": field, "delta": float(ours[field]) - float(control[field])})

    sensitivity = []
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            rows = candidates[(method, sample_seed)]
            for tolerance in spec["AP_tolerance_sensitivity"]:
                ap_hit, count = factorial.tolerance_metrics(rows, tolerance)
                sensitivity.append({"method": method, "train_seed": c.SEED, "sample_seed": sample_seed,
                                    "AP_tolerance": tolerance, "AP_proxy_hit_rate": ap_hit,
                                    "strict_novel_joint_count": count})

    selected = (
        ("sequence_condition_hit_rate", "condition_hit_percent", 100),
        ("AP_proxy_MAE", "AP_proxy_MAE", 1),
        ("strict_novel_joint_condition_AP_count", "strict_novel_joint_count_per_600", 1),
        ("uniqueness", "uniqueness_percent", 100),
        ("unique_strict_novel_fraction", "strict_novelty_percent", 100),
        ("within_target_pairwise_ned_mean", "within_target_pairwise_NED", 1),
    )
    table = []
    for method in c.METHODS:
        row = {"method": method, "display_name": c.DISPLAY[method], "n_training_seeds": 1,
               "n_sampling_seeds": len(spec["sample_seeds"]), "raw_candidates_per_pool": 24 * spec["samples_per_target"]}
        for metric, label, scale in selected:
            item = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            row[label + "_mean"] = float(item["mean"]) * scale
            row[label + "_SD_sampling"] = float(item["SD_between_sampling_seeds"]) * scale
        table.append(row)

    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_mean_sd.csv", aggregate)
    p.write_csv(output / "paired_deltas_vs_ours.csv", paired)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", sensitivity)
    p.write_csv(output / "main_table.csv", table)

    lines = [
        "# Ours-UP 与基线的统一独立测试对比", "",
        "五个方法使用同一批 24 个 held-out test 目标、同一原始预算、sampling seeds 51/52/53、同一冻结 AP 代理与同一新颖性规则。无 CFG、无 Repair、无拒绝后补采样。", "",
        "| 方法 | 条件命中率 % | AP MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        values = []
        for _, label, _ in selected:
            values.append(f"{row[label + '_mean']:.4f} ± {row[label + '_SD_sampling']:.4f}")
        lines.append("| " + row["display_name"] + " | " + " | ".join(values) + " |")
    lines += [
        "", "## 方法定义", "",
        "- Mask-only：缺失 AP 保持不可见，不调用 AP 补全器。",
        "- Hard imputation：用 AP 补全均值作为确定条件。",
        "- Reliability concat：补全均值并把可靠度作为额外条件输入。",
        "- PepMorph (adapted)：按 PepMorph masked conditional CVAE 适配到相同八维条件与数据划分。",
        "- Ours-UP：缺失 AP 训练时使用样本相关不确定性扰动，并采用动态可学习条件门控。",
        "", "## 解释边界", "",
        "- 只有训练 seed=42。表中的 ± 是三个 sampling seed 的 SD，不能表述为跨训练初始化稳定性。",
        "- Ours-UP 正式候选直接复用先前已冻结的独立测试池；其余四个方法在本流程中按同一测试协议采样。",
        "- AP MAE 和联合合格数依赖冻结 SoftAP 代理，不能替代 MD 或湿实验。条件命中只含长度和五项序列描述符。",
        "- PepMorph 的架构、初始化、训练轮数和数据增强与扩散方法不同；这是任务级外部基线，不代表严格等算力。",
        "- 应同时报告条件控制、AP 连续误差、有效候选数、唯一性、新颖性和多样性；不要只保留 Ours-UP 占优的列。",
        "- 该实验用于比较最终冻结候选 B 与基线，不会自动证明样本不确定性机制；机制归因仍由 A-F 消融承担。", "",
    ]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in ("metrics_by_pool.csv", "metrics_mean_sd.csv",
               "paired_deltas_vs_ours.csv", "AP_tolerance_sensitivity.csv", "main_table.csv", "report_zh.md")]
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, outputs)

