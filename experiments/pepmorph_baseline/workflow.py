"""Frozen-target generation, reuse checks, and a complete three-method comparison."""
from __future__ import annotations
import torch
import math
import statistics
import time
from . import core as c, engine as e
from experiments.fixed_missing_labels import evaluation as ev
from experiments.missing_rate_robustness.workflow import candidate_rows

p, gc = c.p, c.gc


def check_metrics(saved, computed):
    for key, value in computed.items():
        if key not in saved or not math.isclose(float(saved[key]), float(value), rel_tol=0., abs_tol=1e-12):
            raise ValueError(f"Saved candidate metrics differ: {key}")


def check_rows(rows, method, seed, sample_seed, targets, quota):
    gc.require_quotas(rows, [t["target_id"] for t in targets], quota)
    references = {t["target_id"]: t["reference"] for t in targets}
    for row in rows:
        if row["method"] != method or int(row["train_seed"]) != seed or int(row["sample_seed"]) != sample_seed or int(row["missing_percent"]) != 50:
            raise ValueError("Candidate method/seed metadata mismatch")
        if abs(float(row["target_AP"])-float(references[row["target_id"]]["ap_norm"])) > 1e-12:
            raise ValueError("Candidate target AP mismatch")
        if not row["sequence"] or set(row["sequence"])-set(p.AA):
            raise ValueError("Invalid generated sequence")


def generate(root, spec, device):
    e.verify_training(root, spec)
    targets = p.read_json(c.TARGETS)
    train_sequences = {r["peptide"] for r in p.read_csv(c.PARENT/"prepared/train.csv")}
    # No evaluator is loaded until all predeclared training seeds are complete.
    evaluator = ev.load_evaluator(spec, device)
    novelty = {}
    for seed in spec["train_seeds"]:
        checkpoint = root/f"models/pepmorph_{seed}/best.pt"
        ck = e.old.load(checkpoint)
        if ck["spec_sha256"] != p.digest(root/"study.json") or ck["seed"] != seed or ck["model_config"] != spec["model"]:
            raise ValueError("Checkpoint identity/configuration mismatch")
        model = e.CVAESimpleEnc(**spec["model"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        for sample_seed in spec["sample_seeds"]:
            arm = root/f"generation/{c.METHOD}_{seed}_{sample_seed}"
            inputs = [root/"study.json", root/"runtime.json", c.TARGETS,
                      c.PARENT/"prepared/train.csv", checkpoint, p.ROOT/spec["AP_evaluator"]]
            if not p.stage_begin(arm, inputs):
                continue
            rows, raw = [], []
            sample_seconds = score_seconds = 0.
            metadata = dict(missing_percent=50, method=c.METHOD, train_seed=seed, sample_seed=sample_seed)
            for index, target in enumerate(targets):
                e.old.seed_all(sample_seed*1000+index)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                sequences = e.sample(model, target["reference"], spec["samples_per_target"], spec["temperature"], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sample_seconds += time.perf_counter()-tick
                if len(sequences) != spec["samples_per_target"]:
                    raise ValueError("Raw generation quota mismatch; never refill after filtering")
                raw.extend(dict(**metadata, target_id=target["target_id"], sequence=s) for s in sequences)
                # Incremental raw output preserves failed-evaluation candidates for inspection.
                p.write_csv(arm/"raw_candidates.csv", raw)
                tick = time.perf_counter()
                scores = ev.ap_scores(evaluator, sequences, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                score_seconds += time.perf_counter()-tick
                rows.extend(candidate_rows(sequences, scores, target, metadata, spec, train_sequences, novelty))
            check_rows(rows, c.METHOD, seed, sample_seed, targets, spec["samples_per_target"])
            metrics = {**metadata, **gc.arm_metrics(rows)}
            p.write_csv(arm/"candidates.csv", rows)
            p.dump(arm/"metrics.json", metrics)
            p.dump(arm/"timing.json", dict(sampling_seconds=sample_seconds, AP_scoring_seconds=score_seconds,
                model_load_included=False, sampling_includes_CPU_transfer=True,
                comparison="Descriptive only: old methods lack timing under this identical timer"))
            p.stage_finish(arm, [arm/"raw_candidates.csv", arm/"candidates.csv", arm/"metrics.json", arm/"timing.json"])
            print(f"GENERATED train_seed={seed} sample_seed={sample_seed}: {metrics['generated_count']} raw candidates; strict qualified={metrics['strict_novel_sequence_condition_count']}", flush=True)
        del model


def load_arm(arm, method, seed, sample_seed, targets, quota):
    p.verified_stage(arm)
    record = p.read_json(arm/"started.json")
    if record["inputs"].get(str(c.TARGETS)) != p.digest(c.TARGETS):
        raise ValueError("Arm does not bind the common target file")
    rows = p.read_csv(arm/"candidates.csv")
    check_rows(rows, method, seed, sample_seed, targets, quota)
    computed = gc.arm_metrics(rows)
    saved = p.read_json(arm/"metrics.json")
    check_metrics(saved, computed)
    for key, value in dict(method=method, train_seed=seed, sample_seed=sample_seed, missing_percent=50).items():
        if saved[key] != value:
            raise ValueError("Arm metric metadata mismatch")
    return saved


def summarize(root, spec):
    e.verify_training(root, spec)
    targets = p.read_json(c.TARGETS)
    methods = [c.METHOD] if spec["smoke"] else ["hard", "gate_constant", c.METHOD]
    rows, inputs = [], [root/"study.json", c.TARGETS]
    for method in methods:
        for seed in spec["train_seeds"]:
            for sample_seed in spec["sample_seeds"]:
                base = root/"generation" if method == c.METHOD else c.REFERENCE/"rate_50/generation"
                arm = base/f"{method}_{seed}_{sample_seed}"
                rows.append(load_arm(arm, method, seed, sample_seed, targets, spec["samples_per_target"]))
                inputs.extend([arm/"completed.json", arm/"candidates.csv", arm/"metrics.json"])
    per_seed, mean_sd = c.aggregate(rows, methods, spec["train_seeds"], spec["sample_seeds"], 24*spec["samples_per_target"])
    directory = root/"summary"
    if p.stage_begin(directory, inputs):
        p.write_csv(directory/"generation_pools.csv", rows)
        p.write_csv(directory/"generation_per_training_seed.csv", per_seed)
        p.write_csv(directory/"generation_mean_sd.csv", mean_sd)
        # Same-number seeds are alignment labels; do not claim shared architecture RNG.
        differences = []
        if not spec["smoke"]:
            for seed in spec["train_seeds"]:
                ours = next(r for r in per_seed if r["method"] == "gate_constant" and r["train_seed"] == seed)
                baseline = next(r for r in per_seed if r["method"] == c.METHOD and r["train_seed"] == seed)
                differences += [dict(train_seed=seed, metric=k, gate_constant_minus_pepmorph=ours[k]-baseline[k]) for k in gc.METRICS]
        p.write_csv(directory/"differences_by_training_seed.csv", differences,
                    ["train_seed", "metric", "gate_constant_minus_pepmorph"])
        text = ["# PepMorph 接入实验报告", "", "SMOKE 流程检查；不能用于论文。" if spec["smoke"] else "正式 50% AP 缺失协议：每方法 3 个训练 seed，各 3 个采样 seed，每池 600 条。",
                "", "## 共同目标上的生成结果", "",
                "| 方法 | 长度＋五描述符命中率（%） | 严格新颖且条件合格的唯一数 | AP 代理 MAE | 唯一率（%） |",
                "|---|---:|---:|---:|---:|"]
        def formatted(method, metric, percent=False):
            r = next(x for x in mean_sd if x["method"] == method and x["metric"] == metric)
            scale = 100 if percent else 1
            sd = r["SD_between_training_seeds"]
            return f"{r['mean']*scale:.3f}" + (f" ± {sd*scale:.3f}" if sd is not None else "")
        for method in methods:
            text.append(f"| {method} | {formatted(method, 'sequence_condition_hit_rate', True)} | {formatted(method, 'strict_novel_sequence_condition_count')} | {formatted(method, 'AP_proxy_MAE')} | {formatted(method, 'uniqueness', True)} |")
        text += ["", "## 解释边界", "",
                 "- 均值和 SD 的重复单位是训练 seed；每个训练 seed 先平均 3 个采样 seed。",
                 "- 主条件指标只包含长度与五描述符，不包含 AP 或疏水矩。AP 指标来自冻结 SoftAP 代理；不是 MD 或实验验证。",
                 "- PepMorph 适配为共同的八个数值属性，不使用 SA、β-sheet 二元标签或 AP 补全；随机初始化训练 250 epoch。",
                 "- Hard/Gate-constant 复用共同目标下已冻结的结果；它们使用序列预训练、100 epoch 微调和训练拟合补全器。初始化、额外随机序列及训练成本不同，不声称等算力。",
                 "- Pre-existing external PepMorph AR weights were not used; the adapted masked CVAE baseline was trained from scratch on the shared 8-attribute split.",
                 "- 正式排名必须保留全部结果，无论 PepMorph 或 Gate-constant 哪个更好。",
                 "- 本表只新增 PepMorph；Mask-only 和 Concat 共同目标补采样不属于本次运行。",
                 "- CVAE 的重建 NLL 使用参考序列编码的潜变量，不是可与扩散 masked-token CE 混排的序列似然。",
                 "- 随机增强按原始代码配置数量 15000/epoch，限定 3–10 aa，并排除验证/测试精确序列；不用其标签。",
                 "- 同数字训练 seed 的差值只用于展示，不代表两个架构拥有相同随机路径；未自动宣称统计显著性。", ""]
        report = directory/"report_zh.md"
        report.write_text("\n".join(text), encoding="utf-8")
        p.stage_finish(directory, [directory/"generation_pools.csv", directory/"generation_per_training_seed.csv",
                                  directory/"generation_mean_sd.csv", directory/"differences_by_training_seed.csv", report])
    p.dump(root/"completed.json", dict(smoke=spec["smoke"], training_runs=len(spec["train_seeds"]),
        new_candidate_pools=len(spec["train_seeds"])*len(spec["sample_seeds"]),
        source_sha256=p.digest(root/"study.json"), summary={str(directory/"completed.json"): p.digest(directory/"completed.json")}))
    print(f"DONE: {directory/'report_zh.md'}", flush=True)
