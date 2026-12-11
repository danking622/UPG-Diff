"""New rate-specific imputers; frozen trainers/sampler; shared-target evaluation."""
from __future__ import annotations

import statistics
from pathlib import Path

import torch

from experiments.fixed_missing_labels import protocol as p, engine as e, evaluation as ev
from experiments.gate_constant import core as gc
from experiments.gate_constant.workflow import constant_cache
from . import core as c

DESC_NAMES = ("aromatic_ratio", "hydrophobic_ratio", "net_charge_norm",
              "beta_propensity_norm", "beta_amphiphilicity_norm")


def prepare_protocol(suite, spec, targets, audit):
    directory = suite/"protocol"
    inputs = [suite/"study.json", *[p.ROOT/f"data/processed/{s}.csv" for s in ("train", "valid", "test")]]
    if p.stage_begin(directory, inputs):
        p.dump(directory/"targets.json", targets)
        p.dump(directory/"audit.json", audit)
        p.stage_finish(directory, [directory/"targets.json", directory/"audit.json"])
    if p.read_json(directory/"targets.json") != targets or p.read_json(directory/"audit.json") != audit:
        raise ValueError("Frozen target protocol differs from current deterministic selection")
    for rate in c.RATES:
        rate_spec = dict(spec, missing_rate=rate/100, missing_percent=rate,
                         suite_file=str(suite/"study.json"), suite_sha256=p.digest(suite/"study.json"),
                         target_sha256=p.digest(directory/"targets.json"),
                         reuse_frozen_models=(rate == 50))
        c.bind_spec(suite/f"rate_{rate}", rate_spec)


def check_constant_copy(original, modified, value):
    if set(original) != set(modified):
        raise ValueError("Cache keys changed")
    for key in original:
        if key == "ap_confidence":
            continue
        if torch.is_tensor(original[key]):
            equal = torch.equal(original[key], modified[key])
        else:
            equal = original[key] == modified[key]
        if not equal:
            raise ValueError(f"Non-reliability cache content changed: {key}")
    observed = original["has_ap"]
    if not torch.equal(original["ap_confidence"][observed], modified["ap_confidence"][observed]):
        raise ValueError("Observed AP confidence changed")
    expected = torch.full_like(modified["ap_confidence"][~observed], value)
    if not torch.equal(modified["ap_confidence"][~observed], expected):
        raise ValueError("Missing AP confidence is not constant")


def prepare_constant(base, spec):
    p.verified_stage(base/"cache")
    train = e.load(base/"cache/train.pt")
    missing = ~train["has_ap"]
    if not missing.any():
        raise ValueError("No missing AP training rows")
    value = float(train["ap_confidence"][missing].mean())
    if not 0 < value <= 1:
        raise ValueError("Invalid training-only mean reliability")
    branch = base/"constant"
    branch_spec = dict(spec, methods=["gate_constant"], constant_r=value,
                       base_study=str(base), base_sha256=p.digest(base/"study.json"))
    c.bind_spec(branch, branch_spec)
    directory = branch/"cache"
    inputs = [branch/"study.json", base/"cache/train.pt", base/"cache/valid.pt"]
    if not p.stage_begin(directory, inputs):
        return
    audit = {"constant_r": value, "computed_from_training_missing_rows_only": True,
             "training_missing_rows": int(missing.sum()), "smoke_reduced_cache": spec["smoke"],
             "other_fields_preserved": True, "validation_test_used_to_choose_constant": False,
             "source_ids_rule": "Missing AP remains SOURCE_IMPUTED in the frozen trainer"}
    for split in ("train", "valid"):
        original = train if split == "train" else e.load(base/"cache/valid.pt")
        modified = constant_cache(original, value)
        check_constant_copy(original, modified, value)
        e.save_torch(directory/f"{split}.pt", modified)
    p.dump(directory/"intervention_audit.json", audit)
    p.stage_finish(directory, [directory/"train.pt", directory/"valid.pt", directory/"intervention_audit.json"])
    print(f"rate={spec['missing_percent']}%: training-only constant r={value:.12f}", flush=True)


def train_all(suite, spec, device):
    total = len(c.NEW_RATES)*len(c.METHODS)*len(spec["train_seeds"])
    job = 0
    for rate in c.NEW_RATES:
        base = suite/f"rate_{rate}"
        local = p.read_json(base/"study.json")
        print(f"=== rate={rate}%: fit ONE shared imputer; {local['posterior_epochs']} epochs ===", flush=True)
        p.prepare(base, local)
        e.fit_posterior(base, local, device)
        e.make_cache(base, local, device)
        prepare_constant(base, local)
        for seed in spec["train_seeds"]:
            for method in c.METHODS:
                job += 1
                root, architecture = c.model_location(suite, rate, method)
                p.verified_stage(root/"cache")
                print(f"GENERATOR JOB {job}/{total}: missing={rate}%, method={method}, TRAIN_SEED={seed}, epochs={local['generator_epochs']}. Epoch is NOT another seed.", flush=True)
                e.train_generator(root, p.read_json(root/"study.json"), architecture, seed, device)


def verify_training(suite, spec):
    for rate in c.RATES:
        data_root = c.data_location(suite, rate)
        for stage in ("prepared", "posterior", "cache"):
            p.verified_stage(data_root/stage)
        for method in c.METHODS:
            root, architecture = c.model_location(suite, rate, method)
            p.verified_stage(root/"cache")
            expected_epochs = 100 if rate == 50 else spec["generator_epochs"]
            for seed in spec["train_seeds"]:
                directory = root/f"models/{architecture}_{seed}"
                p.verified_stage(directory)
                history = p.read_json(directory/"history.json")
                if [r["epoch"] for r in history] != list(range(1, expected_epochs+1)):
                    raise ValueError(f"Incomplete training history: {directory}")
    # Called before ANY test evaluation, including --stage evaluate resumes.
    p.verify_hashes(spec["frozen_inputs"])


def constant_for(suite, rate):
    root, _ = c.model_location(suite, rate, "gate_constant")
    return float(p.read_json(root/"study.json")["constant_r"])


def evaluate_tokens(suite, rate, spec, device):
    data_root = c.data_location(suite, rate)
    directory = suite/f"rate_{rate}/diagnostics"
    model_files = [root/f"models/{arch}_{seed}/best.pt" for method in c.METHODS
                   for root, arch in [c.model_location(suite, rate, method)] for seed in spec["train_seeds"]]
    gate_root, _ = c.model_location(suite, rate, "gate_constant")
    inputs = [suite/"study.json", data_root/"prepared/test.csv", data_root/"posterior/best.pt", gate_root/"study.json", *model_files]
    if not p.stage_begin(directory, inputs):
        return
    backbone, posterior = e.load_posterior(data_root, device)
    data = e.read_features(data_root/"prepared/test.csv", spec["smoke_rows"])
    data = e.cache_data(backbone, posterior, data, spec, device)
    del backbone, posterior
    value = constant_for(suite, rate)
    overrides = torch.full_like(data["ap_confidence"], value)
    records, outputs = [], []
    for method in c.METHODS:
        root, architecture = c.model_location(suite, rate, method)
        for seed in spec["train_seeds"]:
            model = e.load_generator(root, architecture, seed, device)
            for variant in c.VARIANTS:
                metrics, rows = e.token_epoch(model, architecture, data, spec, device, spec["test_noise_seed"],
                                             all_imputed=(variant == "all_AP_imputed"),
                                             overrides=overrides if method == "gate_constant" else None, return_rows=True)
                records.append({"missing_percent": rate, "method": method, "train_seed": seed, "variant": variant, **metrics})
                file = directory/f"tokens_{method}_{seed}_{variant}.csv"
                p.write_csv(file, rows)
                outputs.append(file)
                print(f"TEST rate={rate}%, method={method}, train_seed={seed}, {variant}: {metrics}", flush=True)
            del model
    p.write_csv(directory/"token_metrics.csv", records)
    p.dump(directory/"scope.json", {"constant_r": value, "clean_reference_sequence_used_by_imputer": True,
                                   "interpretation": "Token reconstruction diagnostics; not blind missing-query generation."})
    p.stage_finish(directory, [directory/"token_metrics.csv", directory/"scope.json", *outputs])


def candidate_rows(sequences, scores, target, metadata, spec, train_sequences, novelty):
    if len(sequences) != len(scores):
        raise ValueError("Sequence/score counts differ")
    ref = target["reference"]
    values = [float(ref["aromatic_ratio"]), float(ref["hydrophobic_ratio"]), float(ref["net_charge_recomputed_norm"]),
              min(1., max(0., (float(ref["beta_propensity"])-.37)/1.33)),
              min(1., max(0., float(ref["beta_amphiphilicity"])/9.))]
    rows = []
    for sequence, score in zip(sequences, scores):
        if not sequence or set(sequence)-set(p.AA):
            raise ValueError("Invalid generated peptide")
        descriptor = ev.compute_descriptors(sequence)
        errors = [abs(getattr(descriptor, name)-value) for name, value in zip(DESC_NAMES, values)]
        ap_error = abs(score-float(ref["ap_norm"]))
        if sequence not in novelty:
            novelty[sequence] = ev.strict_novel(sequence, train_sequences)
        row = {**metadata, "target_id": target["target_id"], "sequence": sequence, "length": len(sequence),
               "target_AP": float(ref["ap_norm"]), "predicted_AP": score, "AP_proxy_absolute_error": ap_error,
               "five_descriptor_MAE": statistics.mean(errors),
               "sequence_condition_hit": int(len(sequence) == int(float(ref["length"])) and all(x <= spec["target_tolerance"]+1e-12 for x in errors)),
               "AP_proxy_hit": int(ap_error <= spec["target_tolerance"]+1e-12),
               "train_exact": int(sequence in train_sequences), "strict_novel": int(novelty[sequence])}
        row.update({name+"_error": value for name, value in zip(DESC_NAMES, errors)})
        rows.append(row)
    return rows


def generate(suite, rate, spec, device):
    directory = suite/f"rate_{rate}/generation"
    target_file = suite/"protocol/targets.json"
    # Every rate has the same sequence split; labels play no part in novelty.
    train_file = gc.PARENT/"prepared/train.csv"
    inputs = [suite/"study.json", target_file, train_file, p.ROOT/spec["AP_evaluator"]]
    inputs += [root/f"models/{arch}_{seed}/best.pt" for method in c.METHODS
               for root, arch in [c.model_location(suite, rate, method)] for seed in spec["train_seeds"]]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(target_file)
    train_sequences = {r["peptide"] for r in p.read_csv(train_file)}
    evaluator = ev.load_evaluator(spec, device)
    novelty, metrics, outputs = {}, [], []
    for method in c.METHODS:
        root, architecture = c.model_location(suite, rate, method)
        for seed in spec["train_seeds"]:
            model = e.load_generator(root, architecture, seed, device)
            for sample_seed in spec["sample_seeds"]:
                arm = directory/f"{method}_{seed}_{sample_seed}"
                metadata = {"missing_percent": rate, "method": method, "train_seed": seed, "sample_seed": sample_seed}
                arm_inputs = [suite/"study.json", target_file, train_file, root/f"models/{architecture}_{seed}/best.pt", p.ROOT/spec["AP_evaluator"]]
                if p.stage_begin(arm, arm_inputs):
                    rows = []
                    for index, target in enumerate(targets):
                        e.seed_all(sample_seed*1000+index)
                        sequences = ev.sample(model, architecture, target["reference"], spec["samples_per_target"], spec, device)
                        scores = ev.ap_scores(evaluator, sequences, device)
                        rows.extend(candidate_rows(sequences, scores, target, metadata, spec, train_sequences, novelty))
                    gc.require_quotas(rows, [t["target_id"] for t in targets], spec["samples_per_target"])
                    item = {**metadata, **gc.arm_metrics(rows)}
                    p.write_csv(arm/"candidates.csv", rows)
                    p.dump(arm/"metrics.json", item)
                    p.stage_finish(arm, [arm/"candidates.csv", arm/"metrics.json"])
                metrics.append(p.read_json(arm/"metrics.json"))
                outputs += [arm/"candidates.csv", arm/"metrics.json", arm/"completed.json"]
                print(f"GENERATE rate={rate}%, method={method}, TRAIN_SEED={seed}, SAMPLE_SEED={sample_seed}, candidates={metrics[-1]['generated_count']}", flush=True)
            del model
    gc.require_grid(metrics, c.METHODS, spec["train_seeds"], spec["sample_seeds"], 24*spec["samples_per_target"])
    p.write_csv(directory/"metrics.csv", metrics)
    p.stage_finish(directory, [directory/"metrics.csv", *outputs])


def summarize(suite, spec):
    inputs = [suite/"study.json", suite/"protocol/targets.json", suite/"protocol/audit.json"]
    generation, tokens = [], []
    targets = p.read_json(suite/"protocol/targets.json")
    for rate in c.RATES:
        root = suite/f"rate_{rate}"
        for stage in ("diagnostics", "generation"):
            p.verified_stage(root/stage)
        for filename in ("diagnostics/token_metrics.csv", "generation/metrics.csv"):
            inputs.append(root/filename)
        group = p.read_csv(root/"generation/metrics.csv")
        gc.require_grid(group, c.METHODS, spec["train_seeds"], spec["sample_seeds"], 24*spec["samples_per_target"])
        # Recompute every arm from candidates; refuse stale metrics or quota drift.
        for item in group:
            if int(item["missing_percent"]) != rate:
                raise ValueError("Wrong rate metadata")
            arm = root/f"generation/{item['method']}_{item['train_seed']}_{item['sample_seed']}"
            p.verified_stage(arm)
            rows = p.read_csv(arm/"candidates.csv")
            gc.require_quotas(rows, [t["target_id"] for t in targets], spec["samples_per_target"])
            for row in rows:
                for key in ("method", "train_seed", "sample_seed", "missing_percent"):
                    if str(row[key]) != str(item[key]):
                        raise ValueError("Candidate arm metadata mismatch")
            for key, value in gc.arm_metrics(rows).items():
                if abs(value-float(item[key])) > 1e-12:
                    raise ValueError(f"Candidate/summary metric drift: {key}")
        generation.extend(group)
        tokens.extend(p.read_csv(root/"diagnostics/token_metrics.csv"))
    tables = c.aggregate_generation(generation, spec)
    token_summary, token_paired = c.aggregate_tokens(tokens, spec)
    directory = suite/"summary"
    if not p.stage_begin(directory, inputs):
        return
    filenames = ("generation_per_training_seed.csv", "generation_mean_sd.csv", "paired_generation_per_seed.csv",
                 "paired_generation_summary.csv", "changes_from_30_per_seed.csv")
    outputs = []
    for filename, rows in zip(filenames, tables):
        p.write_csv(directory/filename, rows)
        outputs.append(directory/filename)
    for filename, rows in (("token_mean_sd.csv", token_summary), ("paired_token_per_seed.csv", token_paired)):
        p.write_csv(directory/filename, rows)
        outputs.append(directory/filename)
    provenance = [{"missing_percent": rate, "method": method, "train_seed": seed,
                   "model_root": str(root), "architecture": arch,
                   "checkpoint_sha256": p.digest(root/f"models/{arch}_{seed}/best.pt"),
                   "constant_r": constant_for(suite, rate) if method == "gate_constant" else None,
                   "reused_frozen_50_percent_checkpoint": rate == 50}
                  for rate in c.RATES for method in c.METHODS
                  for root, arch in [c.model_location(suite, rate, method)] for seed in spec["train_seeds"]]
    p.dump(directory/"model_provenance.json", provenance)
    outputs.append(directory/"model_provenance.json")
    lines = ["# 训练 AP 标签缺失率稳健性实验", "",
             "**Smoke：仅流程验收，不能作为论文结果。**" if spec["smoke"] else "正式结果：30% / 50% / 70% 原有训练 AP 标签缺失。", "",
             "主要指标预先固定为严格新颖且满足序列条件的唯一候选数；条件命中率为关键次要指标。",
             "每个训练 seed 内先平均采样 seed，再计算训练 seed 间 mean ± SD。", "",
             "| 缺失率 | 方法 | 条件命中率（%） | 严格新颖合格数 / 600（smoke / 48） |",
             "|---|---|---:|---:|"]
    def show(rate, method, metric, scale=1):
        item = next(r for r in tables[1] if r["missing_percent"] == rate and r["method"] == method and r["metric"] == metric)
        sd = item["SD_between_training_seeds"]
        return f"{item['mean']*scale:.2f} ± {sd*scale:.2f}" if sd is not None else f"{item['mean']*scale:.2f} (n=1)"
    for rate in c.RATES:
        for method in c.METHODS:
            lines.append(f"| {rate}% | {method} | {show(rate, method, 'sequence_condition_hit_rate', 100)} | {show(rate, method, 'strict_novel_sequence_condition_count')} |")
    lines += ["", "## 配对差值：Gate-constant − Hard", "",
              "| 缺失率 | 指标 | 平均差 | 最小 seed 差 | 最大 seed 差 |", "|---|---|---:|---:|---:|"]
    for r in tables[3]:
        if r["metric"] in (spec["primary_metric"], spec["secondary_metric"]):
            lines.append(f"| {r['missing_percent']}% | {r['metric']} | {r['mean']:.6f} | {r['min_seed_value']:.6f} | {r['max_seed_value']:.6f} |")
    lines += ["", "## 如何读这轮结果", "",
              "- 先检查各缺失率内 Gate-constant 相对 Hard 的配对幅度和三个 seed 方向，再检查从 30% 到 70% 的变化。不要预设曲线一定单调下降。",
              "- 若要声称退化更慢，需要比较两种方法各自的变化量；仅在 70% 时分数更高不足以支持这个说法。changes_from_30_per_seed.csv 保留了对应差值。",
              "- 目标来自 70% 缺失后仍可见的训练标签，并在新训练前固定。30/50/70% 全部使用同一 24 目标及同一采样预算。",
              "- 50% 模型沿用已有 checkpoint，但在本轮目标上重新采样。不能把旧表 211.22 等数值填入本轮曲线。",
              "- 30% 与 70% 各自重新拟合一个补全器；同缺失率下 Hard/Gate-constant 共用补全均值。常数只用该设置的缺失训练样本计算。",
              "- 训练隐藏标签不供补全器或生成器使用；验证集原有可见标签仍用于 checkpoint 选择；测试评价在完整训练网格完成后进行。",
              "- 这是训练标签缺失稳健性，生成时提供明确目标；不是未知目标属性的盲补全任务。",
              "- 条件命中为长度+五项描述符；AP 是冻结 SoftAP 代理评价，结构疏水矩没有纳入命中指标。",
              "- 严格新颖排除训练集完全重复及同长度一残基近邻，并在目标间按序列去重；不代表实测自组装成功。",
              "- 缺失率分母是原有 AP 标签，另有自然缺失；精确数量见 protocol/audit.json。",
              "- 重复单位是三个生成器微调 seed，不是采样 seed、候选或 token。每个缺失率只有一个固定掩码和补全器。",
              "- 沿用原数据归一化、划分和历史模型，未重新证明同源近邻或历史评价器独立性；50% 结果已参与方法选择，不能称这轮为完全未触碰的最终测试。",
              "- 本轮不含 guidance、Repair、Posterior Sampling 或 Consistency。结果不会自动选择新模型或覆盖旧结果。", ""]
    (directory/"report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs.append(directory/"report_zh.md")
    p.stage_finish(directory, outputs)
