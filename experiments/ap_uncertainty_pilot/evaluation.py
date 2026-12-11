"""Shared validation targets and scoring; never reads the test split."""
import statistics

import torch
from experiments.fixed_missing_labels import engine as e, evaluation as ev, protocol as p
from . import core as c, training as t

DESCRIPTORS = ("aromatic_ratio", "hydrophobic_ratio", "net_charge_norm", "beta_propensity_norm", "beta_amphiphilicity_norm")


def prepare(root, spec):
    directory = root / "prepared"
    inputs = [root / "study.json", c.PARENT / "cache/train.pt", c.R1 / "cache/train.pt", c.R1 / "cache/valid.pt", c.PARENT / "prepared/train.csv", c.PARENT / "prepared/valid.csv"]
    if not p.stage_begin(directory, inputs):
        return
    original = e.load(c.PARENT / "cache/train.pt")
    train = e.load(c.R1 / "cache/train.pt")
    for key in original:
        if key != "ap_confidence":
            equal = torch.equal(original[key], train[key]) if torch.is_tensor(original[key]) else original[key] == train[key]
            if not equal:
                raise ValueError(f"Baseline cache changed non-reliability field: {key}")
    if not (train["ap_confidence"][~train["has_ap"]] == 1).all():
        raise ValueError("Baseline missing reliability must be 1")
    sigma = t.matched_sigma(train)  # Always full training missing pool, even in smoke.
    training = p.read_csv(c.PARENT / "prepared/train.csv")
    validation = p.read_csv(c.PARENT / "prepared/valid.csv")
    valid_cache = e.load(c.R1 / "cache/valid.pt")
    if train["sequences"] != [r["peptide"] for r in training] or valid_cache["sequences"] != [r["peptide"] for r in validation]:
        raise ValueError("Cache/CSV sequence order mismatch")
    if set(train["sequences"]) & set(valid_cache["sequences"]):
        raise ValueError("Exact train/validation sequence overlap")
    # Reuse only the deterministic selection rule, with VALIDATION rows as input.
    targets = ev.targets_from_train(validation)
    if len(targets) != 24 or len({x["target_id"] for x in targets}) != 24:
        raise ValueError("Need 24 unique validation target IDs")
    if any(int(float(x["reference"]["has_ap"])) != 1 for x in targets):
        raise ValueError("Generation targets must have observed AP")
    p.dump(directory / "targets.json", targets)
    p.dump(directory / "noise_scale.json", {"constant_sigma": sigma, "constant_variance": sigma*sigma,
           "train_missing_n": int((~train["has_ap"]).sum()), "computed_from_full_training_cache": True,
           "matching_scope": "Expected noise variance before clipping; post-clipping moments are recorded each epoch",
           "distribution": "Gaussian perturbation around clipped cached mean, censored to [0,1]; not an exact truncated Gaussian posterior"})
    p.dump(directory / "audit.json", {"same_cached_means_std_sequences": True, "target_split": "validation",
           "training_rows": len(training), "validation_rows": len(validation), "target_count": len(targets),
           "validation_previously_used_for_checkpoint_selection": True, "test_labels_or_targets_used": False})
    p.stage_finish(directory, [directory / n for n in ("targets.json", "noise_scale.json", "audit.json")])


def tokens(root, spec, device):
    directory = root / "validation_tokens"
    inputs = [root / "study.json", root / "runtime.json", c.R1 / "cache/valid.pt"] + [t.checkpoint(root, spec, m) for m in c.METHODS]
    if not p.stage_begin(directory, inputs):
        return
    data = t.data_split(spec, "valid")
    rows = []
    for method in c.METHODS:
        model = t.load_model(root, spec, method, device)
        result, _ = e.token_epoch(model, "gate", data, spec, device, spec["validation_noise_seed"])
        rows.append(dict(method=method, train_seed=42, **result))
        del model
    if len({r["masked_tokens"] for r in rows}) != 1:
        raise ValueError("Validation token masks differ")
    if spec["baseline_reuse"]:
        ck = e.load(c.R1 / "models/gate_42/best.pt")
        expected = ck["history"][-1]["valid"]
        actual = rows[0]
        if actual["masked_tokens"] != expected["masked_tokens"] or abs(actual["masked_token_ce"] - expected["masked_token_ce"]) > 1e-6 or abs(actual["masked_AA_accuracy"] - expected["masked_AA_accuracy"]) > 1e-7:
            raise ValueError("Reused A checkpoint validation replay failed; inspect runtime/configuration")
    p.write_csv(directory / "metrics.csv", rows)
    p.stage_finish(directory, [directory / "metrics.csv"])


def candidate_rows(sequences, scores, target, method, sample_seed, spec, train_sequences, novelty):
    if len(sequences) != len(scores):
        raise ValueError("Sequence/score count mismatch")
    ref = target["reference"]
    tv = [float(ref["aromatic_ratio"]), float(ref["hydrophobic_ratio"]), float(ref["net_charge_recomputed_norm"]),
          min(1., max(0., (float(ref["beta_propensity"])-.37)/1.33)), min(1., max(0., float(ref["beta_amphiphilicity"])/9.))]
    rows = []
    for sequence, score in zip(sequences, scores):
        if not sequence or set(sequence)-set(p.AA):
            raise ValueError("Invalid peptide from sampler")
        descriptor = ev.compute_descriptors(sequence)
        errors = [abs(getattr(descriptor, name)-value) for name, value in zip(DESCRIPTORS, tv)]
        ap_error = abs(score-float(ref["ap_norm"]))
        if sequence not in novelty:
            novelty[sequence] = ev.strict_novel(sequence, train_sequences)
        rows.append(dict(method=method, train_seed=42, sample_seed=sample_seed, target_id=target["target_id"],
                         sequence=sequence, target_AP=float(ref["ap_norm"]), predicted_AP=score,
                         AP_proxy_absolute_error=ap_error, five_descriptor_MAE=statistics.mean(errors),
                         sequence_condition_hit=int(len(sequence) == int(float(ref["length"])) and all(x <= spec["target_tolerance"]+1e-12 for x in errors)),
                         AP_proxy_hit=int(ap_error <= spec["target_tolerance"]+1e-12),
                         train_exact=int(sequence in train_sequences), strict_novel=int(novelty[sequence])))
        rows[-1].update({name+"_error": error for name, error in zip(DESCRIPTORS, errors)})
    return rows


def generate(root, spec, device):
    targets = p.read_json(root / "prepared/targets.json")
    training = {r["peptide"] for r in p.read_csv(c.PARENT / "prepared/train.csv")}
    evaluator = ev.load_evaluator(spec, device)
    novelty = {}
    for method in c.METHODS:
        model = t.load_model(root, spec, method, device)
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            inputs = [root / "study.json", root / "runtime.json", root / "prepared/targets.json", c.PARENT / "prepared/train.csv", t.checkpoint(root, spec, method), p.ROOT / spec["AP_evaluator"]]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for index, target in enumerate(targets):
                e.seed_all(sample_seed*1000+index)
                sequences = ev.sample(model, "gate", target["reference"], spec["samples_per_target"], spec, device)
                scores = ev.ap_scores(evaluator, sequences, device)
                rows += candidate_rows(sequences, scores, target, method, sample_seed, spec, training, novelty)
            c.quotas(rows, targets, spec["samples_per_target"])
            item = dict(method=method, train_seed=42, sample_seed=sample_seed, **c.pool_metrics(rows))
            p.write_csv(directory / "candidates.csv", rows)
            p.dump(directory / "metrics.json", item)
            p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
            print(f"GENERATED {method} TRAIN_SEED=42 SAMPLE_SEED={sample_seed} candidates={len(rows)}", flush=True)
        del model


def summarize(root, spec):
    p.verified_stage(root / "validation_tokens")
    targets = p.read_json(root / "prepared/targets.json")
    metrics, inputs = [], [root / "study.json", root / "validation_tokens/metrics.csv", root / "prepared/targets.json", root / "prepared/noise_scale.json"]
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            p.verified_stage(directory)
            rows = p.read_csv(directory / "candidates.csv")
            if any(r["method"] != method or int(r["train_seed"]) != 42 or int(r["sample_seed"]) != sample_seed for r in rows):
                raise ValueError("Candidate pool identity mismatch")
            c.quotas(rows, targets, spec["samples_per_target"])
            recalculated = c.pool_metrics(rows)
            saved = p.read_json(directory / "metrics.json")
            if any(abs(value-float(saved[key])) > 1e-12 for key, value in recalculated.items()):
                raise ValueError("Candidate metrics cannot be reproduced")
            metrics.append(saved)
            inputs += [directory / f for f in ("completed.json", "candidates.csv", "metrics.json")]
    c.validate_grid(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    fields = [k for k in metrics[0] if k not in ("method", "train_seed", "sample_seed", "generated_count")]
    aggregate = []
    for method in c.METHODS:
        rows = [r for r in metrics if r["method"] == method]
        for key in fields:
            values = [r[key] for r in rows]
            aggregate.append(dict(method=method, metric=key, mean=statistics.mean(values),
                                  SD_between_sampling_seeds=statistics.stdev(values) if len(values)>1 else 0.,
                                  n_training_seeds=1, n_sampling_seeds=len(values)))
    paired = []
    for left, right in (("posterior", "mean"), ("constant_noise", "mean"), ("posterior", "constant_noise")):
        for sample_seed in spec["sample_seeds"]:
            a = next(r for r in metrics if r["method"] == left and r["sample_seed"] == sample_seed)
            b = next(r for r in metrics if r["method"] == right and r["sample_seed"] == sample_seed)
            for key in fields:
                paired.append(dict(contrast=f"{left}_minus_{right}", sample_seed=sample_seed, metric=key, delta=a[key]-b[key]))
    for name, rows in (("metrics_by_pool.csv", metrics), ("metrics_mean_sd.csv", aggregate), ("paired_deltas.csv", paired)):
        p.write_csv(output / name, rows)
    lines = ["# " + ("SMOKE：只检查流程" if spec["smoke"] else "AP 不确定性利用 A/B/C 验证集探索"), "",
             "A：均值补全，复用 Gate-r1；B：样本相关标准差扰动；C：匹配总体方差的统一标准差扰动。三组都保留来源与可学习门控，显式可靠度统一为 1。",
             "正式 pilot 只有训练 seed=42。以下先平均采样 seed；此处 SD 是采样波动，不能作为跨训练稳定性或显著性证据。",
             "目标来自验证集；该验证集过去也用于选择 checkpoint，因此不是未接触的最终测试。与历史训练目标表的数值不能直接比较。", "",
             "| 方法 | 条件命中率 % | AP MAE | 严格新颖且条件+AP 合格数 | 唯一率 % | 严格新颖率 % | 同目标 pairwise NED |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    selected = [("sequence_condition_hit_rate",100), ("AP_proxy_MAE",1), ("strict_novel_joint_condition_AP_count",1), ("uniqueness",100), ("unique_strict_novel_fraction",100), ("within_target_pairwise_ned_mean",1)]
    for method in c.METHODS:
        values = []
        for key, scale in selected:
            r = next(x for x in aggregate if x["method"] == method and x["metric"] == key)
            values.append(f"{r['mean']*scale:.4f} ± {r['SD_between_sampling_seeds']*scale:.4f}")
        lines.append("| " + c.DISPLAY[method] + " | " + " | ".join(values) + " |")
    lines += ["", f"每个采样池：24 个目标 × {spec['samples_per_target']} 条；不进行拒绝采样或补采样。",
              "", "## 如何判断", "",
              "- 同时检查 B−A 与 B−C。B 只超过 A、却未超过 C，不能把改善归因于逐样本不确定性。",
              "- 命中率和合格数越高越好，AP MAE 越低越好；同时检查唯一率、新颖率与多样性代价。",
              "- 这是方向筛选，不自动宣告胜者；有一致趋势后才能考虑更多训练 seed 或额外属性。",
              "- B 是以缓存均值为中心的有界噪声训练近似，不是已验证的新后验算法。C 匹配的是裁剪前期望方差，裁剪后不保证匹配。",
              "- 每轮 AP 噪声的裁剪率、均值偏移、裁剪前后 MSE 保存在 models/<method>_42/history.json 的 AP_noise 字段。",
              "- 条件命中指长度与五项序列描述符，不包含结构疏水矩；AP 是冻结代理预测，不是 MD 或实验测量。",
              "- 严格新颖排除训练序列完全重复和同长度单残基近邻；合格数在一个采样池内跨目标按序列去重。",
              "- 同目标 NED 是生成序列之间的两两距离，不是到训练集最近序列的距离。",
              "- AP 噪声只用于缺失 AP 的训练条件；验证选模统一用均值，正式生成目标 AP 统一为已指定条件且 r=1。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    p.verify_hashes(spec["frozen_inputs"])
    p.stage_finish(output, [output / n for n in ("metrics_by_pool.csv", "metrics_mean_sd.csv", "paired_deltas.csv", "report_zh.md")])
