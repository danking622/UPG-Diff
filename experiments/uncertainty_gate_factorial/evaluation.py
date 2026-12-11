"""Evaluate frozen A/B/C and new D/E/F on one identical validation target grid."""
import statistics
from experiments.fixed_missing_labels import engine as e, evaluation as base_ev, protocol as p
from experiments.ap_uncertainty_pilot import core as oldc, evaluation as oldev, training as oldt
from . import core as c, training as t


def prepare(root, spec):
    reference = c.reference_root(spec["smoke"])
    directory = root / "prepared"
    inputs = [root / "study.json", reference / "prepared/targets.json", reference / "prepared/noise_scale.json"]
    if not p.stage_begin(directory, inputs):
        return
    targets = p.read_json(reference / "prepared/targets.json")
    noise = p.read_json(reference / "prepared/noise_scale.json")
    if len(targets) != 24 or noise["train_missing_n"] != 80166:
        raise ValueError("Frozen A/B/C preparation mismatch")
    audit = {
        "reference_study": str(reference.resolve()), "target_split": "validation",
        "target_count": len(targets), "training_seed": 42,
        "new_training_arms": list(c.NEW_METHODS), "reference_arms": list(c.REFERENCE_METHODS),
        "test_labels_or_targets_used": False,
        "warning": "Single-training-seed mechanism screen; not confirmatory evidence.",
    }
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "audit.json"])


def tokens(root, spec, device):
    reference = c.reference_root(spec["smoke"])
    directory = root / "validation_tokens"
    inputs = [root / "study.json", reference / "validation_tokens/metrics.csv", oldc.R1 / "cache/valid.pt"]
    inputs += [t.checkpoint(root, method) for method in c.NEW_METHODS]
    if not p.stage_begin(directory, inputs):
        return
    rows = p.read_csv(reference / "validation_tokens/metrics.csv")
    if tuple(r["method"] for r in rows) != c.REFERENCE_METHODS:
        raise ValueError("Reference validation rows changed")
    data = t.subset(e.load(oldc.R1 / "cache/valid.pt"), spec["smoke_rows"])
    for method in c.NEW_METHODS:
        model = t.load_model(root, method, device)
        result, _ = e.token_epoch(model, "gate", data, spec, device, spec["validation_noise_seed"])
        rows.append({"method": method, "train_seed": 42, **result})
        del model
    if len({int(r["masked_tokens"]) for r in rows}) != 1:
        raise ValueError("Validation masks differ across A-F")
    p.write_csv(directory / "metrics.csv", rows)
    p.stage_finish(directory, [directory / "metrics.csv"])


def generate(root, spec, device):
    reference = c.reference_root(spec["smoke"])
    targets = p.read_json(reference / "prepared/targets.json")
    training = {r["peptide"] for r in p.read_csv(oldc.PARENT / "prepared/train.csv")}
    evaluator = base_ev.load_evaluator(spec, device)
    novelty = {}
    for method in c.NEW_METHODS:
        model = t.load_model(root, method, device)
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            inputs = [root / "study.json", reference / "prepared/targets.json",
                      oldc.PARENT / "prepared/train.csv", t.checkpoint(root, method),
                      p.ROOT / spec["AP_evaluator"]]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for index, target in enumerate(targets):
                e.seed_all(sample_seed * 1000 + index)
                sequences = base_ev.sample(model, "gate", target["reference"], spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += oldev.candidate_rows(sequences, scores, target, method, sample_seed, spec, training, novelty)
            c.quotas(rows, targets, spec["samples_per_target"])
            item = {"method": method, "train_seed": 42, "sample_seed": sample_seed, **oldc.pool_metrics(rows)}
            p.write_csv(directory / "candidates.csv", rows)
            p.dump(directory / "metrics.json", item)
            p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
            print(f"GENERATED {method} seed=42 sample={sample_seed} candidates={len(rows)}", flush=True)
        del model


def pool(root, spec, method, sample_seed):
    reference = c.reference_root(spec["smoke"])
    directory = (reference if method in c.REFERENCE_METHODS else root) / f"generation/{method}_42_{sample_seed}"
    p.verified_stage(directory)
    rows = p.read_csv(directory / "candidates.csv")
    saved = p.read_json(directory / "metrics.json")
    if any(r["method"] != method or int(r["train_seed"]) != 42 or int(r["sample_seed"]) != sample_seed for r in rows):
        raise ValueError("Candidate identity mismatch")
    recalculated = oldc.pool_metrics(rows)
    if any(abs(float(saved[key]) - value) > 1e-12 for key, value in recalculated.items()):
        raise ValueError("Saved metrics cannot be reproduced")
    return directory, rows, saved


def summarize(root, spec):
    p.verified_stage(root / "validation_tokens")
    reference = c.reference_root(spec["smoke"])
    targets = p.read_json(reference / "prepared/targets.json")
    metrics, candidate_sets = [], {}
    inputs = [root / "study.json", root / "validation_tokens/metrics.csv", reference / "prepared/targets.json"]
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            directory, rows, saved = pool(root, spec, method, sample_seed)
            c.quotas(rows, targets, spec["samples_per_target"])
            metrics.append(saved)
            candidate_sets[(method, sample_seed)] = rows
            inputs += [directory / name for name in ("completed.json", "candidates.csv", "metrics.json")]
    c.validate_grid(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    aggregate, fields = c.aggregate(metrics, spec)
    paired = []
    contrasts = (("posterior", "shuffled_dynamic"), ("posterior", "posterior_static"),
                 ("shuffled_dynamic", "shuffled_static"))
    for left, right in contrasts:
        for seed in spec["sample_seeds"]:
            a = next(r for r in metrics if r["method"] == left and int(r["sample_seed"]) == seed)
            b = next(r for r in metrics if r["method"] == right and int(r["sample_seed"]) == seed)
            for key in fields:
                paired.append({"contrast": f"{left}_minus_{right}", "sample_seed": seed,
                               "metric": key, "delta": float(a[key]) - float(b[key])})
    interaction = []
    for seed in spec["sample_seeds"]:
        rows = {m: next(r for r in metrics if r["method"] == m and int(r["sample_seed"]) == seed)
                for m in ("posterior", "shuffled_dynamic", "posterior_static", "shuffled_static")}
        for key in fields:
            value = ((float(rows["posterior"][key]) - float(rows["shuffled_dynamic"][key]))
                     - (float(rows["posterior_static"][key]) - float(rows["shuffled_static"][key])))
            interaction.append({"sample_seed": seed, "metric": key, "interaction": value})
    sensitivity = []
    for method in c.METHODS:
        for seed in spec["sample_seeds"]:
            rows = candidate_sets[(method, seed)]
            for tolerance in spec["AP_tolerance_sensitivity"]:
                hit, count = c.tolerance_metrics(rows, tolerance)
                sensitivity.append({"method": method, "train_seed": 42, "sample_seed": seed,
                                    "AP_tolerance": tolerance, "AP_proxy_hit_rate": hit,
                                    "strict_novel_joint_count": count})
    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_mean_sd.csv", aggregate)
    p.write_csv(output / "paired_deltas.csv", paired)
    p.write_csv(output / "factorial_interaction.csv", interaction)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", sensitivity)

    selected = (("sequence_condition_hit_rate", 100), ("AP_proxy_MAE", 1),
                ("strict_novel_joint_condition_AP_count", 1), ("uniqueness", 100),
                ("unique_strict_novel_fraction", 100), ("within_target_pairwise_ned_mean", 1))
    lines = ["# 不确定性对应关系 × 门控形式：A-F 单训练种子筛选", "",
             "A/B/C 直接复用已冻结候选；D/E/F 在同一协议下新训练。所有结果仅有训练 seed=42，SD 只表示三个采样 seed 的波动。", "",
             "| 方法 | 条件命中率 % | AP MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in c.METHODS:
        values = []
        for metric, scale in selected:
            row = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            values.append(f"{float(row['mean'])*scale:.4f} ± {float(row['SD_between_sampling_seeds'])*scale:.4f}")
        lines.append("| " + c.DISPLAY[method] + " | " + " | ".join(values) + " |")
    lines += ["", "## 预先指定的机制比较", "",
              "- B−D：样本与 sigma 的正确对应关系，在动态门控下是否有增益。",
              "- B−E：样本不确定性扰动下，动态门控相对静态属性门控的增益。",
              "- (B−D)−(E−F)：原始尺度交互项；每个指标方向需结合越高/越低越好解释。",
              "- A/C 是背景参照，不参与 2×2 主交互。AP 阈值敏感性不会替代连续 AP MAE。",
              "- 这是验证集、单训练 seed 的方向筛选，不能宣称统计显著性或跨训练稳定性。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in ("metrics_by_pool.csv", "metrics_mean_sd.csv", "paired_deltas.csv",
               "factorial_interaction.csv", "AP_tolerance_sensitivity.csv", "report_zh.md")]
    p.stage_finish(output, outputs)
