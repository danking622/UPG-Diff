"""Target preparation, frozen sampling and held-out test reporting."""
import statistics

from experiments.fixed_missing_labels import engine as e, evaluation as base_ev, protocol as p
from experiments.ap_uncertainty_pilot import core as abc, evaluation as abc_ev, training as abc_train
from experiments.uncertainty_gate_factorial import core as fac, training as fac_train
from . import core as c


def load_model(method, device):
    if method in c.METHODS[:3]:
        spec = p.read_json(abc.FULL / "study.json")
        return abc_train.load_model(abc.FULL, spec, method, device)
    return fac_train.load_model(fac.FULL, method, device)


def prepare(root, spec, device):
    directory = root / "prepared"
    train_csv = abc.PARENT / "prepared/train.csv"
    test_csv = abc.PARENT / "prepared/test.csv"
    inputs = [root / "study.json", train_csv, test_csv, p.ROOT / spec["AP_evaluator"]]
    if not p.stage_begin(directory, inputs):
        return
    train = p.read_csv(train_csv)
    test = p.read_csv(test_csv)
    train_sequences = {row["peptide"] for row in train}
    test_sequences = {row["peptide"] for row in test}
    overlap = train_sequences & test_sequences
    if overlap:
        raise ValueError("Exact train/test sequence overlap")
    targets = base_ev.targets_from_train(test)
    if len(targets) != spec["target_count"] or [x["target_id"] for x in targets] != [f"L{length}_P{k}" for length in range(5, 11) for k in range(1, 5)]:
        raise ValueError("Unexpected deterministic test target grid")
    if any(int(float(x["reference"]["has_ap"])) != 1 for x in targets):
        raise ValueError("Every test target must have observed AP")
    if {x["reference"]["peptide"] for x in targets} & train_sequences:
        raise ValueError("A selected test target appears in training")
    p.dump(directory / "targets.json", targets)

    observed = [row for row in test if int(float(row["has_ap"]))]
    audit_rows = observed[:128] if spec["smoke"] else observed
    evaluator = base_ev.load_evaluator(spec, device)
    predictions = base_ev.ap_scores(evaluator, [row["peptide"] for row in audit_rows], device)
    evaluator_mae = statistics.mean(abs(pred-float(row["ap_norm"])) for pred, row in zip(predictions, audit_rows))
    audit = {
        "train_rows": len(train), "test_rows": len(test),
        "exact_train_test_overlap": 0, "test_observed_AP_n": len(observed),
        "AP_evaluator_audit_n": len(audit_rows), "AP_evaluator_test_MAE": evaluator_mae,
        "selected_target_count": len(targets),
        "target_selection": "within each length 5..10, deterministic AP quantiles 0.25/0.50/0.75/0.90",
        "model_or_threshold_selection_on_test": False,
        "historical_AP_evaluator_independence": "Not re-established; this audit is descriptive and does not prove evaluator independence.",
    }
    p.dump(directory / "audit.json", audit)
    p.stage_finish(directory, [directory / "targets.json", directory / "audit.json"])


def generate(root, spec, device):
    targets = p.read_json(root / "prepared/targets.json")
    train_csv = abc.PARENT / "prepared/train.csv"
    training = {row["peptide"] for row in p.read_csv(train_csv)}
    evaluator = base_ev.load_evaluator(spec, device)
    novelty = {}
    for method in c.METHODS:
        model = load_model(method, device)
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            inputs = [root / "study.json", root / "prepared/targets.json", train_csv,
                      c.checkpoint(method), p.ROOT / spec["AP_evaluator"]]
            if not p.stage_begin(directory, inputs):
                continue
            rows = []
            for index, target in enumerate(targets):
                e.seed_all(sample_seed * 1000 + index)
                sequences = base_ev.sample(model, "gate", target["reference"], spec["samples_per_target"], spec, device)
                scores = base_ev.ap_scores(evaluator, sequences, device)
                rows += abc_ev.candidate_rows(sequences, scores, target, method, sample_seed, spec, training, novelty)
            fac.quotas(rows, targets, spec["samples_per_target"])
            metrics = {"method": method, "train_seed": 42, "sample_seed": sample_seed, **abc.pool_metrics(rows)}
            p.write_csv(directory / "candidates.csv", rows)
            p.dump(directory / "metrics.json", metrics)
            p.stage_finish(directory, [directory / "candidates.csv", directory / "metrics.json"])
            print(f"TEST {method} seed=42 sample={sample_seed} candidates={len(rows)}", flush=True)
        del model


def summarize(root, spec):
    targets = p.read_json(root / "prepared/targets.json")
    validation_summary = fac.FULL / "summary/metrics_mean_sd.csv"
    metrics, candidates, inputs = [], {}, [root / "study.json", root / "prepared/targets.json",
                                           root / "prepared/audit.json", validation_summary]
    for method in c.METHODS:
        for sample_seed in spec["sample_seeds"]:
            directory = root / f"generation/{method}_42_{sample_seed}"
            p.verified_stage(directory)
            rows = p.read_csv(directory / "candidates.csv")
            fac.quotas(rows, targets, spec["samples_per_target"])
            saved = p.read_json(directory / "metrics.json")
            recalculated = abc.pool_metrics(rows)
            if any(abs(float(saved[key])-value) > 1e-12 for key, value in recalculated.items()):
                raise ValueError("Test candidate metrics cannot be reproduced")
            metrics.append(saved)
            candidates[(method, sample_seed)] = rows
            inputs += [directory / name for name in ("completed.json", "candidates.csv", "metrics.json")]
    c.validate_grid(metrics, spec)
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    aggregate, fields = c.aggregate(metrics)
    paired = []
    for left, right in (("posterior", "shuffled_dynamic"), ("posterior", "mean"),
                        ("posterior", "constant_noise"), ("posterior", "posterior_static")):
        for seed in spec["sample_seeds"]:
            a = next(row for row in metrics if row["method"] == left and int(row["sample_seed"]) == seed)
            b = next(row for row in metrics if row["method"] == right and int(row["sample_seed"]) == seed)
            for metric in fields:
                paired.append({"contrast": f"{left}_minus_{right}", "sample_seed": seed,
                               "metric": metric, "delta": float(a[metric])-float(b[metric])})
    sensitivity = []
    for method in c.METHODS:
        for seed in spec["sample_seeds"]:
            rows = candidates[(method, seed)]
            for tolerance in spec["AP_tolerance_sensitivity"]:
                hit, count = fac.tolerance_metrics(rows, tolerance)
                sensitivity.append({"method": method, "train_seed": 42, "sample_seed": seed,
                                    "AP_tolerance": tolerance, "AP_proxy_hit_rate": hit,
                                    "strict_novel_joint_count": count})
    validation = p.read_csv(validation_summary)
    comparison = []
    for row in aggregate:
        old = next((x for x in validation if x["method"] == row["method"] and x["metric"] == row["metric"]), None)
        if old is not None:
            comparison.append({"method": row["method"], "metric": row["metric"],
                               "validation_mean": float(old["mean"]), "test_mean": float(row["mean"]),
                               "test_minus_validation": float(row["mean"])-float(old["mean"])})
    p.write_csv(output / "metrics_by_pool.csv", metrics)
    p.write_csv(output / "metrics_mean_sd.csv", aggregate)
    p.write_csv(output / "paired_deltas.csv", paired)
    p.write_csv(output / "AP_tolerance_sensitivity.csv", sensitivity)
    p.write_csv(output / "validation_test_comparison.csv", comparison)

    selected = (("sequence_condition_hit_rate", 100), ("AP_proxy_MAE", 1),
                ("strict_novel_joint_condition_AP_count", 1), ("uniqueness", 100),
                ("unique_strict_novel_fraction", 100), ("within_target_pairwise_ned_mean", 1))
    lines = ["# 冻结 A-F 模型的独立测试目标生成评价", "",
             "所有 checkpoint、目标选择规则、采样预算和 AP 容差在读取测试结果前固定。模型未重训；测试目标序列不输入生成器。", "",
             "| 方法 | 条件命中率 % | AP MAE | SN-D+AP /600 | 唯一率 % | 严格新颖率 % | 同目标 NED |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in c.METHODS:
        values = []
        for metric, scale in selected:
            row = next(x for x in aggregate if x["method"] == method and x["metric"] == metric)
            values.append(f"{float(row['mean'])*scale:.4f} ± {float(row['SD_between_sampling_seeds'])*scale:.4f}")
        lines.append("| " + c.DISPLAY[method] + " | " + " | ".join(values) + " |")
    lines += ["", "## 解释边界", "",
              "- 主机制对照为 B−D；B−A/B−C 是性能取舍，B−E 是门控形式对照。",
              "- SD 只来自 sampling seeds 51/52/53；训练 seed 仍只有 42。",
              "- 测试目标未参与训练或 checkpoint 选择，但 AP 仍由冻结代理预测器评价，其历史独立性未重新建立。",
              "- AP 阈值敏感性是完整报告，不替代连续 AP MAE，也不用于事后选择模型。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [output / name for name in ("metrics_by_pool.csv", "metrics_mean_sd.csv", "paired_deltas.csv",
               "AP_tolerance_sensitivity.csv", "validation_test_comparison.csv", "report_zh.md")]
    p.stage_finish(output, outputs)
