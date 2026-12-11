"""Inference and reporting for held-out AP posterior calibration."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import protocol as p
from . import core as c


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


@torch.inference_mode()
def predict_one(root: Path, spec: dict, train_seed: int, device: torch.device) -> None:
    pipeline = c.pipeline_root(train_seed)
    directory = Path(root) / "predictions" / f"seed_{train_seed}"
    inputs = [
        Path(root) / "study.json",
        pipeline / "study.json",
        pipeline / "prepared/completed.json",
        pipeline / "posterior/completed.json",
        pipeline / "prepared/test.csv",
        pipeline / "posterior/best.pt",
    ]
    if not p.stage_begin(directory, inputs):
        return

    data = e.read_features(
        pipeline / "prepared/test.csv",
        limit=spec["smoke_rows"],
        observed_only=True,
    )
    backbone, posterior = e.load_posterior(pipeline, device)
    rows = []
    for index, batch in e.batches(data, int(spec["batch_size"]), device):
        output = e.posterior_output(backbone, posterior, batch)
        targets = batch["ap"].detach().cpu().numpy().astype(float)
        means = output["ap_mean"].detach().cpu().numpy().astype(float)
        logvars = output["ap_logvar"].detach().cpu().numpy().astype(float)
        stds = output["ap_std"].detach().cpu().numpy().astype(float)
        confidences = output["ap_confidence"].detach().cpu().numpy().astype(float)
        for local, source_index in enumerate(index.tolist()):
            target = float(targets[local])
            mean_raw = float(means[local])
            mean_clipped = min(1.0, max(0.0, mean_raw))
            ap_std = float(stds[local])
            absolute_error_raw = abs(mean_raw - target)
            row = {
                "evaluation_index": int(source_index),
                "sequence": data["sequences"][source_index],
                "train_seed": int(train_seed),
                "posterior_seed": int(spec["posterior_seeds"][str(train_seed)]),
                "ap_target": target,
                "ap_mean_raw": mean_raw,
                "ap_mean_clipped": mean_clipped,
                "ap_logvar": float(logvars[local]),
                "ap_std": ap_std,
                "ap_confidence": float(confidences[local]),
                "signed_error_raw": mean_raw - target,
                "absolute_error_raw": absolute_error_raw,
                "absolute_error_clipped": abs(mean_clipped - target),
                "standardized_absolute_error": absolute_error_raw / ap_std,
            }
            for nominal, z_value in c.NORMAL_INTERVALS.items():
                row[f"covered_{int(round(nominal * 100))}"] = int(
                    absolute_error_raw <= z_value * ap_std
                )
            rows.append(row)

    predictions = pd.DataFrame(rows)
    expected = int(spec["smoke_rows"] or spec["observed_test_AP"])
    if len(predictions) != expected or predictions["sequence"].nunique() != expected:
        raise ValueError(
            f"Unexpected prediction cohort for seed {train_seed}: {len(predictions)} versus {expected}"
        )
    numeric = predictions.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or np.any(predictions["ap_std"].to_numpy() <= 0):
        raise ValueError(f"Invalid posterior predictions for seed {train_seed}")
    output_path = directory / "predictions.csv"
    _atomic_csv(predictions, output_path)
    p.stage_finish(directory, [output_path])
    print(
        f"PREDICTED train_seed={train_seed} posterior_seed={spec['posterior_seeds'][str(train_seed)]} "
        f"observed_test_AP={len(predictions)}",
        flush=True,
    )


def predict_all(root: Path, spec: dict, device: torch.device) -> None:
    for train_seed in spec["train_seeds"]:
        predict_one(root, spec, int(train_seed), device)


def _identity_source() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(c.KEY_ABLATION / "metrics_per_training_seed.csv")
    source = source[source["method"].isin(["ours_up", "shuffled_dynamic"])].copy()
    source = source[[
        "method", "train_seed", "n_sampling_seeds", "AP_proxy_MAE",
        "strict_novel_joint_condition_AP_count",
    ]]
    source["method_label"] = source["method"].map({
        "ours_up": "Correct uncertainty",
        "shuffled_dynamic": "Shuffled uncertainty",
    })
    source = source.sort_values(["train_seed", "method"]).reset_index(drop=True)
    if len(source) != 6:
        raise ValueError("Expected two uncertainty-identity conditions for each of three seeds")
    if not (source["n_sampling_seeds"].astype(int) == 3).all():
        raise ValueError("Every downstream identity value must average three sampling seeds")

    wide_mae = source.pivot(index="train_seed", columns="method", values="AP_proxy_MAE")
    wide_count = source.pivot(
        index="train_seed", columns="method", values="strict_novel_joint_condition_AP_count"
    )
    deltas = pd.DataFrame({
        "train_seed": wide_mae.index.astype(int),
        "AP_proxy_MAE_improvement_correct_vs_shuffled":
            wide_mae["shuffled_dynamic"] - wide_mae["ours_up"],
        "strict_candidate_gain_correct_vs_shuffled":
            wide_count["ours_up"] - wide_count["shuffled_dynamic"],
    }).reset_index(drop=True)
    return source, deltas


def _figure_source_data(
    bins: pd.DataFrame,
    coverage: pd.DataFrame,
    quartiles: pd.DataFrame,
    identity: pd.DataFrame,
) -> pd.DataFrame:
    """One tidy source-data table covering every quantitative Figure 4 panel."""
    expected_seeds = set(c.TRAIN_SEEDS)
    for name, frame in (
        ("deciles", bins), ("coverage", coverage),
        ("quartiles", quartiles), ("identity", identity),
    ):
        if set(frame["train_seed"].astype(int)) != expected_seeds:
            raise ValueError(f"Figure source {name} does not contain all three training seeds")
    expected_bins = {(seed, index) for seed in c.TRAIN_SEEDS for index in range(1, c.BIN_COUNT + 1)}
    if set(zip(bins["train_seed"].astype(int), bins["uncertainty_bin"].astype(int))) != expected_bins:
        raise ValueError("Figure source has an incomplete uncertainty-decile grid")
    expected_coverage = {
        (seed, nominal) for seed in c.TRAIN_SEEDS for nominal in c.NORMAL_INTERVALS
    }
    actual_coverage = set(zip(
        coverage["train_seed"].astype(int), coverage["nominal_coverage"].astype(float)
    ))
    if actual_coverage != expected_coverage:
        raise ValueError("Figure source has an incomplete predictive-coverage grid")
    expected_quartiles = {
        (seed, label) for seed in c.TRAIN_SEEDS
        for label in ("low_uncertainty", "high_uncertainty")
    }
    if set(zip(quartiles["train_seed"].astype(int), quartiles["uncertainty_group"])) != expected_quartiles:
        raise ValueError("Figure source has an incomplete uncertainty-quartile grid")
    expected_identity = {
        (seed, method) for seed in c.TRAIN_SEEDS
        for method in ("ours_up", "shuffled_dynamic")
    }
    if set(zip(identity["train_seed"].astype(int), identity["method"])) != expected_identity:
        raise ValueError("Figure source has an incomplete correct-versus-shuffled grid")

    rows = []
    for row in bins.itertuples(index=False):
        rows.append({
            "panel": "a", "source": "held-out AP test calibration",
            "series": f"train_seed_{row.train_seed}", "train_seed": row.train_seed,
            "x": row.mean_ap_std, "x_label": "mean predicted AP scale",
            "y": row.ap_mae_raw, "y_label": "empirical AP MAE",
            "group": f"uncertainty_decile_{row.uncertainty_bin}", "n": row.samples,
            "statistical_unit": "posterior model seed",
        })
    for row in coverage.itertuples(index=False):
        rows.append({
            "panel": "b", "source": "held-out AP test calibration",
            "series": f"train_seed_{row.train_seed}", "train_seed": row.train_seed,
            "x": row.nominal_coverage, "x_label": "nominal coverage",
            "y": row.empirical_coverage, "y_label": "empirical coverage",
            "group": f"central_interval_{int(round(row.nominal_coverage * 100))}",
            "n": row.samples, "statistical_unit": "posterior model seed",
        })
    quartile_x = {"low_uncertainty": 0.0, "high_uncertainty": 1.0}
    for row in quartiles.itertuples(index=False):
        rows.append({
            "panel": "c", "source": "held-out AP test calibration",
            "series": f"train_seed_{row.train_seed}", "train_seed": row.train_seed,
            "x": quartile_x[row.uncertainty_group], "x_label": "uncertainty quartile",
            "y": row.ap_mae_raw, "y_label": "AP MAE",
            "group": row.uncertainty_group, "n": row.samples,
            "statistical_unit": "posterior model seed",
        })
    method_x = {"shuffled_dynamic": 0.0, "ours_up": 1.0}
    for row in identity.itertuples(index=False):
        common = {
            "source": "paired downstream uncertainty-identity ablation",
            "series": f"train_seed_{row.train_seed}", "train_seed": row.train_seed,
            "x": method_x[row.method], "x_label": "uncertainty identity",
            "group": row.method_label, "n": row.n_sampling_seeds,
            "statistical_unit": "generator training seed",
        }
        rows.append({
            "panel": "d", **common, "y": row.AP_proxy_MAE,
            "y_label": "AP proxy MAE",
        })
        rows.append({
            "panel": "e", **common, "y": row.strict_novel_joint_condition_AP_count,
            "y_label": "strict novel joint-condition AP count per 600",
        })
    return pd.DataFrame(rows)[[
        "panel", "source", "series", "train_seed", "x", "x_label", "y", "y_label",
        "group", "n", "statistical_unit",
    ]]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def _mean_sd(aggregate: pd.DataFrame, metric: str, digits: int = 4) -> str:
    row = aggregate.loc[aggregate["metric"] == metric].iloc[0]
    return f"{row['mean']:.{digits}f} ± {row['sd_between_training_seeds']:.{digits}f}"


def write_report(
    root: Path,
    spec: dict,
    per_seed: pd.DataFrame,
    aggregate: pd.DataFrame,
    identity: pd.DataFrame,
    identity_deltas: pd.DataFrame,
) -> Path:
    summary_dir = Path(root) / "summary"
    evaluated_n = int(spec["smoke_rows"] or spec["observed_test_AP"])
    run_label = "烟雾测试" if spec["smoke"] else "正式评价"
    seed_rows = []
    for row in per_seed.itertuples(index=False):
        seed_rows.append([
            str(row.train_seed),
            str(row.posterior_seed),
            str(row.samples),
            f"{row.ap_mae_raw:.4f}",
            f"{row.ap_mae_clipped:.4f}",
            f"{row.mean_ap_std:.4f}",
            f"{row.std_error_spearman:.3f}",
            f"{row.mean_absolute_coverage_error:.3f}",
            f"{row.low_uncertainty_quartile_mae:.4f}",
            f"{row.high_uncertainty_quartile_mae:.4f}",
        ])
    identity_rows = []
    for seed in c.TRAIN_SEEDS:
        subset = identity[identity["train_seed"] == seed].set_index("method")
        identity_rows.append([
            str(seed),
            f"{subset.loc['ours_up', 'AP_proxy_MAE']:.4f}",
            f"{subset.loc['shuffled_dynamic', 'AP_proxy_MAE']:.4f}",
            f"{subset.loc['ours_up', 'strict_novel_joint_condition_AP_count']:.1f}",
            f"{subset.loc['shuffled_dynamic', 'strict_novel_joint_condition_AP_count']:.1f}",
        ])

    correlation_positive = int((per_seed["std_error_spearman"] > 0).sum())
    quartile_positive = int((per_seed["high_minus_low_uncertainty_mae"] > 0).sum())
    identity_mae_wins = int(
        (identity_deltas["AP_proxy_MAE_improvement_correct_vs_shuffled"] > 0).sum()
    )
    identity_count_wins = int(
        (identity_deltas["strict_candidate_gain_correct_vs_shuffled"] > 0).sum()
    )
    text = f"""# AP样本级不确定性有效性：三训练种子独立测试集评价（{run_label}）

## 实验目的

本实验回答两个问题：（1）AP后验输出的样本级预测尺度 `ap_std` 是否能够识别更容易出错的补全；（2）下游生成器使用与样本正确对应的不确定性，是否优于打乱后的不确定性。该实验只加载已经训练完成的三个AP后验模型做推理，不重新训练生成器，也不使用测试集做温度缩放或参数选择。

## 固定协议

- 数据划分：固定独立测试集，共 {spec['test_rows']:,} 条序列，其中 {spec['observed_test_AP']:,} 条具有真实AP标签；本次运行每个模型实际评价 {evaluated_n:,} 条。
- 输入控制：推理时将AP值及其掩码置零；SA占位值和掩码同样置零。模型只能使用序列、长度和其余序列描述符。
- 重复单位：三个独立训练的AP后验检查点，训练种子为 42、123、2026；每个检查点评价完全相同的测试样本。
- 校准定义：原始后验均值和预测尺度用于高斯负对数似然、误差相关性与预测区间覆盖率；截断到 `[0,1]` 的均值只作为与实际部署一致的补充MAE。
- 统计汇总：先在每个模型种子内部汇总，再计算三个模型种子的均值和样本标准差。每个模型内的 {evaluated_n:,} 条肽不是独立训练重复。

## 每个训练种子的测试结果

{_markdown_table(
    ['训练种子', '后验种子', 'n', '原始MAE', '截断MAE', '平均σ', 'ρ(σ,|误差|)', '覆盖误差', '低σ四分位MAE', '高σ四分位MAE'],
    seed_rows,
)}

## 三种子汇总

- 原始AP MAE：{_mean_sd(aggregate, 'ap_mae_raw')}。
- 截断AP MAE：{_mean_sd(aggregate, 'ap_mae_clipped')}。
- `Spearman ρ(ap_std, |AP误差|)`：{_mean_sd(aggregate, 'std_error_spearman', 3)}；三个种子中有 {correlation_positive}/3 个为正。
- 平均绝对覆盖误差：{_mean_sd(aggregate, 'mean_absolute_coverage_error', 3)}。
- 低不确定性四分位MAE：{_mean_sd(aggregate, 'low_uncertainty_quartile_mae')}。
- 高不确定性四分位MAE：{_mean_sd(aggregate, 'high_uncertainty_quartile_mae')}；三个种子中有 {quartile_positive}/3 个高于低不确定性组。

## 正确不确定性与打乱不确定性的下游对照

这部分复用已经完成的严格配对实验：模型结构、训练种子、采样种子和候选预算均保持一致，只打乱样本之间的 `ap_std` 对应关系。

{_markdown_table(
    ['训练种子', '正确σ：AP代理MAE', '打乱σ：AP代理MAE', '正确σ：严格候选数', '打乱σ：严格候选数'],
    identity_rows,
)}

正确对应的不确定性在 {identity_mae_wins}/3 个训练种子上取得更低的AP代理MAE，并在 {identity_count_wins}/3 个训练种子上保留更多严格有效候选。

## 论文中可支持的结论

若误差十分位曲线、相关系数和高低不确定性四分位结果方向一致，可以表述为：**AP后验输出的样本级预测尺度与实际补全误差相关，能够识别相对困难的样本；保持不确定性与样本的正确对应关系还能改善下游AP控制和严格候选保留。**

这里的 `ap_std` 是模型学习得到的异方差预测尺度。它可以作为样本级预测不确定性的操作性估计，但不能据此宣称已经获得真实贝叶斯不确定性或生物学不确定性。测试集没有参与后验训练、检查点选择或后处理校准。
"""
    path = summary_dir / "report_zh.md"
    path.write_text(text, encoding="utf-8")
    return path


def summarize(root: Path, spec: dict) -> None:
    summary_dir = Path(root) / "summary"
    prediction_paths = [c.prediction_path(root, int(seed)) for seed in spec["train_seeds"]]
    inputs = [Path(root) / "study.json", *prediction_paths, c.KEY_ABLATION / "metrics_per_training_seed.csv"]
    if not p.stage_begin(summary_dir, inputs):
        return

    per_seed_rows = []
    all_bins = []
    all_coverage = []
    all_quartiles = []
    for train_seed, prediction_file in zip(spec["train_seeds"], prediction_paths):
        frame = pd.read_csv(prediction_file)
        summary, bins, coverage, quartiles = c.summarize_predictions(
            frame,
            train_seed=int(train_seed),
            posterior_seed=int(spec["posterior_seeds"][str(train_seed)]),
            bin_count=int(spec["uncertainty_bins"]),
        )
        per_seed_rows.append(summary)
        all_bins.append(bins)
        all_coverage.append(coverage)
        all_quartiles.append(quartiles)

    per_seed = pd.DataFrame(per_seed_rows).sort_values("train_seed")
    bins = pd.concat(all_bins, ignore_index=True)
    coverage = pd.concat(all_coverage, ignore_index=True)
    quartiles = pd.concat(all_quartiles, ignore_index=True)
    aggregate = c.aggregate_summary(per_seed)
    bins_aggregate = c.aggregate_table(
        bins,
        ["uncertainty_bin"],
        ["mean_ap_std", "ap_mae_raw", "ap_mae_clipped"],
    )
    coverage_aggregate = c.aggregate_table(
        coverage,
        ["nominal_coverage"],
        ["empirical_coverage", "coverage_gap", "mean_interval_width"],
    )
    quartiles_aggregate = c.aggregate_table(
        quartiles,
        ["uncertainty_group"],
        ["mean_ap_std", "ap_mae_raw", "ap_mae_clipped"],
    )
    identity, identity_deltas = _identity_source()
    figure_source = _figure_source_data(bins, coverage, quartiles, identity)

    tables = {
        "metrics_per_seed.csv": per_seed,
        "metrics_mean_sd.csv": aggregate,
        "deciles_per_seed.csv": bins,
        "deciles_mean_sd.csv": bins_aggregate,
        "coverage_per_seed.csv": coverage,
        "coverage_mean_sd.csv": coverage_aggregate,
        "quartiles_per_seed.csv": quartiles,
        "quartiles_mean_sd.csv": quartiles_aggregate,
        "downstream_identity_per_seed.csv": identity,
        "downstream_identity_paired_deltas.csv": identity_deltas,
        "figure4_source_data.csv": figure_source,
    }
    outputs = []
    for filename, table in tables.items():
        path = summary_dir / filename
        _atomic_csv(table, path)
        outputs.append(path)
    outputs.append(write_report(root, spec, per_seed, aggregate, identity, identity_deltas))
    audit_path = summary_dir / "audit.json"
    p.dump(audit_path, {
        "split": "held-out test",
        "test_rows": spec["test_rows"],
        "observed_test_AP_per_model": int(spec["smoke_rows"] or spec["observed_test_AP"]),
        "train_seeds": spec["train_seeds"],
        "posterior_seeds": spec["posterior_seeds"],
        "AP_and_SA_hidden_from_input": True,
        "raw_mean_used_for_calibration": True,
        "test_time_scaling_or_calibration": False,
        "uncertainty_bins": spec["uncertainty_bins"],
        "replicate_unit": spec["replicate_unit"],
        "downstream_identity_values_average_sampling_seeds": 3,
    })
    outputs.append(audit_path)
    p.stage_finish(summary_dir, outputs)
    print(f"SUMMARIZED: {summary_dir / 'report_zh.md'}", flush=True)
