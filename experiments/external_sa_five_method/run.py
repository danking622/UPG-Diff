"""Score all five formal methods with the frozen external SA predictor."""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

from experiments.external_sa_evaluation import core as base
from experiments.external_sa_evaluation.run import load_score_cache, write_score_cache
from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def score_sequences(root: Path, sequences: list[str], batch_size: int) -> dict[str, float]:
    directory = root / "scores"
    inputs = [root / "study.json", *c.required_files()]
    if not p.stage_begin(directory, inputs):
        return load_score_cache(directory / "sequence_scores.csv")

    expected = set(sequences)
    partial = directory / "partial_sequence_scores.csv"
    scores = load_score_cache(partial)
    if not scores:
        legacy = load_score_cache(c.LEGACY_SCORE_CACHE)
        scores = {sequence: value for sequence, value in legacy.items() if sequence in expected}
        write_score_cache(partial, scores)
        print(f"Reused {len(scores):,} frozen external-SA sequence scores from v1", flush=True)
    if set(scores) - expected:
        raise ValueError("Partial score cache contains sequences outside the final candidate inventory")
    remaining = [sequence for sequence in sequences if sequence not in scores]
    if remaining:
        from src.evaluation import score_with_sa_predictor as external

        args = SimpleNamespace(predictor_src=str(c.PREDICTOR_SRC),
                               model_path=str(c.PREDICTOR_MODEL),
                               data_dir=str(c.PREDICTOR_DATA), batch_size=batch_size)
        predictor = external.load_predictor(args)
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start:start + batch_size]
            new_scores = external.score_unique_sequences(predictor, batch, batch_size)
            if set(new_scores) != set(batch):
                raise ValueError("External predictor did not return exactly one score per sequence")
            for sequence, probability in new_scores.items():
                value = float(probability)
                if not math.isfinite(value) or not -1e-7 <= value <= 1.0 + 1e-7:
                    raise ValueError(f"External predictor returned invalid probability: {value}")
                scores[sequence] = min(1.0, max(0.0, value))
            write_score_cache(partial, scores)
            print(f"External SA scored/reused {len(scores):,}/{len(sequences):,} unique sequences", flush=True)
    if set(scores) != expected:
        raise ValueError("External-SA score cache is incomplete")
    final = directory / "sequence_scores.csv"
    write_score_cache(final, scores)
    p.stage_finish(directory, [final])
    return scores


def write_scored_pools(root: Path, specs: list[dict], scores: dict[str, float]) -> None:
    p.verified_stage(root / "scores")
    for spec in specs:
        directory = root / "scored" / spec["key"]
        source = spec["source"]
        inputs = [root / "study.json", root / "scores/completed.json",
                  root / "scores/sequence_scores.csv", source / "completed.json",
                  source / "candidates.csv"]
        if not p.stage_begin(directory, inputs):
            continue
        rows = p.read_csv(source / "candidates.csv")
        base.validate_pool(rows, spec)
        scored = base.attach_scores(rows, scores)
        metrics = {"method": spec["method"], "train_seed": spec["train_seed"],
                   "sample_seed": spec["sample_seed"], "source_pool": str(source),
                   **base.pool_metrics(scored)}
        p.write_csv(directory / "candidates_external_sa.csv", scored)
        p.dump(directory / "metrics.json", metrics)
        p.stage_finish(directory, [directory / "candidates_external_sa.csv",
                                   directory / "metrics.json"])
        print(f"Wrote external-SA pool: {spec['key']}", flush=True)


def paired_direction(per_seed: list[dict]) -> list[dict]:
    output = []
    for baseline in c.METHODS[:-1]:
        for field in c.METRIC_FIELDS:
            deltas = []
            for seed in c.TRAIN_SEEDS:
                ours = next(row for row in per_seed if row["method"] == "ours_up"
                            and int(row["train_seed"]) == seed)
                control = next(row for row in per_seed if row["method"] == baseline
                               and int(row["train_seed"]) == seed)
                deltas.append(float(ours[field]) - float(control[field]))
            output.append({"contrast": f"ours_up_minus_{baseline}", "metric": field,
                           "n_training_seeds": len(deltas),
                           "ours_wins": sum(delta > 0 for delta in deltas),
                           "mean_delta": statistics.mean(deltas),
                           "min_seed_delta": min(deltas), "max_seed_delta": max(deltas)})
    return output


def summarize(root: Path, specs: list[dict]) -> None:
    inputs = [root / "study.json", root / "scores/completed.json"]
    by_pool, threshold_rows = [], []
    for pool in specs:
        directory = root / "scored" / pool["key"]
        p.verified_stage(directory)
        rows = p.read_csv(directory / "candidates_external_sa.csv")
        saved = p.read_json(directory / "metrics.json")
        recalculated = base.pool_metrics(rows)
        for field, value in recalculated.items():
            if not math.isclose(float(saved[field]), float(value), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Cannot reproduce {pool['key']} metric {field}")
        by_pool.append(saved)
        for threshold in c.THRESHOLDS:
            threshold_rows.append({"method": pool["method"], "train_seed": pool["train_seed"],
                                   "sample_seed": pool["sample_seed"], "threshold": threshold,
                                   **base.threshold_metrics(rows, threshold)})
        inputs += [directory / "completed.json", directory / "candidates_external_sa.csv",
                   directory / "metrics.json"]
    per_seed = c.summarize_sampling_within_training(by_pool)
    aggregate = c.aggregate_training_seeds(per_seed)
    direction = paired_direction(per_seed)
    directory = root / "summary"
    if not p.stage_begin(directory, inputs):
        return

    p.write_csv(directory / "metrics_by_pool.csv", by_pool)
    p.write_csv(directory / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(directory / "main_table.csv", aggregate)
    p.write_csv(directory / "paired_direction.csv", direction)
    p.write_csv(directory / "threshold_sensitivity_by_pool.csv", threshold_rows)
    labels = (("external_sa_probability_mean", 1.0),
              ("external_sa_probability_median", 1.0),
              ("external_sa_ge_0p8_rate", 100.0),
              ("external_sa_ge_0p9_rate", 100.0),
              ("strict_novel_external_sa_ge_0p9_unique_count", 1.0),
              ("strict_novel_descriptor_external_sa_ge_0p9_unique_count", 1.0))
    lines = ["# 五方法三训练 seed 的外部自组装评价", "",
             "AP_SP_structure.h5 仅在冻结候选生成后评分，未参与训练、模型选择、采样、拒绝或修复。每个训练 seed 内先平均三个 sampling seed，再跨三个训练 seed 报告 mean ± SD。", "",
             "| 方法 | 外部SA均值 | 外部SA中位数 | SA≥0.80 % | SA≥0.90 % | SN+SA≥0.90 /600 | SN-D+SA≥0.90 /600 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        cells = [f"{float(row[field + '_mean']) * scale:.4f} ± {float(row[field + '_SD_training']) * scale:.4f}"
                 for field, scale in labels]
        lines.append(f"| {row['display_name']} | " + " | ".join(cells) + " |")
    lines += ["", "## 解释边界", "",
              "- AP_SP_structure 输出自组装概率，不输出连续 AP，因此不能替代 SoftAPGuide 的 AP target MAE。",
              "- SN 表示严格新颖唯一序列；D 表示长度及五项可计算描述符合格；SA 表示外部概率达到阈值。",
              "- 外部预测器的历史训练样本与当前数据重叠尚未完全追溯，因此称 external pretrained predictor，不称完全独立 oracle。",
              "- 外部预测概率不是 MD 或湿实验成功率。0.80/0.95 只作敏感性分析，主阈值固定为 0.90。",
              "- 所有方法均使用原始 600 条冻结候选，不按外部分数补生成或改变候选池。", ""]
    report = directory / "report_zh.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    outputs = [directory / name for name in ("metrics_by_pool.csv",
               "metrics_per_training_seed.csv", "main_table.csv", "paired_direction.csv",
               "threshold_sensitivity_by_pool.csv", "report_zh.md")]
    p.stage_finish(directory, outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--batch-size", type=int, default=600)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    print("Checking final five-method candidate grid and external predictor bindings...", flush=True)
    specs, sequences = c.validate_all_sources()
    spec = c.make_spec(args.mode == "smoke")
    if args.mode == "check":
        print(f"PASS: 45 pools, {len(sequences):,} unique sequences; "
              f"{spec['legacy_unique_scores_reusable']:,} external scores reusable.")
        print("No predictor loaded and no output written.")
        return
    root = c.SMOKE if args.mode == "smoke" else c.FULL
    if args.mode == "smoke":
        sequences = c.deterministic_smoke_sequences(sequences)
    elif not (c.SMOKE / "completed.json").is_file():
        raise RuntimeError(r"Run scripts\run_external_sa_five_method.cmd smoke first")
    with study_lock(root):
        c.bind_study(root, spec)
        scores = score_sequences(root, sequences, args.batch_size)
        if args.mode == "smoke":
            values = list(scores.values())
            p.dump(root / "completed.json", {"smoke": True,
                   "scored_unique_sequences": len(scores), "minimum_probability": min(values),
                   "maximum_probability": max(values),
                   "score_stage": p.fingerprints((root / "scores").glob("*"))})
            print(f"SMOKE PASS: scored/reused {len(scores)} sequences with AP_SP_structure.")
            return
        write_scored_pools(root, specs, scores)
        summarize(root, specs)
        p.verify_hashes(spec["input_hashes"])
        p.dump(root / "completed.json", {"smoke": False,
               "predictor": spec["predictor_name"], "candidate_pool_count": 45,
               "unique_sequences_scored": len(scores),
               "legacy_scores_reused": spec["legacy_unique_scores_reusable"],
               "summary": p.fingerprints((root / "summary").glob("*"))})
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

