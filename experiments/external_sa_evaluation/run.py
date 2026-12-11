"""Score frozen final candidates with the pretrained external SA predictor."""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def load_score_cache(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    scores = {}
    for row in p.read_csv(path):
        sequence = row["sequence"]
        probability = float(row["external_sa_probability"])
        if sequence in scores or not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid cached external-SA row for {sequence}")
        scores[sequence] = probability
    return scores


def write_score_cache(path: Path, scores: dict[str, float]) -> None:
    p.write_csv(
        path,
        ({"sequence": sequence, "external_sa_probability": scores[sequence]} for sequence in sorted(scores)),
        ["sequence", "external_sa_probability"],
    )


def score_sequences(root: Path, spec: dict, sequences: list[str], batch_size: int) -> dict[str, float]:
    directory = root / "scores"
    inputs = [root / "study.json", *c.required_files()]
    if not p.stage_begin(directory, inputs):
        return load_score_cache(directory / "sequence_scores.csv")

    partial = directory / "partial_sequence_scores.csv"
    scores = load_score_cache(partial)
    expected = set(sequences)
    if set(scores) - expected:
        raise ValueError("Partial cache contains sequences outside the frozen candidate inventory")
    remaining = [sequence for sequence in sequences if sequence not in scores]
    if remaining:
        from src.evaluation import score_with_sa_predictor as external

        args = SimpleNamespace(
            predictor_src=str(c.PREDICTOR_SRC),
            model_path=str(c.PREDICTOR_MODEL),
            data_dir=str(c.PREDICTOR_DATA),
            batch_size=batch_size,
        )
        predictor = external.load_predictor(args)
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start : start + batch_size]
            new_scores = external.score_unique_sequences(predictor, batch, batch_size)
            if set(new_scores) != set(batch):
                raise ValueError("External predictor did not return exactly one score per sequence")
            for sequence, probability in new_scores.items():
                value = float(probability)
                if not math.isfinite(value) or not -1e-7 <= value <= 1.0 + 1e-7:
                    raise ValueError(f"External predictor returned invalid probability: {value}")
                scores[sequence] = min(1.0, max(0.0, value))
            write_score_cache(partial, scores)
            print(f"External SA scored {len(scores):,}/{len(sequences):,} unique sequences", flush=True)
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
        inputs = [
            root / "study.json", root / "scores" / "completed.json",
            root / "scores" / "sequence_scores.csv", source / "completed.json", source / "candidates.csv",
        ]
        if not p.stage_begin(directory, inputs):
            continue
        rows = p.read_csv(source / "candidates.csv")
        c.validate_pool(rows, spec)
        scored = c.attach_scores(rows, scores)
        metrics = {
            "method": spec["method"],
            "train_seed": spec["train_seed"],
            "sample_seed": spec["sample_seed"],
            "source_pool": str(source),
            **c.pool_metrics(scored),
        }
        candidate_path = directory / "candidates_external_sa.csv"
        metric_path = directory / "metrics.json"
        p.write_csv(candidate_path, scored)
        p.dump(metric_path, metrics)
        p.stage_finish(directory, [candidate_path, metric_path])
        print(f"Wrote external-SA pool: {spec['key']}", flush=True)


def paired_direction(per_seed: list[dict]) -> list[dict]:
    output = []
    for baseline in ("hard", "concat"):
        for field in c.METRIC_FIELDS:
            deltas = []
            for seed in c.TRAIN_SEEDS:
                ours = next(row for row in per_seed if row["method"] == "ours_up" and int(row["train_seed"]) == seed)
                control = next(row for row in per_seed if row["method"] == baseline and int(row["train_seed"]) == seed)
                deltas.append(float(ours[field]) - float(control[field]))
            output.append({
                "contrast": f"ours_up_minus_{baseline}",
                "metric": field,
                "n_training_seeds": len(deltas),
                "ours_wins": sum(delta > 0 for delta in deltas),
                "mean_delta": statistics.mean(deltas),
                "min_seed_delta": min(deltas),
                "max_seed_delta": max(deltas),
            })
    return output


def summarize(root: Path, spec: dict, specs: list[dict]) -> None:
    inputs = [root / "study.json", root / "scores" / "completed.json"]
    by_pool = []
    threshold_by_pool = []
    for pool in specs:
        directory = root / "scored" / pool["key"]
        p.verified_stage(directory)
        rows = p.read_csv(directory / "candidates_external_sa.csv")
        saved = p.read_json(directory / "metrics.json")
        recalculated = c.pool_metrics(rows)
        for field, value in recalculated.items():
            if not math.isclose(float(saved[field]), float(value), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Cannot reproduce {pool['key']} metric {field}")
        by_pool.append(saved)
        for threshold in c.THRESHOLDS:
            threshold_by_pool.append({
                "method": pool["method"],
                "train_seed": pool["train_seed"],
                "sample_seed": pool["sample_seed"],
                "threshold": threshold,
                **c.threshold_metrics(rows, threshold),
            })
        inputs.extend((directory / "completed.json", directory / "candidates_external_sa.csv", directory / "metrics.json"))

    primary_rows = [row for row in by_pool if row["method"] in c.PRIMARY_METHODS]
    per_seed = c.summarize_sampling_within_training(primary_rows, c.PRIMARY_METHODS, c.TRAIN_SEEDS)
    aggregate = c.aggregate_training_seeds(per_seed, c.PRIMARY_METHODS)
    extended = c.extended_seed42_summary(by_pool)
    direction = paired_direction(per_seed)
    directory = root / "summary"
    if not p.stage_begin(directory, inputs):
        return

    p.write_csv(directory / "metrics_by_pool.csv", by_pool)
    p.write_csv(directory / "metrics_per_training_seed.csv", per_seed)
    p.write_csv(directory / "main_table.csv", aggregate)
    p.write_csv(directory / "extended_seed42_table.csv", extended)
    p.write_csv(directory / "paired_direction.csv", direction)
    p.write_csv(directory / "threshold_sensitivity_by_pool.csv", threshold_by_pool)

    lines = [
        "# 冻结候选的外部自组装预测评价", "",
        "AP_SP_structure.h5 仅在生成完成后评分；未用于训练、checkpoint选择、生成引导、拒绝采样或Repair。", "",
        "主分析先在每个训练seed内平均三个sampling seed，再对三个独立训练seed报告mean ± SD。主阈值预先固定为SA≥0.90。", "",
        "| 方法 | 外部SA均值 | 外部SA中位数 | SA≥0.80 % | SA≥0.90 % | SN+SA≥0.90 /600 | SN-D+SA≥0.90 /600 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = (
        ("external_sa_probability_mean", 1.0),
        ("external_sa_probability_median", 1.0),
        ("external_sa_ge_0p8_rate", 100.0),
        ("external_sa_ge_0p9_rate", 100.0),
        ("strict_novel_external_sa_ge_0p9_unique_count", 1.0),
        ("strict_novel_descriptor_external_sa_ge_0p9_unique_count", 1.0),
    )
    for row in aggregate:
        cells = []
        for field, scale in labels:
            cells.append(f"{float(row[field + '_mean']) * scale:.4f} ± {float(row[field + '_SD_training']) * scale:.4f}")
        lines.append(f"| {row['display_name']} | " + " | ".join(cells) + " |")
    lines += [
        "", "## 五方法单训练seed补充比较", "",
        "下表固定训练seed=42，±仅为三个sampling seed的SD，不能解释为跨训练初始化稳定性。", "",
        "| 方法 | 外部SA均值 | SA≥0.90 % | SN+SA≥0.90 /600 | SN-D+SA≥0.90 /600 |",
        "|---|---:|---:|---:|---:|",
    ]
    short_labels = (
        ("external_sa_probability_mean", 1.0),
        ("external_sa_ge_0p9_rate", 100.0),
        ("strict_novel_external_sa_ge_0p9_unique_count", 1.0),
        ("strict_novel_descriptor_external_sa_ge_0p9_unique_count", 1.0),
    )
    for row in extended:
        cells = []
        for field, scale in short_labels:
            cells.append(f"{float(row[field + '_mean']) * scale:.4f} ± {float(row[field + '_SD_sampling']) * scale:.4f}")
        lines.append(f"| {row['display_name']} | " + " | ".join(cells) + " |")
    lines += [
        "", "## 解释边界", "",
        "- AP_SP_structure输出自组装概率，不输出连续AP；它不能替代SoftAPGuide的AP target MAE。",
        "- SN表示严格新颖唯一序列；D表示长度及五项可计算描述符合格；SA表示外部预测概率达到预设阈值。",
        "- 外部预测器的历史训练样本和当前数据重叠尚未完全追溯，因此称为external pretrained predictor，不称完全独立oracle。",
        "- 预测自组装概率不是MD或湿实验成功率。",
        "- 0.80和0.95阈值只作敏感性分析；论文主结论使用预先固定的0.90。",
        "- 所有方法均使用冻结的原始600条候选，不按外部SA分数补生成或改变候选池。", "",
    ]
    report = directory / "report_zh.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    outputs = [directory / name for name in (
        "metrics_by_pool.csv", "metrics_per_training_seed.csv", "main_table.csv",
        "extended_seed42_table.csv", "paired_direction.csv",
        "threshold_sensitivity_by_pool.csv", "report_zh.md",
    )]
    p.stage_finish(directory, outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--batch-size", type=int, default=600)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    print("Checking frozen candidate grids and external predictor bindings...", flush=True)
    specs, sequences = c.validate_all_sources()
    spec = c.make_spec(args.mode == "smoke")
    if args.mode == "check":
        print(f"PASS: 27 primary pools + 6 additional external-baseline pools; {len(sequences):,} unique sequences.")
        print("No model was loaded and no output was written.")
        return

    root = c.SMOKE if args.mode == "smoke" else c.FULL
    if args.mode == "smoke":
        sequences = c.deterministic_smoke_sequences(sequences)
    elif not (c.SMOKE / "completed.json").is_file():
        raise RuntimeError(r"Run scripts\run_external_sa_evaluation.cmd smoke first")

    with study_lock(root):
        c.bind_study(root, spec)
        scores = score_sequences(root, spec, sequences, args.batch_size)
        if args.mode == "smoke":
            values = list(scores.values())
            p.dump(root / "completed.json", {
                "smoke": True,
                "scored_unique_sequences": len(scores),
                "minimum_probability": min(values),
                "maximum_probability": max(values),
                "score_stage": p.fingerprints((root / "scores").glob("*")),
            })
            print(f"SMOKE PASS: scored {len(scores)} sequences with AP_SP_structure.")
            return

        write_scored_pools(root, specs, scores)
        summarize(root, spec, specs)
        p.verify_hashes(spec["input_hashes"])
        p.dump(root / "completed.json", {
            "smoke": False,
            "predictor": spec["predictor_name"],
            "predictor_model_sha256": spec["predictor_model_sha256"],
            "unique_sequences_scored": len(scores),
            "primary_pool_count": 27,
            "extended_additional_pool_count": 6,
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

