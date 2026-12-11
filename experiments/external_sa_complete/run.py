"""Score all final peptide model and A-F candidate pools with frozen auxiliary SA model."""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from experiments.external_sa_evaluation import core as old
from experiments.external_sa_evaluation.run import load_score_cache, write_score_cache
from . import core as c


def score(root: Path, spec: dict, sequences: list[str], batch_size: int) -> dict[str, float]:
    directory = root / "scores"
    inputs = [root / "study.json", c.OLD_EXTERNAL / "scores/sequence_scores.csv",
              old.PREDICTOR_MODEL, old.PREDICTOR_IMPL, old.SCORER_IMPL, *old.PREDICTOR_FEATURES]
    if not p.stage_begin(directory, inputs):
        return load_score_cache(directory / "sequence_scores.csv")
    expected = set(sequences)
    inherited = load_score_cache(c.OLD_EXTERNAL / "scores/sequence_scores.csv")
    scores = {seq: value for seq, value in inherited.items() if seq in expected}
    partial = directory / "partial_sequence_scores.csv"
    if partial.exists():
        resumed = load_score_cache(partial)
        if set(resumed) - expected:
            raise ValueError("Partial score cache contains unexpected sequences")
        scores.update(resumed)
    remaining = [seq for seq in sequences if seq not in scores]
    print(f"Reused {len(scores):,} scores; new sequences to score: {len(remaining):,}", flush=True)
    if remaining:
        from src.evaluation import score_with_sa_predictor as external
        args = SimpleNamespace(predictor_src=str(old.PREDICTOR_SRC),
                               model_path=str(old.PREDICTOR_MODEL),
                               data_dir=str(old.PREDICTOR_DATA), batch_size=batch_size)
        predictor = external.load_predictor(args)
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start:start + batch_size]
            new = external.score_unique_sequences(predictor, batch, batch_size)
            if set(new) != set(batch):
                raise ValueError("Predictor output inventory mismatch")
            for sequence, value in new.items():
                value = float(value)
                if not math.isfinite(value) or not -1e-7 <= value <= 1 + 1e-7:
                    raise ValueError("Invalid auxiliary SA probability")
                scores[sequence] = min(1.0, max(0.0, value))
            write_score_cache(partial, scores)
            print(f"SA scored {len(scores):,}/{len(sequences):,}", flush=True)
    if set(scores) != expected:
        raise ValueError("Incomplete unified score cache")
    write_score_cache(directory / "sequence_scores.csv", scores)
    p.stage_finish(directory, [directory / "sequence_scores.csv"])
    return scores


def attach_pools(root, specs, scores):
    p.verified_stage(root / "scores")
    for spec in specs:
        directory = root / "scored" / spec["key"]
        inputs = [root / "study.json", root / "scores/completed.json",
                  root / "scores/sequence_scores.csv", spec["source"] / "completed.json",
                  spec["source"] / "candidates.csv"]
        if not p.stage_begin(directory, inputs):
            continue
        rows = p.read_csv(spec["source"] / "candidates.csv")
        c.validate_pool(rows, spec)
        scored = old.attach_scores(rows, scores)
        metrics = {"cohort": spec["cohort"], "method": spec["method"],
                   "train_seed": spec["train_seed"], "sample_seed": spec["sample_seed"],
                   **old.pool_metrics(scored)}
        p.write_csv(directory / "candidates_auxiliary_sa.csv", scored)
        p.dump(directory / "metrics.json", metrics)
        p.stage_finish(directory, [directory / "candidates_auxiliary_sa.csv",
                                   directory / "metrics.json"])


def summarize(root, spec, specs):
    metrics, sensitivity = [], []
    inputs = [root / "study.json", root / "scores/completed.json"]
    for pool in specs:
        directory = root / "scored" / pool["key"]
        p.verified_stage(directory)
        rows = p.read_csv(directory / "candidates_auxiliary_sa.csv")
        saved = p.read_json(directory / "metrics.json")
        for field, value in old.pool_metrics(rows).items():
            if not math.isclose(float(saved[field]), float(value), rel_tol=0, abs_tol=1e-12):
                raise ValueError("Cannot reproduce auxiliary SA metrics")
        metrics.append(saved)
        for threshold in old.THRESHOLDS:
            sensitivity.append({"cohort": pool["cohort"], "method": pool["method"],
                                "train_seed": pool["train_seed"],
                                "sample_seed": pool["sample_seed"], "threshold": threshold,
                                **old.threshold_metrics(rows, threshold)})
        inputs += [directory / "completed.json", directory / "candidates_auxiliary_sa.csv",
                   directory / "metrics.json"]
    main_rows = [r for r in metrics if r["cohort"] == "heldout_test_main"]
    factor_rows = [r for r in metrics if r["cohort"] == "validation_factorial"]
    per_seed = c.summarize_within_training(main_rows, c.MAIN_METHODS)
    main = c.aggregate_training(per_seed)
    factor = c.aggregate_factorial(factor_rows)
    paired = c.paired_ours_mean(per_seed)
    directory = root / "summary"
    if not p.stage_begin(directory, inputs):
        return
    p.write_csv(directory / "metrics_by_pool.csv", metrics)
    p.write_csv(directory / "main_metrics_per_training_seed.csv", per_seed)
    p.write_csv(directory / "main_table.csv", main)
    p.write_csv(directory / "ours_vs_mean_paired_direction.csv", paired)
    p.write_csv(directory / "factorial_A_F_table.csv", factor)
    p.write_csv(directory / "threshold_sensitivity_by_pool.csv", sensitivity)
    labels = (("external_sa_probability_mean", 1), ("external_sa_probability_median", 1),
              ("external_sa_ge_0p8_rate", 100), ("external_sa_ge_0p9_rate", 100),
              ("strict_novel_external_sa_ge_0p9_unique_count", 1),
              ("strict_novel_descriptor_external_sa_ge_0p9_unique_count", 1))
    lines = ["# 冻结辅助SA预测器：最终主模型与A–F消融", "",
             "AP_SP_structure是基于同源论文数据另行训练并冻结的辅助评价器。它未用于训练、选模、采样、候选过滤或Repair，因此结果属于模型交叉佐证，不作为数据独立的生物学验证。", "",
             "## Held-out test正式主表", "",
             "每个训练seed内先平均三个sampling seed，再在三个训练seed间报告mean ± SD；每个池固定600条候选。", "",
             "| 方法 | SA均值 | SA中位数 | SA≥0.80 % | SA≥0.90 % | SN+SA≥0.90 /600 | SN-D+SA≥0.90 /600 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in main:
        cells = [f"{float(row[f + '_mean'])*scale:.4f} ± {float(row[f + '_SD_training'])*scale:.4f}"
                 for f, scale in labels]
        lines.append(f"| {row['display_name']} | " + " | ".join(cells) + " |")
    lines += ["", "## A–F验证集机制表", "",
              "仅训练seed=42；±是三个sampling seed的波动，不能解释为跨训练稳定性。", "",
              "| 方法 | SA均值 | SA中位数 | SA≥0.80 % | SA≥0.90 % | SN+SA≥0.90 /600 | SN-D+SA≥0.90 /600 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in factor:
        cells = [f"{float(row[f + '_mean'])*scale:.4f} ± {float(row[f + '_SD_sampling'])*scale:.4f}"
                 for f, scale in labels]
        lines.append(f"| {row['display_name']} | " + " | ".join(cells) + " |")
    lines += ["", "## 边界", "",
              "- 预测器输出自组装概率，不输出连续AP，不能替代真实AP-only评价器。",
              "- 预测器与生成器数据来自同一论文来源，不声称数据独立性。",
              "- 主阈值预先固定为0.90；0.80和0.95仅作敏感性分析。",
              "- 预测概率不等于MD或湿实验结果。", ""]
    (directory / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    outputs = [directory / name for name in ("metrics_by_pool.csv",
               "main_metrics_per_training_seed.csv", "main_table.csv",
               "ours_vs_mean_paired_direction.csv", "factorial_A_F_table.csv",
               "threshold_sensitivity_by_pool.csv", "report_zh.md")]
    p.stage_finish(directory, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--batch-size", type=int, default=600)
    args = parser.parse_args()
    specs, sequences, bindings = c.validate_inputs()
    own = list(Path(__file__).parent.glob("*.py")) + [p.ROOT / "scripts/run_external_sa_complete.cmd"]
    code_hashes = p.fingerprints(own)
    spec = c.make_spec(args.mode == "smoke", bindings, code_hashes)
    if args.mode == "check":
        main_n = sum(x["cohort"] == "heldout_test_main" for x in specs)
        factor_n = sum(x["cohort"] == "validation_factorial" for x in specs)
        print(f"PASS: {main_n} final-model pools + {factor_n} A-F pools; {len(sequences):,} unique sequences.")
        return
    root = c.SMOKE if args.mode == "smoke" else c.ROOT
    if args.mode == "smoke":
        old_scores = load_score_cache(c.OLD_EXTERNAL / "scores/sequence_scores.csv")
        unseen = [s for s in sequences if s not in old_scores]
        sequences = (unseen or sequences)[:24]
    elif not (c.SMOKE / "completed.json").is_file():
        raise RuntimeError(r"Run scripts\run_external_sa_complete.cmd smoke first")
    with study_lock(root):
        c.bind_study(root, spec)
        scores = score(root, spec, sequences, args.batch_size)
        if args.mode == "smoke":
            p.dump(root / "completed.json", {"smoke": True, "scored_sequences": len(scores),
                   "minimum": min(scores.values()), "maximum": max(scores.values()),
                   "code_hashes": code_hashes})
            print(f"SMOKE PASS: scored {len(scores)} sequences")
            return
        smoke = p.read_json(c.SMOKE / "completed.json")
        if smoke["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; rerun smoke in a new result directory")
        attach_pools(root, specs, scores)
        summarize(root, spec, specs)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {"smoke": False, "unique_sequences": len(scores),
               "pool_count": len(specs), "summary": p.fingerprints((root / "summary").glob("*"))})
        print(f"DONE: {root / 'summary/report_zh.md'}")


if __name__ == "__main__":
    main()

