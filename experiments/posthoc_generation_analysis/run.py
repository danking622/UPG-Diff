from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import pandas as pd

from . import core as c


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results/posthoc_generation_analysis_v1"
TRAIN = ROOT / "results/fixed_missing_labels_v1/prepared/train.csv"
TARGETS = ROOT / "results/missing_rate_robustness_v1/protocol/targets.json"
METHODS = ("hard", "gate_constant", "pepmorph_adapted")
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (48, 49, 50)
QUOTA = 25
REQUIRED_COLUMNS = {
    "missing_percent", "method", "train_seed", "sample_seed", "target_id", "sequence", "length",
    "target_AP", "predicted_AP", "AP_proxy_absolute_error", "five_descriptor_MAE",
    "sequence_condition_hit", "AP_proxy_hit", "train_exact", "strict_novel",
    *(name + "_error" for name in c.ATTRIBUTES),
}
POOL_METRICS = [
    "generated_count", "unique_count", "uniqueness",
    "unique_exact_novel_fraction", "unique_strict_novel_fraction",
    "nearest_train_ned_median", "nearest_train_ned_mean", "nearest_train_ned_unique_median",
    "within_target_pairwise_ned_mean", "within_target_pairwise_ned_SD",
    "within_target_duplicate_pair_rate", "within_target_exact_match_rate",
    "AP_proxy_MAE", "five_descriptor_MAE", "sequence_condition_hit_rate",
    "AP_proxy_hit_rate", "joint_condition_AP_hit_rate",
    "strict_novel_sequence_condition_count", "strict_novel_joint_condition_AP_count",
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def candidate_arm(method: str, train_seed: int, sample_seed: int) -> Path:
    if method == "pepmorph_adapted":
        return ROOT / f"results/pepmorph_baseline_v1/generation/{method}_{train_seed}_{sample_seed}"
    return ROOT / f"results/missing_rate_robustness_v1/rate_50/generation/{method}_{train_seed}_{sample_seed}"


def verify_arm_completion(arm: Path, candidate: Path) -> None:
    completion = arm / "completed.json"
    if not completion.is_file():
        raise FileNotFoundError(f"Missing completion record: {completion}")
    record = load_json(completion)
    resolved = candidate.resolve()
    matches = [(Path(name).resolve(), expected) for name, expected in record.get("outputs", {}).items()]
    expected = next((value for path, value in matches if path == resolved), None)
    if expected is None:
        raise ValueError(f"Completion record does not bind {candidate}")
    if digest(candidate) != expected:
        raise ValueError(f"Completed candidate file changed: {candidate}")


def source_files() -> list[Path]:
    directory = Path(__file__).parent
    return [directory / "__init__.py", directory / "core.py", directory / "run.py"]


def input_files() -> list[Path]:
    files = [TRAIN, TARGETS]
    for method in METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                arm = candidate_arm(method, train_seed, sample_seed)
                files += [arm / "candidates.csv", arm / "completed.json"]
    return files


def expected_study() -> dict:
    files = input_files()
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs:\n" + "\n".join(missing))
    return {
        "version": "posthoc_generation_analysis_v1",
        "analysis_only": True,
        "missing_percent": 50,
        "methods": list(METHODS),
        "train_seeds": list(TRAIN_SEEDS),
        "sample_seeds": list(SAMPLE_SEEDS),
        "targets": 24,
        "samples_per_target": QUOTA,
        "primary_tolerance": 0.10,
        "sensitivity_tolerances": list(c.THRESHOLDS),
        "nearest_train_NED": "Exact minimum RapidFuzz Levenshtein.normalized_distance over every unique training sequence; denominator is the longer sequence length.",
        "within_target_diversity": "All unordered pairs among the 25 raw candidates for each frozen target; target means are averaged within each pool.",
        "aggregation": "Three sample-seed pools are averaged within each training seed; reported SD is across three training seeds.",
        "statistical_scope": "Candidates, sequence pairs, targets and sample seeds are not treated as independent training repetitions. Cross-architecture seed labels support descriptive alignment only.",
        "AP_scope": "Frozen SoftAP proxy predictions already stored with candidates; no model/evaluator is loaded by this analysis.",
        "hydrophobic_moment_scope": "Not reported: it is missing for part of the frozen target bank and no sequence-only recomputation is claimed.",
        "frozen_inputs": {str(path.resolve()): digest(path) for path in files},
        "source_sha256": {str(path.resolve()): digest(path) for path in source_files()},
    }


def read_and_validate_inputs(verbose: bool = True) -> tuple[pd.DataFrame, list[dict], set[str]]:
    targets = load_json(TARGETS)
    if len(targets) != 24 or len({item["target_id"] for item in targets}) != 24:
        raise ValueError("Expected 24 unique frozen targets")
    target_map = {item["target_id"]: c.target_values(item) for item in targets}
    target_ids = list(target_map)
    train_frame = pd.read_csv(TRAIN)
    if "peptide" not in train_frame or train_frame["peptide"].isna().any():
        raise ValueError("Training reference needs a complete peptide column")
    training = set(train_frame["peptide"].astype(str))
    if len(training) != len(train_frame):
        raise ValueError("Training reference contains duplicate sequences")

    frames: list[pd.DataFrame] = []
    novelty_cache: dict[str, bool] = {}
    descriptor_cache: dict[str, dict[str, float]] = {}
    for method in METHODS:
        for train_seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                arm = candidate_arm(method, train_seed, sample_seed)
                path = arm / "candidates.csv"
                verify_arm_completion(arm, path)
                frame = pd.read_csv(path)
                absent = REQUIRED_COLUMNS - set(frame.columns)
                if absent:
                    raise ValueError(f"Missing columns in {path}: {sorted(absent)}")
                if len(frame) != 24 * QUOTA:
                    raise ValueError(f"Expected 600 candidates in {path}, found {len(frame)}")
                c.validate_quota(frame, target_ids, QUOTA)
                if set(frame["method"].astype(str)) != {method}:
                    raise ValueError(f"Method mismatch in {path}")
                if set(frame["train_seed"].astype(int)) != {train_seed} or set(frame["sample_seed"].astype(int)) != {sample_seed}:
                    raise ValueError(f"Seed mismatch in {path}")
                if set(frame["missing_percent"].astype(int)) != {50}:
                    raise ValueError(f"Missing-rate mismatch in {path}")

                for row in frame.to_dict("records"):
                    sequence = str(row["sequence"])
                    target = target_map[str(row["target_id"])]
                    if not sequence or set(sequence) - set(c.AA) or len(sequence) != int(row["length"]):
                        raise ValueError(f"Invalid candidate sequence in {path}: {sequence!r}")
                    if len(sequence) != target["length"]:
                        raise ValueError(f"Candidate length differs from frozen target: {sequence}")
                    if not math.isclose(float(row["target_AP"]), target["AP"], rel_tol=0.0, abs_tol=c.EPSILON):
                        raise ValueError(f"Target AP drift in {path}")
                    if sequence not in descriptor_cache:
                        descriptor_cache[sequence] = c.descriptor_values(sequence)
                        novelty_cache[sequence] = c.strict_novel(sequence, training)
                    descriptor = descriptor_cache[sequence]
                    errors = {name: abs(descriptor[name] - target[name]) for name in c.ATTRIBUTES}
                    for name, value in errors.items():
                        if not math.isclose(float(row[name + "_error"]), value, rel_tol=0.0, abs_tol=c.EPSILON):
                            raise ValueError(f"Saved {name} error differs in {path}: {sequence}")
                    ap_error = abs(float(row["predicted_AP"]) - target["AP"])
                    if not math.isclose(float(row["AP_proxy_absolute_error"]), ap_error, rel_tol=0.0, abs_tol=c.EPSILON):
                        raise ValueError(f"Saved AP error differs in {path}: {sequence}")
                    mean_error = statistics.mean(errors.values())
                    if not math.isclose(float(row["five_descriptor_MAE"]), mean_error, rel_tol=0.0, abs_tol=c.EPSILON):
                        raise ValueError(f"Saved five-descriptor MAE differs in {path}: {sequence}")
                    expected_condition = int(all(value <= 0.10 + c.EPSILON for value in errors.values()))
                    expected_ap = int(ap_error <= 0.10 + c.EPSILON)
                    checks = {
                        "sequence_condition_hit": expected_condition,
                        "AP_proxy_hit": expected_ap,
                        "train_exact": int(sequence in training),
                        "strict_novel": int(novelty_cache[sequence]),
                    }
                    for name, expected in checks.items():
                        if c.validate_binary(row[name], name) != expected:
                            raise ValueError(f"Saved {name} differs in {path}: {sequence}")
                frames.append(frame)
                if verbose:
                    print(f"Verified {method} train={train_seed} sample={sample_seed}: {len(frame)} rows", flush=True)
    combined = pd.concat(frames, ignore_index=True)
    if len(combined) != len(METHODS) * len(TRAIN_SEEDS) * len(SAMPLE_SEEDS) * 24 * QUOTA:
        raise AssertionError("Unexpected combined candidate count")
    return combined, targets, training


def annotate(frame: pd.DataFrame, targets: list[dict], training: set[str], workers: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_map = {item["target_id"]: c.target_values(item) for item in targets}
    sequences = frame["sequence"].astype(str).tolist()
    nearest = c.nearest_training_ned(sequences, training, workers)
    cache = {sequence: c.descriptor_values(sequence) for sequence in set(sequences)}
    records = []
    for row in frame.to_dict("records"):
        sequence, target_id = str(row["sequence"]), str(row["target_id"])
        target, values = target_map[target_id], cache[sequence]
        output = dict(row)
        for name in c.ATTRIBUTES:
            output[name] = values[name]
            output["target_" + name] = target[name]
            output[name + "_error_recomputed"] = abs(values[name] - target[name])
        output["AP_proxy_absolute_error_recomputed"] = abs(float(row["predicted_AP"]) - target["AP"])
        output["strict_novel_recomputed"] = int(c.strict_novel(sequence, training))
        output["nearest_train_ned"] = nearest[sequence][0]
        output["nearest_train_sequence"] = nearest[sequence][1]
        records.append(output)
    nearest_frame = pd.DataFrame([
        {"sequence": sequence, "nearest_train_ned": value[0], "nearest_train_sequence": value[1]}
        for sequence, value in sorted(nearest.items())
    ])
    return pd.DataFrame(records), nearest_frame


def identities(frame: pd.DataFrame) -> list[str]:
    return ["method", "train_seed", "sample_seed"]


def target_metrics(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in annotated.groupby([*identities(annotated), "target_id"], sort=True):
        method, train_seed, sample_seed, target_id = keys
        within = c.within_target_statistics(group["sequence"].astype(str).tolist())
        sequence_set = set(group["sequence"].astype(str))
        strict = {s for s in sequence_set if int(group.loc[group["sequence"].eq(s), "strict_novel_recomputed"].iloc[0])}
        errors = group[[name + "_error_recomputed" for name in c.ATTRIBUTES]]
        condition = errors.le(0.10 + c.EPSILON).all(axis=1)
        ap_hit = group["AP_proxy_absolute_error_recomputed"].le(0.10 + c.EPSILON)
        qualified = set(group.loc[condition & group["strict_novel_recomputed"].eq(1), "sequence"].astype(str))
        joint = set(group.loc[condition & ap_hit & group["strict_novel_recomputed"].eq(1), "sequence"].astype(str))
        rows.append({
            "method": method, "train_seed": int(train_seed), "sample_seed": int(sample_seed),
            "target_id": target_id, "length": int(group["length"].iloc[0]),
            "generated_count": len(group), "unique_count": len(sequence_set),
            "uniqueness": len(sequence_set) / len(group),
            "unique_strict_novel_fraction": len(strict) / len(sequence_set),
            "nearest_train_ned_median": float(group["nearest_train_ned"].median()),
            "AP_proxy_MAE": float(group["AP_proxy_absolute_error_recomputed"].mean()),
            "five_descriptor_MAE": float(errors.to_numpy().mean()),
            "sequence_condition_hit_rate": float(condition.mean()),
            "AP_proxy_hit_rate": float(ap_hit.mean()),
            "joint_condition_AP_hit_rate": float((condition & ap_hit).mean()),
            "strict_novel_sequence_condition_count": len(qualified),
            "strict_novel_joint_condition_AP_count": len(joint),
            **within,
        })
    return pd.DataFrame(rows)


def pool_metrics(annotated: pd.DataFrame, per_target: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in annotated.groupby(identities(annotated), sort=True):
        method, train_seed, sample_seed = keys
        unique = group.drop_duplicates("sequence")
        errors = group[[name + "_error_recomputed" for name in c.ATTRIBUTES]]
        condition = errors.le(0.10 + c.EPSILON).all(axis=1)
        ap_hit = group["AP_proxy_absolute_error_recomputed"].le(0.10 + c.EPSILON)
        strict_condition = set(group.loc[condition & group["strict_novel_recomputed"].eq(1), "sequence"].astype(str))
        strict_joint = set(group.loc[condition & ap_hit & group["strict_novel_recomputed"].eq(1), "sequence"].astype(str))
        target_group = per_target[
            per_target["method"].eq(method)
            & per_target["train_seed"].eq(train_seed)
            & per_target["sample_seed"].eq(sample_seed)
        ]
        rows.append({
            "method": method, "train_seed": int(train_seed), "sample_seed": int(sample_seed),
            "generated_count": len(group), "unique_count": len(unique), "uniqueness": len(unique) / len(group),
            "unique_exact_novel_fraction": float((~unique["train_exact"].astype(bool)).mean()),
            "unique_strict_novel_fraction": float(unique["strict_novel_recomputed"].mean()),
            "nearest_train_ned_median": float(group["nearest_train_ned"].median()),
            "nearest_train_ned_mean": float(group["nearest_train_ned"].mean()),
            "nearest_train_ned_unique_median": float(unique["nearest_train_ned"].median()),
            "within_target_pairwise_ned_mean": float(target_group["within_target_pairwise_ned_mean"].mean()),
            "within_target_pairwise_ned_SD": float(target_group["within_target_pairwise_ned_mean"].std(ddof=0)),
            "within_target_duplicate_pair_rate": float(target_group["within_target_duplicate_pair_rate"].mean()),
            "within_target_exact_match_rate": float(target_group["within_target_exact_match_rate"].mean()),
            "AP_proxy_MAE": float(group["AP_proxy_absolute_error_recomputed"].mean()),
            "five_descriptor_MAE": float(errors.to_numpy().mean()),
            "sequence_condition_hit_rate": float(condition.mean()),
            "AP_proxy_hit_rate": float(ap_hit.mean()),
            "joint_condition_AP_hit_rate": float((condition & ap_hit).mean()),
            "strict_novel_sequence_condition_count": len(strict_condition),
            "strict_novel_joint_condition_AP_count": len(strict_joint),
        })
    return pd.DataFrame(rows)


def attribute_metrics(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in annotated.groupby(identities(annotated), sort=True):
        method, train_seed, sample_seed = keys
        for name in c.ATTRIBUTES:
            error = group[name + "_error_recomputed"].astype(float)
            rows.append({
                "method": method, "train_seed": int(train_seed), "sample_seed": int(sample_seed),
                "attribute": name, "MAE": float(error.mean()),
                "hit_rate_at_0.10": float(error.le(0.10 + c.EPSILON).mean()),
            })
    return pd.DataFrame(rows)


def threshold_metrics(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in annotated.groupby(identities(annotated), sort=True):
        method, train_seed, sample_seed = keys
        errors = group[[name + "_error_recomputed" for name in c.ATTRIBUTES]]
        for threshold in c.THRESHOLDS:
            condition = errors.le(threshold + c.EPSILON).all(axis=1)
            ap_hit = group["AP_proxy_absolute_error_recomputed"].le(threshold + c.EPSILON)
            strict = group["strict_novel_recomputed"].eq(1)
            rows.append({
                "method": method, "train_seed": int(train_seed), "sample_seed": int(sample_seed),
                "threshold": threshold,
                "all_five_descriptor_hit_rate": float(condition.mean()),
                "all_five_plus_AP_proxy_hit_rate": float((condition & ap_hit).mean()),
                "strict_novel_five_descriptor_unique_count": len(set(group.loc[condition & strict, "sequence"].astype(str))),
                "strict_novel_five_descriptor_plus_AP_unique_count": len(set(group.loc[condition & ap_hit & strict, "sequence"].astype(str))),
            })
    return pd.DataFrame(rows)


def length_metrics(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in annotated.groupby([*identities(annotated), "length"], sort=True):
        method, train_seed, sample_seed, length = keys
        errors = group[[name + "_error_recomputed" for name in c.ATTRIBUTES]]
        condition = errors.le(0.10 + c.EPSILON).all(axis=1)
        ap_hit = group["AP_proxy_absolute_error_recomputed"].le(0.10 + c.EPSILON)
        rows.append({
            "method": method, "train_seed": int(train_seed), "sample_seed": int(sample_seed), "length": int(length),
            "generated_count": len(group), "uniqueness": group["sequence"].nunique() / len(group),
            "nearest_train_ned_median": float(group["nearest_train_ned"].median()),
            "AP_proxy_MAE": float(group["AP_proxy_absolute_error_recomputed"].mean()),
            "five_descriptor_MAE": float(errors.to_numpy().mean()),
            "sequence_condition_hit_rate": float(condition.mean()),
            "joint_condition_AP_hit_rate": float((condition & ap_hit).mean()),
        })
    return pd.DataFrame(rows)


def differences(per_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    for comparator in ("hard", "pepmorph_adapted"):
        for train_seed in TRAIN_SEEDS:
            gate = per_seed[(per_seed.method == "gate_constant") & (per_seed.train_seed == train_seed)].iloc[0]
            base = per_seed[(per_seed.method == comparator) & (per_seed.train_seed == train_seed)].iloc[0]
            for metric in POOL_METRICS:
                records.append({
                    "comparison": f"gate_constant_minus_{comparator}", "train_seed": train_seed,
                    "metric": metric, "difference": float(gate[metric]) - float(base[metric]),
                })
    by_seed = pd.DataFrame(records)
    summary = by_seed.groupby(["comparison", "metric"], sort=True)["difference"].agg(
        mean_difference="mean", SD_difference="std", min_seed_difference="min", max_seed_difference="max", n_training_seeds="count"
    ).reset_index()
    return by_seed, summary


def metric(mean_sd: pd.DataFrame, method: str, name: str) -> tuple[float, float]:
    row = mean_sd[(mean_sd.method == method) & (mean_sd.metric == name)].iloc[0]
    return float(row["mean"]), float(row["SD_between_training_seeds"])


def render_report(mean_sd: pd.DataFrame, attribute_mean_sd: pd.DataFrame, threshold_mean_sd: pd.DataFrame, difference_summary: pd.DataFrame) -> str:
    display = {"hard": "Hard imputation", "gate_constant": "Gate-constant", "pepmorph_adapted": "PepMorph adapted"}
    lines = [
        "# 共同目标生成结果：统一离线评价", "",
        "本报告只读取 50% AP 缺失协议下已经冻结的 27 个候选池，不训练模型、不重新生成、不调用评价器。每个方法含 3 个训练 seed；每个训练 seed 先平均 3 个采样 seed，表中的 SD 来自 3 个训练 seed。", "",
        "## 主结果（主阈值 0.10）", "",
        "| 方法 | 最近训练集 NED 中位数 | 同目标配对 NED | 五描述符命中率（%） | AP 代理 MAE | 严格新颖＋五描述符唯一数 | 严格新颖＋五描述符＋AP 唯一数 |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method_name in METHODS:
        nn, nn_sd = metric(mean_sd, method_name, "nearest_train_ned_median")
        diversity, diversity_sd = metric(mean_sd, method_name, "within_target_pairwise_ned_mean")
        condition, condition_sd = metric(mean_sd, method_name, "sequence_condition_hit_rate")
        ap, ap_sd = metric(mean_sd, method_name, "AP_proxy_MAE")
        count, count_sd = metric(mean_sd, method_name, "strict_novel_sequence_condition_count")
        joint, joint_sd = metric(mean_sd, method_name, "strict_novel_joint_condition_AP_count")
        lines.append(
            f"| {display[method_name]} | {nn:.4f} ± {nn_sd:.4f} | {diversity:.4f} ± {diversity_sd:.4f} | "
            f"{condition*100:.2f} ± {condition_sd*100:.2f} | {ap:.4f} ± {ap_sd:.4f} | {count:.2f} ± {count_sd:.2f} | {joint:.2f} ± {joint_sd:.2f} |"
        )
    lines += ["", "NED 越大表示离训练集更远；同目标配对 NED 越大表示候选更分散。MAE 越小越好，其余命中率和有效唯一数越大越好。", "", "## 逐属性控制", "",
              "| 方法 | 属性 | MAE | 0.10 命中率（%） |", "|---|---|---:|---:|"]
    for _, row in attribute_mean_sd.sort_values(["method", "attribute", "metric"]).iterrows():
        if row["metric"] != "MAE":
            continue
        hit = attribute_mean_sd[(attribute_mean_sd.method == row.method) & (attribute_mean_sd.attribute == row.attribute) & (attribute_mean_sd.metric == "hit_rate_at_0.10")].iloc[0]
        lines.append(f"| {display[row.method]} | {row.attribute} | {row['mean']:.4f} ± {row.SD_between_training_seeds:.4f} | {hit['mean']*100:.2f} ± {hit.SD_between_training_seeds*100:.2f} |")
    lines += ["", "## 阈值敏感性", "", "| 方法 | 阈值 | 五描述符命中率（%） | 严格新颖＋五描述符唯一数 | 严格新颖＋五描述符＋AP 唯一数 |", "|---|---:|---:|---:|---:|"]
    for method_name in METHODS:
        for threshold in c.THRESHOLDS:
            subset = threshold_mean_sd[(threshold_mean_sd.method == method_name) & (threshold_mean_sd.threshold == threshold)]
            def tm(name: str) -> pd.Series:
                return subset[subset.metric == name].iloc[0]
            hit, count, joint = tm("all_five_descriptor_hit_rate"), tm("strict_novel_five_descriptor_unique_count"), tm("strict_novel_five_descriptor_plus_AP_unique_count")
            lines.append(f"| {display[method_name]} | {threshold:.3f} | {hit['mean']*100:.2f} ± {hit.SD_between_training_seeds*100:.2f} | {count['mean']:.2f} ± {count.SD_between_training_seeds:.2f} | {joint['mean']:.2f} ± {joint.SD_between_training_seeds:.2f} |")
    lines += ["", "## 解释边界", "",
              "- 最近训练集 NED 是对整个训练序列集合的精确最小归一化 Levenshtein 距离；未使用旧脚本的长度 ±1 近似。",
              "- 同目标多样性使用每个目标 25 条原始候选的全部无序对，包含重复序列；先按目标计算，再在候选池内等权平均 24 个目标。",
              "- 严格新颖表示既不与训练序列完全相同，也不在同长度训练序列的一次替换范围内；有效数按唯一序列计数。",
              "- AP 是已有候选文件中的冻结 SoftAP 代理预测，不是独立湿实验、MD 或新评价器验证。",
              "- 疏水矩因部分冻结目标缺失且不能仅由当前序列指标可靠补算，本报告不把它加入联合命中。",
              "- Gate-constant 与 PepMorph 的同编号 seed 只用于描述性对齐；两种架构的随机路径和训练预算不同，不据此声称配对显著性。",
              "- 详细的逐候选、逐目标、逐长度、逐池和方法差值均保存在同目录 CSV 中；正文应报告预先固定的 0.10 主阈值，阈值曲线作为稳健性分析。", ""]
    return "\n".join(lines)


def check_only() -> None:
    expected_study()
    frame, targets, training = read_and_validate_inputs()
    if len(set(frame["sequence"].astype(str))) == 0 or len(training) == 0 or len(targets) != 24:
        raise AssertionError("Input validation produced empty data")
    print(f"PASS: 27 frozen pools, {len(frame):,} candidate rows, {len(set(frame['sequence'])):,} unique candidates, {len(training):,} unique training references.")
    print("No analysis outputs were written and no model/evaluator was loaded.")


def run(workers: int | None) -> None:
    study = expected_study()
    RESULT.mkdir(parents=True, exist_ok=True)
    study_path = RESULT / "study.json"
    if study_path.exists() and load_json(study_path) != study:
        raise RuntimeError(f"Study contract changed. Preserve {RESULT} and use a new versioned result directory.")
    if not study_path.exists():
        atomic_json(study_path, study)
    completion = RESULT / "completed.json"
    if completion.exists():
        record = load_json(completion)
        if record.get("study_sha256") != digest(study_path):
            raise ValueError("Completed result does not bind the current study")
        for name, expected in record.get("outputs", {}).items():
            path = Path(name)
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Completed output changed: {path}")
        print(f"PASS: verified completed analysis at {RESULT}")
        return

    frame, targets, training = read_and_validate_inputs()
    annotated, nearest = annotate(frame, targets, training, workers)
    by_target = target_metrics(annotated)
    by_pool = pool_metrics(annotated, by_target)
    per_seed, mean_sd = c.mean_sd_by_training_seed(by_pool, POOL_METRICS, ["method"])
    attributes = attribute_metrics(annotated)
    attribute_per_seed, attribute_mean_sd = c.mean_sd_by_training_seed(attributes, ["MAE", "hit_rate_at_0.10"], ["method", "attribute"])
    thresholds = threshold_metrics(annotated)
    threshold_values = ["all_five_descriptor_hit_rate", "all_five_plus_AP_proxy_hit_rate", "strict_novel_five_descriptor_unique_count", "strict_novel_five_descriptor_plus_AP_unique_count"]
    threshold_per_seed, threshold_mean_sd = c.mean_sd_by_training_seed(thresholds, threshold_values, ["method", "threshold"])
    lengths = length_metrics(annotated)
    length_values = ["generated_count", "uniqueness", "nearest_train_ned_median", "AP_proxy_MAE", "five_descriptor_MAE", "sequence_condition_hit_rate", "joint_condition_AP_hit_rate"]
    length_per_seed, length_mean_sd = c.mean_sd_by_training_seed(lengths, length_values, ["method", "length"])
    difference_by_seed, difference_summary = differences(per_seed)

    files = {
        "annotated_candidates.csv": annotated,
        "nearest_training_sequence.csv": nearest,
        "metrics_by_target.csv": by_target,
        "metrics_by_pool.csv": by_pool,
        "metrics_per_training_seed.csv": per_seed,
        "metrics_mean_sd.csv": mean_sd,
        "attribute_by_pool.csv": attributes,
        "attribute_per_training_seed.csv": attribute_per_seed,
        "attribute_mean_sd.csv": attribute_mean_sd,
        "threshold_by_pool.csv": thresholds,
        "threshold_per_training_seed.csv": threshold_per_seed,
        "threshold_mean_sd.csv": threshold_mean_sd,
        "length_by_pool.csv": lengths,
        "length_per_training_seed.csv": length_per_seed,
        "length_mean_sd.csv": length_mean_sd,
        "gate_differences_by_training_seed.csv": difference_by_seed,
        "gate_difference_summary.csv": difference_summary,
    }
    outputs: list[Path] = []
    for name, data in files.items():
        path = RESULT / name
        atomic_csv(path, data)
        outputs.append(path)
    report = RESULT / "report_zh.md"
    report.write_text(render_report(mean_sd, attribute_mean_sd, threshold_mean_sd, difference_summary), encoding="utf-8")
    outputs.append(report)
    # Recheck all frozen inputs immediately before publication.
    for name, expected in study["frozen_inputs"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen input changed during analysis: {name}")
    atomic_json(completion, {
        "study_sha256": digest(study_path),
        "candidate_rows": len(annotated),
        "unique_candidates": int(annotated["sequence"].nunique()),
        "result_scope": "post-hoc analysis only",
        "outputs": {str(path.resolve()): digest(path) for path in outputs},
    })
    print(f"DONE: {report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified post-hoc analysis of frozen generation candidates")
    parser.add_argument("mode", choices=("check", "run"))
    parser.add_argument("--workers", type=int, default=None, help="Nearest-neighbour worker threads (default: min(8, CPU count))")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode == "check":
        check_only()
    else:
        run(args.workers)


if __name__ == "__main__":
    main()

