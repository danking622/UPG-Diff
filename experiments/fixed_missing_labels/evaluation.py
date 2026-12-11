"""Held-out diagnostics and unguided generation; never used for checkpoint selection."""
from __future__ import annotations

from pathlib import Path
import statistics

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol as p
from . import engine as e
from .scalar_stats import correlation
from src.data.peptide_dataset import AMINO_ACIDS, PAD_ID, MASK_ID
from src.evaluation.candidate_metrics import compute_descriptors
from src.models.soft_ap_guide import SoftAPGuide


def permute_reliability(data, valid, seed):
    """Shuffle within length and validation-defined mean-AP bins, preserving mean/source."""
    cuts = torch.quantile(valid["ap_mean"], torch.tensor([.2, .4, .6, .8]))
    bins = torch.bucketize(data["ap_mean"], cuts)
    lengths = data["attention"].sum(1)
    out = data["ap_confidence"].clone()
    generator = torch.Generator().manual_seed(seed)
    for length in torch.unique(lengths):
        for group in range(5):
            indices = torch.where((lengths == length) & (bins == group))[0]
            order = torch.randperm(len(indices), generator=generator)
            out[indices] = data["ap_confidence"][indices[order]]
    return out


def grouped_token_metrics(records, data, cuts):
    groups = torch.bucketize(data["ap_std"], cuts)
    result = []
    for q in range(4):
        rows = [r for r in records if bool(data["has_ap"][r["index"]]) and int(groups[r["index"]]) == q]
        n = sum(r["masked_tokens"] for r in rows)
        result.append({"quartile": q+1, "samples": len(rows), "masked_tokens": n,
                       "masked_token_ce": sum(r["loss_sum"] for r in rows)/n if n else None,
                       "masked_AA_accuracy": sum(r["correct"] for r in rows)/n if n else None})
    return result


def diagnostics(study, spec, device):
    study = Path(study)
    directory = study/"diagnostics"
    checkpoints = [study/f"models/{m}_{s}/best.pt" for m in p.METHODS for s in spec["train_seeds"]]
    if not p.stage_begin(directory, [study/"study.json", study/"prepared/test.csv",
                                    study/"cache/valid.pt", study/"cache/train.pt", study/"posterior/best.pt", *checkpoints]):
        return
    backbone, posterior = e.load_posterior(study, device)
    test = e.read_features(study/"prepared/test.csv", spec["smoke_rows"])
    test = e.cache_data(backbone, posterior, test, spec, device)
    valid, train = e.load(study/"cache/valid.pt"), e.load(study/"cache/train.pt")
    if not valid["has_ap"].any() or not test["has_ap"].any():
        raise ValueError("Observed validation/test AP required for uncertainty diagnostics")
    cuts = torch.quantile(valid["ap_std"][valid["has_ap"]], torch.tensor([.25, .5, .75]))
    observed = test["has_ap"]
    errors = (test["ap_mean"]-test["ap"]).abs()
    qtest = torch.bucketize(test["ap_std"], cuts)
    calibration = []
    for q in range(4):
        mask = observed & (qtest == q)
        calibration.append({"quartile": q+1, "samples": int(mask.sum()),
                            "mean_std": float(test["ap_std"][mask].mean()) if mask.any() else None,
                            "AP_MAE_raw_mean": float(errors[mask].mean()) if mask.any() else None})
    p.dump(directory/"uncertainty.json", {
        "validation_quartile_cuts": cuts.tolist(), "test_quartiles": calibration,
        "std_absolute_error_spearman": correlation(test["ap_std"][observed].numpy(), errors[observed].numpy()),
        "test_AP_MAE_raw_mean": float(errors[observed].mean()),
        "test_AP_MAE_clipped_mean": float((test["ap_mean"].clamp(0, 1)[observed]-test["ap"][observed]).abs().mean()),
        "gaussian_95_interval_coverage_untruncated": float((errors[observed] <= 1.96*test["ap_std"][observed]).float().mean()),
        "reliability_definition": "exp(-std), heuristic; interval coverage is diagnostic, not proof of calibration.",
    })
    missing = ~train["has_ap"]
    constant = float(train["ap_confidence"][missing].mean())
    summaries, stratified, row_outputs = [], [], []
    for method in p.METHODS:
        for seed in spec["train_seeds"]:
            model = e.load_generator(study, method, seed, device)
            variants = [("observed_when_available", False, None), ("all_AP_imputed", True, None)]
            if method == "gate":
                variants += [("all_AP_imputed_constant_r", True, torch.full_like(test["ap_confidence"], constant)),
                             ("all_AP_imputed_r1", True, torch.ones_like(test["ap_confidence"]))]
                variants += [(f"all_AP_imputed_shuffle_{s}", True, permute_reliability(test, valid, s))
                             for s in spec["reliability_permutations"]]
            for variant, all_imputed, override in variants:
                metrics, records = e.token_epoch(model, method, test, spec, device, spec["test_noise_seed"],
                                                all_imputed=all_imputed, overrides=override, return_rows=True)
                item = {"method": method, "train_seed": seed, "variant": variant, **metrics,
                        "changed_reliability_fraction": float((override != test["ap_confidence"]).float().mean()) if override is not None else 0.}
                summaries.append(item)
                row_path = directory/f"tokens_{method}_{seed}_{variant}.csv"
                p.write_csv(row_path, records)
                row_outputs.append(row_path)
                if variant == "all_AP_imputed":
                    stratified.extend({"method": method, "train_seed": seed, **r} for r in grouped_token_metrics(records, test, cuts))
                print(f"Diagnostic: {item}", flush=True)
            del model
    p.write_csv(directory/"token_metrics.csv", summaries)
    p.write_csv(directory/"uncertainty_strata.csv", stratified)
    p.dump(directory/"interpretation.json", {
        "primary": "observed_when_available uses true held-out AP as a supplied condition when available.",
        "all_AP_imputed": "Secondary reconstruction diagnostic: posterior sees CLEAN reference sequence. Not blind de novo missing-query inference.",
        "perturbation": "Inference-only reliability interventions on the existing Gate. They do not replace retrained same-architecture ablations.",
        "statistics": "Training seed is the repetition unit. Test tokens, quartiles and permutations are not independent training repetitions.",
        "constant_r": constant,
    })
    p.stage_finish(directory, [directory/"token_metrics.csv", directory/"uncertainty_strata.csv",
                               directory/"uncertainty.json", directory/"interpretation.json", *row_outputs])


def targets_from_train(rows):
    """24 deterministic jointly observed targets, using visible training AP only."""
    targets = []
    for length in range(5, 11):
        group = sorted([r for r in rows if int(float(r["has_ap"])) and int(float(r["length"])) == length],
                       key=lambda r: (float(r["ap_norm"]), r["peptide"]))
        if len(group) < 4:
            raise ValueError(f"Need >=4 visible-AP training targets at length {length}")
        selected = set()
        for k, quantile in enumerate((.25, .5, .75, .9), 1):
            desired = round((len(group)-1)*quantile)
            index = min((j for j in range(len(group)) if j not in selected), key=lambda j: (abs(j-desired), j))
            selected.add(index)
            targets.append({"target_id": f"L{length}_P{k}", "reference": group[index]})
    return targets


@torch.no_grad()
def sample(model, method, target, count, spec, device):
    template = e.features([target])
    values = template["values"].to(device).repeat(count, 1)
    reliability = template["masks"].to(device).repeat(count, 1)
    source = torch.where(reliability > .5, e.SOURCE_OBSERVED, e.SOURCE_UNKNOWN).long()
    length = int(float(target["length"]))
    attention = torch.arange(10, device=device)[None, :].expand(count, -1) < length
    ids = torch.full((count, 10), PAD_ID, dtype=torch.long, device=device)
    ids[attention] = MASK_ID
    for t in range(100, 0, -1):
        time = torch.full((count,), t, dtype=torch.long, device=device)
        logits = e.forward(model, method, ids, time, attention, values, reliability, source)["token_logits"]
        probs = (logits/spec["temperature"]).softmax(-1)
        drawn = torch.multinomial(probs.reshape(-1, 20), 1).reshape(count, 10)
        confidence = probs.gather(-1, drawn[..., None]).squeeze(-1)
        remaining = (ids == MASK_ID) & attention
        for row in range(count):
            positions = torch.where(remaining[row])[0]
            keep = int(length*(t-1)//100)
            n = len(positions)-keep
            if n > 0:
                chosen = positions[torch.topk(confidence[row, positions], n).indices]
                ids[row, chosen] = drawn[row, chosen]
    if (ids[attention] >= 20).any():
        raise ValueError("Sampler left non-AA tokens")
    return ["".join(AMINO_ACIDS[x] for x in row[:length]) for row in ids.cpu().tolist()]


def load_evaluator(spec, device):
    ck = e.load(p.ROOT/spec["AP_evaluator"])
    model = SoftAPGuide(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    return model.eval()


@torch.no_grad()
def ap_scores(model, sequences, device, batch_size=256):
    result = []
    for i in range(0, len(sequences), batch_size):
        encoded = [e.encode_peptide(s, 10) for s in sequences[i:i+batch_size]]
        ids = torch.tensor([r[0] for r in encoded], device=device)
        att = torch.tensor([r[1] for r in encoded], dtype=torch.bool, device=device)
        probs = F.one_hot(ids.clamp(max=19), 20).float()*att[..., None]
        result.extend(model(probs, att).cpu().tolist())
    if not all(np.isfinite(result)):
        raise ValueError("Non-finite AP evaluator output")
    return result


def strict_novel(sequence, reference_set):
    if sequence in reference_set:
        return False
    for i, original in enumerate(sequence):
        for aa in p.AA:
            if aa != original and sequence[:i]+aa+sequence[i+1:] in reference_set:
                return False
    return True


def generation(study, spec, device):
    study = Path(study)
    directory = study/"generation"
    inputs = [study/"study.json", study/"prepared/train.csv", study/"prepared/test.csv", p.ROOT/spec["AP_evaluator"]]
    inputs += [study/f"models/{m}_{s}/best.pt" for m in p.METHODS for s in spec["train_seeds"]]
    if not p.stage_begin(directory, inputs):
        return
    train = p.read_csv(study/"prepared/train.csv")
    targets = targets_from_train(train)
    p.dump(directory/"targets.json", targets)
    reference_set = {r["peptide"] for r in train}
    evaluator = load_evaluator(spec, device)
    # Audit a separate predictive error; no model selection is performed here.
    heldout = [r for r in p.read_csv(study/"prepared/test.csv") if int(float(r["has_ap"]))]
    if spec["smoke_rows"]:
        heldout = heldout[:spec["smoke_rows"]]
    hp = ap_scores(evaluator, [r["peptide"] for r in heldout], device)
    p.dump(directory/"AP_evaluator_audit.json", {
        "test_observed_AP_n": len(hp),
        "test_observed_AP_MAE": float(np.mean([abs(y-float(r["ap_norm"])) for y, r in zip(hp, heldout)])),
        "scope": spec["AP_evaluation_scope"],
        "training_inputs": "Not provided to this experiment's trainers, sampler or checkpoint selection.",
        "historical_training_independence": "Not re-established by this experiment; error does not prove independent validation.",
    })
    metrics = []
    outputs = [directory/"targets.json", directory/"AP_evaluator_audit.json"]
    novelty_cache = {}
    desc_names = ("aromatic_ratio", "hydrophobic_ratio", "net_charge_norm", "beta_propensity_norm", "beta_amphiphilicity_norm")
    for method in p.METHODS:
        for train_seed in spec["train_seeds"]:
            model = e.load_generator(study, method, train_seed, device)
            for sample_seed in spec["sample_seeds"]:
                arm = directory/f"{method}_{train_seed}_{sample_seed}"
                arm_inputs = [study/"study.json", directory/"targets.json", study/"prepared/train.csv",
                              study/f"models/{method}_{train_seed}/best.pt", p.ROOT/spec["AP_evaluator"]]
                if p.stage_begin(arm, arm_inputs):
                    rows = []
                    for target_index, target in enumerate(targets):
                        e.seed_all(sample_seed*1000+target_index)
                        sequences = sample(model, method, target["reference"], spec["samples_per_target"], spec, device)
                        scores = ap_scores(evaluator, sequences, device)
                        # Evaluate against intended float64 targets, not float32 round-trip artifacts.
                        ref = target["reference"]
                        target_values = [float(ref["length"])/10, float(ref["ap_norm"]),
                                         float(ref["aromatic_ratio"]), float(ref["hydrophobic_ratio"]),
                                         float(ref["net_charge_recomputed_norm"]),
                                         min(1., max(0., (float(ref["beta_propensity"])-.37)/1.33)),
                                         min(1., max(0., float(ref["beta_amphiphilicity"])/9.))]
                        for sequence, score in zip(sequences, scores):
                            d = compute_descriptors(sequence)
                            errors = [abs(getattr(d, name)-target_values[j+2]) for j, name in enumerate(desc_names)]
                            ap_error = abs(score-target_values[1])
                            hit = all(x <= spec["target_tolerance"]+1e-12 for x in errors)
                            if sequence not in novelty_cache:
                                novelty_cache[sequence] = strict_novel(sequence, reference_set)
                            row = {"method": method, "train_seed": train_seed, "sample_seed": sample_seed,
                                   "target_id": target["target_id"], "sequence": sequence, "length": len(sequence),
                                   "target_AP": target_values[1], "predicted_AP": score, "AP_proxy_absolute_error": ap_error,
                                   "five_descriptor_MAE": float(np.mean(errors)), "sequence_condition_hit": int(hit),
                                   "AP_proxy_hit": int(ap_error <= spec["target_tolerance"]+1e-12),
                                   "train_exact": int(sequence in reference_set), "strict_novel": int(novelty_cache[sequence])}
                            row.update({name+"_error": error for name, error in zip(desc_names, errors)})
                            rows.append(row)
                    unique = {r["sequence"] for r in rows}
                    descriptor_qualified = {r["sequence"] for r in rows if r["strict_novel"] and r["sequence_condition_hit"]}
                    proxy_qualified = {r["sequence"] for r in rows if r["strict_novel"] and r["sequence_condition_hit"] and r["AP_proxy_hit"]}
                    item = {"method": method, "train_seed": train_seed, "sample_seed": sample_seed,
                            "generated_count": len(rows), "uniqueness": len(unique)/len(rows),
                            "unique_exact_novel_fraction": len(unique-reference_set)/len(unique),
                            "unique_strict_novel_fraction": sum(novelty_cache[s] for s in unique)/len(unique),
                            "AP_proxy_MAE": statistics.mean(r["AP_proxy_absolute_error"] for r in rows),
                            "five_descriptor_MAE": statistics.mean(r["five_descriptor_MAE"] for r in rows),
                            "sequence_condition_hit_rate": statistics.mean(r["sequence_condition_hit"] for r in rows),
                            "AP_proxy_hit_rate": statistics.mean(r["AP_proxy_hit"] for r in rows),
                            "six_condition_proxy_hit_rate": statistics.mean(r["sequence_condition_hit"]*r["AP_proxy_hit"] for r in rows),
                            "strict_novel_sequence_condition_count": len(descriptor_qualified),
                            "strict_novel_six_condition_proxy_count": len(proxy_qualified)}
                    p.write_csv(arm/"candidates.csv", rows)
                    p.dump(arm/"metrics.json", item)
                    p.stage_finish(arm, [arm/"candidates.csv", arm/"metrics.json"])
                metrics.append(p.read_json(arm/"metrics.json"))
                outputs += [arm/"candidates.csv", arm/"metrics.json", arm/"completed.json"]
                print(f"Generation: {metrics[-1]}", flush=True)
            del model
    p.write_csv(directory/"metrics.csv", metrics)
    p.stage_finish(directory, [*outputs, directory/"metrics.csv"])


def summarize(study, spec):
    study = Path(study)
    for stage in ("diagnostics", "generation"):
        p.verified_stage(study/stage)
    directory = study/"summary"
    inputs = [study/"study.json", study/"diagnostics/token_metrics.csv", study/"generation/metrics.csv",
              study/"diagnostics/uncertainty.json"]
    if not p.stage_begin(directory, inputs):
        return
    generation_rows = p.read_csv(study/"generation/metrics.csv")
    expected = {(m, str(s), str(g)) for m in p.METHODS for s in spec["train_seeds"] for g in spec["sample_seeds"]}
    actual = [(r["method"], r["train_seed"], r["sample_seed"]) for r in generation_rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Incomplete/duplicate generation grid; no main summary published.")
    aggregate, per_seed = [], []
    fields = [k for k in generation_rows[0] if k not in ("method", "train_seed", "sample_seed", "generated_count")]
    for method in p.METHODS:
        for seed in spec["train_seeds"]:
            rows = [r for r in generation_rows if r["method"] == method and int(r["train_seed"]) == seed]
            per_seed.append({"method": method, "train_seed": seed,
                             **{k: statistics.mean(float(r[k]) for r in rows) for k in fields}})
        for field in fields:
            values = [r[field] for r in per_seed if r["method"] == method]
            aggregate.append({"method": method, "metric": field, "n_training_seeds": len(values),
                              "mean": statistics.mean(values), "SD_between_training_seeds": statistics.stdev(values) if len(values)>1 else None})
    p.write_csv(directory/"generation_per_training_seed.csv", per_seed)
    p.write_csv(directory/"generation_mean_sd.csv", aggregate)
    contrasts = []
    for control in ("hard", "concat"):
        for field in fields:
            deltas = []
            for seed in spec["train_seeds"]:
                a = next(r for r in per_seed if r["method"] == "gate" and r["train_seed"] == seed)
                b = next(r for r in per_seed if r["method"] == control and r["train_seed"] == seed)
                deltas.append(a[field]-b[field])
            contrasts.append({"contrast": "gate_minus_"+control, "metric": field,
                              "n_training_seeds": len(deltas), "mean_delta": statistics.mean(deltas),
                              "min_seed_delta": min(deltas), "max_seed_delta": max(deltas)})
    p.write_csv(directory/"paired_generation_deltas.csv", contrasts)
    token_rows = p.read_csv(study/"diagnostics/token_metrics.csv")
    token_summary = []
    for method in p.METHODS:
        for variant in ("observed_when_available", "all_AP_imputed"):
            rows = [r for r in token_rows if r["method"] == method and r["variant"] == variant]
            if {int(r["train_seed"]) for r in rows} != set(spec["train_seeds"]) or len(rows) != len(spec["train_seeds"]):
                raise ValueError("Incomplete token evaluation grid")
            for field in ("masked_token_ce", "masked_AA_accuracy"):
                values = [float(r[field]) for r in rows]
                token_summary.append({"method": method, "variant": variant, "metric": field,
                                      "mean": statistics.mean(values),
                                      "SD_between_training_seeds": statistics.stdev(values) if len(values)>1 else None})
    p.write_csv(directory/"token_mean_sd.csv", token_summary)
    lines = ["# 固定 AP 标签缺失实验", "", "**仅短流程验收，不是正式结果。**" if spec["smoke"] else "正式第一轮：固定 50% AP 标签缺失。", "",
             "缺失率分母是原本有 AP 的训练序列；同一缺失名单贯穿训练。验证集原有标签用于选 checkpoint。",
             "所有模型沿用同一序列预训练权重；3 个 seed 是生成器独立微调重复，补全器和数据划分没有重复。",
             "AP 原始归一化尺度沿用数据集；历史预训练数据绑定和同源近邻独立性没有因此获得重新认证。", "",
             "## 原始生成结果", "", "下表先在每个训练 seed 内平均采样 seed，再计算训练 seed 间 mean ± SD。", "",
             "| 方法 | 指标 | Mean | SD |", "|---|---|---:|---:|"]
    for r in aggregate:
        sd = "NA" if r["SD_between_training_seeds"] is None else f"{r['SD_between_training_seeds']:.6f}"
        lines.append(f"| {r['method']} | {r['metric']} | {r['mean']:.6f} | {sd} |")
    lines += ["", "## 解释边界", "",
              "- AP_proxy 使用冻结 SoftAP 预测器，只用于评价。它的历史训练独立性未重新证明，不能替代 MD/湿实验。",
              "- sequence_condition 指长度和五项序列描述符；six_condition_proxy 再加 AP 预测命中。结构疏水矩未评价，不能称全部条件命中。",
              "- 严格新颖：排除训练集完全重复及同长度一残基近邻；合格计数在全部目标间按序列去重，一条序列满足其任一被分配目标即计一次。",
              "- 目标为可见训练序列的联合属性，长度 5–10 各四个；与旧 Repair 的目标和采样设置不同，不能把两轮数值直接当作模型提升。",
              "- 本轮没有 guidance、Repair、SA 筛选；固定 r 和打乱 r 是推理干预，并非重训后的同架构消融。",
              "- all_AP_imputed 的补全器看到完整参考序列，仅作重建机制诊断；不能解释为盲生成时自动补全未知目标。",
              "- 对于 token CE/MAE，Gate−对照小于 0 更好；对于命中率/合格计数，大于 0 更好。",
              "- 3 个训练 seed 的方向一致性是初步证据。不要把 token、采样 seed、可靠度打乱重复合并成更多独立训练重复。", "",
              "下一步先一起检查 paired_generation_deltas.csv、token_mean_sd.csv 和 uncertainty.json；依据结果决定是否扩展缺失率。"]
    (directory/"report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    p.stage_finish(directory, [directory/n for n in ("generation_per_training_seed.csv", "generation_mean_sd.csv",
                                                    "paired_generation_deltas.csv", "token_mean_sd.csv", "report_zh.md")])
