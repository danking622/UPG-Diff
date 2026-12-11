"""Audit gate convergence and run a matched, per-layer FiLM control.

This experiment reads the completed 2x2 study and RealOnly evaluator. It
never writes to their checkpoint or candidate directories. All continuation
checkpoints, newly sampled candidates, and summaries have a separate root.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import statistics
from pathlib import Path

import torch

from experiments.ap_uncertainty_pilot import core as pilot_core
from experiments.fixed_missing_labels import engine as e
from experiments.fixed_missing_labels import evaluation as base_ev
from experiments.fixed_missing_labels import protocol as p
from experiments.mean_gate_multitrain.training import unit_reliability
from experiments.ours_up_multitrain import evaluation as ours_eval
from experiments.uncertainty_gate_factorial import training as factorial_training
from experiments.uncertainty_gate_factorial.models import StaticConditionGateDenoiser
from experiments.upg_mechanism_2x2 import core as parent
from src.models.uncertainty_gated_diffusion import UncertaintyGatedDiscreteDenoiser

from .models import FiLMConditionDenoiser


ROOT = p.ROOT / "results" / "gate_validation_v1"
REALONLY = p.ROOT / "results/softap_realonly_v1/checkpoints/soft_ap_realonly_best.pt"
END_EPOCH = 150
ARMS = ("static_ext", "dynamic_ext", "film")
TRAIN_SEEDS = (42, 123, 2026)
SAMPLE_SEEDS = (51, 52, 53)


def source_model(arm: str, seed: int) -> Path:
    if arm == "static_ext":
        return parent.FULL / "models" / f"mean_static_{seed}"
    if arm == "dynamic_ext":
        if seed == 42:
            return p.ROOT / "results/gate_r1_v1/models/gate_42"
        return parent.SOURCE / "models" / f"mean_gate_{seed}"
    raise ValueError(f"FiLM has no trained source checkpoint: {arm}")


def model_folder(root: Path, arm: str, seed: int) -> Path:
    return root / "models" / f"{arm}_{seed}"


def model_for(arm: str, device: torch.device):
    classes = {
        "static_ext": StaticConditionGateDenoiser,
        "dynamic_ext": UncertaintyGatedDiscreteDenoiser,
        "film": FiLMConditionDenoiser,
    }
    return classes[arm](max_length=10, **e.MODEL).to(device)


def study_spec() -> dict:
    spec = p.read_json(parent.FULL / "study.json")
    if spec["smoke"] or tuple(spec["train_seeds"]) != TRAIN_SEEDS:
        raise ValueError("Unexpected parent study")
    if tuple(spec["sample_seeds"]) != SAMPLE_SEEDS or spec["generator_epochs"] != 100:
        raise ValueError("The source training/sampling schedule changed")
    if spec["target_count"] != 24 or spec["samples_per_target"] != 25:
        raise ValueError("The source 24 x 25 candidate protocol changed")
    return spec


def preflight() -> dict:
    parent.verify_inputs()
    p.verified_stage(parent.FULL / "summary")
    spec = study_spec()
    for seed in TRAIN_SEEDS:
        p.verified_stage(parent.cache_stage(seed))
        for arm in ("static_ext", "dynamic_ext"):
            folder = source_model(arm, seed)
            p.verified_stage(folder)
            history = p.read_json(folder / "history.json")
            if len(history) != 100 or [r["epoch"] for r in history] != list(range(1, 101)):
                raise ValueError(f"Incomplete source history: {folder}")
    if not REALONLY.is_file():
        raise FileNotFoundError(REALONLY)
    p.verified_stage(parent.FULL / "protocol")
    return spec


def manifest() -> dict:
    files = [
        parent.FULL / "study.json", parent.TARGETS, parent.TRAIN,
        parent.PRETRAIN, REALONLY, Path(__file__), Path(__file__).with_name("models.py"),
    ]
    for seed in TRAIN_SEEDS:
        cache = parent.cache_stage(seed)
        files += [cache / "completed.json", cache / "train.pt", cache / "valid.pt"]
        for arm in ("static_ext", "dynamic_ext"):
            source = source_model(arm, seed)
            files += [source / "completed.json", source / "last.pt", source / "best.pt"]
    return {
        "experiment": "gate_validation_v1",
        "end_epoch": END_EPOCH,
        "arms": list(ARMS),
        "training_seeds": list(TRAIN_SEEDS),
        "sampling_seeds": list(SAMPLE_SEEDS),
        "AP_evaluator": "SoftAP-RealOnly, evaluation only",
        "input_sha256": p.fingerprints(files),
    }


def bind(root: Path) -> None:
    expected = manifest()
    path = root / "manifest.json"
    if path.exists():
        if p.read_json(path) != expected:
            raise ValueError(f"Existing run has different inputs or code: {root}")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Nonempty unbound output directory: {root}")
        p.dump(path, expected)


def historical_audit() -> list[dict]:
    rows = []
    for arm in ("static_ext", "dynamic_ext"):
        for seed in TRAIN_SEEDS:
            history = p.read_json(source_model(arm, seed) / "history.json")
            best = min(history, key=lambda r: float(r["valid"]["masked_token_ce"]))
            rows.append({
                "arm": "Mean + Static" if arm == "static_ext" else "Mean + Dynamic",
                "train_seed": seed,
                "trained_epochs": len(history),
                "best_epoch": best["epoch"],
                "best_valid_masked_token_CE": best["valid"]["masked_token_ce"],
                "last_valid_masked_token_CE": history[-1]["valid"]["masked_token_ce"],
                "best_valid_masked_AA_accuracy": best["valid"]["masked_AA_accuracy"],
            })
    return rows


def print_audit() -> None:
    print("Historical 100-epoch convergence audit:")
    for r in historical_audit():
        print(
            f"{r['arm']:15s} seed={r['train_seed']:4d} "
            f"best_epoch={r['best_epoch']:3d} "
            f"best_valid_CE={r['best_valid_masked_token_CE']:.4f} "
            f"last_valid_CE={r['last_valid_masked_token_CE']:.4f}"
        )
    for seed in TRAIN_SEEDS:
        ck = e.load(source_model("static_ext", seed) / "best.pt")
        gates = torch.sigmoid(ck["model_state_dict"]["static_gate_logits"])
        print(
            f"Static seed={seed} AP gate={float(gates[1]):.4f}, "
            f"beta-amphiphilicity gate={float(gates[6]):.4f}"
        )


def smoke(device: torch.device) -> None:
    spec = study_spec()
    sample_data = factorial_training.subset(
        unit_reliability(e.load(parent.cache_stage(42) / "train.pt")), 8
    )
    small_spec = {**spec, "batch_size": 8}
    for arm in ("static_ext", "dynamic_ext"):
        source = e.load(source_model(arm, 42) / "last.pt")
        model = model_for(arm, device)
        model.load_state_dict(source["model_state_dict"], strict=True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=spec["generator_lr"],
            weight_decay=spec["weight_decay"],
        )
        optimizer.load_state_dict(source["optimizer"])
        if int(source["epoch"]) != 100:
            raise ValueError(f"Source continuation epoch is not 100: {arm}")
        metrics, _ = e.token_epoch(
            model, "gate", sample_data, small_spec, device, 991
        )
        if not math.isfinite(metrics["masked_token_ce"]):
            raise ValueError(f"Nonfinite {arm} token loss")
        print(f"PASS: {arm} source model and optimizer can resume")
    e.seed_all(42)
    pretrained = e.pretrained(spec)
    e.seed_all(42)
    model = model_for("film", device)
    loaded = model.load_unconditional_weights(pretrained)
    if set(loaded) != set(pretrained):
        raise ValueError("FiLM did not receive all unconditional pretrained weights")
    ids = torch.randint(0, 20, (3, 8), device=device)
    t = torch.tensor((10, 50, 100), device=device)
    attention = torch.ones_like(ids, dtype=torch.bool)
    values = torch.rand((3, 8), device=device)
    reliability = torch.ones_like(values)
    source = torch.ones_like(values, dtype=torch.long)
    out = model(ids, t, attention, values, reliability, source)["token_logits"]
    if out.shape != (3, 8, 20):
        raise ValueError(f"Unexpected FiLM logits shape: {out.shape}")
    out.square().mean().backward()
    if model.film[-1].weight.grad is None or not torch.isfinite(model.film[-1].weight.grad).all():
        raise ValueError("FiLM projection has no finite gradient")
    metrics, _ = e.token_epoch(model, "gate", sample_data, small_spec, device, 991)
    if not math.isfinite(metrics["masked_token_ce"]):
        raise ValueError("Nonfinite FiLM token loss")
    model.eval()
    target = p.read_json(parent.TARGETS)[0]["reference"]
    generated = base_ev.sample(model, "gate", target, 2, spec, device)
    if len(generated) != 2 or any(len(s) != int(float(target["length"])) for s in generated):
        raise ValueError("FiLM generation failed the target-length contract")
    print("PASS: FiLM training loss, backpropagation and sampling")


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def train_one(root: Path, arm: str, seed: int, spec: dict, device: torch.device) -> None:
    folder = model_folder(root, arm, seed)
    done = folder / "completed.json"
    if done.exists():
        record = p.read_json(done)
        p.verify_hashes(record["outputs"])
        print(f"Verified completed model: {arm}, seed {seed}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    last_path, best_path = folder / "last.pt", folder / "best.pt"
    source_last = source_model(arm, seed) / "last.pt" if arm != "film" else None
    source_hash = p.digest(source_last) if source_last else "fresh_pretrained"

    if last_path.exists():
        ck = e.load(last_path)
        if (ck.get("validation_arm") != arm or ck.get("validation_seed") != seed
                or ck.get("source_last_sha256") != source_hash
                or ck.get("target_end_epoch") != END_EPOCH):
            raise ValueError(f"Resume identity mismatch: {last_path}")
        model = model_for(arm, device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer = torch.optim.AdamW(
            (v for v in model.parameters() if v.requires_grad),
            lr=spec["generator_lr"], weight_decay=spec["weight_decay"],
        )
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = ck["history"], float(ck["best"]), int(ck["epoch"]) + 1
        e.restore_rng(ck["rng"])
    elif arm == "film":
        e.seed_all(seed)
        pretrained = e.pretrained(spec)
        e.seed_all(seed)
        model = model_for(arm, device)
        loaded = model.load_unconditional_weights(pretrained)
        if set(loaded) != set(pretrained):
            raise ValueError("Unconditional pretrained weights were not fully transferred")
        optimizer = torch.optim.AdamW(
            (v for v in model.parameters() if v.requires_grad),
            lr=spec["generator_lr"], weight_decay=spec["weight_decay"],
        )
        history, best, start = [], math.inf, 1
    else:
        ck = e.load(source_last)
        if int(ck["epoch"]) != 100 or len(ck["history"]) != 100:
            raise ValueError(f"Source checkpoint is not the 100-epoch continuation point: {source_last}")
        model = model_for(arm, device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=spec["generator_lr"],
            weight_decay=spec["weight_decay"],
        )
        optimizer.load_state_dict(ck["optimizer"])
        history, best, start = list(ck["history"]), float(ck["best"]), 101
        e.restore_rng(ck["rng"])
        _atomic_copy(source_model(arm, seed) / "best.pt", best_path)

    cache = parent.cache_stage(seed)
    train = unit_reliability(e.load(cache / "train.pt"))
    valid = unit_reliability(e.load(cache / "valid.pt"))
    for epoch in range(start, END_EPOCH + 1):
        train_metrics, _ = e.token_epoch(
            model, "gate", train, spec, device, seed * 100000 + epoch,
            optimizer, seed * 100000 + epoch,
        )
        saved_rng = e.rng_state()
        valid_metrics, _ = e.token_epoch(
            model, "gate", valid, spec, device, spec["validation_noise_seed"]
        )
        e.restore_rng(saved_rng)
        history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics})
        score = float(valid_metrics["masked_token_ce"])
        improved = score < best
        best = min(score, best)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "epoch": epoch,
            "best": best,
            "rng": e.rng_state(),
            "validation_arm": arm,
            "validation_seed": seed,
            "source_last_sha256": source_hash,
            "target_end_epoch": END_EPOCH,
        }
        if improved:
            e.save_torch(best_path, checkpoint)
        e.save_torch(last_path, checkpoint)
        p.dump(folder / "history.json", history)
        print(
            f"{arm} seed={seed} epoch={epoch}/{END_EPOCH} "
            f"valid_CE={score:.6f}", flush=True,
        )

    if not best_path.is_file() or not last_path.is_file():
        raise ValueError(f"Incomplete model outputs: {folder}")
    p.dump(done, {
        "arm": arm, "seed": seed, "source_last_sha256": source_hash,
        "best_epoch": min(history, key=lambda r: r["valid"]["masked_token_ce"])["epoch"],
        "outputs": p.fingerprints((best_path, last_path, folder / "history.json")),
    })


def train(root: Path, arm: str, device: torch.device) -> None:
    spec = preflight()
    bind(root)
    for seed in TRAIN_SEEDS:
        train_one(root, arm, seed, spec, device)


def load_trained(root: Path, arm: str, seed: int, device: torch.device):
    folder = model_folder(root, arm, seed)
    record = p.read_json(folder / "completed.json")
    p.verify_hashes(record["outputs"])
    model = model_for(arm, device)
    model.load_state_dict(e.load(folder / "best.pt")["model_state_dict"], strict=True)
    return model.eval()


@torch.no_grad()
def evaluate(root: Path, device: torch.device) -> None:
    spec = preflight()
    bind(root)
    targets = p.read_json(parent.TARGETS)
    train_sequences = {row["peptide"] for row in p.read_csv(parent.TRAIN)}
    evaluator = base_ev.load_evaluator(
        {"AP_evaluator": str(REALONLY.relative_to(p.ROOT))}, device
    )
    novelty = {}
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            model = load_trained(root, arm, seed, device)
            for sample_seed in SAMPLE_SEEDS:
                folder = root / "generation" / f"{arm}_{seed}_{sample_seed}"
                inputs = [
                    root / "manifest.json", parent.TARGETS, parent.TRAIN,
                    REALONLY, model_folder(root, arm, seed) / "best.pt",
                ]
                if not p.stage_begin(folder, inputs):
                    continue
                rows = []
                for target_index, target in enumerate(targets):
                    e.seed_all(sample_seed * 1000 + target_index)
                    sequences = base_ev.sample(
                        model, "gate", target["reference"], spec["samples_per_target"],
                        spec, device,
                    )
                    scores = base_ev.ap_scores(evaluator, sequences, device)
                    rows += ours_eval.candidate_rows(
                        sequences, scores, target, arm, seed, sample_seed, spec,
                        train_sequences, novelty,
                    )
                ours_eval.write_arm(
                    folder, inputs, rows, arm, seed, sample_seed, targets, spec
                )
            del model
    summarize(root)


def summarize(root: Path) -> None:
    bind(root)
    pool_rows = []
    inputs = [root / "manifest.json"]
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            for sample_seed in SAMPLE_SEEDS:
                folder = root / "generation" / f"{arm}_{seed}_{sample_seed}"
                p.verified_stage(folder)
                rows = p.read_csv(folder / "candidates.csv")
                if len(rows) != 600:
                    raise ValueError(f"Wrong candidate count: {folder}")
                saved = p.read_json(folder / "metrics.json")
                inputs += [folder / "completed.json", folder / "candidates.csv", folder / "metrics.json"]
                computed = pilot_core.pool_metrics(rows)
                for key, value in computed.items():
                    if not math.isclose(float(saved[key]), float(value), rel_tol=0, abs_tol=1e-12):
                        raise ValueError(f"Metric mismatch for {key}: {folder}")
                pool_rows.append(saved)
    fields = (
        "sequence_condition_hit_rate", "AP_proxy_MAE", "five_descriptor_MAE",
        "strict_novel_sequence_condition_count",
        "strict_novel_joint_condition_AP_count",
    )
    by_seed, summary = [], []
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            selected = [r for r in pool_rows if r["method"] == arm and r["train_seed"] == seed]
            if len(selected) != 3:
                raise ValueError(f"Incomplete sampling grid: {arm}/{seed}")
            by_seed.append({
                "arm": arm, "train_seed": seed,
                **{key: statistics.mean(float(r[key]) for r in selected) for key in fields},
            })
        for key in fields:
            values = [float(r[key]) for r in by_seed if r["arm"] == arm]
            summary.append({
                "arm": arm, "metric": key, "mean": statistics.mean(values),
                "SD_between_training_seeds": statistics.stdev(values),
                "n_training_seeds": 3, "sampling_seeds_per_training_seed": 3,
                "raw_candidates_per_pool": 600,
            })
    output = root / "summary"
    if not p.stage_begin(output, inputs):
        return
    p.write_csv(output / "metrics_by_pool.csv", pool_rows)
    p.write_csv(output / "metrics_per_training_seed.csv", by_seed)
    p.write_csv(output / "metrics_summary.csv", summary)
    p.write_csv(output / "historical_100_epoch_audit.csv", historical_audit())
    p.stage_finish(output, (
        output / "metrics_by_pool.csv", output / "metrics_per_training_seed.csv",
        output / "metrics_summary.csv", output / "historical_100_epoch_audit.csv",
    ))
    print(f"New RealOnly-scored comparison: {output / 'metrics_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("check", "smoke", "train-static", "train-dynamic",
                         "train-film", "evaluate", "summarize")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.mode == "check":
        preflight()
        print_audit()
        print("PASS: frozen inputs and source histories verified; no files written")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the pepmorph5070 environment")
    device = torch.device(args.device)
    if args.mode == "smoke":
        preflight()
        smoke(device)
        print("PASS: smoke test completed; no files written")
    elif args.mode.startswith("train-"):
        train(args.output, {
            "train-static": "static_ext",
            "train-dynamic": "dynamic_ext",
            "train-film": "film",
        }[args.mode], device)
    elif args.mode == "evaluate":
        evaluate(args.output, device)
    elif args.mode == "summarize":
        preflight()
        summarize(args.output)


if __name__ == "__main__":
    main()
