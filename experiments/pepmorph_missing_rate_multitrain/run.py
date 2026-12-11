"""User-run entry point for the PepMorph missing-rate completion experiment."""
from __future__ import annotations

import argparse

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from experiments.pepmorph_baseline import engine as pep_engine
from . import core as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Formal training batch size; omit to reuse the 50% PepMorph value")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    print("Checking nested masks, frozen PepMorph protocol, targets and RealOnly evaluator...", flush=True)
    base, bindings, code_hashes, audit = c.verify_inputs()
    smoke = args.mode == "smoke"
    root = c.SMOKE if smoke else c.FULL
    saved_batch = (p.read_json(root / "study.json")["batch_size"]
                   if (root / "study.json").exists() and args.batch_size is None else args.batch_size)
    spec = c.make_spec(base, bindings, code_hashes, audit, smoke, saved_batch)
    if args.mode == "check":
        print("PASS: 10/30/50/70% masks are nested and frozen inputs are verified.")
        print("Formal new work: 9 PepMorph trainings + 27 candidate pools; 50% reuses 3 models/9 pools.")
        print("No model was loaded and no file was written.")
        return

    import torch
    from . import evaluation, training
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    current_runtime = pep_engine.runtime(device)
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_pepmorph_missing_rate_multitrain.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        smoke_done = p.read_json(c.SMOKE / "completed.json")
        if smoke_spec["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; rerun smoke with a new result version")
        p.verify_hashes(smoke_done["summary"])

    with study_lock(root):
        c.bind_study(root, spec)
        if (root / "runtime.json").exists():
            if p.read_json(root / "runtime.json") != current_runtime:
                raise ValueError("Runtime changed during this study")
        else:
            p.dump(root / "runtime.json", current_runtime)
        if args.stage in ("all", "train"):
            training.train_all(root, spec, device)
            if args.stage == "train":
                print("TRAINING COMPLETE. Run the evaluate stage.", flush=True)
                return
        training.verify_training(root, spec)
        evaluation.generate(root, spec, device)
        evaluation.summarize(root, spec, device)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke, "rates": spec["rates"],
            "train_seeds": spec["train_seeds"], "sample_seeds": spec["sample_seeds"],
            "new_training_runs": spec["new_training_runs"],
            "new_candidate_pools": spec["new_candidate_pools"],
            "reused_50_percent_candidate_pools": spec["reused_50_percent_candidate_pools"],
            "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

