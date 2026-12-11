"""Entry point for the final Ours-UP missing-rate experiment."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def runtime(torch, device):
    return {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    print("Checking nested masks, frozen checkpoints, independent targets and source bindings...", flush=True)
    fixed, old, pilot, main_spec, test, bindings, code_hashes, audit = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec((fixed, old, pilot, main_spec, test), bindings, code_hashes, audit, smoke)
    if args.mode == "check":
        print("PASS: 10/30/50/70 masks are nested; reusable checkpoints and held-out targets verified.")
        print("Formal run uses TRAIN_SEED=42 only and trains 7 new models, each for 100 epochs.")
        print("Epoch numbers are optimization passes, not additional seeds.")
        return

    import torch
    from . import training
    from . import evaluation

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    current_runtime = runtime(torch, device)
    if current_runtime != fixed["runtime"]:
        raise ValueError("Runtime differs from the frozen parent studies")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_ours_up_missing_rate.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes or p.read_json(c.SMOKE / "runtime.json") != current_runtime:
            raise ValueError("Code/runtime changed after smoke")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])

    with study_lock(root):
        c.bind_study(root, spec)
        if (root / "runtime.json").exists():
            if p.read_json(root / "runtime.json") != current_runtime:
                raise ValueError("Runtime changed during this study")
        else:
            p.dump(root / "runtime.json", current_runtime)
        evaluation.prepare_protocol(root, spec)
        if args.stage in ("all", "train"):
            training.train_all(root, spec, device)
            if args.stage == "train":
                print("TRAINING COMPLETE. Run scripts\\run_ours_up_missing_rate.cmd evaluate", flush=True)
                return
        training.verify_training(root, spec)
        evaluation.generate(root, spec, device)
        evaluation.summarize(root, spec)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke, "training_seed": 42, "rates": spec["rates"],
            "sample_seeds": spec["sample_seeds"], "new_training_runs": spec["new_training_runs"],
            "target_split": "held-out test", "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

