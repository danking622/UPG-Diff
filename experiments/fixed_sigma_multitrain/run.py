"""Run the formal matched-variance Fixed-sigma + Dynamic control."""
from __future__ import annotations

import argparse
import sys

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def runtime(torch, device):
    return {"python": sys.version, "executable": sys.executable,
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    print("Checking frozen posterior caches, reference pools and held-out targets...", flush=True)
    parent, bindings, code_hashes = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec(parent, bindings, code_hashes, smoke)
    if args.mode == "check":
        print("PASS: frozen three-seed protocol and 27 reference pools verified.")
        print("Formal new work: 3 fixed-sigma generators; no posterior retraining.")
        print("TRAIN_SEEDS=42/123/2026; SAMPLE_SEEDS=51/52/53; 600 per pool.")
        return

    import torch
    from . import evaluation, training

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the pepmorph5070 GPU environment")
    device = torch.device(args.device)
    current_runtime = runtime(torch, device)
    if current_runtime != p.read_json(c.KEY / "runtime.json"):
        raise ValueError("Runtime differs from frozen formal comparison")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        completed = c.SMOKE / "completed.json"
        if not completed.is_file():
            raise RuntimeError("Run scripts\\run_fixed_sigma_multitrain.cmd smoke first")
        if p.read_json(c.SMOKE / "study.json")["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; use a new versioned study")
        if p.read_json(c.SMOKE / "runtime.json") != current_runtime:
            raise ValueError("Runtime changed after smoke")
        p.verify_hashes(p.read_json(completed)["summary"])

    with study_lock(root):
        c.bind_study(root, spec)
        if (root / "runtime.json").exists():
            if p.read_json(root / "runtime.json") != current_runtime:
                raise ValueError("Runtime changed during study")
        else:
            p.dump(root / "runtime.json", current_runtime)
        evaluation.prepare_protocol(root, spec)
        if args.stage in ("all", "train"):
            training.train_all(root, spec, device)
            if args.stage == "train":
                print("TRAINING COMPLETE. Run scripts\\run_fixed_sigma_multitrain.cmd evaluate")
                return
        training.verify_training(root, spec)
        evaluation.generate(root, spec, device)
        evaluation.summarize(root, spec)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke, "train_seeds": spec["train_seeds"],
            "posterior_seeds": spec["posterior_seeds"],
            "sample_seeds": spec["sample_seeds"],
            "new_posterior_runs": 0, "new_generator_runs": spec["new_generator_runs"],
            "target_split": "held-out test",
            "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
