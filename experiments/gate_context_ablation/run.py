"""Run the formal UPG-Diff timestep/layer gate-input ablation."""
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
    parent, bindings, code = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec(parent, bindings, code, smoke)
    if args.mode == "check":
        print("PASS: frozen posterior caches, targets, UPG-Diff pools and code verified.")
        print("New formal jobs: six generators (No-time/No-layer × three training seeds).")
        print("No posterior retraining; 18 new pools plus nine reused UPG-Diff pools.")
        return

    import torch
    from . import evaluation, training

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the pepmorph5070 GPU environment")
    device = torch.device(args.device)
    current = runtime(torch, device)
    if current != p.read_json(c.key.FULL / "runtime.json"):
        raise ValueError("Runtime differs from frozen UPG-Diff comparison")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        done = c.SMOKE / "completed.json"
        if not done.is_file():
            raise RuntimeError("Run scripts\\run_gate_context_ablation.cmd smoke first")
        if p.read_json(c.SMOKE / "study.json")["code_hashes"] != code:
            raise ValueError("Code changed since smoke; run smoke again before formal study")
        if p.read_json(c.SMOKE / "runtime.json") != current:
            raise ValueError("Runtime changed since smoke")
        p.verify_hashes(p.read_json(done)["summary"])

    with study_lock(root):
        c.bind_study(root, spec)
        if (root / "runtime.json").exists():
            if p.read_json(root / "runtime.json") != current:
                raise ValueError("Runtime changed during study")
        else:
            p.dump(root / "runtime.json", current)
        evaluation.prepare_protocol(root, spec)
        if args.stage in ("all", "train"):
            training.train_all(root, spec, device)
            if args.stage == "train":
                print("TRAINING COMPLETE. Run scripts\\run_gate_context_ablation.cmd evaluate")
                return
        training.verify_training(root, spec)
        evaluation.generate(root, spec, device)
        evaluation.summarize(root, spec)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke, "train_seeds": spec["train_seeds"],
            "sample_seeds": spec["sample_seeds"],
            "new_generator_runs": spec["new_generator_runs"],
            "new_posterior_runs": 0,
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
