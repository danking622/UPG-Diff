"""Entry point for formal three-training-seed missing-rate robustness."""
from __future__ import annotations

import argparse
import sys

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def runtime(torch, device):
    return {
        "python": sys.version,
        "executable": sys.executable,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    print("Checking nested masks, frozen parents, independent targets and candidate grids...", flush=True)
    fixed, missing, multitrain, test, bindings, code_hashes, audit = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec((fixed, missing, multitrain, test), bindings, code_hashes, audit, smoke)
    if args.mode == "check":
        print("PASS: 30/50/70% masks are nested and all frozen parent results are verified.")
        print("Formal new work: 4 posterior models + 8 generators; existing seed-42 and 50% arms are reused.")
        print("TRAIN_SEEDS=42/123/2026; SAMPLE_SEEDS=51/52/53.")
        return

    import torch
    from . import evaluation
    from . import training

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    current_runtime = runtime(torch, device)
    if current_runtime != fixed["runtime"]:
        raise ValueError("Runtime differs from the frozen parent studies")
    root = c.SMOKE if smoke else c.FULL

    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_ours_up_missing_rate_multitrain.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; rerun smoke in a new versioned result directory")
        if p.read_json(c.SMOKE / "runtime.json") != current_runtime:
            raise ValueError("Runtime changed after smoke")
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
                print("TRAINING COMPLETE. Run scripts\\run_ours_up_missing_rate_multitrain.cmd evaluate", flush=True)
                return
        training.verify_training(root, spec)
        evaluation.generate(root, spec, device)
        evaluation.summarize(root, spec)
        p.verify_hashes(bindings)
        p.dump(root / "completed.json", {
            "smoke": smoke,
            "rates": spec["rates"],
            "train_seeds": spec["train_seeds"],
            "posterior_seeds": spec["posterior_seeds"],
            "sample_seeds": spec["sample_seeds"],
            "new_posterior_runs": spec["new_posterior_runs"],
            "new_generator_runs": spec["new_generator_runs"],
            "target_split": "held-out test",
            "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints((root / "summary").glob("*")),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
