"""Run the frozen, unified Ours-UP main baseline comparison."""
from __future__ import annotations

import argparse
import platform
import sys

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    print("Checking frozen checkpoints, held-out targets, evaluator and source bindings...", flush=True)
    fixed, mask, pep, pilot, test, bindings, code_hashes = c.verify_inputs()
    if args.mode == "check":
        print("PASS: five seed-42 checkpoints and frozen independent-test protocol verified; no model load or writes.")
        print("Formal grid: 5 methods x 3 sampling seeds x 24 targets x 25 candidates = 9000 scored rows.")
        print("Only 7200 rows are newly sampled; 1800 frozen Ours-UP rows are reused exactly.")
        return

    # Torch is deliberately imported before numpy/pandas-heavy evaluation modules.
    import torch
    from . import evaluation as ev

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    runtime = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
               "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda, "device": str(device),
               "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    reference_runtime = test["runtime"]
    for key in ("python", "executable", "torch", "cuda_runtime", "device", "GPU"):
        if runtime[key] != reference_runtime[key]:
            raise ValueError(f"Runtime differs from frozen Ours-UP test ({key})")

    smoke = args.mode == "smoke"
    root = c.SMOKE if smoke else c.FULL
    spec = c.make_spec((fixed, mask, pep, pilot, test), bindings, code_hashes, smoke)
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_ours_up_main_comparison.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes or p.read_json(c.SMOKE / "runtime.json") != runtime:
            raise ValueError("Code/runtime changed after smoke")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])

    with study_lock(root):
        if (root / "study.json").exists():
            if p.read_json(root / "study.json") != spec or p.read_json(root / "runtime.json") != runtime:
                raise ValueError("Study settings changed; refusing stale or mixed outputs")
        else:
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError("Unbound nonempty output directory")
            p.dump(root / "study.json", spec)
            p.dump(root / "runtime.json", runtime)
        ev.prepare(root, spec)
        ev.generate(root, spec, device)
        ev.summarize(root, spec)
        p.verify_hashes(bindings)
        summary_files = list((root / "summary").glob("*"))
        p.dump(root / "completed.json", {
            "smoke": smoke,
            "training_performed": False,
            "train_seeds": [42],
            "sample_seeds": spec["sample_seeds"],
            "target_split": "held-out test",
            "newly_sampled_methods": list(c.METHODS if smoke else c.METHODS[:-1]),
            "reused_frozen_method": None if smoke else "ours_up",
            "study_sha256": p.digest(root / "study.json"),
            "summary": p.fingerprints(summary_files),
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()

