"""Run the single-seed uncertainty-assignment x gate-form factorial screen."""
import argparse
import ast
import sys
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from . import core as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "pilot"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    for path in Path(__file__).parent.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    smoke = args.mode == "smoke"
    print("Checking frozen A/B/C pools, caches, targets, checkpoints and source bindings...", flush=True)
    original, reference_study, hashes, code_hashes = c.verify_inputs(smoke if args.mode != "check" else False)
    spec = c.make_spec(original, reference_study, hashes, code_hashes, smoke)
    if args.mode == "check":
        print("PASS: read-only syntax/content checks; no model load, training, sampling or output writes.")
        print("New arms: D shuffled+dynamic, E posterior+static, F shuffled+static; TRAIN_SEED=42 only.")
        print("A/B/C are frozen references. Formal grid: 24 targets x 25 candidates x 3 sample seeds.")
        return

    import torch
    from experiments.fixed_missing_labels.run import study_lock
    from . import evaluation as ev, training as t
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the original pepmorph5070 environment")
    device = torch.device(args.device)
    runtime = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
               "cuda_runtime": torch.version.cuda, "device": str(device),
               "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if runtime != p.read_json(c.reference_root(smoke) / "runtime.json"):
        raise ValueError("Runtime differs from frozen A/B/C study")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_uncertainty_gate_factorial.cmd smoke before formal training")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes or p.read_json(c.SMOKE / "runtime.json") != runtime:
            raise ValueError("Code/runtime changed after smoke")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])
    with study_lock(root):
        if (root / "study.json").exists():
            if p.read_json(root / "study.json") != spec or p.read_json(root / "runtime.json") != runtime:
                raise ValueError("Study changed; refusing mixed results")
        else:
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError("Unbound nonempty result directory")
            p.dump(root / "study.json", spec)
            p.dump(root / "runtime.json", runtime)
        ev.prepare(root, spec)
        if args.stage in ("all", "train"):
            for method in c.NEW_METHODS:
                t.train(root, spec, method, device)
            if args.stage == "train":
                print("Training complete. Run the evaluate command.", flush=True)
                return
        for method in c.NEW_METHODS:
            p.verified_stage(root / f"models/{method}_42")
        ev.tokens(root, spec, device)
        ev.generate(root, spec, device)
        ev.summarize(root, spec)
        p.verify_hashes(hashes)
        p.dump(root / "completed.json", {"smoke": smoke, "training_seed": 42,
               "new_training_runs": 3, "evaluation_split": "validation",
               "summary": p.fingerprints((root / "summary").glob("*"))})
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
