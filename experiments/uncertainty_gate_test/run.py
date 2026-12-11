"""Run frozen A-F generation on deterministic held-out test targets."""
import argparse
import ast
import sys
from pathlib import Path

from experiments.fixed_missing_labels import protocol as p
from . import core as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "test"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    for path in Path(__file__).parent.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print("Checking frozen A-F checkpoints, train/test split, evaluator and source bindings...", flush=True)
    original, _, factorial_study, hashes, code_hashes = c.verify_inputs()
    smoke = args.mode == "smoke"
    spec = c.make_spec(original, hashes, code_hashes, smoke)
    if args.mode == "check":
        print("PASS: read-only checks; no test target access through model, no training, sampling or writes.")
        print("Formal test: frozen A-F, 24 held-out targets, 25 candidates/target, sampling seeds 51/52/53.")
        return

    import torch
    from experiments.fixed_missing_labels.run import study_lock
    from . import evaluation as ev
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate pepmorph5070")
    device = torch.device(args.device)
    runtime = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
               "cuda_runtime": torch.version.cuda, "device": str(device),
               "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if runtime != factorial_study["runtime"]:
        raise ValueError("Runtime differs from frozen A-F training study")
    root = c.SMOKE if smoke else c.FULL
    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_uncertainty_gate_test.cmd smoke before formal test")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes or p.read_json(c.SMOKE / "runtime.json") != runtime:
            raise ValueError("Code/runtime changed after smoke")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])
    with study_lock(root):
        if (root / "study.json").exists():
            if p.read_json(root / "study.json") != spec or p.read_json(root / "runtime.json") != runtime:
                raise ValueError("Study changed; refusing stale or mixed test results")
        else:
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError("Unbound nonempty test result directory")
            p.dump(root / "study.json", spec)
            p.dump(root / "runtime.json", runtime)
        ev.prepare(root, spec, device)
        ev.generate(root, spec, device)
        ev.summarize(root, spec)
        p.verify_hashes(hashes)
        p.dump(root / "completed.json", {"smoke": smoke, "training_performed": False,
               "training_seed": 42, "sample_seeds": spec["sample_seeds"], "target_split": "test",
               "summary": p.fingerprints((root / "summary").glob("*"))})
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
