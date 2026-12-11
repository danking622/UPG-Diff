"""Run A/B/C pilot. New training: two arms, one seed, 100 epochs each."""
import argparse
import ast
import sys
from pathlib import Path

from . import core as c
from experiments.fixed_missing_labels import protocol as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "pilot"))
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    for path in Path(__file__).parent.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print("Checking frozen parent caches, Gate-r1 checkpoint, and source bindings...", flush=True)
    original, hashes = c.verify_inputs()
    spec = c.make_spec(original, hashes, args.mode == "smoke")
    if args.mode == "check":
        print("PASS: read-only content/syntax checks; no tensor/model load or output writes.")
        print("Pilot: TRAIN_SEED=42 only; B and C each 100 epochs; A reuses Gate-r1.")
        print("All A/B/C resampled on 24 VALIDATION targets, 25 candidates/target, SAMPLE_SEEDS=48,49,50.")
        return
    import torch
    from experiments.fixed_missing_labels.run import study_lock
    from experiments.fixed_missing_labels import engine as e
    from . import training as t, evaluation as ev

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the original pepmorph5070 environment")
    device = torch.device(args.device)
    runtime = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
               "cuda_runtime": torch.version.cuda, "device": str(device),
               "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if runtime != original["runtime"]:
        raise ValueError(f"Runtime differs from frozen A baseline. Current={runtime}; expected={original['runtime']}")
    root = c.SMOKE if spec["smoke"] else c.FULL
    if not spec["smoke"]:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Complete smoke before pilot; run scripts\\run_ap_uncertainty_pilot.cmd smoke")
        previous = p.read_json(c.SMOKE / "study.json")
        if previous["frozen_inputs"] != hashes or p.read_json(c.SMOKE / "runtime.json") != runtime:
            raise ValueError("Smoke inputs/code/runtime differ from pilot")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["summary"])
    with study_lock(root):
        if (root / "study.json").exists():
            if p.read_json(root / "study.json") != spec or p.read_json(root / "runtime.json") != runtime:
                raise ValueError("Study changed; refusing mixed or stale results")
        else:
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError("Unbound nonempty result folder")
            p.dump(root / "study.json", spec)
            p.dump(root / "runtime.json", runtime)
        ev.prepare(root, spec)
        # Confirm A and its historic validation criterion BEFORE any new training.
        compatibility = root / "compatibility"
        if p.stage_begin(compatibility, [root / "study.json", root / "runtime.json", c.R1 / "models/gate_42/best.pt", c.R1 / "cache/valid.pt"]):
            a_spec = dict(spec, baseline_reuse=True)
            model = t.load_model(root, a_spec, "mean", device)
            data = e.load(c.R1 / "cache/valid.pt")
            actual, _ = e.token_epoch(model, "gate", data, original, device, original["validation_noise_seed"])
            ck = e.load(c.R1 / "models/gate_42/best.pt")
            expected = ck["history"][-1]["valid"]
            if actual["masked_tokens"] != expected["masked_tokens"] or abs(actual["masked_token_ce"]-expected["masked_token_ce"]) > 1e-6 or abs(actual["masked_AA_accuracy"]-expected["masked_AA_accuracy"]) > 1e-7:
                raise ValueError(f"A baseline replay failed: actual={actual}, expected={expected}")
            p.dump(compatibility / "report.json", {"A_validation_replay": True, "actual": actual, "expected": expected})
            p.stage_finish(compatibility, [compatibility / "report.json"])
            del model, data, ck
        if args.stage in ("all", "train"):
            for method in c.METHODS:
                t.train(root, spec, method, device)
            if args.stage == "train":
                print("Training complete. Run the same mode with --stage evaluate.", flush=True)
                return
        for method in c.METHODS:
            if not (method == "mean" and spec["baseline_reuse"]):
                p.verified_stage(root / f"models/{method}_42")
        ev.tokens(root, spec, device)
        ev.generate(root, spec, device)
        ev.summarize(root, spec)
        p.verify_hashes(hashes)
        p.dump(root / "completed.json", {"smoke": spec["smoke"], "training_seed": 42,
               "new_training_runs": 3 if spec["smoke"] else 2, "evaluation_split": "validation",
               "summary": p.fingerprints((root / "summary").glob("*"))})
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
