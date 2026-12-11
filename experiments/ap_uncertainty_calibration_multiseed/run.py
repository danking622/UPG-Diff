"""Run held-out multi-seed AP uncertainty calibration and Figure 4 generation."""
from __future__ import annotations

import argparse
import sys

from experiments.fixed_missing_labels import protocol as p
from experiments.fixed_missing_labels.run import study_lock
from . import core as c


def runtime(torch, device):
    import numpy
    import pandas
    return {
        "python": sys.version,
        "executable": sys.executable,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    print("Checking frozen posterior checkpoints, identical held-out tests and paired identity ablation...", flush=True)
    bindings, code_hashes, audit = c.verify_inputs()
    if args.mode == "check":
        print("PASS: three formal posterior checkpoints and the held-out test protocol are valid.")
        print(f"Test rows={audit['test_rows']}; observed AP={audit['observed_test_AP']}; exact train/test overlap=0.")
        print("This workflow is inference-only: no posterior or generator will be retrained.")
        return

    import torch
    from . import evaluation

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the pepmorph5070 environment")
    device = torch.device(args.device)
    smoke = args.mode == "smoke"
    root = c.SMOKE if smoke else c.FULL
    spec = c.make_spec(bindings, code_hashes, audit, smoke)
    current_runtime = runtime(torch, device)

    if not smoke:
        if not (c.SMOKE / "completed.json").is_file():
            raise RuntimeError("Run scripts\\run_ap_uncertainty_calibration_multiseed.cmd smoke first")
        smoke_spec = p.read_json(c.SMOKE / "study.json")
        if smoke_spec["code_hashes"] != code_hashes:
            raise ValueError("Code changed after smoke; rerun smoke in a new versioned directory")
        if p.read_json(c.SMOKE / "runtime.json") != current_runtime:
            raise ValueError("Runtime changed between smoke and full evaluation")
        p.verify_hashes(p.read_json(c.SMOKE / "completed.json")["outputs"])

    with study_lock(root):
        c.bind_study(root, spec)
        runtime_path = root / "runtime.json"
        if runtime_path.exists():
            if p.read_json(runtime_path) != current_runtime:
                raise ValueError("Runtime changed during the study")
        else:
            p.dump(runtime_path, current_runtime)

        evaluation.predict_all(root, spec, device)
        evaluation.summarize(root, spec)
        p.verify_hashes(bindings)
        outputs = {
            **p.fingerprints([c.prediction_path(root, seed) for seed in c.TRAIN_SEEDS]),
            **p.fingerprints((root / "summary").glob("*")),
        }
        p.dump(root / "completed.json", {
            "smoke": smoke,
            "train_seeds": list(c.TRAIN_SEEDS),
            "observed_test_AP_per_seed": int(spec["smoke_rows"] or spec["observed_test_AP"]),
            "split": "held-out test",
            "generator_retraining": False,
            "study_sha256": p.digest(root / "study.json"),
            "outputs": outputs,
        })
        print(f"DONE: {root / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
