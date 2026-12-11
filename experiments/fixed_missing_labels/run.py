"""CLI: check is read-only; smoke and full have separate, immutable study roots."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys

from . import protocol as p


def dependencies():
    local = sorted(Path(__file__).parent.glob("*.py"))
    source = [p.ROOT/name for name in p.SOURCE_FILES]
    data = [p.ROOT/f"data/processed/{s}.csv" for s in ("train", "valid", "test")]
    checkpoints = [p.ROOT/p.study_spec()[k] for k in ("pretrain", "AP_evaluator")]
    return [*local, *source, *data, *checkpoints]


def check():
    for name in ("torch", "numpy", "pandas"):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"Missing dependency: {name}. Use the project conda environment.")
    for path in dependencies():
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    counts, sets = {}, {}
    for split in ("train", "valid", "test"):
        rows = [r for r in p.read_csv(p.ROOT/f"data/processed/{split}.csv") if 1 <= p.number(r, "length") <= 10]
        sequence_set = set()
        observed = 0
        for row in rows:
            p.sanitize(row, set())
            if row["peptide"] in sequence_set:
                raise ValueError(f"Duplicate in {split}: {row['peptide']}")
            sequence_set.add(row["peptide"])
            observed += int(float(row["has_ap"]))
        counts[split] = {"sequences": len(rows), "observed_AP": observed}
        sets[split] = sequence_set
        if split == "train":
            hidden = p.missing_sequences(rows, .5, p.study_spec()["mask_seed"])
            counts[split]["permanently_hidden_AP"] = len(hidden)
            for length in range(5, 11):
                n = sum(int(float(r["has_ap"])) and r["peptide"] not in hidden and len(r["peptide"]) == length for r in rows)
                if n < 4:
                    raise ValueError(f"Insufficient visible target rows for length {length}")
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if sets[a] & sets[b]:
            raise ValueError(f"Exact overlap: {a}/{b}")
    print(counts, flush=True)
    print("PASS: source syntax, dependencies and dataset protocol. No tensor/model load, training, sampling or output writes.")
    print("Checkpoint dimensions/state dictionaries are checked during smoke. Historical pretraining/evaluator independence is not certified here.")


@contextmanager
def study_lock(study):
    study.mkdir(parents=True, exist_ok=True)
    with (study/"run.lock").open("a+b") as f:
        f.seek(0, 2)
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another process is already running this study.") from exc
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "prepare", "posterior", "train", "evaluate"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.mode == "check":
        check()
        return
    import torch
    from . import engine as e
    from . import evaluation as ev

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    study = p.ROOT/("results/fixed_missing_labels_v1_smoke" if args.mode == "smoke" else "results/fixed_missing_labels_v1")
    spec = p.study_spec(args.mode == "smoke")
    spec["frozen_inputs"] = p.fingerprints(dependencies())
    spec["runtime"] = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
                       "cuda_runtime": torch.version.cuda, "device": str(device),
                       "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if args.mode == "full":
        smoke = p.ROOT/"results/fixed_missing_labels_v1_smoke"
        if not (smoke/"completed.json").exists():
            raise RuntimeError("Run the smoke workflow successfully before starting the formal study.")
        smoke_spec = p.read_json(smoke/"study.json")
        if smoke_spec["frozen_inputs"] != spec["frozen_inputs"] or smoke_spec["runtime"] != spec["runtime"]:
            raise ValueError("Smoke was completed with different inputs/code/runtime; validate the current version first.")
        p.verify_hashes(p.read_json(smoke/"completed.json")["summary"])
    with study_lock(study):
        if (study/"study.json").exists():
            if p.read_json(study/"study.json") != spec:
                raise ValueError("Frozen inputs/settings/runtime changed. Refusing to mix runs; create a separately versioned study.")
        else:
            if any(x.name != "run.lock" for x in study.iterdir()):
                raise ValueError("Existing unbound study files; refuse to adopt them.")
            p.dump(study/"study.json", spec)
        print(f"Study: {study}; device={device}; smoke={spec['smoke']}", flush=True)
        print("Fixed 50% of originally observed training AP hidden; SA disabled; generator auxiliary AP loss disabled.", flush=True)
        p.prepare(study, spec)
        if args.stage == "prepare":
            return
        if args.stage in ("all", "posterior", "train"):
            e.fit_posterior(study, spec, device)
            e.make_cache(study, spec, device)
        if args.stage == "posterior":
            return
        if args.stage in ("all", "train"):
            p.verified_stage(study/"cache")
            for seed in spec["train_seeds"]:
                for method in p.METHODS:
                    e.train_generator(study, spec, method, seed, device)
            if args.stage == "train":
                return
        # No test inference until the full requested training grid has finished.
        p.verified_stage(study/"cache")
        p.verified_stage(study/"posterior")
        for seed in spec["train_seeds"]:
            for method in p.METHODS:
                p.verified_stage(study/f"models/{method}_{seed}")
        ev.diagnostics(study, spec, device)
        ev.generation(study, spec, device)
        ev.summarize(study, spec)
        p.verify_hashes(spec["frozen_inputs"])
        p.dump(study/"completed.json", {"smoke": spec["smoke"], "training_runs": len(spec["train_seeds"])*len(p.METHODS),
                                      "summary": p.fingerprints(list((study/"summary").glob("*")))})
        print(f"DONE: {study / 'summary/report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
