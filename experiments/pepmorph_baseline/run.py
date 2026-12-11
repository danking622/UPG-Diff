"""User-run entry point; check mode imports no tensor runtime and writes nothing."""
from __future__ import annotations
import argparse
import contextlib
import os
import re
from . import core as c

p = c.p


@contextlib.contextmanager
def exclusive(root):
    """OS-released advisory lock: crashes never leave an unrecoverable PID lock."""
    stream = (root/"run.lock").open("a+b")
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "full"))
    parser.add_argument("--stage", choices=("all", "train", "generate", "summarize"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Set before starting a new study; omitted resumes its frozen batch size")
    parser.add_argument("--name", default="pepmorph_baseline_v1", help="New output name for any changed configuration")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        raise ValueError("--name must be a simple result-directory name")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    print("Checking frozen data, targets, upstream sources, and reusable reference results...", flush=True)
    parent, bindings = c.preflight()
    root = p.ROOT/"results"/(args.name + ("_smoke" if args.mode == "smoke" else ""))
    if args.mode == "check":
        for candidate in (root, root.with_name(root.name+"_smoke")):
            if (candidate/"study.json").exists():
                saved = p.read_json(candidate/"study.json")
                p.verify_hashes(saved["frozen_inputs"])
                expected = c.specification(parent, bindings, saved["smoke"], saved["batch_size"])
                if saved != expected:
                    raise ValueError("Existing study is stale relative to current code/protocol")
        print("PASS: read-only preflight; no torch import, model load, training, generation, or output writes.", flush=True)
        return
    batch_size = args.batch_size
    if batch_size is None and (root/"study.json").exists():
        batch_size = p.read_json(root/"study.json")["batch_size"]
    spec = c.specification(parent, bindings, args.mode == "smoke", batch_size)
    if not spec["smoke"]:
        smoke = root.with_name(root.name+"_smoke")
        smoke_spec = p.read_json(smoke/"study.json") if (smoke/"study.json").exists() else None
        if not smoke_spec or not (smoke/"completed.json").exists():
            raise RuntimeError("First complete the smoke workflow successfully for the same --name")
        p.verify_hashes(smoke_spec["frozen_inputs"])
        smoke_done = p.read_json(smoke/"completed.json")
        if not smoke_done["smoke"] or smoke_spec["frozen_inputs"] != bindings or smoke_done["source_sha256"] != p.digest(smoke/"study.json"):
            raise ValueError("Smoke belongs to different code/data")
        p.verify_hashes(smoke_done["summary"])
        p.verified_stage(smoke/"summary")
    # Runtime imported only after all pure-Python prechecks and smoke gating.
    import torch
    from . import engine as e, workflow as w
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the active conda environment; no silent CPU fallback.")
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    c.bind(root, spec)
    with exclusive(root):
        now = e.runtime(device)
        if (root/"runtime.json").exists():
            if p.read_json(root/"runtime.json") != now:
                raise ValueError("Runtime changed. Resume with the same environment/device.")
        else:
            p.dump(root/"runtime.json", now)
        if args.stage in ("all", "train"):
            e.train_all(root, spec, device)
        if args.stage in ("all", "generate"):
            w.generate(root, spec, device)
        if args.stage in ("all", "summarize"):
            w.summarize(root, spec)
        p.verify_hashes(spec["frozen_inputs"])


if __name__ == "__main__":
    main()
