"""Select a fixed checkpoint by development loss, without opening test predictions."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def choose(kind, folders):
    by_voice = kind == "speech"
    reference = None
    runs = []
    for root in folders:
        path = root / "report.json"
        doc = json.loads(path.read_text())
        ident, snapshots = doc["identity"], doc["history"]
        dev = (
            ident["data"]["dev.jsonl"]
            if by_voice
            else ident["data"]["splits"]["dev"]["source_sha256"]
        )
        if reference is None:
            reference = dev, ident["base"]
        elif reference != (dev, ident["base"]):
            raise ValueError("Mismatched development fold or base")
        if (
            not doc["complete"]
            or snapshots[-1]["step"] != ident["steps"]
            or not all(math.isfinite(r["objective"]) for r in snapshots)
            or len({r["step"] for r in snapshots}) != len(snapshots)
        ):
            raise ValueError("Incomplete run")
        best = min(snapshots, key=lambda r: (r["objective"], r["step"]))
        if best != doc["best"]:
            raise ValueError("Inconsistent checkpoint")
        files = {"adapter.safetensors": best["sha256"]} if by_voice else best["files"]
        for name, expected in files.items():
            file = root / str(best["step"]) / name
            if Path(name).name != name or digest(file) != expected:
                raise ValueError("Weight mismatch")
        runs.append(
            {
                "method": root.name,
                "trainable": ident["trainable"],
                "step": best["step"],
                "objective": best["objective"],
                "report_sha256": digest(path),
                "files": files,
            }
        )
    if len({r["method"] for r in runs}) != len(runs):
        raise ValueError("Duplicate methods")
    winner = min(runs, key=lambda r: (r["objective"], r["trainable"]))
    return {
        "kind": kind,
        "dev_sha256": reference[0],
        "selected": winner["method"],
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("speech", "editor"))
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = choose(args.kind, args.folders)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["selected"], file=sys.stdout)
