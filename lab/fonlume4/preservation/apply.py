"""Apply a fixed verifier to public-test inputs and private predictions, without labels."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from omissions import Verifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from mac import pinned
from prepare import read, sha


def run(suite, weights, predictions, out):
    source = pinned(suite)
    rows = read(predictions)
    if rows.keys() != source.keys():
        raise ValueError("Mismatched ID set")
    verifier = Verifier.load(weights)
    changed = 0
    record = []
    start = time.perf_counter()
    for uid, row in rows.items():
        text = source[uid]["input"]
        draft = row["output"]
        if not isinstance(draft, str):
            raise TypeError("Expected string")
        selected = verifier.verify(text, draft)
        changed += int(selected != draft)
        record.append({"id": uid, "output": selected})
    elapsed = time.perf_counter() - start
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in record:
            print(json.dumps(row, ensure_ascii=False), file=f)
    return {
        "suite": suite,
        "rows": len(rows),
        "abstentions": changed,
        "elapsed_s": elapsed,
        "input_sha256": sha(predictions),
        "verifier_sha256": sha(weights),
        "output_sha256": sha(out),
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("dc", "kanso", "transfer"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(run(args.suite, args.weights, args.predictions, args.out), indent=2)
    )
