"""Serial paired replay of the public adapter and the default review checks."""

import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mlx.core as mx

from fonlume import MODELS, validate
from v2edit import nanbeige as n
from v2edit.lookahead import preview
from v2edit.metrics import paired, score
from v2edit.review import review
from v2edit.rewrite import DATA


def summary(xs):
    return {
        f"p{p}": round(sorted(xs)[math.ceil(len(xs) * p / 100) - 1], 2)
        for p in [50, 95, 99]
    }


def main():
    if Path.cwd() != ROOT:
        raise SystemExit("Run at the repository root")
    destination = ROOT / ".local/v2/editbench/e5.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    folder = ROOT / ".local/v2/released/edit"
    validate(folder, MODELS["edit"][1])
    n.verify()
    n.DIGEST = MODELS["edit"][1]["adapters.safetensors"]
    n.PROFILES["tuned"] = (n.BASE, folder)
    model, tok = n.open_model("tuned")
    setup = time.monotonic() - start
    rows = n.read("test")
    if Counter(r["lang"] for r in rows) != {"pt": 36, "en": 36, "mixed": 36}:
        raise ValueError("Expected three matched language buckets")
    runs = {"serial": n.suggest, "preview": preview}
    times = {k: [] for k in [*runs, "guarded"]}
    pred = {k: [] for k in [*runs, "copy", "guarded"]}
    reason = []
    for method in runs.values():
        method(model, tok, "One, um, two.")
    for i, row in enumerate(rows):
        source = row["input"]
        pred["copy"].append(source)
        for k in list(runs) if i % 2 == 0 else list(reversed(runs)):
            start = time.monotonic()
            generated = runs[k](model, tok, source)
            times[k].append(1000 * (time.monotonic() - start))
            pred[k].append(generated)
            if k == "preview":
                answer = review(source, generated)
                times["guarded"].append(1000 * (time.monotonic() - start))
                pred["guarded"].append(answer["suggestion"])
                reason.append(answer["reason"])
        if (i + 1) % 18 == 0:
            print("completed", i + 1, flush=True)
    measurements = {}
    for field in ["all", "lang", "category"]:
        for group in sorted({r[field] for r in rows}) if field != "all" else ["all"]:
            ids = [i for i, r in enumerate(rows) if field == "all" or r[field] == group]
            subset = [rows[i] for i in ids]
            point = {
                k: score(subset, [v[i] for i in ids])
                for k, v in pred.items()
                if k != "serial"
            }
            if field != "category":
                point["ms"] = {
                    k: summary([v[i] for i in ids]) for k, v in times.items()
                }
            measurements.setdefault(field, {})[group] = point
    report = {
        "schema": 1,
        "model": MODELS["edit"][0],
        "adapter_sha256": n.DIGEST,
        "input_sha256": n.sha(DATA / "test.jsonl"),
        "machine": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "mlx_peak_bytes": mx.get_peak_memory(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "guard_sha256": n.sha(ROOT / "v2edit/review.py"),
        "limit": n.LIMIT,
        "load_verify_s": round(setup, 3),
        "sum_ms": {k: round(sum(v), 3) for k, v in times.items()},
        "differences": sum(
            x != y for x, y in zip(pred["serial"], pred["preview"], strict=True)
        ),
        "review_reasons": Counter(reason),
        "measurements": measurements,
        "exact_vs_copy": {
            k: paired(rows, pred["copy"], pred[k]) for k in ("preview", "guarded")
        },
    }
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(measurements["all"]["all"], report["differences"])
    if report["differences"]:
        raise ValueError(
            "Serial and lookahead diverged. Inspect before claiming parity."
        )


if __name__ == "__main__":
    main()
