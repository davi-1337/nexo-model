"""Check both Compose partitions against the frozen Clarity protocol on CPU."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("lab/compose", "lab/corpus", ".")]
import benchmark
import build
import data
import rules


def audit():
    if Path.cwd() != ROOT:
        raise ValueError("Run in nexo-model")
    expected = json.loads((rules.HERE / "preflight.json").read_text())["benchmark"]
    if benchmark.identity() != expected:
        raise ValueError("Benchmark changed")
    files = ["data.py", "english.tsv", "portuguese.tsv", "validation.tsv"]
    hashes = {name: benchmark.digest(data.HERE / name) for name in files}
    rows = dict(zip(("train", "dev"), data.split(), strict=True))
    result = {
        "benchmark": expected,
        "compose": hashes,
        "compose_splits": {
            name: {"pairs": len(items), "sha256": data.digest(items)}
            for name, items in rows.items()
        },
        "method": "Both sides against both sides, normalized exact, shared 10-word span, RapidFuzz ratio >=90, first match per Compose field.",
        "checks": {},
        "collisions": 0,
    }
    for part in ("dev", "test"):
        cases = rules.cases(part)
        guard = build.Guard()
        for case in cases:
            guard.add([case.source, case.target])
        for split, items in rows.items():
            counts = Counter(
                guard.hit([row[key]]) for row in items for key in ("input", "target")
            )
            counts.pop(None, None)
            result["checks"][f"compose_{split}_vs_clarity_{part}"] = {
                "clarity_pairs": len(cases),
                "compose_fields": len(items) * 2,
                **{issue: counts[issue] for issue in ("exact", "span", "near")},
            }
            result["collisions"] += sum(counts.values())
    if hashes != {name: benchmark.digest(data.HERE / name) for name in files}:
        raise ValueError("Compose changed while auditing")
    return result


if __name__ == "__main__":
    report = audit()
    benchmark.dump(benchmark.LOCAL / "audit-compose.json", report)
    print(json.dumps(report, sort_keys=True))
    sys.exit(int(bool(report["collisions"])))
