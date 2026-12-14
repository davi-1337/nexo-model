"""Reproduce the anonymous preflight before exposing any test inputs."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "lab/corpus")]
import benchmark
import build
import rules
import sources

import corpus
import corpus2

TOKENIZERS = {
    ".local/q3/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ".local/v2/nanbeige/base/tokenizer.json": "a002676e923776f5a59d21320d667920e732000f7762fb72e6be6e911790e060",
}


def old_material():
    sources.prepare()
    guard, reserved = build.benchmark()
    path = sources.OUT / "manifest.json"
    sources.verify(
        path, "9daf9c99a8f285b117adba32bdd0df1951c3fe41e7dee9392c29ac13268699b8"
    )
    manifest = json.loads(path.read_text())
    if reserved != manifest["quarantine"]:
        raise ValueError("Historic evaluation pool changed")
    fingerprints = {"manifest": benchmark.digest(path)}
    previous = 0
    for subset, meta in manifest["files"].items():
        file = sources.OUT / (subset + ".jsonl")
        sources.verify(file, meta["sha256"])
        fingerprints[subset] = meta["sha256"]
        for row in map(json.loads, file.read_text().splitlines()):
            guard.add([row["input"], row["target"], *row["negatives"]])
            previous += 1
    for row in [
        *corpus.rows("train", corpus.TRAIN, [18] * 3),
        *corpus2.make_rows("train"),
    ]:
        guard.add([row["verbatim"], *row["alternatives"], *row.get("negatives", [])])
        previous += 1
    return guard, {
        "checksums": fingerprints,
        "reserved": sum(reserved.values()),
        "additional": previous,
    }


def validate(items, guard):
    seen = defaultdict(list)
    for c in items:
        seen[c.family].append(c)
    if len({c.id for c in items}) != len(items):
        raise ValueError("Repeated case")
    for variants in seen.values():
        if sorted(c.lang for c in variants) != ["en", "mixed", "pt"]:
            raise ValueError("Invalid family")
        family = []
        for case in variants:
            for raw in (case.source, case.target):
                issue = guard.hit([raw])
                if issue:
                    raise ValueError(f"{case.id} contamination {issue}")
                family.append(raw)
            if not case.claims or case.purpose not in ("message", "prompt"):
                raise ValueError(f"{case.id} incomplete")
            for reference, text in ((False, case.source), (True, case.target)):
                row = rules.judge(case, {"text": text})
                if (
                    not row["complete"]
                    or (reference and not row["joint"])
                    or (case.landmarks and row["grouped"] != reference)
                    or (reference and row["disfluency"])
                    or (not reference and bool(row["retired"]) != bool(case.retired))
                ):
                    raise ValueError(f"{case.id} inconsistent rules")
        guard.add(family)


def audit():
    guard, history = old_material()
    dev, test = (rules.cases(part) for part in ("dev", "test"))
    if len(test) < 60 or {c.family for c in dev} & {c.family for c in test}:
        raise ValueError("Incorrect sampling plan")
    validate(dev + test, guard)
    lengths = {}
    for name, digest in TOKENIZERS.items():
        path = ROOT / name
        sources.verify(path, digest)
        tok = Tokenizer.from_file(str(path))
        sizes = [len(tok.encode(c.source, add_special_tokens=False).ids) for c in test]
        if sum(x > 96 for x in sizes) < 12 or any(
            (n > 96) != bool(c.landmarks) for c, n in zip(test, sizes, strict=True)
        ):
            raise ValueError("Length bands violated")
        lengths[name] = {
            "sha256": digest,
            "min": min(sizes),
            "max": max(sizes),
            "over_96": sum(x > 96 for x in sizes),
        }
    result = {
        "benchmark": benchmark.identity(),
        "previous": history,
        "tokenizers": lengths,
        "dev": len(dev),
        "test": len(test),
        "families": len({c.family for c in test}),
        "language": Counter(c.lang for c in test),
        "purpose": Counter(c.purpose for c in test),
        "claims": sum(len(c.claims) for c in test),
        "collisions": 0,
    }
    benchmark.dump(benchmark.LOCAL / "audit.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    audit()
