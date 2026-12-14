"""Cross-check raw and normalized text on both sides of every example pair."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from prepare import CACHE, EXPECTED, reference, sha


def normalized(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def shingles(words):
    return {words[i : i + 4] for i in range(len(words) - 3)}


def pair(row):
    for field in ("target", "output", "reference", "expected"):
        if field in row:
            return row["input"], row[field]
    raise ValueError("No gold text in record")


class Index:
    """Exhaustive Jaccard >= 0.85 via an inverted four-word shingle index."""

    def __init__(self, records):
        self.raw, self.norm = set(), set()
        self.raw_pairs, self.inputs = set(), set()
        self.grams, self.postings = [], defaultdict(list)
        self.rows = 0
        for row in records:
            self.rows += 1
            value_pair = pair(row)
            self.raw_pairs.add(value_pair)
            self.inputs.add(value_pair[0])
            for text in value_pair:
                self.raw.add(text)
                value = normalized(text)
                if value in self.norm or not value:
                    continue
                self.norm.add(value)
                grams = shingles(value)
                if grams:
                    for gram in grams:
                        self.postings[gram].append(len(self.grams))
                    self.grams.append(grams)

    def test(self, text):
        value = normalized(text)
        marks = set()
        if text in self.raw:
            marks.add("raw")
        if not value:
            return marks | ({"nonlexical_collision"} if text in self.raw else set())
        if value in self.norm:
            marks.add("normalized")
        grams = shingles(value)
        if grams and value not in self.norm:
            candidates = Counter(idx for g in grams for idx in self.postings.get(g, ()))
            for idx, shared in candidates.items():
                union = len(grams) + len(self.grams[idx]) - shared
                if 100 * shared >= 85 * union:
                    marks.add("near_distinct")
                    break
        return marks

    def compare(self, refs):
        counts = Counter()
        for row in refs.values():
            src, label = pair(row)
            if (src, label) in self.raw_pairs:
                counts["identical_raw_pair"] += 1
            if src in self.inputs:
                counts["input_against_input_raw"] += 1
            x, y = self.test(src), self.test(label)
            for prefix, found in (("input", x), ("reference", y), ("either", x | y)):
                counts.update(prefix + "_" + f for f in found)
        return {
            "test_rows": len(refs),
            "matches_by_test_row": dict(sorted(counts.items())),
        }


def examine(paths):
    tests = {name: reference(name) for name in EXPECTED}
    report = {"against_training": {}, "between_benchmarks": {}}
    for path in paths:
        idx = Index(json.loads(line) for line in path.read_bytes().splitlines())
        key = f"{path.parent.name}/{path.name}"
        if key in report["against_training"]:
            raise ValueError("Distinct labels required for train splits")
        report["against_training"][key] = {
            "sha256": sha(path),
            "train_rows": idx.rows,
            "benchmarks": {name: idx.compare(test) for name, test in tests.items()},
        }
    for i, (name, refs) in enumerate(tests.items()):
        idx = Index(refs.values())
        for k, other in list(tests.items())[i + 1 :]:
            report["between_benchmarks"][f"{name}_against_{k}"] = idx.compare(other)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=CACHE / "overlap.json")
    args = parser.parse_args()
    report = examine(args.split)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(args.out)
