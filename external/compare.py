"""Diagnostic overlap and paired score uncertainty on the released 374 examples."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import quantiles
import sys

from rapidfuzz import fuzz, process

from external.evaluate import ROOT, checked, digest, records
from cleanup import read_train


def norm(s):
    return " ".join(s.casefold().split())


def overlap(rows, training, field, key):
    """Report aggregate overlap. Do not output any row text or identifier."""
    candidates = [norm(r[key]) for r in training]
    known = set(candidates)
    matched = exact = empty = 0
    for r in rows:
        v = norm(r[field])
        if not v:
            empty += 1
        elif v in known:
            exact += 1
        elif process.extractOne(v, candidates, scorer=fuzz.ratio, score_cutoff=90):
            matched += 1
    return dict(empty=empty, exact_nonempty=exact, similar_nonexact=matched)


def keyed(records_, ids, field):
    predictions = {}
    for r in records_:
        if r["id"] in predictions or not isinstance(r.get(field), str):
            raise ValueError("Duplicate or invalid prediction")
        predictions[r["id"]] = r[field]
    if predictions.keys() != ids:
        raise ValueError("Unknown or missing IDs")
    return predictions


def frozen(path, sha, ids, field):
    if not sha or digest(path) != sha:
        raise ValueError("Frozen prediction hash required")
    return keyed([json.loads(line) for line in path.read_bytes().splitlines() if line], ids, field)


def interval(entries, repetitions=10000):
    # Group sums preserve pairing, including unbalanced persona sizes.
    groups = defaultdict(list)
    for persona, difference in entries:
        groups[persona].append(difference)
    lumps = [(sum(group), len(group)) for group in groups.values()]
    rng = random.Random(20261213)
    draws = []
    for _ in range(repetitions):
        sample = rng.choices(lumps, k=len(lumps))
        draws.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
    q = quantiles(draws, n=40, method="inclusive")
    return dict(groups=len(groups), delta_pp=round(100 * sum(d for _, d in entries)/len(entries), 2),
                low=round(q[0], 2), high=round(q[-1], 2))


def paired(rows, a, b):
    n = len(rows)
    fields = [("retained", True, "exact"), ("correct_edits", False, "exact"), ("damage", None, "damaged")]
    for name, clean, key in fields:
        pairs = []
        for r, x, y in zip(rows, a, b, strict=True):
            if r["id"] != x["id"] or r["id"] != y["id"] or x["identity"] != y["identity"]:
                raise ValueError("Scorer order drift")
            if clean is None or x["identity"] == clean:
                pairs.append((r["persona"], int(x[key])-int(y[key])))
        if n == 0 or not pairs:
            raise ValueError("Empty comparison")
        print(name, interval(pairs), flush=True)


def by_length(scored):
    bands = {"under_50": "<50", "50_199": "50-199", "200_499": "200-499",
             "500_plus": "500+", "800_plus": "500+"}
    results = {}
    for label in dict.fromkeys(bands.values()):
        group = [r for r in scored if bands[r["bucket"]] == label]
        clean = [r for r in group if r["identity"]]
        edits = [r for r in group if not r["identity"]]
        results[label] = {
            "retained": (sum(r["exact"] for r in clean), len(clean)),
            "correct_edits": (sum(r["exact"] for r in edits), len(edits)),
            "damage": (sum(r["damaged"] for r in group), len(group)),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, help="One JSON object per line, fields id and text")
    parser.add_argument("--frozen", help="SHA-256 for the complete prediction file")
    args = parser.parse_args()
    if bool(args.predictions) != bool(args.frozen):
        parser.error("pass both --predictions and --frozen")
    for name in ["score_comparison.py", "classify_diff.py"]:
        checked(name)
    sys.path.insert(0, str(ROOT.resolve()))
    from score_comparison import score_one
    sys.path.pop(0)
    rows = records("heldout-374.jsonl")
    train, dev = read_train()
    for label, sample in [("fit", train), ("validation", dev)]:
        print(label, len(sample), "shared personas", len({r["persona"] for r in sample} & {r["persona"] for r in rows}))
        print(label, "input", overlap(rows, sample, "input", "input"), flush=True)
        print(label, "reference", overlap(rows, sample, "expected", "output"), flush=True)
    ids = {r["id"] for r in rows}
    if len(ids) != 374:
        raise ValueError("Unexpected test size")
    systems = {"copy": {r["id"]: r["input"] for r in rows},
               "flow-ft": keyed(records("compare/flow-ft.jsonl"), ids, "output")}
    local = [
        ("C", "DizFIO_C.jsonl", "ec7518e6189205b9393731aabc0bd5c340da221682da7e74bda0ed8d5170af63"),
        ("ungated", "Ungated.jsonl", "0c39d89988819348d447a748ad7e6a0ec83dd1c17c5ea1bd24b2b859c3a9af0f"),
    ]
    for name, file, sha in local:
        systems[name] = frozen(ROOT / file, sha, ids, "output")
    comparisons = [("C", "copy"), ("C", "ungated"), ("C", "flow-ft")]
    if args.predictions:
        systems["additional"] = frozen(args.predictions, args.frozen, ids, "text")
        comparisons.extend([("additional", "C"), ("additional", "flow-ft")])
    graded = {}
    for name, outputs in systems.items():
        result = score_one(rows, outputs)
        print(name, "retained", result["passthrough"]["hits"], "edited", result["edit"]["hits"],
              "damage", result["damage"]["rows"], flush=True)
        graded[name] = result["per_row"]
        for band, rates in by_length(graded[name]).items():
            print(name, band, rates)
    for a, b in comparisons:
        print(a, "minus", b)
        paired(rows, graded[a], graded[b])


if __name__ == "__main__":
    main()
