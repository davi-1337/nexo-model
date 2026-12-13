"""Nonsemantic automatic measures. Group paired comparisons at scenario level."""

import random
from collections import Counter

from rapidfuzz.distance import Levenshtein

from .actions import NEG, NUMBER


def reward(s, target, d):
    if s == d:
        return 0.0
    if not d.strip() or s == target:
        return -4.0
    if d == target:
        return 2.0
    corruption = any(
        p.findall(s) != p.findall(d) and p.findall(target) != p.findall(d)
        for p in (NUMBER, NEG)
    )
    distance = Levenshtein.distance(d, target) / max(1, Levenshtein.distance(s, target))
    return max(-4.0, min(0.0, 0.5 - distance - 2 * corruption))


def score(rows, preds):
    clean = keep = fix = wrong = delta = total = risk = empty = 0
    for row, d in zip(rows, preds, strict=True):
        s, t = row["input"], row["target"]
        clean += s == t
        keep += s == t == d
        fix += s != t and d == t
        wrong += s != t and d not in (s, t)
        delta += Levenshtein.distance(d, t)
        total += len(t)
        risk += any(
            p.findall(d) != p.findall(t) and p.findall(d) != p.findall(s)
            for p in (NUMBER, NEG)
        )
        empty += bool(s.strip() and not d.strip())
    return {
        "n": len(rows),
        "clean": clean,
        "keep": keep,
        "edit": len(rows) - clean,
        "fix": fix,
        "wrong": wrong,
        "number_or_negation": risk,
        "empty": empty,
        "cer": round(delta / max(total, 1), 6),
        "utility": fix - 4 * (clean - keep) - wrong,
    }


def paired(rows, before, after):
    groups = Counter()
    for row, a, b in zip(rows, before, after, strict=True):
        groups[row["family"]] += int(b == row["target"]) - int(a == row["target"])
    rng = random.Random(214)
    values = list(groups.values())
    boot = sorted(sum(rng.choices(values, k=len(values))) for _ in range(5000))
    return {
        "groups": len(values),
        "exact_gain": sum(values),
        "interval": [boot[125], boot[4874]],
    }
