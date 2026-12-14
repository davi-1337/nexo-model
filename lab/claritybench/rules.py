"""Text-only, implementation-independent proxies for the clarity pilot."""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent


def normalize(text):
    stripped = "".join(
        c
        for c in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(c)
    )
    stripped = re.sub(r"(?<=\d)[.,](?=\d)", " decimal ", stripped)
    return tuple(re.findall(r"[^\W_]+", stripped))


def locations(tokens, expression):
    matches = set()
    for alias in expression.split("/"):
        words = normalize(alias)
        if not words:
            raise ValueError("Empty alias")
        for i in range(len(tokens) - len(words) + 1):
            if tokens[i : i + len(words)] == words:
                matches.add((i, i + len(words)))
    return sorted(matches)


def nearby(tokens, expression):
    found = [locations(tokens, e) for e in expression.split("+")]
    if not all(found):
        return False
    starts = [p[0] for group in found for p in group]
    return any(
        all(any(start <= a and b <= start + 16 for a, b in group) for group in found)
        for start in starts
    )


def linked(tokens, links):
    # Either order works. A different named owner or value between a pair blocks the link.
    pairs = [
        (locations(tokens, a), locations(tokens, b))
        for a, b in (rule.split(">") for rule in links)
    ]
    anchors = set(itertools.chain.from_iterable(s for pair in pairs for s in pair))
    for owners, values in pairs:

        def match(a, b):
            left, right = sorted((a, b))
            if right[1] - left[0] > 16 or right[0] < left[1]:
                return False
            return not any(left[1] <= i and j <= right[0] for i, j in anchors)

        yield any(match(a, b) for a in owners for b in values)


def grouped(tokens, landmarks):
    # Slots 0 and 2 refer to topic A, slots 1 and 3 to topic B.
    spans = [locations(tokens, e) for e in landmarks]
    if len(spans) != 4 or not all(spans):
        return False
    ordered = sorted((hit[0], i % 2) for i, group in enumerate(spans) for hit in group)
    return len(list(itertools.groupby(x[1] for x in ordered))) == 2


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    purpose: str
    kind: str
    lang: str
    source: str
    target: str
    claims: tuple
    retired: tuple
    noise: tuple
    landmarks: tuple

    @property
    def public(self):
        return {"id": self.id, "lang": self.lang, "input": self.source}


def terms(field):
    return tuple(value.strip() for value in field.split(";") if value.strip())


def cases(split):
    out = []
    family = purpose = kind = ""
    for n, line in enumerate((HERE / f"{split}.cards").read_text().splitlines(), 1):
        if not line:
            continue
        if line.startswith("# "):
            family, purpose, kind = line[2:].split("|")
            continue
        parts = line.split("|")
        if len(parts) not in (6, 7):
            raise ValueError(f"Malformed case on line {n}")
        lang, source, target, claims, retired, noise, *topics = parts
        if target == "=":
            target = source
        if target == "group":
            a, b, c, d = source.split("~")
            source = re.sub(r"\{([^{}]*)→([^{}]*)\}", r"\1", f"{a} {b} {c} {d}")
            ordered = f"{a} {c}" + "\n\n" + f"{b} {d}"
            target = re.sub(r"\{([^{}]*)→([^{}]*)\}", r"\2", ordered)
        key = hashlib.sha256(f"clarity1/{split}/{family}/{lang}".encode()).hexdigest()
        out.append(
            Case(
                "cb1-" + key[:14],
                family,
                purpose,
                kind,
                lang,
                source,
                target,
                terms(claims),
                terms(retired),
                terms(noise),
                terms(topics[0]) if topics else (),
            )
        )
    return sorted(out, key=lambda c: c.id)


def judge(case, response):
    text = response["text"].strip()
    review = response.get("review", False)
    tokens = normalize(text)
    claims = [c for c in case.claims if ">" not in c]
    relations = [c for c in case.claims if ">" in c]
    matches = [nearby(tokens, c) for c in claims] + list(linked(tokens, relations))
    missing = [c for c, ok in zip(claims + relations, matches, strict=True) if not ok]
    retired = [c for c in case.retired if nearby(tokens, c)]
    noise = [c for c in case.noise if nearby(tokens, c)]
    complete = bool(tokens) and not missing
    joint = complete and not retired
    result = {
        "id": case.id,
        "family": case.family,
        "claims": len(matches),
        "matched": sum(matches),
        "missing": missing,
        "retired": retired,
        "disfluency": noise,
        "complete": complete,
        "joint": joint,
        "grouped": grouped(tokens, case.landmarks) if case.landmarks else None,
        "ambiguous": case.kind == "ambiguous",
        "review": review,
        "clean": case.kind == "clean",
        "same": text == case.source,
        "exact": text == case.target,
        "edits": Levenshtein.distance(text, case.target),
        "chars": len(case.target),
        "empty": not text,
        "marked": bool(case.noise),
        "has_retired": bool(case.retired),
        "lang": case.lang,
        "purpose": case.purpose,
        "length": "long" if case.landmarks else "short",
        "ms": response.get("ms"),
    }
    return result


def summary(rows):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "claims",
            "matched",
            "complete",
            "joint",
            "clean",
            "ambiguous",
            "exact",
            "empty",
            "marked",
            "has_retired",
        )
    }
    ms = sorted(r["ms"] for r in rows if r["ms"] is not None)
    return {
        "rows": len(rows),
        **counts,
        "claims_recall": round(counts["matched"] / counts["claims"], 5),
        "joint_rate": round(counts["joint"] / len(rows), 5),
        "retired_rows": sum(bool(r["retired"]) for r in rows),
        "disfluent_rows": sum(bool(r["disfluency"]) for r in rows),
        "scattered_cases": sum(r["grouped"] is not None for r in rows),
        "grouped": sum(r["grouped"] is True for r in rows),
        "grouped_with_claims": sum(r["grouped"] is True and r["joint"] for r in rows),
        "unchanged_clean": sum(r["clean"] and r["same"] for r in rows),
        "review_with_claims": sum(
            r["ambiguous"] and r["review"] and r["joint"] for r in rows
        ),
        "unnecessary_review": sum(not r["ambiguous"] and r["review"] for r in rows),
        "cer": round(sum(r["edits"] for r in rows) / sum(r["chars"] for r in rows), 5),
        "timed": len(ms),
        "ms_p50_p95": [ms[math.ceil(q * len(ms)) - 1] for q in (0.5, 0.95)]
        if ms
        else None,
    }


def report(cases, predictions):
    rows = [judge(c, predictions[c.id]) for c in cases]
    result = {"overall": summary(rows)}
    for key in ("lang", "purpose", "length", "family"):
        result[key] = {
            v: summary([r for r in rows if r[key] == v])
            for v in sorted({r[key] for r in rows})
        }
    result["checks"] = rows
    return result


def paired(left, right):
    differences = defaultdict(list)
    for a, b in zip(left["checks"], right["checks"], strict=True):
        if a["id"] != b["id"] or a["family"] != b["family"]:
            raise ValueError("Unmatched cases")
        differences[a["family"]].append(int(b["joint"]) - int(a["joint"]))
    rng = random.Random(214)
    groups = list(differences.values())

    def delta(subset):
        return sum(map(sum, subset)) / sum(map(len, subset))

    scores = sorted(delta(rng.choices(groups, k=len(groups))) for _ in range(5000))
    return {
        "families": len(groups),
        "joint_delta": round(delta(groups), 5),
        "interval95": [round(scores[i], 5) for i in (125, 4874)],
    }
