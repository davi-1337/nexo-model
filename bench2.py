"""Paired, deterministic diagnostics for the v2 text editor protocol."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

from rapidfuzz.distance import Levenshtein

from corpus2 import LANG, ROOT, make_rows

# Count differences against the intended text. A drift alarm is a request for
# inspection, not an adjudicated error. Keep names and flags case-sensitive.
MARKERS = {
    "negation": r"\b(?:não|nunca|nem|sem|jamais|no|not|never|without|\w+['’]t)\b",
    "hedge": r"\b(?:acho|talvez|parece|pode|might|may|could|probably|perhaps)\b",
    "condition": r"\b(?:se|só|somente|apenas|unless|if|only|provided)\b",
    "number": r"(?:R?\$\s*)?\d+(?:[.,]\d+)?%?",
    "question": r"\?",
    "fragment": r"…|\.{3}",
}
TOKENS = re.compile(r"--[\w-]+|\w+(?:['’]\w+)*")


def tokenize(text):
    return TOKENS.findall(text)


def score(row, output):
    actual = output["text"]
    review = output["review"]
    if not isinstance(actual, str) or type(review) is not bool:
        raise ValueError("Each prediction requires text and a boolean review flag")
    alts = row["alternatives"]
    dist, ref = min((Levenshtein.distance(actual, t) / len(t), t) for t in alts)
    words, gold = tokenize(actual), tokenize(ref)
    alarms = set()
    if not words:
        alarms.add("empty")
    if any(words == tokenize(foil) for foil in row["negatives"]):
        alarms.add("foil")
    if row["review_required"] and not review:
        alarms.add("unresolved")
    for kind, pattern in MARKERS.items():
        if re.findall(pattern, ref.casefold()) != re.findall(pattern, actual.casefold()):
            alarms.add(kind)
    if row["language"] == "mixed":
        source = row["verbatim"]
        for span in row["spans"]:
            if span["language"] != "en":
                continue
            fragment = source[span["start"]:span["end"]]
            if fragment in ref and fragment not in actual:
                alarms.add("switch")
    if row["category"] == "vocabulary" and words != gold:
        alarms.add("identifier")
    # Full reference equality tests exact scope, including which values survive
    # a multiple repair. Never give a pass just for keeping the final number.
    repair = row["category"] in {"repair","multiple","delayed"} and row["verbatim"] != ref
    if repair and words != gold:
        alarms.add("repair")
    return dict(id=row["id"], group=row["group"], language=row["language"],
                category=row["category"], distance=dist, exact=actual == ref,
                edit_required=row["verbatim"] != ref, repair=repair, review=review,
                needs_review=row["review_required"], lexical_drift=words != gold,
                alarms=sorted(alarms), silent_alarm=bool(alarms) and not review)


def paired(rows, baseline, seed=42, samples=5000):
    if not rows or samples < 100:
        raise ValueError("Need at least one pair and 100 resamples")
    base = {r["id"]:r for r in baseline}
    if len(rows) != len(base) or set(base) != {r["id"] for r in rows}:
        raise ValueError("Missing or duplicate IDs")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["distance"]-base[row["id"]]["distance"])
    rng = random.Random(seed)
    names = sorted(groups)
    values = []
    for _ in range(samples):
        values.append(statistics.fmean(value for name in rng.choices(names,k=len(names))
                                       for value in groups[name]))
    values.sort()
    return dict(groups=len(groups), delta=statistics.fmean(v for g in groups.values() for v in g),
                low=values[int(0.025*samples)], high=values[int(0.975*samples)])


def evaluate(rows, outputs, baseline=None):
    if len(outputs) != len(rows) or set(outputs) != {r["id"] for r in rows}:
        raise ValueError("All prediction IDs must match exactly")
    scores = [score(r, outputs[r["id"]]) for r in rows]
    reports = {}
    for lang in LANG:
        sub = [s for s in scores if s["language"] == lang]
        if not sub:
            continue
        def total(key):
            return sum(bool(r[key]) for r in sub)
        result = dict(n=len(sub), mean=statistics.fmean(r["distance"] for r in sub),
                      exact=total("exact"), lexical_drift=total("lexical_drift"),
                      review=total("review"), needs_review=total("needs_review"),
                      alarms=total("alarms"), silent_alarm=total("silent_alarm"),
                      repairs=total("repair"), repaired_exact=sum(r["repair"] and r["exact"] for r in sub),
                      changed_clean=sum(not r["edit_required"] and not r["exact"] for r in sub),
                      clean=len(sub)-total("edit_required"),
                      missed_review=sum(r["needs_review"] and not r["review"] for r in sub),
                      by_alarm={k:sum(k in r["alarms"] for r in sub)
                                for k in sorted({a for r in sub for a in r["alarms"]})})
        if baseline is not None:
            result["paired"] = paired(sub,[b for b in baseline if b["language"]==lang])
        reports[lang] = result
    return reports, scores


def unique(pairs):
    mapped = dict(pairs)
    if len(mapped) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return mapped


def load_predictions(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def rows_for(split, frozen=None):
    if split == "dev":
        return make_rows("dev")
    if not frozen or not re.fullmatch("[0-9a-f]{64}", frozen):
        raise ValueError("Provide the SHA-256 of frozen prediction bytes")
    if split == "bench":
        return make_rows("bench")
    raise ValueError(split)



def compare_swift(digest):
    """Recompile only a frozen export, then open the public benchmark."""
    import portable
    source = portable.DEST / "Dizfio.swift"
    if digest != portable.hashfile(source):
        raise ValueError("Different Swift export. Freeze the correct source digest.")
    binary = portable.compile_swift([source],"bench2")
    rows = make_rows("bench")
    baseline = None
    for method in ("all","rules","trained"):
        result = portable.run(binary,[r["verbatim"] for r in rows],method)
        outputs = {r["id"]:pred for r,pred in zip(rows,result,strict=True)}
        report,scores = evaluate(rows,outputs,baseline)
        if method == "all":
            baseline = scores
        path = ROOT / f"{method}-bench.json"
        path.write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
        print(method,portable.hashfile(path),json.dumps(report,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions",type=Path,nargs="?")
    p.add_argument("--baseline",type=Path)
    p.add_argument("--split",choices=["dev","bench"],default="dev")
    p.add_argument("--frozen",help="SHA-256 of frozen predictions JSON, required on public benchmark")
    p.add_argument("--failures",action="store_true")
    p.add_argument("--swift",help="SHA-256 of the Swift source to compile for the public benchmark")
    args = p.parse_args()
    if args.swift:
        if args.predictions or args.baseline or args.frozen or args.failures or args.split != "dev":
            p.error("--swift runs its own frozen comparison and takes no other flags")
        compare_swift(args.swift)
        raise SystemExit
    if args.split != "dev" and (args.predictions is None or
            hashlib.sha256(args.predictions.read_bytes()).hexdigest() != args.frozen):
        p.error("Benchmark requires an explicit, matching prediction digest")
    rows = rows_for(args.split,args.frozen)
    identity = {r["id"]:dict(text=r["verbatim"],review=False) for r in rows}
    baseline = load_predictions(args.baseline) if args.baseline else identity
    predictions = load_predictions(args.predictions) if args.predictions else identity
    _, base = evaluate(rows,baseline)
    report, scores = evaluate(rows,predictions,base)
    print(json.dumps(report,indent=2))
    if args.failures:
        for row, s in zip(rows,scores):
            if s["alarms"]:
                print(json.dumps([s["id"],s["alarms"],row["alternatives"],
                                  predictions[s["id"]]["text"]],ensure_ascii=False))
