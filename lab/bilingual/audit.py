"""Check the release pair by pair. The optional exclusion index never feeds generation."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter

from build_pairs import EDITS, HERE, MARKERS, NAMES, OUT, QUANTITIES, SEED, WHEN, key

ROOT = HERE.parents[1]
SPLITS = {"train": "train.jsonl", "validation": "dev-strict.jsonl"}
DIGESTS = {
    "train": "c846cb5b663518dc4547c1943de2ec2a49e46bed284fef32f1734a6aa276b8f0",
    "validation": "702dac176cbf27bc064b9b0aad23381386c5a1a68395ebe925f2e57e6e3628fc",
}
SCENES = {
    s.split("|")[0]: s.split("|")
    for s in (HERE / "scenes.txt").read_text().splitlines()
    if s and not s.startswith("#")
}
NAMES_POOL = {k: set(x.split()) for k, x in NAMES.items()}
NUMBERS = set(" ".join(QUANTITIES).split())
NEGATION = {"não", "not", "won't", "can't", "don't"}
TOKEN = re.compile(r"\w+(?:'\w+)?")
PRIVATE = re.compile(r"@|://|www\.|[\\<>\x00-\x1f]|\d{5,}")
SLOTS = {
    lang: re.compile(" (?:" + "|".join(re.escape(t) for t in times.split("|")) + ")$")
    for lang, times in WHEN.items()
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def validate(row, split):
    require(set(row) == {"id", "lang", "family", "origin", "input", "target"}, "Schema")
    require(
        all(
            type(v) is str and v and v == v.strip() and not PRIVATE.search(v)
            for v in row.values()
        ),
        "Unexpected token or contact",
    )
    lang = row["lang"]
    require(lang in ("pt", "en"), "Language")
    dev = split == "validation"
    family = row["family"]
    require(family in SCENES and family.startswith("dev-") == dev, "Family")
    scene = SCENES[family]
    j = int(lang == "en")
    mode = row["origin"].removeprefix("original-cc0-")
    require(mode in EDITS and row["origin"] == "original-cc0-" + mode, "Origin")
    identifier = re.fullmatch(f"bi1-{family}-{lang}-(" + r"\d{4})r?", row["id"])
    require(identifier and EDITS[int(identifier[1]) % len(EDITS)] == mode, "Identifier")
    x, y = row["input"], row["target"]
    require(all(6 <= len(t.split()) <= 22 for t in [x, y]), "Length")
    require((x == y) == (mode == "clean") and y[-1] in ".?", "Copy or punctuation")
    if mode in {"number", "name", "time"}:
        # A withdrawn value and its spoken marker must account for the entire edit.
        hidden = {
            "time": WHEN[lang].split("|"),
            "name": NAMES["dev" if dev else lang].split(),
            "number": QUANTITIES[j].split(),
        }[mode]
        require(
            any(
                x.replace(old + ", " + cue + ", ", "", 1) == y
                for cue in MARKERS[j]
                if ", " + cue + ", " in x
                for old in hidden
            ),
            "Repair changed extra content",
        )
    action = scene[1 + j]
    condition = scene[5 + j]
    require(action in y and action in x, "Missing action")
    has_condition = y[:-1].endswith(" " + condition)
    require((condition in x) == has_condition, "Condition drift")
    head = y[:-1].removesuffix(" " + condition)
    match = SLOTS[lang].search(head)
    require(match and match[0] in x, "Missing or unsupported time")
    body = head[: match.start()]
    objects = scene[3 + j].split(",")
    if not j:
        objects = [s.split(" ", 1)[1] for s in objects]
    require(
        any(body.endswith(" " + s) and " " + s in x for s in objects), "Object drift"
    )
    source, target = (TOKEN.findall(t) for t in (x, y))
    pool = NAMES_POOL["dev" if dev else lang]
    src_names, dst_names = (
        {t.removesuffix("'s") for t in words} & pool for words in (source, target)
    )
    require(
        dst_names <= src_names and len(src_names - dst_names) == int(mode == "name"),
        "Name drift",
    )
    src_nums, dst_nums = (
        {t for t in words if t in NUMBERS or any(c.isdigit() for c in t)}
        for words in (source, target)
    )
    require(
        dst_nums <= src_nums and (mode in ("time", "number") or src_nums == dst_nums),
        "Number drift",
    )
    lower_x, lower_y = ({w.lower() for w in words} for words in (source, target))
    require(lower_x & NEGATION == lower_y & NEGATION, "Negation drift")
    return {
        "with_condition": int(has_condition),
        "with_name": int(bool(dst_names)),
        "with_number_or_clock_digits": int(bool(dst_nums)),
        "with_negation": int(bool(lower_y & NEGATION)),
        "questions": int(y.endswith("?")),
    }


def pairs(split):
    with (OUT / SPLITS[split]).open() as stream:
        for line in stream:
            yield json.loads(line)


def inspect():
    require(
        not (NAMES_POOL["pt"] | NAMES_POOL["en"]) & NAMES_POOL["dev"],
        "Name pool overlap",
    )
    seen, ids = set(), set()
    report = {}
    for split, name in SPLITS.items():
        path = OUT / name
        require(digest(path) == DIGESTS[split], "File changed")
        origins, counts, languages, families = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        lengths = {"input": Counter(), "target": Counter()}
        for row in pairs(split):
            counts.update(validate(row, split))
            text = {key(row[k]) for k in lengths}
            require(
                row["id"] not in ids and seen.isdisjoint(text),
                "Repeated row or cross-side match",
            )
            ids.add(row["id"])
            seen.update(text)
            origins[row["origin"]] += 1
            languages[row["lang"]] += 1
            families[row["family"]] += 1
            for k, hist in lengths.items():
                hist[len(row[k].split())] += 1
        n = 51200 if split == "train" else 512
        require(languages == {"en": n, "pt": n}, "Balance")
        require(
            set(families.values()) == {1600 if split == "train" else 256},
            "Family counts",
        )
        report[split] = {
            "sha256": DIGESTS[split],
            "rows": 2 * n,
            "families": len(families),
            "languages": languages,
            "edits": origins,
            "counts": counts,
            "whitespace_words": {
                k: {
                    "min": min(c),
                    "max": max(c),
                    "mean": round(sum(i * freq for i, freq in c.items()) / (2 * n), 3),
                }
                for k, c in lengths.items()
            },
        }
    return report


def exclusions():
    sys.path[:0] = [
        str(ROOT / folder) for folder in ("lab/claritybench", "lab/corpus", ".")
    ]
    import benchmark
    import build
    import rules
    import sources

    require(
        benchmark.identity()
        == json.loads((rules.HERE / "preflight.json").read_text())["benchmark"],
        "Clarity changed",
    )
    clarity = build.Guard()
    for part in ("dev", "test"):
        for card in rules.cases(part):
            clarity.add([card.source, card.target])
    sources.prepare()
    historical, counts = build.benchmark()
    for name in ("dev", "test", "barali-dev"):
        path = sources.OUT / (name + ".jsonl")
        expected = json.loads((sources.OUT / "manifest.json").read_text())["files"][
            name
        ]["sha256"]
        sources.verify(path, expected)
        for row in map(json.loads, path.read_text().splitlines()):
            historical.add([row["input"], row["target"], *row.get("negatives", [])])
            counts["corpus-" + name] += 1
    validation = build.Guard()
    collisions = Counter({"train_validation": 0, "clarity": 0, "historical": 0})
    for split in ("validation", "train"):
        for row in pairs(split):
            texts = [row["input"], row["target"]]
            if split == "validation":
                validation.add(texts)
            else:
                collisions["train_validation"] += bool(validation.hit(texts))
            collisions["clarity"] += bool(clarity.hit(texts))
            for text in map(build.normalize, texts):
                if text in historical.exact or any(
                    g in historical.shared for g in historical.grams(text)
                ):
                    collisions["historical"] += 1
                    break
    return {
        "matches": collisions,
        "historical_rows": sum(counts.values()),
        "method": "Normalized exact and shared 10-word sequences on both sides. RapidFuzz ratio >=90 also applied across splits and against Clarity.",
        "clarity_sha256": benchmark.digest(rules.HERE / "preflight.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclusions",
        action="store_true",
        help="Require local historical and Clarity files for contamination screening",
    )
    args = parser.parse_args()
    report = {
        "seed": SEED,
        "strict_validation_seed": SEED + 1,
        "license": "CC0-1.0",
        "splits": inspect(),
        "recipe": {
            f: digest(HERE / f)
            for f in ("scenes.txt", "build_pairs.py", "strict_dev.py", "audit.py")
        },
    }
    print(json.dumps(report["splits"], indent=2), flush=True)
    if args.exclusions:
        report["exclusions"] = exclusions()
        print(report["exclusions"], flush=True)
        require(
            not any(report["exclusions"]["matches"].values()), "Cross-corpus overlap"
        )
        (OUT / "audit.json").write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
