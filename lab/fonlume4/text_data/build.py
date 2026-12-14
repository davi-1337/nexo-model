"""Reconstruct training and model selection splits from four pinned public *train* files.

The only additional inputs are the two scenario files next to this script.
Run with the nexo-model Python environment. No evaluation files are opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from rapidfuzz import fuzz, process
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEST = ROOT / ".local/v4/text_data"
BASE = "https://huggingface.co/datasets/davia1337/"
UPSTREAM = {
    "dictation-cleanup": (
        (
            "https://raw.githubusercontent.com/AbhishekBarali/dictation-cleanup-dataset/"
            "a587a62960bc40b24c717c2524d03062c9208ffa/train-3337.jsonl"
        ),
        "044de2f7804fe9e0fa229a54ca5e3e77ac56763320c3130d6fab12b7e4706aa5",
        ".local/v2/corpus/raw/barali-train.jsonl",
        "CC-BY-4.0",
    ),
    "nexocorpus": (
        BASE
        + "NexoCorpus/resolve/fe7f43699d86acf4798b35aba59ae646fc4feb6a/v3/train.jsonl",
        "b7df26a5bd0a99c8ef63f5bb76b878e737c7856a9f76c43048a20edf64c22cf9",
        ".local/v2/public/corpus/v3/train.jsonl",
        "CC0-1.0",
    ),
    "messages": (
        BASE
        + "Fonlume-3-Messages/resolve/37d6454627150182a67e3d418b07f7fca2d2bc30/data/train.jsonl",
        "b409f6578017992d9e83e4c71a6ed10fb603778ac100c576a3b7fc0bcf059689",
        ".local/v2/hub3/messages/data/train.jsonl",
        "Apache-2.0",
    ),
    "field": (
        BASE
        + "Fonlume-3-Field-Messages/resolve/796925cf3bb5e32524a14e1caae28d22af0199ed/data/train.jsonl",
        "7fc269b8228e5ca5c8d611df17de3f42ebe2377661d97567cdfc105218b5c961",
        ".local/v2/hub3/fielddata/data/train.jsonl",
        "Apache-2.0",
    ),
}
TOK = (
    (
        "https://huggingface.co/Xylolabs/Nanbeige4.3-3B-MLX-4bit/resolve/"
        "ba34e6093c3b7342174bc1d9d10bb2f40cfec095/tokenizer.json"
    ),
    "a002676e923776f5a59d21320d667920e732000f7762fb72e6be6e911790e060",
    ".local/v2/nanbeige/base/tokenizer.json",
)
DEV_PERSONAS = ("p09", "p20", "p35", "p42")
MAX_PAIR_TOKENS = 4096 - 160
KEY = "contrast"
LANGS = ("pt", "en", "mixed")
PT = {
    "inline": [
        "quer dizer",
        "digo",
        "melhor",
        "na verdade",
        "corrigindo",
        "ou melhor",
        "desculpa",
        "não",
    ],
    "later": [
        "Corrigindo, eu quis dizer {a}, não {b}.",
        "Onde eu disse {b}, leia {a}.",
        "O certo é {a}, não {b}.",
        "Troca “{b}” por “{a}”.",
    ],
    "history": [
        "Antes estava escrito “{a}”. ",
        "A opção “{a}” foi descartada. ",
        "No primeiro rascunho dizia “{a}”. ",
        "O texto antigo dizia “{a}”. ",
    ],
    "or": " ou ",
}
EN = {
    "inline": [
        "sorry",
        "no",
        "actually",
        "make that",
        "I mean",
        "rather",
        "correction",
        "wait",
    ],
    "later": [
        'Change "{b}" to "{a}".',
        "I meant {a}, not {b}.",
        'Replace "{b}" with "{a}".',
        "Correction, {a} instead of {b}.",
    ],
    "history": [
        'The draft said "{a}". ',
        'We ruled out "{a}". ',
        'The old version said "{a}". ',
        'The original note reads "{a}". ',
    ],
    "or": " or ",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(name, spec, dest, fetch):
    url, expected, local = spec[:3]
    path = dest / "sources" / name
    if not path.exists() and (ROOT / local).is_file():
        path = ROOT / local
    if not path.exists() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=60) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if digest(tmp) != expected:
            raise ValueError(f"Bad download for {name}")
        tmp.replace(path)
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or invalid file {name}. Run with --fetch.")
    return path


def row(source, ref, family, language, category, x, y):
    assert isinstance(x, str) and isinstance(y, str)
    return {
        "id": source + "/" + str(ref),
        "input": x,
        "target": y,
        "category": category,
        "source": source,
        "group": source + "/" + family,
        "language": language,
    }


def tabular(name, separator):
    for number, line in enumerate((HERE / name).read_text().splitlines(), 1):
        if line and not line.startswith("#"):
            fields = line.split(separator)
            if any(not f or f.strip() != f for f in fields):
                raise ValueError(f"Malformed record at {name} line {number}")
            if fields[0] not in ("train", "dev"):
                raise ValueError("Invalid split")
            yield fields


def variants(pattern, locale, family):
    """Each lexical frame includes copies and repairs in opposite directions."""
    head, a, b, tail = re.fullmatch(
        r"([^{}]*)\{([^|{}]+)\|([^|{}]+)\}([^{}]*)", pattern
    ).groups()
    if a == b or not pattern.endswith((".", "?", "!")):
        raise ValueError(f"Invalid repair in {family}")
    # Reorder slot values by group to prevent a global first-value preference.
    seed = int(sha((family + locale).encode())[:10], 16)
    if seed % 2:
        a, b = b, a
    phrases = EN if locale == "en" else PT
    cue = phrases["inline"][(seed >> 1) % len(phrases["inline"])]
    later = phrases["later"][(seed >> 4) % len(phrases["later"])].format(a=a, b=b)
    history = phrases["history"][(seed >> 6) % len(phrases["history"])].format(a=a)
    old, clean = head + a + tail, head + b + tail
    alt = head + a + phrases["or"] + b + tail
    yield "inline", f"{head}{a}, {cue}, {b}{tail}", clean
    yield "retrospective", clean + " " + later, old
    yield "clean", clean, clean
    yield "alternative", alt, alt
    yield "history", history + clean, history + clean
    # Repeat a phrase, rather than duplicating a bare number or isolated letter.
    before = re.search(r"(?:[^\s.,!?]+ ){1,2}$", head)
    repeated = a if len(a.split()) > 1 or before is None else before[0] + a
    yield "restart", head + a + " " + repeated + tail, old


def original():
    for split, family, *patterns in tabular("repairs.psv", ";"):
        for lang, pattern in zip(LANGS, patterns, strict=True):
            for category, x, y in variants(pattern, lang, family):
                ref = f"{family}-{lang}-{category}"
                yield split, row(KEY, ref, family, lang, category, x, y)
    for split, family, lang, category, x, y in tabular("dialogs.psv", "|"):
        assert lang in LANGS
        x = x.replace("\\n", "\n")
        y = x if y == "=" else y.replace("\\n", "\n")
        ref = family + "-" + lang + "-" + sha(x.encode())[:12]
        yield split, row(KEY, ref, family, lang, category, x, y)


def prior(source, rows, removed):
    for i, r in enumerate(rows):
        if source == "dictation-cleanup":
            assert r["input_source"] == "authored" and r["mode"] == "default"
            part = "dev" if r["persona"] in DEV_PERSONAS else "train"
            entry = row(
                source,
                r["id"],
                r["persona"],
                "unlabeled",
                r["category"],
                r["input"],
                r["output"],
            )
            entry["subcategory"] = r["subcategory"]
            yield part, entry
        elif source == "nexocorpus":
            assert r["consent"].startswith("synthetic") and r["audio"] is None
            yield (
                "train",
                row(
                    source,
                    r["id"],
                    r["group"],
                    r["lang"],
                    r["category"],
                    r["input"],
                    r["target"],
                ),
            )
        elif source == "messages":
            if r["family"].startswith("anchor-"):
                removed[source + "/duplicate-replay"] += 1
                continue
            yield (
                "train",
                row(
                    source,
                    i,
                    r["family"],
                    r["lang"],
                    "rewrite",
                    r["input"],
                    r["target"],
                ),
            )
        elif source == "field":
            yield (
                "train",
                row(
                    source,
                    r["id"],
                    r["id"],
                    r["language"],
                    r["category"],
                    r["input"],
                    r["target"],
                ),
            )
        else:
            raise ValueError("Unexpected source")


def norm(text):
    folded = unicodedata.normalize("NFKC", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", folded))


class Reserved:
    """Input and target overlap against the model-selection fold only."""

    def __init__(self, dev):
        self.raw = {r["input"] for r in dev}
        self.standard = {
            n for r in dev for k in ("input", "target") if (n := norm(r[k]))
        }
        self.spans = {s for text in self.standard for s in self.windows(text)}
        self.index = defaultdict(list)
        for text in sorted(self.standard):
            self.index[len(text) // 12].append(text)

    @staticmethod
    def windows(text):
        tokens = text.split()
        for i in range(len(tokens) - 11):
            yield " ".join(tokens[i : i + 12])

    def match(self, row):
        if row["input"] in self.raw:
            return "raw-input"
        for text in (norm(row["input"]), norm(row["target"])):
            if not text:
                continue
            if text in self.standard:
                return "normalized"
            if any(s in self.spans for s in self.windows(text)):
                return "span"
            if len(text) < 12:
                continue
            # Normalized Indel similarity cannot reach .90 outside these bounds.
            lo, hi = len(text) * 9 // 11, len(text) * 11 // 9
            for bucket in range(lo // 12, hi // 12 + 1):
                if process.extractOne(
                    text, self.index[bucket], scorer=fuzz.ratio, score_cutoff=90
                ):
                    return "near"
        return None


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    return digest(path)


def stats(rows):
    mode = Counter(
        "keep" if r["input"] == r["target"] else "edit" if r["target"] else "empty"
        for r in rows
    )
    return {
        "rows": len(rows),
        "groups": len({r["group"] for r in rows}),
        "raw_equal": sum(r["input"] == r["target"] for r in rows),
        "source": dict(Counter(r["source"] for r in rows)),
        "language": dict(Counter(r["language"] for r in rows)),
        "category": dict(Counter(r["category"] for r in rows)),
        "intent": dict(mode),
    }


def prepare(dest, fetch=False):
    dest.mkdir(parents=True, exist_ok=True)
    t = Tokenizer.from_file(str(resolve("tokenizer.json", TOK, dest, fetch)))
    candidates = list(original())
    initial = {}
    removed = Counter()
    for name, spec in UPSTREAM.items():
        path = resolve(name + ".jsonl", spec, dest, fetch)
        rows = list(map(json.loads, path.read_text().splitlines()))
        initial[name] = len(rows)
        candidates += list(prior(name, rows, removed))
    assert len({r["id"] for _, r in candidates}) == len(candidates)
    by_input = defaultdict(set)
    for _, r in candidates:
        by_input[r["input"]].add(r["target"])
    folds, seen = {"train": [], "dev": []}, set()
    max_pair_tokens = 0
    # Reserve development examples first, even for duplicates across sources.
    for fold, r in sorted(candidates, key=lambda item: item[0]):
        x, y, src = r["input"], r["target"], r["source"]
        # A pre-training overlap audit found one empty input shared with
        # the external suite. Leave the content-free identity to the runtime.
        if x == y == "":
            removed[src + "/empty-identity"] += 1
            continue
        if len(by_input[x]) != 1:
            removed[src + "/conflict"] += 1
            continue
        if x in seen:
            removed[src + "/duplicate-input"] += 1
            continue
        if any(k in x + y for k in ("<|", "<think>", "</think>")):
            removed[src + "/control"] += 1
            continue
        size = sum(len(t.encode(k, add_special_tokens=False).ids) for k in (x, y))
        if size > MAX_PAIR_TOKENS:
            removed[src + "/context"] += 1
            continue
        max_pair_tokens = max(max_pair_tokens, size)
        folds[fold].append(r)
        seen.add(x)
    dev = folds["dev"]
    guard = Reserved(dev)
    train = []
    for r in folds["train"]:
        reason = guard.match(r)
        if reason:
            removed[r["source"] + "/" + reason] += 1
        else:
            train.append(r)
    assert not {r["group"] for r in dev}.intersection(r["group"] for r in train)
    controls = {
        "lexicons": {f: digest(HERE / f) for f in ("repairs.psv", "dialogs.psv")},
        "maximum_combined_tokens": max_pair_tokens,
        "pair_budget": MAX_PAIR_TOKENS,
        "development_personas": DEV_PERSONAS,
        "exclusions": dict(removed),
        "candidate_rows": {**initial, KEY: sum(1 for _ in original())},
        "sources": {
            k: {"url": s[0], "sha256": s[1], "license": s[3]}
            for k, s in UPSTREAM.items()
        },
        "tokenizer": {"url": TOK[0], "sha256": TOK[1]},
        "splits": {},
        "public": {},
    }
    for split, rows in [("train", train), ("dev", dev)]:
        rows.sort(key=lambda r: sha(r["id"].encode()))
        h = dump(dest / (split + ".jsonl"), rows)
        controls["splits"][split] = {**stats(rows), "sha256": h}
        public = [r for r in rows if r["source"] == KEY]
        public_name = "validation" if split == "dev" else split
        h = dump(dest / "public/data" / (public_name + ".jsonl"), public)
        controls["public"][public_name] = {**stats(public), "sha256": h}
    (dest / "manifest.json").write_text(
        json.dumps(controls, indent=2, sort_keys=True) + "\n"
    )
    for split, data in controls["splits"].items():
        print(split, data["rows"], data["source"], data["intent"], data["sha256"])
    print("removed", dict(removed), "max tokens", max_pair_tokens)
    return controls


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    prepare(args.dest, args.fetch)
