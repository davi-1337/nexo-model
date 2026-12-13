"""Build a text-only corpus. Run from nexo-model with the locked environment."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import sources as src
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(src.ROOT))
from corpus2 import unmark

SEED = "1213-a"
CARDS = src.HERE / "cards.txt"
FILES = ("train", "dev", "test", "barali-aux", "barali-dev")
NEAR = 90
ENGLISH = {
    "i",
    "am",
    "a",
    "are",
    "will",
    "the",
    "we",
    "please",
    "you",
    "your",
    "is",
    "it",
    "now",
    "to",
    "for",
    "in",
    "at",
    "my",
    "his",
    "her",
    "on",
    "with",
    "why",
    "what",
    "if",
    "how",
    "where",
    "who",
    "this",
    "was",
    "did",
    "not",
    "do",
    "and",
    "can",
    "be",
    "that",
    "from",
    "have",
    "has",
    "just",
    "about",
    "of",
    "up",
    "out",
    "these",
    "want",
    "first",
    "last",
    "when",
    "but",
    "our",
    "don't",
    "haven't",
    "i'm",
    "it's",
    "let's",
    "he",
    "she",
    "there",
    "here",
    "by",
    "so",
    "every",
    "mean",
    "they",
    "new",
    "should",
    "may",
    "get",
    "could",
    "would",
    "as",
    "had",
    "only",
    "more",
    "no",
    "all",
    "keep",
    "tell",
    "change",
    "put",
    "into",
    "after",
    "make",
    "then",
    "before",
    "already",
    "been",
}
BLOCK = re.compile(
    r"https?://|@|www\.|\d{6,}|\b(?:password|secret|token|key|barali|abhishek|phone number|surname|my name is|my address|senha|cpf)\b",
    re.IGNORECASE,
)


def order(identity):
    return sha256((SEED + "/" + identity).encode()).hexdigest()


def normalize(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(
        re.findall(
            r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))
        )
    )


def write(path, obj):
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(s, encoding="utf-8")


def lines(path, rows):
    data = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        for r in rows
    )
    path.write_text(data, encoding="utf-8")


class Guard:
    """Entire strings at >=90 normalized Indel similarity, or an exact 10-word span."""

    def __init__(self):
        self.sizes = defaultdict(list)
        self.exact = set()
        self.shared = set()

    @staticmethod
    def grams(text):
        words = text.split()
        for i in range(len(words) - 9):
            yield " ".join(words[i : i + 10])

    def add(self, texts):
        for raw in texts:
            text = normalize(raw)
            if text and text not in self.exact:
                self.exact.add(text)
                self.sizes[len(text) // 10].append(text)
                self.shared.update(self.grams(text))

    def hit(self, texts):
        for text in sorted(set(map(normalize, texts))):
            if not text or text in self.exact:
                return "exact"
            if any(g in self.shared for g in self.grams(text)):
                return "span"
            n = len(text)
            # 2*min(n,m)/(n+m) must reach NEAR/100 for a possible match.
            lo = n * NEAR // (200 - NEAR)
            hi = n * (200 - NEAR) // NEAR
            for size in range(lo // 10, hi // 10 + 1):
                candidates = self.sizes.get(size)
                if candidates and process.extractOne(
                    text, candidates, scorer=fuzz.ratio, score_cutoff=NEAR
                ):
                    return "near"
        return None


def benchmark():
    guard, counts = Guard(), Counter()
    for name, strings in src.reserved():
        guard.add(strings)
        counts[name] += 1
    return guard, counts


def card_seeds():
    seen = set()
    for line in CARDS.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        split, family, category, *specs = line.split(";")
        if family in seen or split not in FILES[:3]:
            raise ValueError(family)
        seen.add(family)
        for lang, spec in zip(["pt", "en", "mixed"], specs, strict=True):
            if category == "repair":
                left, old, new, right = re.fullmatch(
                    r"(.*?)\{([^|]+)\|([^}]+)\}(.*)", spec
                ).groups()
                target, base = left + new + right, left + old + right
                repair = left, old, new, right
            else:
                raw, _, target = spec.rpartition("=>")
                base, repair = raw or target, None
            yield {
                "split": split,
                "family": "card-" + family,
                "category": category,
                "lang": lang,
                "base": base,
                "target": target,
                "repair": repair,
            }


def plain(s):
    return s.replace("[", "").replace("]", "")


def pair(
    source,
    origin,
    rid,
    lang,
    family,
    category,
    x,
    y,
    split="train",
    persona=None,
    repairs=None,
    negatives=None,
):
    if lang == "mixed":
        x, spans = unmark(x, lang)
        y = unmark(y, lang)[0]
    else:
        spans = [
            {"language": "pt-BR" if lang == "pt" else lang, "start": 0, "end": len(x)}
        ]
    original = source.startswith("cards-")
    key = source + "-" + rid
    pivot = max(1, len(x.split()) // 2)
    boundary = list(re.finditer(r"\S+", x))[pivot - 1].end()
    prefixes = (
        [{"input": x[:boundary], "target": x[:boundary]}] if boundary < len(x) else []
    )
    return {
        "id": key,
        "schema": 3,
        "split": split,
        "source": source,
        "origin": origin,
        "source_id": rid,
        "persona": persona,
        "family": family,
        "group": family,
        "lang": lang,
        "language": "pt-BR" if lang == "pt" else lang,
        "mode": "natural",
        "category": category,
        "input": x,
        "target": y,
        "is_copy": x == y,
        "verbatim": x,
        "spans": spans,
        "audio": None,
        "revisions": [],
        "prefixes": prefixes + [{"input": x, "target": y}],
        "alternatives": [y],
        "required": [y],
        "forbidden": negatives or [],
        "negatives": negatives or [],
        "repairs": repairs or [],
        "review": "automatic checks only",
        "review_required": category == "ambiguous",
        "rights": "CC0-1.0" if original else "CC-BY-4.0",
        "consent": "synthetic, no participants"
        if original
        else "public licensed text only",
    }


def variations(item):
    lang, family, category, split = (
        item[k] for k in ["lang", "family", "category", "split"]
    )
    x, y = item["base"], item["target"]

    def emit(kind, op, a, b, links=None, foil=None):
        return pair(
            "cards-" + split,
            "original-synthetic",
            family[5:] + "-" + lang + "-" + kind,
            lang,
            family,
            op,
            a,
            b,
            split,
            repairs=links,
            negatives=foil,
        )

    if not item["repair"]:
        links = []
        if category == "multiple":
            links = [
                {"old": a, "cue": cue, "replacement": b}
                for a, cue, b in re.findall(r"(\d+), ([^,]+), (\d+)", x)
            ]
        yield emit("main", category, x, y, links)
        if x != y and (split == "train" or category in {"restart", "hesitation"}):
            yield emit("clean", "copy", y, y)
        return
    left, old, new, right = item["repair"]
    cues = (
        ("sorry", "no", "I mean", "wait", "actually", "make that")
        if lang == "en"
        else ("digo", "não", "quer dizer", "pera", "melhor", "corrigindo")
    )
    n = int(order(family + lang)[:8], 16)
    for j in range(2 if split == "train" else 1):
        before, after = (new, old) if j else (old, new)
        cue = cues[(n + j + 1) % len(cues)]
        wrong = left + before + right
        goal = left + after + right
        speech = left + before + ", " + cue + ", " + after + right
        if j and n % 2 and cue not in ("não", "no"):
            speech = speech.replace(", " + cue + ", ", " " + cue + " ").rstrip(".?")
        links = [{"old": plain(before), "replacement": plain(after), "cue": cue}]
        yield emit("edit" + str(j), "repair", speech, goal, links, [plain(wrong)])
    yield emit("clean", "copy", x, x)
    if split == "train":
        filler = ("uh", "um")[n % 2] if lang == "en" else ("ahn", "hum")[n % 2]
        if left.strip():
            speech = left.rstrip() + ", " + filler + ", " + new + right
        else:
            speech = filler.capitalize() + ", " + y
        yield emit("pause", "hesitation", speech, y)


def barali_reason(row):
    x, y = row["input"], row["output"]
    if row["input_source"] != "authored" or row["mode"] != "default":
        return "provenance"
    if row["category"] in {
        "hallucination_loop",
        "language_preserved",
        "empty_or_noise",
        "format_intent",
        "speaker_grammar",
    }:
        return "mode"
    if (
        not 8 <= len(x) <= 360
        or not 4 <= len(y) <= 360
        or x != x.strip()
        or y != y.strip()
    ):
        return "bounds"
    if re.search(r"\b(?:niet|dus|schrijven|resultaten|wij)\b", x, re.IGNORECASE):
        return "language"
    if BLOCK.search(x + " " + y) or re.search(
        r"\b(?:name|segwari|shrestha|speako|bikash|thibaut|claude|sha von|log in flow)\b",
        x + " " + y,
        re.IGNORECASE,
    ):
        return "contact_or_identifier"
    if any(ord(c) > 127 and c.isalpha() for c in x + y) or not (
        set(re.findall(r"[\w']+", x.lower())) & ENGLISH
    ):
        return "language"
    if x != y:
        if (
            not 0.35 <= len(y) / len(x) <= 1.15
            or fuzz.ratio(x.casefold(), y.casefold()) < 50
        ):
            return "rewrite"
        if row["category"] == "wrong_word_right_transcription" and row[
            "subcategory"
        ] in {"project_tool_name", "homophone_context"}:
            return "unsupported_guess"
        # Permit a retracted quantity, never a numeric quantity introduced out of thin air.
        if not set(re.findall(r"\d+", y)) <= set(re.findall(r"\d+", x)):
            return "new_number"
    return None


def public_reason(text, is_cv):
    if (
        not 7 <= len(text.split()) <= 22
        or not 30 <= len(text) <= 150
        or text != text.strip()
    ):
        return "bounds"
    if (
        not text[0].isupper()
        or not re.fullmatch(r"[\w '’,-]+[.?!]", text)
        or "  " in text
    ):
        return "shape"
    if BLOCK.search(text) or any(
        t[:1].isupper() and t != "I" for t in text.split()[1:]
    ):
        return "contact_or_proper_name"
    if is_cv and not re.search(
        r"\b(você|eu|a gente|quem|pra|quer|quando|posso|tem|se|como|me|não|onde|foi|está|ela|ele|sei|preciso|gosta)\b",
        text,
        re.IGNORECASE,
    ):
        return "register"
    return None


def disfluency(text, lang, index):
    if index % 10 < 4:
        return text, "copy"
    en = lang == "en"
    words = text.split()
    safe = [
        i
        for i in range(2, min(len(words) - 1, 7))
        if words[i - 1][-1].isalpha() and words[i][0].islower()
    ]
    if not safe:
        return text, "copy"
    i = safe[index % len(safe)]
    if index % 10 in (4, 5):
        cue = ("uh", "um")[index % 2] if en else ("ahn", "hum")[index % 2]
        return " ".join(words[:i]) + ", " + cue + ", " + " ".join(
            words[i:]
        ), "hesitation"
    if index % 10 in (6, 7):
        pos = min(3, i)
        prefix = " ".join(words[:pos])
        if prefix[-1].isalpha() and "," not in prefix:
            restart = (
                text
                if en and words[0] in ("I", "I'd", "I've", "I'll", "I'm")
                else text[0].lower() + text[1:]
            )
            return prefix + ", " + restart, "restart"
    if index % 10 == 8:
        return text[:-1], "punctuation"
    cue = ("Um", "Uh")[index % 2] if en else ("Ahn", "Hum")[index % 2]
    lower = text if en and text.startswith("I") else text[0].lower() + text[1:]
    return cue + ", " + lower, "hesitation"


def public_seeds(counts):
    # Normalize and filter independently following the official source-level partition.
    for row in src.records("sem-train.jsonl"):
        name = "semfence"
        counts[name]["raw"] += 1
        text = row["text"]
        if (
            row["origin"] != "common_voice:sentence-collector"
            or row["split"] != "train"
            or row["source_license"] != "CC0-1.0"
        ):
            counts[name]["non_collector"] += 1
            continue
        why = public_reason(text, True)
        if why:
            counts[name][why] += 1
            continue
        yield name, row["text_id"], "pt", text
    held_ids = {
        i
        for loc in ("pt_br", "en_us")
        for split in ("dev", "test")
        for i, _ in src.fleurs(loc, split)
    }
    for loc in ("pt_br", "en_us"):
        name = "fleurs-" + loc
        seen = set()
        for idx, text in src.fleurs(loc, "train"):
            counts[name]["raw"] += 1
            if idx in held_ids or idx in seen:
                counts[name]["reserved_or_repeat"] += 1
                continue
            seen.add(idx)
            why = public_reason(text, False)
            if why:
                counts[name][why] += 1
                continue
            yield name, idx, loc[:2], text


def assemble():
    benchmark_guard, benchmark_counts = benchmark()
    counts, rows = defaultdict(Counter), {s: [] for s in FILES}
    previous = Guard()
    # Freeze translations, templates and family membership before emission.
    seeds = list(card_seeds())
    for split in ("test", "dev", "train"):
        pool = [r for r in seeds if r["split"] == split]
        here = Guard()
        family_texts = []
        current = None
        for seed in pool:
            if current != seed["family"]:
                here.add(family_texts)
                family_texts = []
                current = seed["family"]
            texts = [plain(seed["base"]), plain(seed["target"])]
            why = benchmark_guard.hit(texts) or previous.hit(texts)
            if why:
                raise ValueError(("card collision", seed["family"], why))
            if here.hit(texts):
                raise ValueError(("card duplicate", seed["family"]))
            family_texts.extend(texts)
        for seed in pool:
            for row in variations(seed):
                if benchmark_guard.hit([row["input"], row["target"]]) or previous.hit(
                    [row["input"], row["target"]]
                ):
                    raise ValueError(("variant collision", row["id"]))
                rows[split].append(row)
        for row in rows[split]:
            previous.add([row["input"], row["target"]])
        counts["cards-" + split].update(
            families=len(pool) // 3, scenarios=len(pool), emitted=len(rows[split])
        )
    print("Cards passed", flush=True)
    upstream = list(src.records("barali-train.jsonl"))
    reserved_personas = {r["persona"] for r in src.records("barali-heldout.jsonl")}
    historical = [r for r in upstream if int(r["persona"][1:]) % 5 == 0]
    historic_ids = [r["id"] for r in historical]
    if len(historical) != 623:
        raise ValueError("Historical validation membership changed")
    rejected = Counter()
    for split in ("barali-dev", "train", "barali-aux"):
        source = "cleanup-" + split
        for r in upstream:
            target_split = (
                "barali-dev"
                if r["id"] in historic_ids
                else "barali-aux"
                if r["persona"] in reserved_personas
                else "train"
            )
            if split != target_split:
                continue
            counts[source]["raw"] += 1
            x, y = r["input"], r["output"]
            why = (
                barali_reason(r) or benchmark_guard.hit([x, y]) or previous.hit([x, y])
            )
            if why:
                counts[source][why] += 1
                if split == "barali-dev":
                    rejected[why] += 1
                continue
            rows[split].append(
                pair(
                    source,
                    "authored",
                    r["id"],
                    "en",
                    "cleanup-" + r["persona"],
                    r["category"],
                    x,
                    y,
                    split,
                    r["persona"],
                )
            )
            counts[source]["emitted"] += 1
            if split != "barali-dev":
                previous.add([x, y])
        if split == "barali-dev":
            for r in historical:
                previous.add([r["input"], r["output"]])
    print("Barali passed", flush=True)
    selected = []
    approved = set((src.HERE / "approved.txt").read_text().splitlines())
    for name, idx, lang, text in sorted(
        public_seeds(counts), key=lambda x: order(x[0] + "-" + x[1])
    ):
        if name + "-" + idx not in approved:
            counts[name]["outside_reviewed_pool"] += 1
            continue
        why = benchmark_guard.hit([text]) or previous.hit([text])
        if why:
            counts[name][why] += 1
            continue
        previous.add([text])
        selected.append((name, idx, lang, text))
    for name, idx, lang, text in selected:
        speech, category = disfluency(text, lang, int(order(name + idx)[:8], 16))
        if speech != text and benchmark_guard.hit([speech]):
            counts[name]["augmented_collision"] += 1
            continue
        family = "fleurs-" + idx if name.startswith("fleurs") else name + "-" + idx
        origin = (
            "common_voice:sentence-collector"
            if name == "semfence"
            else "read-speech prompt"
        )
        rows["train"].append(
            pair(name, origin, idx, lang, family, category, speech, text)
        )
        counts[name]["emitted"] += 1
    for split, subset in rows.items():
        subset.sort(key=lambda r: order(r["id"]))
    return rows, counts, benchmark_counts, historic_ids, rejected


def stats(rows):
    return {
        "rows": len(rows),
        "families": len({r["family"] for r in rows}),
        "sources": Counter(r["source"] for r in rows),
        "languages": Counter(r["lang"] for r in rows),
        "categories": Counter(r["category"] for r in rows),
        "by_language": {
            lang: {
                "copies": sum(x["is_copy"] for x in group),
                "rows": len(group),
                "copy_ncer": round(
                    sum(
                        Levenshtein.distance(r["input"], r["target"]) / len(r["target"])
                        for r in group
                    )
                    / len(group),
                    6,
                ),
            }
            for lang in sorted({r["lang"] for r in rows})
            if (group := [r for r in rows if r["lang"] == lang])
        },
    }


def build(out):
    rows, filters, benchmark_counts, historic_ids, rejected = assemble()
    out.mkdir(parents=True, exist_ok=True)
    for split, subset in rows.items():
        if (
            not subset
            or len({x["id"] for x in subset}) != len(subset)
            or len({x["input"] for x in subset}) != len(subset)
        ):
            raise ValueError("Missing or conflicting inputs in " + split)
        lines(out / (split + ".jsonl"), subset)
        print(split, stats(subset))
    write(out / "barali-dev-ids.json", historic_ids)
    manifest = {
        "seed": SEED,
        "schema": 3,
        "quarantine": benchmark_counts,
        "filters": filters,
        "historical_validation": {
            "raw": len(historic_ids),
            "excluded": rejected,
            "sha256": src.checksum(out / "barali-dev-ids.json"),
        },
        "files": {
            name: dict(
                **stats(rows[name]), sha256=src.checksum(out / (name + ".jsonl"))
            )
            for name in rows
        },
        "upstream": {k: {"url": v[0], "sha256": v[1]} for k, v in src.FILES.items()},
        "recipes": {
            p.name: src.checksum(p)
            for p in [
                CARDS,
                src.HERE / "approved.txt",
                src.HERE / "sources.py",
                Path(__file__),
                src.ROOT / "corpus.py",
                src.ROOT / "corpus2.py",
            ]
        },
    }
    write(out / "manifest.json", manifest)
    (out / "manifest.sha256").write_text(
        src.checksum(out / "manifest.json") + "  manifest.json\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=src.OUT)
    args = parser.parse_args()
    src.prepare(args.fetch)
    build(args.out)
