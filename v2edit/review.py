"""Conservative, inspectable rejection rules for a local suggestion. Always review."""

import re
from collections import Counter

from .actions import NEG

CUE = re.compile(
    r"\b(?:quer dizer|digo|corrigindo|corrige|pera|na verdade|desculpa|melhor|"
    r"correction|correct|sorry|make that|i mean|actually|no|wait|não|scratch that)\b",
    re.IGNORECASE,
)
# A time is a single value. A verbal cue may only replace its adjacent value.
VALUE = r"(?<![\w.,:+−-])\d+(?:(?:[.,:]|[hH])\d+)*%?(?!\w)"
NUMBER = re.compile(r"[-+−]?\d+(?:(?:[.,:]|[hH])\d+)*%?")
DIRECT = re.compile(
    rf"{VALUE},\s+(?:quer dizer|digo|corrigindo|não|sorry|i mean|no|make that),\s+(?P<replacement>{VALUE})",
    re.IGNORECASE,
)
WORDS = re.compile(r"\w+", re.UNICODE)
FILLERS = re.compile(r"(?:u+h+|um+|e+r+m+|h+m+|hum+|ahn+|éh+|hã+|huh)", re.IGNORECASE)


def review(source, generated):
    def result(text, reason):
        return {"source": source, "suggestion": text, "review": True, "reason": reason}

    if generated == source:
        return result(source, "unchanged")
    if not generated.strip() or len(generated) > max(24, len(source) * 1.5):
        return result(source, "length")
    if DIRECT.sub(r"\g<replacement>", source) == generated:
        return result(generated, "local_number_repair")
    old, new = NUMBER.findall(source), NUMBER.findall(generated)
    if Counter(new) - Counter(old):
        return result(source, "unsupported_number")
    if old != new:
        return result(source, "ambiguous_number")
    if [w.casefold() for w in NEG.findall(source)] != [
        w.casefold() for w in NEG.findall(generated)
    ]:
        return result(source, "condition_or_polarity")
    if not CUE.search(source):
        remaining = set(WORDS.findall(generated.casefold()))
        missing = set(WORDS.findall(source.casefold())) - remaining
        if any(not FILLERS.fullmatch(w) for w in missing):
            return result(source, "missing_word")
    return result(generated, "candidate")


if __name__ == "__main__":
    import json

    from .metrics import score
    from .nanbeige import OUT
    from .rewrite import read, write

    report = {}
    for split in ("dev", "test"):
        rows = read(split)
        raw = json.loads((OUT / f"n2-tuned-{split}.json").read_text())
        assert [r["id"] for r in rows] == [d["id"] for d in raw]
        decided = [
            review(r["input"], d["text"]) for r, d in zip(rows, raw, strict=True)
        ]
        report[split] = {
            "score": score(rows, [d["suggestion"] for d in decided]),
            "reasons": Counter(d["reason"] for d in decided),
        }
    print(report)
    write(OUT / "n2-review.json", report)
