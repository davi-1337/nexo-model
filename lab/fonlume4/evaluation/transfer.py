"""Exact and lexical diagnostics for an independent, synthetic contrast set."""

import re
import unicodedata
from collections import Counter

LEXEME = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)


def tokens(text):
    return LEXEME.findall(
        unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    )


def end(words, alternative, start):
    spell = tokens(alternative)
    if not spell:
        raise ValueError("No lexical tokens in alternative")
    for i in range(start, len(words) - len(spell) + 1):
        if words[i : i + len(spell)] == spell:
            return i + len(spell)
    return len(words) + 1


def evaluate(row, out):
    words = tokens(out)
    valid, cursor = True, 0
    missing = 0
    for required in row["required"]:
        if min(end(words, word, 0) for word in required) > len(words):
            missing += 1
        cursor = min(end(words, word, cursor) for word in required)
        if cursor > len(words):
            valid = False
    stale = any(end(words, word, 0) <= len(words) for word in row["reject"])
    retained = Counter(tokens(row["reference"])) & Counter(tokens(row["input"]))
    lost = retained - Counter(words)
    answer = row["reference"]
    return {
        "exact": int(out == answer),
        "lexical_exact": int(tokens(answer) == words),
        "ordered_anchors": int(valid),
        "stale": int(stale),
        "anchors_without_stale": int(valid and not stale),
        "missing_anchors": missing,
        "word_loss": int(bool(lost)),
        "words_lost": sum(lost.values()),
        "word_insertions": sum((Counter(words) - Counter(tokens(answer))).values()),
    }


def validate(rows):
    groups = Counter()
    for row in rows.values():
        clean = row["input"] == row["reference"]
        groups[(row["language"], row["category"], row["group"], clean)] += 1
        out = evaluate(row, row["reference"])
        if (
            not out["anchors_without_stale"]
            or out["missing_anchors"]
            or out["word_loss"]
        ):
            raise ValueError(f"Reference fails its own anchors on {row['id']}")
        if (
            clean == bool(row["reject"])
            or evaluate(row, row["input"])["stale"] == clean
        ):
            raise ValueError(f"Stale cue mismatch on {row['id']}")
    units = {(lang, category, group) for lang, category, group, _ in groups}
    if len(units) != 72 or set(groups.values()) != {1}:
        raise ValueError("Expected 72 contrast pairs")
    counts = Counter((lang, category) for lang, category, _ in units)
    if len(counts) != 18 or set(counts.values()) != {4}:
        raise ValueError("Expected four scenarios per language and category")
