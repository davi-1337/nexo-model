"""Bounded English edit actions for an in-memory policy. No labels or corpus metadata."""

import re

from cleanup import CASE, LINE, SYMBOLS, cases

BREAK = re.compile(r",(?=\n)")
COMMAND = re.compile(
    r"\b(?:means?|phrase|word|term|literally|type|called|says?|name|sentence|poem|style|business|instruction|prompt|example)\b",
    re.IGNORECASE,
)
PUNCT = re.compile(
    r" +(colon|semicolon|comma|full stop|question mark|exclamation mark)(?= |$)",
    re.IGNORECASE,
)
PUNCTUATION = {
    "colon": ":",
    "semicolon": ";",
    "comma": ",",
    "full stop": ".",
    "question mark": "?",
    "exclamation mark": "!",
}
SYMBOLS = {
    **SYMBOLS,
    " crying laughing emoji": " 😂",
    " clapping hands emoji": " 👏",
    " red heart emoji": " ❤️",
}
SYMBOL_RULE = re.compile(
    "|".join(re.escape(k) + (r"\.?$" if not k.endswith(" ") else "") for k in SYMBOLS),
    re.IGNORECASE,
)
EMAIL = re.compile(r"\b([\w.-]+) at ([\w-]+(?: dot [\w-]+){1,3})\b", re.IGNORECASE)
LABEL = re.compile(
    r"^(.*?)(?:list this|bullet that|make that numbered)\. +([^.!?]+)\.$", re.IGNORECASE
)
FIX = re.compile(
    r"(?P<old>\b\d+(?:[.:]\d+)?%?|\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))"
    r"(?P<unit>(?: +\w+){0,2})[,.] +(?:actually,? +(?:make (?:that|it) +)?|sorry,? +|no,? +|scratch that\. +)"
    r"(?P<new>\d+(?:[.:]\d+)?%?|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b",
    re.IGNORECASE,
)
# Exact doubled spans and pronounced fragments. Exclude tabs and newlines.
WORD = re.compile(r"\S+")


def duplicate_spans(s):
    # Search at most 36 tokens ahead. Prefer the shortest repeated block and
    # skip consumed blocks. An unmatched final punctuation suffix survives.
    tokens = list(WORD.finditer(s))
    words = [t[0].lower() for t in tokens]
    index = {}
    for i, w in enumerate(words):
        index.setdefault(w.rstrip(".,!?"), []).append(i)
    taken = 0
    for i, w in enumerate(words):
        if i < taken:
            continue
        for j in index[w.rstrip(".,!?")]:
            if j <= i:
                continue
            if j - i > 36 or 2 * j - i > len(words):
                break
            start = tokens[i].start()
            block = s[start : tokens[j - 1].end()]
            if not block:
                continue
            pos = j
            end = tokens[j - 1].end()
            while pos + j - i <= len(tokens):
                if s[end : tokens[pos].start()].strip(" "):
                    break
                cut = tokens[pos].start() + len(block)
                if s[tokens[pos].start() : cut].lower() != block.lower():
                    break
                if cut < len(s) and (s[cut].isalnum() or s[cut] in "'_"):
                    break
                pos += j - i
                end = cut
            if pos != j:
                yield start, end, block, pos - j >= 2 * (j - i)
                taken = pos
                break


FRAGMENT = re.compile(r"\b([a-z]{3,9}) +(?=\1[a-z]{3,}\b)", re.IGNORECASE)
DOUBLED = re.compile(r"\b(\w{2,})[,.-] +\1\b", re.IGNORECASE)
FUNCT = {
    "the",
    "a",
    "an",
    "on",
    "in",
    "we",
    "so",
    "to",
    "has",
    "if",
    "is",
    "are",
    "i",
    "of",
    "for",
    "this",
    "with",
    "from",
    "will",
    "because",
    "my",
    "our",
    "your",
    "he",
    "her",
    "at",
    "it",
    "and",
    "or",
    "as",
    "was",
    "do",
}


def action_seeds(s):
    if not s.strip():
        if s:
            yield "noise", ""
        return
    if re.fullmatch(r"[\s.,!?…-]+", s):
        yield "noise", ""
        return
    if LINE.search(s):
        draft = LINE.sub(lambda m: "\n\n" if "paragraph" in m[1].lower() else "\n", s)
        yield "line", draft
        yield (
            "sentence",
            re.sub(r"\n[a-z]", lambda m: m[0].upper(), BREAK.sub(".", draft)),
        )
    if CASE.search(s):
        yield "case", CASE.sub(cases, s)
    label = LABEL.fullmatch(s)
    if label:
        items = [v.strip() for v in label[2].split(",")]
        if 2 <= len(items) <= 12 and all(items):
            numbered = "make that numbered" in label[0].lower()
            pre = label[1].strip()
            lines = [
                (f"{i}. " if numbered else "- ") + t[:1].upper() + t[1:]
                for i, t in enumerate(items, 1)
            ]
            yield "list", (pre + "\n\n" if pre else "") + "\n".join(lines)
    if EMAIL.search(s):
        yield (
            "email",
            EMAIL.sub(
                lambda m: m[1] + "@" + re.sub(" dot ", ".", m[2], flags=re.IGNORECASE),
                s,
            ),
        )
    if PUNCT.search(s):
        yield "punct", PUNCT.sub(lambda m: PUNCTUATION.get(m[1].lower(), m[0]), s)
    draft = SYMBOL_RULE.sub(lambda m: SYMBOLS.get(m[0].lower().rstrip("."), m[0]), s)
    if draft != s:
        yield "symbol", draft
    fix = FIX.search(s)
    if fix and fix["old"][0].isdigit() == fix["new"][0].isdigit():
        yield "repair", s[: fix.start()] + s[fix.start("new") :]
    if FRAGMENT.search(s):
        yield "fragment", FRAGMENT.sub("", s)
    if DOUBLED.search(s):
        yield "punct_dup", DOUBLED.sub(r"\1", s)
    # Only a repeated token can start a repeated word span.
    words = s.lower().split()
    if len(words) != len(set(words)):
        hits = list(duplicate_spans(s))
        if hits:
            parts = []
            offset = 0
            for start, end, block, _ in hits:
                parts.extend([s[offset:start], block])
                offset = end
            yield "loop", "".join(parts) + s[offset:]


def features(s, draft, kind):
    cues = {"bias"}
    if COMMAND.search(s):
        cues.add("meta")
    if any(c in s for c in '"“”`'):
        cues.add("quote")
    if s.endswith("?"):
        cues.add("question")
    if len(s) > 180:
        cues.add("long")
    if len(s) > 750:
        cues.add("very_long")
    if re.search(r"\d", s):
        cues.add("number")
    if "." in s[:-1]:
        cues.add("multi")
    if len(draft) < len(s) / 2:
        cues.add("large")
    if kind in {"line", "sentence"}:
        m = LINE.search(s)
        if m:
            before = s[: m.start()].strip()
            after = s[m.end() :]
            if before.endswith((".", "?", "!")):
                cues.add("end")
            if before.endswith(","):
                cues.add("comma")
            if after[:1].isupper():
                cues.add("upper")
            if m[0].strip().endswith("."):
                cues.add("period")
            if s[: m.start()].lower().endswith((" a", " the", " this", " of", " our")):
                cues.add("article")
            if LINE.search(s, m.end()):
                cues.add("again")
    if kind in {"loop", "punct_dup"}:
        if kind == "loop":
            hits = list(duplicate_spans(s))
            a, b, block, triple = hits[0]
            if len(hits) > 1:
                cues.add("again")
            if triple:
                cues.add("triple")
            if a == 0 and b == len(s):
                cues.add("whole")
        else:
            m = DOUBLED.search(s)
            block = m[1]
            if DOUBLED.search(s, m.end()):
                cues.add("again")
            if "," in m[0]:
                cues.add("comma")
            if m[0] == s:
                cues.add("whole")
        first = block.lower()
        if first in FUNCT:
            cues.add("function")
        if first in ("had", "that", "very", "really", "no", "yes"):
            cues.add("emphasis")
        if len(first.split()) > 3:
            cues.add("phrase")
        if len(first.split()) == 1:
            cues.add("word")
    if kind == "fragment":
        m = FRAGMENT.search(s)
        if len(m[1]) >= 4:
            cues.add("root")
        if m[1].lower() in FUNCT:
            cues.add("function")
    return tuple(sorted(cues | {kind + "." + c for c in cues}))


def actions(s):
    choices = [("copy", s, ())]
    if len(s) > 4096:
        return choices
    seen = {s}
    for kind, draft in action_seeds(s):
        if draft not in seen:
            choices.append((kind, draft, features(s, draft, kind)))
            seen.add(draft)
    return choices
