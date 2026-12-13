"""Text-only alternatives. Model inputs never include references or language labels."""

import re

from edit_actions import action_seeds, features

PROTECTED = re.compile(
    r'https?://|www\.|\S+@\S+|[`"“”]|\w+_\w+|(?:^|\s)--?\w|[{}]|\n|\t', re.IGNORECASE
)
NEG = re.compile(
    r"\b(?:not|don't|never|without|no|não|nem|sem|nunca|jamais|unless|except|até|talvez|if|se|only|apenas)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*%?")
FILL = re.compile(
    r"(?<!\w)(?:u+h+|u+m+m*|e+r+m+|h+m+|hum+|ahn+|éh+|hã+|huh)(?!\w)[, ]*",
    re.IGNORECASE,
)
SPOKEN = re.compile(
    r" +(nova linha|novo parágrafo|ponto final|ponto de interrogação|ponto de exclamação|vírgula|dois pontos)(?:[.,])?(?= |$) *",
    re.IGNORECASE,
)
MARKS = {
    "nova linha": "\n",
    "novo parágrafo": "\n\n",
    "ponto final": ". ",
    "ponto de interrogação": "? ",
    "ponto de exclamação": "! ",
    "vírgula": ", ",
    "dois pontos": ": ",
}
BRANDS = {
    "github": "GitHub",
    "git hub": "GitHub",
    "typescript": "TypeScript",
    "type script": "TypeScript",
    "next js": "Next.js",
    "node js": "Node.js",
    "javascript": "JavaScript",
    "java script": "JavaScript",
    "kubernetes": "Kubernetes",
    "postgresql": "PostgreSQL",
    "python": "Python",
    "readme": "README",
    "macos": "macOS",
    "docker": "Docker",
    "gitlab": "GitLab",
    "api": "API",
    "sql": "SQL",
    "json": "JSON",
    "react": "React",
}
TECH = re.compile(r"\b(?:" + "|".join(map(re.escape, BRANDS)) + r")\b", re.IGNORECASE)
REPAIR = re.compile(
    r"\b([\w-]+)[,.]? +(?:não,? +pera(?:í)?|quer dizer|digo|corrigindo|desculpa|na verdade|sorry,? +I meant|actually,? +make that|scratch that|I mean|wait,|sorry,)[.,]? +([\w-]+)\b",
    re.IGNORECASE,
)
RESET = re.compile(
    r"^.{1,200}?[.!?] +(?:scratch that|start over|ignore that|esquece isso|recomeçando|melhor dizendo)[.!] +(?=[A-ZÀ-Ü])",
    re.IGNORECASE,
)
CAPS = re.compile(r"\b(?:all caps|em maiúsculas) +([a-zÀ-ÿ]+)\b", re.IGNORECASE)
LITERAL = re.compile(
    r"\b(?:literalmente|literally|palavra|phrase|frase|expressão|word|escreva exatamente|verbatim|quoted)\b",
    re.IGNORECASE,
)
EMPHASIS = re.compile(
    r"\b(?:muito|very|really|não|sim|no|yes|mais|bem|so|had|that|que)\b", re.IGNORECASE
)


def delta(old, new):
    a = 0
    while a < min(len(old), len(new)) and old[a] == new[a]:
        a += 1
    b = 0
    while b < min(len(old), len(new)) - a and old[-b - 1] == new[-b - 1]:
        b += 1
    return a, len(old) - b, len(new) - b


AMBIGUOUS = re.compile(
    r"\b(?:wait,? +i mean|i mean it|please wait|i mean to|no,? +wait|não,? +pera|um, +(?:dois|três|quatro|cinco|seis|sete|oito|nove|dez))\b",
    re.IGNORECASE,
)
ENGLISH = re.compile(
    r"\b(?:the|and|is|are|were|was|that|at|she|he|they|we|you|to|my|it|on|in|with|for|can|could|please|i)\b",
    re.IGNORECASE,
)


def ambiguous(s):
    return AMBIGUOUS.search(s) or (
        re.search(r"\bum,", s, re.IGNORECASE) and not ENGLISH.search(s)
    )


def guarded(s, d, veto):
    if (
        (veto and ambiguous(s))
        or not d.strip()
        or PROTECTED.search(s)
        or LITERAL.search(s)
    ):
        return False
    if NUMBER.findall(s) != NUMBER.findall(d) or NEG.findall(s) != NEG.findall(d):
        return False
    return len(d) >= max(1, len(s) * 0.32)


PAUSE = re.compile(
    r"(?:^|, +)(?:u+h+|um+|e+r+m+|h+m+|hum+|ahn+|éh+|hã+), +", re.IGNORECASE
)
RESTART = re.compile(r"^([\w'-]+(?: +[\w'-]+){1,6}), +(\1)(?= |[.!?])", re.IGNORECASE)


def extra(s):
    if PAUSE.search(s):
        d = PAUSE.sub(lambda m: " " if m.start() else "", s)
        yield "pause", d[:1].upper() + d[1:]
    restart = RESTART.match(s)
    if restart:
        yield "restart", restart[1] + s[restart.end() :]

    if FILL.search(s):
        # "um" can be an article in Portuguese. Never delete the bare word.
        d = FILL.sub(lambda m: m[0] if m[0].strip(" ,").lower() == "um" else "", s)
        yield "filler", re.sub(r" +([.,?!])", r"\1", d).strip()
    if SPOKEN.search(s):
        yield "ptmark", SPOKEN.sub(lambda m: MARKS[m[1].lower()], s).rstrip()
    if TECH.search(s):
        yield "tech", TECH.sub(lambda m: BRANDS[m[0].lower()], s)
    if CAPS.search(s):
        yield "upper", CAPS.sub(lambda m: m[1].upper(), s)
    if RESET.search(s):
        yield "reset", RESET.sub("", s)
    for m in REPAIR.finditer(s):
        yield "replace", s[: m.start()] + s[m.start(2) :]


def choices(s, guard=True, veto=True):
    items = [("copy", s, ())]
    if (
        not s.strip()
        or len(s.encode("utf-8")) > 510
        or (guard and (PROTECTED.search(s) or LITERAL.search(s)))
    ):
        return items
    seen = {s}
    for kind, d in (*action_seeds(s), *extra(s)):
        if d in seen or not d.strip() or (guard and not guarded(s, d, veto)):
            continue
        a, b, _ = delta(s, d)
        if guard and kind in {"loop", "punct_dup"} and EMPHASIS.search(s[a:b]):
            continue
        attrs = features(s, d, kind) + (
            kind,
            "prefix=" + str(a == 0),
            "suffix=" + str(b == len(s)),
        )
        items.append((kind, d, attrs))
        seen.add(d)
        if len(items) >= 12:
            break
    return items
