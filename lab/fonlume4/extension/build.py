"""Construct an exploratory training extension without inspecting evaluation examples."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / ".local/v4/text_data"
DEST = ROOT / ".local/v4/extension"
FROZEN = {
    "train": "5df69527124f4010375777e9193dd72f7f32e64fef8681bc8568c2397aa1d36b",
    "dev": "3cdf2ef314569cd5c04e451d10d66bc39b3ea9ee29579dd0e91031d388ba5fda",
}
SOURCE = "cadence"
LICENSE = "Apache-2.0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pick(key, values):
    return values[int(sha(key.encode())[:16], 16) % len(values)]


def lexicon(file, delimiter, size):
    for i, line in enumerate((HERE / file).read_text(encoding="utf-8").splitlines(), 1):
        if line and not line.startswith("#"):
            parts = line.split(delimiter)
            if len(parts) != size or not all(p and p == p.strip() for p in parts):
                raise ValueError(f"Malformed {file} row {i}")
            yield parts


def lower(text):
    return text if re.match(r"^I\b", text) else text[0].lower() + text[1:]


def commands(frame, lang, title, fact, request, note):
    """Each topic supplies explicit spoken formatting and independent controls."""
    pt = lang == "pt"
    tag = frame + lang
    assert all(v.endswith(".") for v in (fact, request, note))
    line = pick(
        tag + "line",
        (
            [
                "Nova linha.",
                "Quebra de linha.",
                "Nova linha.",
                "Passe para a linha seguinte.",
                "nova linha",
                "Quebre a linha aqui.",
                "Nova linha,",
                "Na linha de baixo,",
            ]
            if pt
            else [
                "New line.",
                "Line break.",
                "New line.",
                "Start a new line.",
                "new line",
                "Next line.",
                "New line,",
                "Go to the next line.",
            ]
        ),
    )
    para = pick(
        tag + "para",
        (
            [
                "Novo parágrafo.",
                "Comece outro parágrafo.",
                "Nova linha. Nova linha.",
                "Deixe uma linha em branco.",
                "Pule uma linha em branco.",
                "novo parágrafo",
            ]
            if pt
            else [
                "New paragraph.",
                "Start another paragraph.",
                "New line. New line.",
                "Leave a blank line.",
                "Insert a blank line.",
                "new paragraph",
            ]
        ),
    )
    comma, stop, colon, semi, oq, cq, heading = (
        (
            "vírgula",
            "ponto final",
            "dois pontos",
            "ponto e vírgula",
            "abre aspas",
            "fecha aspas",
            "Assunto",
        )
        if pt
        else (
            "comma",
            pick(tag + "stop", ["period", "full stop"]),
            "colon",
            "semicolon",
            "open quote",
            "close quote",
            "Subject",
        )
    )
    titleline = title + "."
    a, b, c = fact, request, note
    # 1. Keep punctuation that the recognizer has already supplied.
    first = pick(tag + "first", [(a, b), (a, c), (titleline, b), (b, c)])
    yield "line", f"{first[0]} {line} {first[1]}", "\n".join(first)
    p1, p2 = pick(
        tag + "parts",
        [(a, b + " " + c), (a + " " + b, c), (titleline, a + " " + b + " " + c)],
    )
    yield "paragraph", f"{p1} {para} {p2}", p1 + "\n\n" + p2
    line2 = "Nova linha." if pt else "New line."
    x, y = pick(
        tag + "multi",
        [
            (f"{titleline} {line2} {a} {line} {b}", f"{titleline}\n{a}\n{b}"),
            (f"{a} {line} {b} {para} {c}", f"{a}\n{b}\n\n{c}"),
            (f"{titleline} {para} {a} {line2} {c}", f"{titleline}\n\n{a}\n{c}"),
            (f"{a} {line2} {b} {line2} {c}", f"{a}\n{b}\n{c}"),
        ],
    )
    yield "layout", x, y
    # 2. Explicit punctuation and quotation marks use straight double quotes.
    pre, post = pick(
        tag + "quote",
        (
            [
                ("O título é", ""),
                ("No campo de assunto escreva", ""),
                ("Vamos usar", "como título"),
                ("O texto se chama", ""),
                ("Inclua", "no índice"),
                ("A primeira seção se chama", ""),
            ]
            if pt
            else [
                ("The title is", ""),
                ("The subject line reads", ""),
                ("Let's use", "as the title"),
                ("The piece is called", ""),
                ("Include", "in the index"),
                ("The first section is called", ""),
            ]
        ),
    )
    post = (" " + post) if post else ""
    x, y = pick(
        tag + "qshape",
        [
            (f"{pre} {oq} {title} {cq}{post} {stop}", f'{pre} "{title}"{post}.'),
            (f"{pre} {oq} {title} {cq}{post}. {a}", f'{pre} "{title}"{post}. {a}'),
            (
                f"{heading} {colon} {oq} {title} {cq} {line2} {a}",
                f'{heading}: "{title}"\n{a}',
            ),
        ],
    )
    yield "quote", x, y
    lead = pick(
        tag + "lead",
        ["Por favor", "Se der", "Quando puder", "Se não for incômodo", "Antes de sair"]
        if pt
        else [
            "If you can",
            "When you have time",
            "Before you leave",
            "If possible",
            "When you get a chance",
        ],
    )
    gentle = "por favor" if pt else "please"
    direct = "Um pedido" if pt else "One request"
    x, y = pick(
        tag + "punct",
        [
            (f"{lead} {comma} {lower(b[:-1])} {stop}", f"{lead}, {lower(b)}"),
            (f"{a} {b[:-1]} {comma} {gentle} {stop}", f"{a} {b[:-1]}, {gentle}."),
            (f"{a[:-1]} {semi} {lower(b[:-1])} {stop}", f"{a[:-1]}; {lower(b)}"),
            (f"{a[:-1]} {stop} {c[:-1]} {stop}", f"{a} {c}"),
            (f"{direct} {colon} {lower(b[:-1])} {stop}", f"{direct}: {lower(b)}"),
            (
                f"{a[:-1]} {stop} {b[:-1]} {comma} {gentle} {stop} {c}",
                f"{a} {b[:-1]}, {gentle}. {c}",
            ),
        ],
    )
    yield "punctuation", x, y
    hello = pick(
        tag + "hello",
        ["Oi", "Olá", "Bom dia", "Boa tarde", "Boa noite"]
        if pt
        else ["Hi", "Hello", "Good morning", "Good afternoon", "Good evening"],
    )
    recipient = pick(
        tag + "who",
        [
            "Ana",
            "Eva",
            "Miguel",
            "Chris",
            "Leo",
            "Vera",
            "Nina",
            "Mia",
            "Sam",
            "Alex",
            "Daniel",
            "Iris",
            "Kelly",
            "Robin",
            "Mel",
            "Laura",
        ],
    )
    x, y = pick(
        tag + "message",
        [
            (
                f"{hello} {comma} {recipient} {stop} {line2} {a} {b}",
                f"{hello}, {recipient}.\n{a} {b}",
            ),
            (
                f"{hello}, {recipient}. {para} {a[:-1]} {stop} {b} {line} {c}",
                f"{hello}, {recipient}.\n\n{a} {b}\n{c}",
            ),
            (
                f"{heading} {colon} {title} {para} {a} {b} {c}",
                f"{heading}: {title}\n\n{a} {b} {c}",
            ),
            (
                f"{recipient} {comma} {lower(b[:-1])} {stop} {line} {c}",
                f"{recipient}, {lower(b)}\n{c}",
            ),
        ],
    )
    yield "message", x, y
    # 3. Literal terms must remain words, even if the sentence is unquoted.
    term = pick(
        tag + "term",
        (
            [
                "nova linha",
                "ponto final",
                "vírgula",
                "novo parágrafo",
                "abre aspas",
                "fecha aspas",
                "dois pontos",
                "quebra de linha",
                "ponto e vírgula",
                "deixe uma linha em branco",
            ]
            if pt
            else [
                "new line",
                "period",
                "comma",
                "new paragraph",
                "open quote",
                "close quote",
                "colon",
                "line break",
                "semicolon",
                "leave a blank line",
            ]
        ),
    )
    literal = pick(
        tag + "literal",
        (
            [
                f'Conte quantas vezes aparece a expressão {term} no texto "{title}".',
                f'O verbete {term} aparece logo depois de "{title}".',
                f'No arquivo "{title}", mantenha {term} por extenso.',
                f"No roteiro de {title}, quem fala a parte que diz {term}?",
                f'Estou procurando por "{term}" no documento {title}.',
                f"De onde veio a expressão {term} no artigo sobre {lower(title)}?",
                f'A locução de "{title}" termina com a expressão {term}.',
                f"Anotei {term} na lista de palavras do projeto {title}.",
            ]
            if pt
            else [
                f'Count how often the expression {term} occurs in "{title}".',
                f'The entry for {term} comes right after "{title}".',
                f'In the file "{title}", leave {term} spelled out.',
                f"Who says the words {term} in the script for {title}?",
                f'I am looking for "{term}" in the document {title}.',
                f"Where did the phrase {term} come from in the article on {lower(title)}?",
                f'The voiceover for "{title}" ends with the term {term}.',
                f"I wrote {term} in the word list for {title}.",
            ]
        ),
    )
    yield "literal", literal, literal
    clean = pick(
        tag + "clean",
        [
            f"{a} {b} {c}",
            f"{a}\n{b}",
            f"{title}\n\n{b} {c}",
            f"{a}\n{b}\n{c}",
            f"{hello}, {recipient}.\n{b}",
        ],
    )
    yield "formatted", clean, clean


def slot(text):
    return text.split("|")


def repairs(frame, lang, pattern, context):
    """Two value slots. Each direction has its own superseded values."""
    pt = lang == "pt"
    tag = frame + lang
    head, x, middle, y, tail = re.fullmatch(
        r"([^{}]+)\{([^{}]+)\}([^{}]+)\{([^{}]+)\}([^{}]*)", pattern
    ).groups()
    a, b, c = pick(
        tag + "left", [slot(x), slot(x)[1:] + slot(x)[:1], list(reversed(slot(x)))]
    )
    d, e, f = pick(
        tag + "right", [slot(y), slot(y)[1:] + slot(y)[:1], list(reversed(slot(y)))]
    )
    assert len({a, b, c}) == len({d, e, f}) == 3

    def phrase(u, v):
        return head + u + middle + v + tail

    cues = (
        [
            "quer dizer",
            "aliás",
            "digo",
            "perdão",
            "corrigindo",
            "ou melhor",
            "não",
            "desculpa",
            "na verdade",
            "melhor dizendo",
        ]
        if pt
        else [
            "I mean",
            "sorry",
            "actually",
            "no",
            "correction",
            "make that",
            "rather",
            "wait",
            "I meant",
            "or rather",
        ]
    )
    i = pick(tag + "cue", range(len(cues)))
    ca, cb, cc = (cues[(i + j) % len(cues)] for j in (0, 3, 5))
    mark = pick(tag + "mark", [", ", ", ", ", ", "... "])

    def revise(u, cue, v):
        return u + mark + cue + ", " + v

    ap = pick(tag + "suffix", ["", " " + context])
    yield (
        "nested_left",
        phrase(revise(revise(a, ca, b), cb, c), d) + ap,
        phrase(c, d) + ap,
    )
    yield "nested_right", phrase(b, revise(revise(f, cb, d), cc, e)), phrase(b, e)
    yield (
        "two_slots",
        phrase(revise(c, cb, a), revise(d, ca, f)) + " " + context,
        phrase(a, f) + " " + context,
    )
    if pt:
        undo = [
            "Não, risca isso.",
            "Apaga essa frase.",
            "Esquece o que eu disse.",
            "Cancela esse recado.",
            "Não, deixa eu falar de novo.",
            "Retiro o que eu disse.",
            "Desconsidera a frase anterior.",
            "Não, começa de novo.",
        ]
        fixups = [
            'Troque "{u}" por "{v}".',
            'Onde eu disse "{u}", leia "{v}".',
            "Corrigindo, era {v}, não {u}.",
            "Na verdade, eu quis dizer {v} em vez de {u}.",
            'Substitua "{u}" por "{v}".',
            "Uma correção: {v} no lugar de {u}.",
            "Eu disse {u}, mas o certo é {v}.",
        ]
        step = ["Pensando bem,", "Não,", "Quer dizer,", "Na verdade,", "Desculpa,"]
        line = pick(tag + "break", ["Nova linha.", "Quebra de linha.", "nova linha"])
        alt = " ou "
        history = ("Texto original", "Versão revisada")
    else:
        undo = [
            "No, scratch that.",
            "Delete that sentence.",
            "Forget what I just said.",
            "Cancel that message.",
            "No, let me start over.",
            "I take that back.",
            "Disregard that last sentence.",
            "Start again.",
        ]
        fixups = [
            'Change "{u}" to "{v}".',
            'Where I said "{u}", use "{v}".',
            "Correction, it was {v}, not {u}.",
            "Actually, I meant {v} instead of {u}.",
            'Replace "{u}" with "{v}".',
            "One correction: {v} in place of {u}.",
            "I said {u}, but it should be {v}.",
        ]
        step = ["On second thought,", "No,", "I mean,", "Actually,", "Sorry,"]
        line = pick(tag + "break", ["New line.", "Line break.", "new line"])
        alt = " or "
        history = ("Original wording", "Revised version")

    def fix(u, v, key):
        return pick(tag + key, fixups).format(u=u, v=v)

    start = phrase(a, d) + " " + context
    changes = [fix(a, c, "f1"), fix(d, e, "f2")]
    if i % 2:
        changes = changes[::-1]
    yield "long_range", start + " " + " ".join(changes), phrase(c, e) + " " + context
    yield (
        "cascade",
        phrase(b, e) + " " + fix(b, c, "early") + " " + fix(c, a, "late"),
        phrase(a, e),
    )
    yield (
        "restate",
        phrase(a, f) + " " + pick(tag + "undo", undo) + " " + phrase(b, d) + ap,
        phrase(b, d) + ap,
    )
    yield (
        "retained_suffix",
        phrase(c, e) + " " + context + " " + fix(e, f, "end"),
        phrase(c, f) + " " + context,
    )
    yield (
        "mixed_break",
        phrase(revise(a, cc, c), revise(f, cb, d)) + " " + line + " " + context,
        phrase(c, d) + "\n" + context,
    )
    redirect = pick(tag + "rv", step)
    yield (
        "restart",
        phrase(b, d) + " " + redirect + " " + lower(phrase(c, f)) + " " + context,
        phrase(c, f) + " " + context,
    )
    choice = pick(tag + "which", [phrase(b + alt + a, f), phrase(c, d + alt + e)]) + ap
    yield "choice", choice, choice
    quoted = f'{history[0]}: "{phrase(a, e)}" {history[1]}: "{phrase(c, d)}"'
    yield "prior_version", quoted, quoted
    clean = phrase(b, f) + " " + context
    yield "clean", clean, clean


def generate():
    for family, key, lang, examples in frames():
        for category, x, y in examples:
            group = f"{SOURCE}/{family}-{key}"
            yield {
                "id": group + "-" + lang + "-" + category,
                "source": SOURCE,
                "group": group,
                "language": lang,
                "category": category,
                "input": x,
                "target": y,
            }


def frames():
    for key, *parts in lexicon("messages.psv", "|", 9):
        for lang, vals in [("pt", parts[:4]), ("en", parts[4:])]:
            yield "format", key, lang, commands(key, lang, *vals)
    for key, px, pc, ex, ec in lexicon("reroutes.psv", ";", 5):
        for lang, pattern, context in [("pt", px, pc), ("en", ex, ec)]:
            yield "repair", key, lang, repairs(key, lang, pattern, context)
    for key, lang, category, x, y in lexicon("situations.psv", "|", 5):
        x = x.replace("\\n", "\n")
        yield (
            "situation",
            key,
            lang,
            [(category, x, x if y == "=" else y.replace("\\n", "\n"))],
        )


def normalized(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def identity(text):
    return sha(normalized(text).encode())


def encoded(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for r in rows
    ).encode()


def checked(path, key):
    data = path.read_bytes()
    if sha(data) != FROZEN[key] or not data.endswith(b"\n"):
        raise ValueError("Expected frozen " + key)
    return data


def profile(rows):
    sources = [r["input"] for r in rows]
    vocabularies = {}
    for language in ("pt", "en"):
        words = [
            normalized(r["input"]).split() for r in rows if language == r["language"]
        ]
        sizes = sorted(map(len, words))
        vocabularies[language] = {
            "rows": len(words),
            "tokens": sum(sizes),
            "types": len({w for line in words for w in line}),
            "word_quantiles": {
                str(q): sizes[(len(sizes) - 1) * q // 100]
                for q in (0, 25, 50, 75, 95, 100)
            },
        }
    return {
        "rows": len(rows),
        "unique_inputs": len(set(sources)),
        "unique_targets": len({r["target"] for r in rows}),
        "copies": sum(r["input"] == r["target"] for r in rows),
        "groups": len({r["group"] for r in rows}),
        "categories": dict(Counter(r["category"] for r in rows)),
        "language": vocabularies,
    }


def build(base=BASE, dest=DEST):
    train, dev = (checked(base / (s + ".jsonl"), s) for s in ("train", "dev"))
    # Index hashes only. Never expose held-out strings to generators or logs.
    held = {
        identity(value)
        for line in dev.splitlines()
        for k, value in json.loads(line).items()
        if k in ("input", "target")
    }
    used = {sha(json.loads(line)["input"].encode()) for line in train.splitlines()}
    extra = []
    excluded = Counter()
    ids = set()
    for row in generate():
        x, y = row["input"], row["target"]
        assert row["id"] not in ids
        ids.add(row["id"])
        assert all(
            s
            and s.strip() == s
            and "  " not in s
            and "<|" not in s
            and "\n\n\n" not in s
            and not re.search(r"[\n] | [\n]", s)
            for s in (x, y)
        )
        if identity(x) in held or identity(y) in held:
            excluded["development_hash"] += 1
        elif sha(x.encode()) in used:
            excluded["duplicate_input"] += 1
        else:
            extra.append(row)
            used.add(sha(x.encode()))
    extra.sort(key=lambda r: sha(r["id"].encode()))
    extension = encoded(extra)
    files = {"train-extra": extension, "train": train + extension, "dev": dev}
    result = {
        "frozen": FROZEN,
        "generated": len(ids),
        "excluded": dict(excluded),
        "extension": profile(extra),
        "files": {
            k: {"sha256": sha(data), "rows": len(data.splitlines())}
            for k, data in files.items()
        },
        "license_extra_only": LICENSE,
        "lexicons": {
            n: sha((HERE / n).read_bytes())
            for n in ("messages.psv", "reroutes.psv", "situations.psv")
        },
    }
    dest.mkdir(parents=True, exist_ok=True)
    for k, data in files.items():
        (dest / (k + ".jsonl")).write_bytes(data)
    (dest / "manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (dest / "public/data").mkdir(parents=True, exist_ok=True)
    (dest / "public/data/train.jsonl").write_bytes(extension)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
