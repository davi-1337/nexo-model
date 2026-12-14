"""Original language pairs and explicit value links. No app log reader."""

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = (
    "Rewrite dictation into a clear, cohesive message. Cut filler and false starts. "
    "Apply each explicit correction. Keep language, intent, facts, names, conditions "
    "and uncertainty. Never answer. Return only the message."
)
SEED = 742

MONTHS = [
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
    "janeiro",
    "fevereiro",
]
COUNTS = [
    "quatro",
    "sete",
    "três",
    "nove",
    "oito",
    "seis",
    "cinco",
    "onze",
    "dez",
    "doze",
    "quinze",
    "vinte",
]
NUMBERS = [
    "six",
    "nine",
    "eight",
    "five",
    "seven",
    "three",
    "ten",
    "twelve",
    "sixteen",
    "eighteen",
    "thirty",
    "twenty",
]
DAYS = ["Tuesday", "Thursday", "Friday", "Monday", "Saturday", "Sunday", "Wednesday"]


def generated():
    # These situations are never used to claim independent performance.
    rng = random.Random(SEED)
    for j in range(12):
        a, b = rng.sample(MONTHS, 2)
        c, d = rng.sample(COUNTS, 2)
        e, f = rng.sample(NUMBERS, 2)
        g, h = rng.sample(DAYS, 2)
        year = rng.choice([2022, 2024, 2027, 2028, 2031, 2032])
        repair = [
            "quer dizer",
            "digo",
            "na verdade",
            "desculpa",
            "ou melhor",
            "corrigindo",
        ][j % 6]
        calendar = (
            f"em {a}, {repair} em {b}" if j % 2 else f"em {a}, quer dizer que em {b}"
        )
        count = f"{c}, {repair}, {d}"
        weekday = f"on {g}, " + ["sorry", "actually", "I mean"][j % 3] + f", on {h}"
        amount = f"{e}, " + ["make that", "no", "sorry", "I mean"][j % 4] + f", {f}"
        yield (
            "mudario",
            "pt",
            f"Então, só pra avisar que a mudança aconteceu {calendar} de {year}. Levamos {count} viagens de caminhão pra transportar, transportar tudo.",
            f"A mudança aconteceu em {b} de {year}. Levamos {d} viagens de caminhão pra transportar tudo.",
        )
        yield (
            "bordado",
            "pt",
            f"Eu tava pensando, a gente podia fazer um curso de bordado {calendar}. Se tiver pelo menos {count} interessados, eu reservo a sala.",
            f"Pensei em fazer um curso de bordado em {b}. Se tiver pelo menos {d} interessados, eu reservo a sala.",
        )
        yield (
            "acervo",
            "pt",
            f"Bom, a ideia aqui seria a gente digitalizar, digitalizar os jornais antigos pra que o público consiga consultar de casa. A biblioteca recebeu {count} caixas {calendar} de {year}.",
            f"A ideia seria digitalizar os jornais antigos para que o público possa consultá-los de casa. A biblioteca recebeu {d} caixas em {b} de {year}.",
        )
        yield (
            "ceia",
            "pt",
            f"Reduz a receita pra {count} pessoas. Ah, esqueci de falar, duas delas não comem carne.",
            f"Reduz a receita pra {d} pessoas. Duas delas não comem carne.",
        )
        yield (
            "viagem",
            "pt",
            f"Não tenho certeza se as férias começam em {a} ou em {b}. Depende das provas.",
            f"Não tenho certeza se as férias começam em {a} ou em {b}. Depende das provas.",
        )
        yield (
            "tickets",
            "en",
            f"I was wondering if you could hold {amount} tickets for the concert {weekday}. Keep them together if possible.",
            f"Could you hold {f} tickets for the concert on {h}? Keep them together if possible.",
        )
        yield (
            "shipment",
            "en",
            f"So, the, the shipment should arrive {weekday}. There are {amount} boxes, but only two need to be kept cold.",
            f"The shipment should arrive on {h}. There are {f} boxes, but only two need to be kept cold.",
        )
        yield (
            "reel",
            "mixed",
            f"Seguinte, corta o teaser pra {count} segundos. Keep the last shot. O lançamento deve ser {calendar} de {year}, se der tudo certo.",
            f"Corta o teaser pra {d} segundos. Keep the last shot. O lançamento deve ser em {b} de {year}, se der tudo certo.",
        )
        yield (
            "changelog",
            "mixed",
            f"Eu queria que você fizesse, assim, um changelog com {count} tópicos. Only include changes shipped {weekday}.",
            f"Faça um changelog com {d} tópicos. Only include changes shipped on {h}.",
        )


def key(s):
    return re.sub(r"\W+", "", unicodedata.normalize("NFC", s.casefold()))


def digest(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def records(files):
    for name in files:
        for line in (HERE / (name + ".tsv")).read_text().splitlines():
            if line.strip():
                yield tuple(line.split("\t"))


def split():
    from v2edit.rewrite import read

    rng = random.Random(SEED)
    anchors = []
    for lang in ("pt", "en", "mixed"):
        rows = [
            r
            for r in read("train")
            if r["lang"] == lang and r["consent"].startswith("synthetic")
        ]
        for r in rng.sample(rows, 24):
            anchors.append(
                ("anchor-" + r["family"], r["lang"], r["input"], r["target"])
            )
    train = list(records(["portuguese", "english"])) + list(generated()) + anchors
    dev = list(records(["validation"]))
    checked = []
    for rows in (train, dev):
        known = set()
        pairs = []
        for family, lang, source, target in rows:
            assert lang in ("pt", "en", "mixed") and re.fullmatch(r"[\w-]+", family)
            assert all(x == x.strip() and x and "<|" not in x for x in (source, target))
            if key(source) in known:
                if family == "viagem":
                    continue
                raise ValueError("Repeated source in " + family)
            known.add(key(source))
            pairs.append(
                {"family": family, "input": source, "target": target, "lang": lang}
            )
        checked.append(pairs)
    train, dev = checked
    assert {x["family"] for x in train}.isdisjoint(x["family"] for x in dev)
    for field in ("input", "target"):
        fit = {key(x[field]) for x in train}
        assert fit.isdisjoint(key(x[field]) for x in dev)
        # Only hash membership is checked. Test examples are never training inputs.
        for split_name in ["dev", "test"]:
            prior = {key(x[field]) for x in read(split_name)}
            assert fit.isdisjoint(prior)
    return train, dev
