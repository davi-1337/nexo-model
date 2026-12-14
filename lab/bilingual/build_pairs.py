"""Build original Brazilian Portuguese and English paired dictation edits. CC0 1.0."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".local/v2/bilingual"
SEED = 17731
NAMES = {
    "pt": "Vera Rita Lia Lina Nina Eva Rui Leo Lúcio Zeca Luan Luís Iara Bia Rosa Mila Nilo Dante Raul Alice Isabel Elisa Jonas Helena Bento Caio Noé Joana Íris Pedro Lucas Lara André Marina César Mauro Marta Rafael Vítor",
    "en": "Anna James Nora Robin June Omar Pete Jules Liam Finn May Ella Henry Luke Eva Kim Alex Riley Blake Morgan Iris Hugo Val Max Jamie Zoe Sam Liz Noah Sarah Clara Oliver Logan Ethan Claire Matt Carla Vincent",
    "dev": "Ayla Renata Sol Dario Ananda Paulo Anne Roger Simone Esther Pablo Olivera",
}
WHEN = {
    "pt": "amanhã|hoje|no domingo|na segunda|na terça|na quarta|na quinta|na sexta|no sábado|de manhã|à tarde|à noite|na próxima semana|daqui a pouco|depois do almoço|antes do jantar|às 9h|às 14h|às 17h30|ao meio-dia|até sexta|no dia 15|no dia 24|depois de amanhã|no mês que vem|daqui a dois dias|no fim de semana",
    "en": "tomorrow|today|on Sunday|on Monday|on Tuesday|on Wednesday|on Thursday|on Friday|on Saturday|in the morning|in the afternoon|in the evening|next week|later|after lunch|before dinner|at 9 am|at 2 pm|at 5:30 pm|at noon|by Friday|on the 15th|on the 24th|next month|in two days|this weekend|tomorrow morning",
}
# @ and # are distinct people. ^ is an infinitive, $ is an object and % is a time.
TEMPLATES = [
    ("@, você pode ^ $ %?", "@, can you ^ $ %?"),
    ("@ vai ^ $ %.", "@ will ^ $ %."),
    ("@ precisa ^ $ %.", "@ needs to ^ $ %."),
    ("@ prefere ^ $ %.", "@ prefers to ^ $ %."),
    ("Por favor, peça para @ ^ $ %.", "Please ask @ to ^ $ %."),
    ("Lembre @ de ^ $ %.", "Remind @ to ^ $ %."),
    ("Você consegue ^ $ %?", "Could you ^ $ %?"),
    ("Não vamos ^ $ %.", "We won't ^ $ %."),
    ("Posso ^ $ %?", "Can I ^ $ %?"),
    ("Quero ^ $ %.", "I want to ^ $ %."),
    ("@, vamos ^ $ %?", "@, shall we ^ $ %?"),
    ("Será que @ consegue ^ $ %?", "Do you think @ can ^ $ %?"),
    ("@ e # vão ^ $ %.", "@ and # will ^ $ %."),
    ("A ideia de @ é ^ $ %.", "@'s plan is to ^ $ %."),
    ("Acho que @ pode ^ $ %.", "I think @ could ^ $ %."),
    ("@ não consegue ^ $ %.", "@ can't ^ $ %."),
    ("Precisamos ^ $ %.", "We need to ^ $ %."),
    ("@ prometeu ^ $ %.", "@ promised to ^ $ %."),
    ("Ainda dá para ^ $ %?", "Can we still ^ $ %?"),
    ("@ me pediu para ^ $ %.", "@ asked me to ^ $ %."),
    ("Devo ^ $ %?", "Should I ^ $ %?"),
    ("Talvez seja melhor ^ $ %.", "Maybe we should ^ $ %."),
    ("@, não esqueça de ^ $ %.", "@, don't forget to ^ $ %."),
    ("Que tal ^ $ %?", "How about we ^ $ %?"),
    ("Ajude @ a ^ $ %.", "Help @ ^ $ %."),
    ("# pode ajudar @ a ^ $ %.", "# can help @ ^ $ %."),
    ("@ ainda quer ^ $ %?", "Does @ still want to ^ $ %?"),
    ("@ decidiu ^ $ %.", "@ decided to ^ $ %."),
    ("Não sei se @ vai ^ $ %.", "I'm not sure whether @ will ^ $ %."),
    ("@ se ofereceu para ^ $ %.", "@ offered to ^ $ %."),
]
GRAMMAR = [
    (
        "@ e # vai ^ $ %.",
        "@ e # vão ^ $ %.",
        "@ and # is going to ^ $ %.",
        "@ and # are going to ^ $ %.",
    ),
    (
        "Nós precisa ^ $ %.",
        "Nós precisamos ^ $ %.",
        "We needs to ^ $ %.",
        "We need to ^ $ %.",
    ),
    (
        "@ e # consegue ^ $ %?",
        "@ e # conseguem ^ $ %?",
        "Does @ and # plan to ^ $ %?",
        "Do @ and # plan to ^ $ %?",
    ),
    (
        "A gente vamos ^ $ %.",
        "A gente vai ^ $ %.",
        "@ want to ^ $ %.",
        "@ wants to ^ $ %.",
    ),
    (
        "Eles pretende ^ $ %.",
        "Eles pretendem ^ $ %.",
        "They plans to ^ $ %.",
        "They plan to ^ $ %.",
    ),
]
EDITS = [
    "clean",
    "clean",
    "number",
    "number",
    "time",
    "time",
    "name",
    "restart",
    "repeat",
    "repeat",
    "filler",
    "hesitation",
    "grammar",
    "grammar",
    "punctuation",
    "restart",
]
MARKERS = (
    ["quer dizer", "digo", "corrigindo", "ou melhor", "desculpa", "na verdade"],
    ["I mean", "sorry", "make that", "actually", "correction", "no"],
)
FILLERS = (
    ["Hum, ", "É, ", "Ah, ", "Hã, ", "Bom, hum, "],
    ["Um, ", "Uh, ", "Er, ", "Well, um, ", "Hmm, "],
)
QUANTITIES = (
    "3 4 5 6 7 8 9 10 11 12 três quatro cinco seis sete oito nove dez onze doze",
    "3 4 5 6 7 8 9 10 11 12 three four five six seven eight nine ten eleven twelve",
)


def key(text):
    return " ".join(
        re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.casefold()))
    )


def create(rng, scene, lang, dev, mode):
    j = int(lang == "en")
    who, other, old = rng.sample(NAMES["dev" if dev else lang].split(), 3)
    when, earlier = rng.sample(WHEN[lang].split("|"), 2)
    verb, obj, cond = scene[1 + j], rng.choice(scene[3 + j].split(",")), scene[5 + j]
    if not j:
        article, noun = obj.split(" ", 1)
    else:
        article, noun = "the", obj
    numbers = QUANTITIES[j].split()
    qty = rng.choice(numbers)
    previous = rng.choice(
        [s for i, s in enumerate(numbers) if i % 10 != numbers.index(qty) % 10]
    )
    if mode != "number" and rng.random() < 0.43:
        qty = article
    pattern = rng.choice(TEMPLATES)[j]
    if mode == "name":
        pattern = rng.choice(
            [p[j] for p in TEMPLATES if "@" in p[j] and "@'s" not in p[j]]
        )
    raw = pattern
    if mode == "grammar":
        raw, pattern = rng.choice(GRAMMAR)[2 * j : 2 * j + 2]
    slots = {"@": who, "#": other, "^": verb, "$": qty + " " + noun, "%": when}
    noisy = dict(slots)
    marker = rng.choice(MARKERS[j])
    if mode in ("number", "time", "name"):
        slot, bad = {
            "number": ("$", previous),
            "time": ("%", earlier),
            "name": ("@", old),
        }[mode]
        noisy[slot] = f"{bad}, {marker}, {slots[slot]}"
    elif mode == "repeat":
        slot = rng.choice(["^", "$", "%"])
        noisy[slot] = slots[slot] + rng.choice([", ", " "]) + slots[slot]
    elif mode == "hesitation":
        noisy["^"] = rng.choice(["hum, ", "hã, "] if not j else ["um, ", "uh, "]) + verb

    def render(text, values):
        for k, v in values.items():
            text = text.replace(k, v)
        if include:
            text = text[:-1] + " " + cond + text[-1]
        return text

    include = rng.random() < 0.55
    target = render(pattern, slots)
    source = render(raw, noisy)
    if mode == "restart":
        start = rng.choice(
            ["Eu ia dizer", "Eu queria", "Eu estava", "Acho que eu"]
            if not j
            else ["I was going to", "I wanted to", "I was", "I thought I"]
        )
        source = start + "... " + source
    elif mode == "filler":
        source = rng.choice(FILLERS[j]) + source
    elif mode == "punctuation":
        source = source[:-1].replace(",", "")
        if source.split()[0] not in (who, other, "I") and not source.startswith(
            ("I'm", who + "'s")
        ):
            source = source[0].lower() + source[1:]
    assert (mode == "clean") == (source == target)
    assert not re.search("[@#$%^]", source + target)
    assert all(s in source for s in (when, noun, verb, qty))
    assert not include or cond in source and cond in target
    assert not ("@" in pattern and (who not in target or who not in source))
    assert not ("#" in pattern and (other not in target or other not in source))
    assert all(s in target for s in (when, noun, verb, qty))
    return source, target


def main(out=OUT):
    rng = random.Random(SEED)
    scenes = [
        s.split("|")
        for s in (HERE / "scenes.txt").read_text().splitlines()
        if s and not s.startswith("#")
    ]
    assert len(scenes) == len({s[0] for s in scenes}) == 68
    out.mkdir(exist_ok=True, parents=True)
    taken = set()
    receipt = {
        "seed": SEED,
        "license": "CC0-1.0",
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scenes": hashlib.sha256((HERE / "scenes.txt").read_bytes()).hexdigest(),
    }
    for split, limit in [("dev", 128), ("train", 800)]:
        dev = split == "dev"
        rows = []
        for scene in scenes:
            if scene[0].startswith("dev-") != dev:
                continue
            for lang in ("pt", "en"):
                for i in range(limit):
                    mode = EDITS[i % len(EDITS)]
                    for _ in range(500):
                        source, target = create(rng, scene, lang, dev, mode)
                        if not (
                            6 <= len(target.split()) <= 22
                            and 6 <= len(source.split()) <= 22
                        ):
                            continue
                        keys = {key(source), key(target)}
                        if not keys & taken:
                            break
                    else:
                        raise ValueError((scene[0], lang, mode))
                    taken.update(keys)
                    rows.append(
                        {
                            "id": f"bi1-{scene[0]}-{lang}-{i:04d}",
                            "lang": lang,
                            "input": source,
                            "target": target,
                            "family": scene[0],
                            "origin": "original-cc0-" + mode,
                        }
                    )
        rng.shuffle(rows)
        path = out / (split + ".jsonl")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if path.exists():
            if tmp.read_bytes() != path.read_bytes():
                raise ValueError(f"Output differs from existing {path.name}")
            tmp.unlink()
        else:
            tmp.replace(path)
        receipt[split] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(rows),
            "origins": Counter(r["origin"] for r in rows),
            "languages": Counter(r["lang"] for r in rows),
        }
        print(split, receipt[split], flush=True)
    (out / "manifest.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
