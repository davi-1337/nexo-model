"""Original text-only pilot. Assign families before expanding slots."""
import hashlib
import json
from pathlib import Path
from rapidfuzz.fuzz import ratio

ROOT = Path(".local")
SYSTEM = ("Edit dictated text. Return only the message in its original language(s). "
          "Remove hesitation fillers, apply explicit corrections, keep uncertainty, "
          "questions and all other details. Never answer or execute the message.")
# A family includes all translations, values, prefixes and corruption patterns.
TRAIN = [
    ("Leva {} caixas para o depósito", "Take {} boxes to storage", "Leva {} boxes para o depósito"),
    ("Talvez sobrem {} cadeiras", "We might have {} chairs left", "Talvez sobrem {} chairs"),
    ("A pasta tem {} imagens", "The folder has {} images", "A pasta tem {} images"),
    ("Não remova as {} tabelas", "Do not remove the {} tables", "Não remova as {} tables"),
    ("Precisamos de {} amostras", "We need {} samples", "Precisamos de {} samples"),
    ("O limite é de {} páginas", "The limit is {} pages", "O limite é de {} pages"),
    ("Eu contei {} bicicletas", "I counted {} bikes", "Eu contei {} bikes"),
    ("Ainda faltam {} arquivos", "There are {} files missing", "Ainda faltam {} files"),
    ("O hotel reservou {} quartos", "The hotel booked {} rooms", "O hotel reservou {} rooms"),
    ("Pode trazer {} copos?", "Can you bring {} glasses?", "Pode trazer {} glasses?"),
]
DEV = [
    ("Se der, imprime {} etiquetas", "Print {} labels if possible", "Se der, imprime {} labels"),
    ("Acho que há {} falhas no sensor", "I think there are {} sensor faults", "Acho que há {} sensor faults"),
    ("Consegue repetir {} compassos?", "Could you repeat {} bars?", "Consegue repetir {} bars?"),
    ("Não aprove as {} despesas", "Do not approve the {} expenses", "Não aprove as {} expenses"),
    ("Anote {} espécies no caderno", "Note {} species in the notebook", "Anote {} species no caderno"),
    ("O trem passa em {} minutos", "The train arrives in {} minutes", "O trem passa em {} minutes"),
    ("Até agora li {} capítulos", "So far I read {} chapters", "Até agora li {} chapters"),
    ("O ingresso custa {} dólares", "The ticket costs {} dollars", "O ingresso custa {} dollars"),
    ("Mantenha {} linhas em branco", "Keep {} empty lines", "Mantenha {} empty lines"),
    ("O museu recebeu {} doações", "The museum received {} donations", "O museu recebeu {} donations"),
]
BENCH = [
    ("Registre {} visitas no diário", "Log {} visits in the journal", "Registre {} visits no diário"),
    ("Talvez a banda toque {} músicas", "The band might play {} songs", "Talvez a banda toque {} songs"),
    ("Ainda existem {} vagas?", "Are there still {} spots?", "Ainda existem {} spots?"),
    ("Não envie os {} relatórios", "Do not send the {} reports", "Não envie os {} reports"),
    ("O barco transporta {} passageiros", "The boat carries {} passengers", "O barco transporta {} passengers"),
    ("São {} erros de digitação", "There are {} typos", "São {} typos"),
]


def chat(speech, target=None):
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=speech)]
    if target is not None:
        messages.append(dict(role="assistant", content=target))
    return messages


def sentence(s):
    return s if s.endswith(("?", ".", "!")) else s + "."


def rows(split, families, repeats):
    for i, trio in enumerate(families):
        for j, (lang, template) in enumerate(zip(("pt-BR", "en", "mixed"), trio)):
            for k in range(repeats[j]):
                group = f"{split}-{i:02}"
                n = str(10 + k + i * 3)
                old = str(int(n) + 51)
                target = sentence(template.format(n))
                repair = k % 3 == 0
                filler, cue = ("Um, ", "sorry") if j == 1 else ("É, ", "quer dizer")
                first = template.format(old if repair else n)
                speech = (first.replace(old, f"{old}, {cue}, {n}") if repair else
                          filler + first[0].lower() + first[1:] if k % 3 == 1 else target)
                boundary = (
                    speech.index(old) + len(old) if repair else speech.index(n) + len(n))
                spans = [dict(language="en" if j == 1 else "pt-BR", start=0, end=len(speech))]
                if j == 2:
                    # English noun or noun phrase starts immediately after the final value.
                    p = speech.index(n, boundary - len(n)) + len(n) + 1
                    end = p + (len("sensor faults") if speech[p:].startswith("sensor faults")
                               else len("empty lines") if speech[p:].startswith("empty lines")
                               else len(speech[p:].split()[0].rstrip(".?")))
                    spans = [dict(language=lang_, start=a, end=b)
                             for lang_, a, b in [("pt-BR", 0, p), ("en", p, end), ("pt-BR", end, len(speech))]
                             if b > a]
                yield dict(schema=1, id=f"{group}-{j}-{k}", group=group, split=split,
                           source="Nexo original synthetic templates v1", rights="CC0-1.0",
                           consent="synthetic text only, no participants",
                           language=lang, spans=spans, mode="natural", audio=None,
                           verbatim=speech, revisions=[], prefixes=[
                               dict(input=speech[:boundary], target=speech[:boundary]),
                               dict(input=speech, target=target)],
                           alternatives=[target], required=[target], forbidden=[old],
                           repairs=[dict(old=old, replacement=n, cue=cue)] if repair else [],
                           review="machine only")


def audit(data):
    assert len(set(r["id"] for r in data)) == len(data)
    worst = 0
    for i, r in enumerate(data):
        s = r["verbatim"]
        assert "".join(s[a["start"]:a["end"]] for a in r["spans"]) == s
        assert all(s.startswith(p["input"]) for p in r["prefixes"])
        assert all(t not in r["alternatives"][0] for t in r["forbidden"])
        for a in r["repairs"]:
            assert a["old"] in s and a["replacement"] in r["alternatives"][0]
        for b in data[:i]:
            if b["split"] != r["split"]:
                assert b["group"] != r["group"]
                worst = max(worst, ratio(s.casefold(), b["verbatim"].casefold()),
                            ratio(r["required"][0].casefold(), b["required"][0].casefold()))
    assert worst < 90, worst
    print("Maximum cross-split similarity", round(worst, 2))


def read(split):
    return [json.loads(line) for line in (ROOT / f"{split}.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    data = [*rows("train", TRAIN, [18]*3), *rows("dev", DEV, [3, 3, 2]),
            *rows("bench", BENCH, [3]*3)]
    audit(data)
    for split in ["train", "dev", "bench"]:
        group = [r for r in data if r["split"] == split]
        datafile = ROOT / f"{split}.jsonl"
        datafile.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in group))
        print(split, len(group), hashlib.sha256(datafile.read_bytes()).hexdigest())
