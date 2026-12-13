"""Locally expand audited scenario families. No network, models or user input."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from rapidfuzz.fuzz import ratio

ROOT = Path(".local/v2")
LANG = ("pt-BR", "en", "mixed")
# One line per family, including translations and counterfactuals. {true|foil}
# delimits one fact. [...] marks English in a mixed input. An optional => gives
# a hand-written observation before editing.
TRAIN = """
identity;A oficina {abre|fecha} às oito.;The shop {opens|closes} at eight.;O [workshop] {começa|termina} às oito.
identity;O almoço ficou por {R$ 47,90|R$ 74,90} com a bebida.;Lunch came to {$47.90|$74.90} including the drink.;O [lunch special] saiu por {R$ 47,90|R$ 74,90}.
polarity;Já {pendurei|retirei} as cortinas.;I {already hung|haven't hung} the curtains.;Já {apliquei|reverti} o [patch].
polarity;O bilhete {não inclui|inclui} bagagem.;The ticket {excludes|includes} luggage.;O [ticket] {não inclui|inclui} bagagem.
polarity;Não é que eu {não goste|goste} do bairro.;It's not that I {dislike|like} the neighborhood.;Não é que eu {não curta|curta} o [layout].
polarity;O prédio {ainda não recebeu|já recebeu} o alvará.;The building {still lacks|has} a permit.;O [host] {ainda não recebeu|já recebeu} o certificado.
hedge;{Talvez|Certamente} caiba na mala.;It {might|will} fit in the suitcase.;O [tripod] {talvez caiba|cabe} na mala.
hedge;{Parece que|É certo que} o rio subiu.;The river {seems to have|has} risen.;O [dashboard] {parece|está} incompleto.
hedge;A previsão {pode variar|não varia} com a maré.;The forecast {may vary|never varies} with the tide.;O [forecast] {pode variar|não varia} com a maré.
question;A {Lia|Lua} já viu a planta?;Has {Lia|Lua} seen the floor plan?;A {Lia|Lua} já viu o [floor plan]?
question;Dá pra trocar só {a alça|o fecho}?;Can we just replace the {strap|zipper}?;Dá pra trocar só o [switch] {azul|preto}?
question;Quem ficou com {a chave|o cartão} do salão?;Who took the hall {key|card}?;Quem ficou com o [badge] do {salão|estúdio}?
repetition;Tá muito, muito {longe|perto}.;It's very, very {far|close}.;O [scroll] tá muito, muito {lento|rápido}.
repetition;Calma, calma, {ainda dá tempo|já passou da hora}.;Wait, wait, {we have time|we're late}.;Calma, calma, o [upload] {tá rodando|parou}.
restart;Vou pegar, vou buscar o casaco cinza.=>Vou buscar o casaco {cinza|preto}.;I'll grab, I'll fetch the gray coat.=>I'll fetch the {gray|black} coat.;Vou pegar, vou buscar o [mouse] do monitor.=>Vou buscar o [mouse] do {monitor|roteador}.
restart;Eu tava, eu tava no portão sul.=>Eu tava no portão {sul|norte}.;I was, I was at the south gate.=>I was at the {south|north} gate.;Eu tava, eu tava no [gate] sul.=>Eu tava no [gate] {sul|norte}.
filler;Uai, cadê meu, hã, boné vermelho?=>Uai, cadê meu boné {vermelho|azul}?;Hey, where's my, um, red cap?=>Hey, where's my {red|blue} cap?;Uai, cadê o, hã, [headset] vermelho?=>Uai, cadê o [headset] {vermelho|azul}?
filler;Bah, o café daqui é, tipo, bem forte.=>Bah, o café daqui é bem {forte|fraco}.;Wow, this coffee is, like, really strong.=>Wow, this coffee is really {strong|weak}.;Bah, esse [cold brew] é, tipo, bem forte.=>Bah, esse [cold brew] é bem {forte|fraco}.
repair;Coloca {40|14} gramas de sal.;Add {40|14} grams of salt.;Coloca {40|14} gramas no [mixer].
repair;O palco fica no setor {D|B}.;The stage is in section {D|B}.;O [backstage] fica no setor {D|B}.
repair;A multa caiu para {9%|12%}.;The penalty dropped to {9%|12%}.;A [fee] caiu pra {9%|12%}.
repair;Guarda as toalhas na gaveta {azul|verde}.;Put the towels in the {blue|green} drawer.;Guarda os [earbuds] na gaveta {azul|verde}.
repair;Pede a assinatura da {Nina|Rosa}.;Ask {Nina|Rosa} to sign.;Pede o [sign-off] da {Nina|Rosa}.
delayed;A prova é em maio. A inscrição é gratuita. Leve um lápis. Corrigindo, a prova é em junho.=>A prova é em {junho|maio}. A inscrição é gratuita. Leve um lápis.;The exam is in May. Registration is free. Bring a pencil. Correction, the exam is in June.=>The exam is in {June|May}. Registration is free. Bring a pencil.;O [workshop] é em maio. A inscrição é gratuita. Leve um lápis. Corrigindo, o [workshop] é em junho.=>O [workshop] é em {junho|maio}. A inscrição é gratuita. Leve um lápis.
delayed;A mala pesa 8 kg. Meu voo é direto. Já fiz as malas. A balança é nova. Retificando, a mala pesa 6 kg.=>A mala pesa {6|8} kg. Meu voo é direto. Já fiz as malas. A balança é nova.;The bag weighs 8 kg. My flight is direct. I'm packed. The scale is new. Correction, the bag weighs 6 kg.=>The bag weighs {6|8} kg. My flight is direct. I'm packed. The scale is new.;A mala pesa 8 kg. Meu voo é direto. Fiz o [check-in]. A balança é nova. Retificando, a mala pesa 6 kg.=>A mala pesa {6|8} kg. Meu voo é direto. Fiz o [check-in]. A balança é nova.
multiple;São 7, digo, 4 mesas e 9, digo, 6 bancos.=>São {4|7} mesas e 6 bancos.;It's 7, sorry, 4 tables and 9, sorry, 6 stools.=>It's {4|7} tables and 6 stools.;São 7, digo, 4 [tables] e 9, digo, 6 [stools].=>São {4|7} [tables] e 6 [stools].
ambiguous;O sofá é azul e a poltrona é bege. Ah, é {verde|preta}.;The couch is blue and the chair is beige. Actually it's {green|black}.;O [header] é azul e o [footer] é bege. Ah, é {verde|preto}.
ordering;Aqueça a frigideira. Antes disso, separe o alho.=>Separe o alho. Aqueça a {frigideira|panela}.;Heat the pan. Before that, get the garlic.=>Get the garlic. Heat the {pan|grill}.;Abra o [editor]. Antes disso, instale a fonte.=>Instale a {fonte|extensão}. Abra o [editor].
condition;Se der sol, a gente pedala {se a pista secar|mesmo com a pista molhada}.;If it's sunny, we'll ride {if the track dries|even on a wet track}.;Se der sol, rola um [ride] {se a pista secar|mesmo com a pista molhada}.
condition;Posso ir de ônibus {a menos que|desde que} chova.;I can take the bus {unless|provided} it rains.;Posso ir de [shuttle] {a menos que|desde que} chova.
fragment;Eu ia sugerir {um passeio|um almoço}, mas…;I was going to suggest {a walk|lunch}, but…;Eu ia sugerir um [break] {curto|longo}, mas…
fragment;Talvez a gente consiga terminar {a ponte|a obra} quando…;We could finish the {bridge|road} when…;Talvez dê pra fechar o [sprint] {hoje|amanhã} se…
quote;Ela escreveu “{volto|saio} às sete” no verso.;She wrote “I'll {return|leave} at seven” on the back.;Ela escreveu “[back soon]” no {verso|cartão}.
vocabulary;Use {parseInt|parseFloat} com base explícita.;Use {parseInt|parseFloat} with an explicit radix.;Use {parseInt|parseFloat} com o [radix] explícito.
vocabulary;No manual, documente a opção {--dry-run|--silent} primeiro.;In the manual, document {--dry-run|--silent} first.;No [README], documente {--dry-run|--silent} primeiro.
prompt;Resuma o poema em {três|cinco} versos e preserve as rimas.;Sum up the poem in {three|five} lines and keep the rhymes.;Faça um [summary] em {três|cinco} linhas e preserve as rimas.
email;Oi, Sil, anexo o recibo de {março|abril}. Obrigada pela ajuda.;Hi Sil, I've attached the receipt for {March|April}. Thanks for your help.;Oi, Sil, anexo o [invoice] de {março|abril}. Valeu pela ajuda.
spoken_number;Avançamos dez por cento.=>Avançamos {10%|15%}.;We're up ten percent.=>We're up {10%|15%}.;O [score] subiu dez por cento.=>O [score] subiu {10%|15%}.
""".strip()

DEV = """
identity;Você já ouviu o disco da {Iara|Íris}?;Did you hear {Iara|Iris}'s record?;Já ouviu o [single] da {Iara|Íris}?
polarity;Eu {não tirei|tirei} a etiqueta da camisa.;I {left the tag on|removed the tag from} the shirt.;Eu {não tirei|tirei} a [tag] da camisa.
hedge;{Acho que|Tenho certeza que} o pneu furou.;The tire {might be|is} flat.;O [backup] {talvez esteja|está} corrompido.
question;Tem como reservar {a varanda|o jardim} por uma hora?;Can I reserve the {patio|garden} for an hour?;Dá pra reservar o [lounge] por {duas|três} horas?
repetition;Fala baixo, baixo, o bebê {dormiu|acordou}.;Quiet, quiet, the baby {fell asleep|woke up}.;Baixo, baixo, o [baby monitor] {ligou|desligou}.
restart;O ingresso, a pulseira vale até meio-dia.=>A pulseira vale até {meio-dia|meia-noite}.;The ticket, the wristband is valid until noon.=>The wristband is valid until {noon|midnight}.;O ingresso, o [pass] vale até meio-dia.=>O [pass] vale até {meio-dia|meia-noite}.
repair;O frete ficou em {R$ 11|R$ 19}.;Shipping came to {$11|$19}.;O [shipping] ficou em {R$ 11|R$ 19}.
repair;Reserva a cabine {17|13} pro ensaio.;Reserve booth {17|13} for rehearsal.;Reserva o [booth] {17|13} pro ensaio.
delayed;A caixa é de madeira. Cabe na estante. Tem alças. Não deixe no sol. Corrigindo, é de metal.=>A caixa é de {metal|madeira}. Cabe na estante. Tem alças. Não deixe no sol.;The box is wooden. It fits on the shelf. It has handles. Keep it out of the sun. Correction, it's metal.=>The box is {metal|wooden}. It fits on the shelf. It has handles. Keep it out of the sun.;A caixa é de madeira. Cabe na estante. Tem [handles]. Não deixe no sol. Corrigindo, é de metal.=>A caixa é de {metal|madeira}. Cabe na estante. Tem [handles]. Não deixe no sol.
multiple;Compre 2, melhor, 3 abacates e 6, melhor, 8 limões.=>Compre {3|2} abacates e 8 limões.;Buy 2, wait, 3 avocados and 6, wait, 8 limes.=>Buy {3|2} avocados and 8 limes.;Pega 2, melhor, 3 [avocados] e 6, melhor, 8 limões.=>Pega {3|2} [avocados] e 8 limões.
ambiguous;O curso dura 6 meses e o estágio dura 3. Corrige pra {4|2}.;The course lasts 6 months and the internship lasts 3. Change it to {4|2}.;O [course] dura 6 meses e o estágio dura 3. Corrige pra {4|2}.
ordering;Vista o uniforme. Primeiro, lave as mãos.=>Lave as mãos. Vista o {uniforme|jaleco}.;Put on the uniform. First, wash your hands.=>Wash your hands. Put on the {uniform|apron}.;Vista o [kit]. Primeiro, lave as mãos.=>Lave as {mãos|luvas}. Vista o [kit].
condition;Se a trilha abrir, só vou {se tiver guia|sem guia}.;If the trail opens, I'll only go {with a guide|alone}.;Se a trilha abrir, só vou {se tiver guia|sem guia} no [trekking].
fragment;Ainda quero discutir {o orçamento|a escala} antes de…;I still want to discuss {funding|staffing} before…;Quero discutir o [budget] {hoje|amanhã}, antes de…
quote;No rádio ele disse “{sem sinal|tudo certo}”.;On the radio he said “{no signal|all clear}”.;No rádio ele disse “[all clear]” {ontem|hoje}.
vocabulary;O método {getUserID|getUserId} vai sair da biblioteca.;Remove {getUserID|getUserId} from the library.;O método {getUserID|getUserId} vai sair da [library].
prompt;Monte uma tabela com {altura|idade} e peso dos atletas.;Tabulate the athletes' {height|age} and weight.;Crie um [chart] com {altura|idade} e peso dos atletas.
""".strip()

BENCH = """
polarity;O motorista {já pagou|não pagou} o pedágio.;The driver {has paid|hasn't paid} the toll.;O [driver] {já pagou|não pagou} o pedágio.
polarity;Não disse que era {impossível|possível} remar.;I didn't say rowing was {impossible|possible}.;Não disse que era {impossível|possível} fazer [rafting].
hedge;{Talvez|Certamente} a vacina chegue em agosto.;The shipment {may|will} arrive in August.;A [shipment] {talvez chegue|chega} em agosto.
question;O café do térreo aceita {vale|dinheiro}?;Does the cafe downstairs accept {vouchers|cash}?;O café do térreo aceita [gift cards] {virtuais|impressos}?
repetition;Devagar, devagar, tem {gelo|óleo} na estrada.;Slowly, slowly, there's {ice|oil} on the road.;Devagar, devagar, tem {gelo|óleo} na [highway].
restart;Ela fez, ela tocou flauta no coral.=>Ela tocou {flauta|piano} no coral.;She played, she played flute in the choir.=>She played {flute|piano} in the choir.;Ela fez, ela tocou flauta no [show].=>Ela tocou {flauta|piano} no [show].
filler;Oxe, tu viu, ahn, minha carteira?=>Oxe, tu viu minha {carteira|bolsa}?;Hey, did you see, uh, my wallet?=>Hey, did you see my {wallet|bag}?;Oxe, tu viu, ahn, meu [mouse] preto?=>Oxe, tu viu meu [mouse] {preto|branco}?
repair;O mural mede {32|23} metros.;The mural measures {32|23} meters.;O [banner] mede {32|23} metros.
repair;A tarifa é {5%|7%} do saldo.;The rate is {5%|7%} of the balance.;A [rate] é {5%|7%} do saldo.
delayed;O tapete fica no quarto. Fica longe da umidade. Abra as janelas. Evite o aspirador. Melhor deixar o tapete na sala.=>O tapete fica na {sala|cozinha}. Fica longe da umidade. Abra as janelas. Evite o aspirador.;The rug goes in the bedroom. Keep it dry. Open the windows. Avoid vacuuming. Better put the rug in the den.=>The rug goes in the {den|bedroom}. Keep it dry. Open the windows. Avoid vacuuming.;O [rug] fica no quarto. Evite umidade. Abra as janelas. Evite o aspirador. Melhor deixar o [rug] na sala.=>O [rug] fica na {sala|cozinha}. Evite umidade. Abra as janelas. Evite o aspirador.
multiple;Misture 5, aliás, 8 ovos e 3, aliás, 2 bananas.=>Misture {8|5} ovos e 2 bananas.;Mix 5, actually, 8 eggs and 3, actually, 2 bananas.=>Mix {8|5} eggs and 2 bananas.;Misture 5, aliás, 8 [eggs] e 3, aliás, 2 bananas.=>Misture {8|5} [eggs] e 2 bananas.
ambiguous;A perna esquerda tem 4 cm e a direita tem 7. Era {5|8}.;The left leg is 4 cm and the right one is 7. It was {5|8}.;O [left pad] tem 4 cm e o direito tem 7. Era {5|8}.
ordering;Ligue a chaleira. Só depois de encher o filtro.=>Encha o filtro. Ligue a {chaleira|cafeteira}.;Turn on the kettle. Only after filling the filter.=>Fill the filter. Turn on the {kettle|stove}.;Ligue a [kettle]. Só depois de encher o filtro.=>Encha o {filtro|copo}. Ligue a [kettle].
condition;Se sobrar papel, imprima a capa {só se houver tinta|mesmo sem tinta}.;If there's paper left, print the cover {only if there's ink|even without ink}.;Se sobrar papel, imprima a [cover] {só se houver tinta|mesmo sem tinta}.
fragment;Até pensei em vender a {bicicleta|moto}, só que…;I considered selling my {bike|scooter}, except…;Pensei em vender a [bike] {vermelha|verde}, só que…
quote;A placa diz “{proibido|permitido} estacionar”.;The sign says “{no parking|parking allowed}”.;A placa diz “[no parking]” aos {domingos|sábados}.
vocabulary;Defina {maxRetries|maxAttempts} como zero.;Set {maxRetries|maxAttempts} to zero.;No [client], deixe {maxRetries|maxAttempts} em zero.
email;Boa tarde, confirmo a vistoria das {15h|16h}. Até lá.;Hi, I'm confirming the {3 pm|4 pm} inspection. See you there.;Oi, confirmo o [checkup] das {15h|16h}. Até lá.
spoken_number;O desconto foi de oito por cento.=>O desconto foi de {8%|18%}.;The discount was eight percent.=>The discount was {8%|18%}.;O [discount] foi de oito por cento.=>O [discount] foi de {8%|18%}.
""".strip()

SPLITS = {"train":TRAIN,"dev":DEV,"bench":BENCH}


def unmark(s, language):
    text, spans = "", []
    for i, chunk in enumerate(re.split(r"[\[\]]", s)):
        if chunk:
            lang = "en" if language == "en" or i % 2 else "pt-BR"
            spans.append(dict(language=lang,start=len(text),end=len(text)+len(chunk)))
            text += chunk
    if language == "mixed" and len({x["language"] for x in spans}) != 2:
        raise ValueError(s)
    return text,spans


def make_rows(split):
    rows = []
    for i, line in enumerate(SPLITS[split].splitlines()):
        category,*sheets = line.split(";")
        group = f"v2-{split}-{i:02}"
        for j, (lang, sheet) in enumerate(zip(LANG,sheets,strict=True)):
            speech,_,clean = sheet.rpartition("=>")
            match = re.fullmatch(r"(.*?)\{([^|]+)\|([^}]+)\}(.*)",clean)
            if not match:
                raise ValueError(clean)
            start, good, bad, end = match.groups()
            target = start+good+end
            foil = start+bad+end
            en = lang == "en"
            if category == "repair":
                cue = ", sorry, " if en else ", quer dizer, "
                speech = start + bad + cue + good + end
            clean_speech = speech or target
            variants = [(clean_speech,target,foil)]
            if split == "train":
                if not speech:
                    variants.append((foil,foil,target))
                elif category != "ambiguous":
                    variants.append((target,target,foil))
                variants.extend([(filler + clean_speech,target,foil)
                                 for filler in (("Um, ","Uh, ") if en else ("É, ","Ahn, "))])
                if category != "ambiguous":
                    variants.append((clean_speech.rstrip(".!?"),target,foil))
                if category == "repair":
                    variants.append((speech.replace(cue,", I mean, " if en else ", digo, "),target,foil))
            elif category not in ("ambiguous", "fragment", "quote", "repetition"):
                variants.append((("Um, " if en else "É, ") + clean_speech,target,foil))
            seen = set()
            for k, (marked, intended, negative) in enumerate(variants):
                text, spans = unmark(marked, lang)
                if text in seen:
                    continue
                seen.add(text)
                result = unmark(intended, lang)[0]
                rejected = unmark(negative, lang)[0]
                repair = category in ("repair","multiple","delayed") and text != result
                patches = []
                if repair:
                    if category == "multiple":
                        for old,cue,new in re.findall(r"(\d+), ([^,]+), (\d+)",text):
                            patches.append(dict(old=old, replacement=new, cue=cue))
                    elif bad in text:
                        patches.append(dict(old=bad,replacement=good,cue="correction"))
                words = text.split()
                boundary = len(" ".join(words[:max(1,len(words)//2)]))
                rows.append(dict(schema=2,id=f"{group}-{j}-{k}",group=group,split=split,
                                 source="Nexo original scenarios v2",rights="CC0-1.0",
                                 consent="synthetic text only, no participants", language=lang,
                                 category=category if speech or not k else ("identity" if k==1 and split=="train" else "filler"),
                                 spans=spans,mode="natural",audio=None,verbatim=text,revisions=[],
                                 prefixes=[dict(input=text[:boundary],target=text[:boundary]),
                                           dict(input=text,target=result)],
                                 alternatives=[result],required=[result],forbidden=[rejected],
                                 repairs=patches,review="machine only",negatives=[rejected],
                                 review_required=category=="ambiguous"))
    return rows


def audit(rows):
    seen, groups = {}, {}
    worst = 0.0
    for r in rows:
        assert r["id"] not in seen and r["group"] not in set().union(*(v for k,v in groups.items() if k!=r["split"]))
        seen[r["id"]]=r
        groups.setdefault(r["split"],set()).add(r["group"])
        text = r["verbatim"]
        assert "".join(text[s["start"]:s["end"]] for s in r["spans"])==text
        assert all(text.startswith(p["input"]) for p in r["prefixes"])
        assert not set(r["alternatives"]) & set(r["negatives"])
        assert not any(c in text for c in "[]{}|")
        for a in r["repairs"]:
            assert a["old"] in text and a["replacement"] in r["alternatives"][0]
    for i,a in enumerate(rows):
        for b in rows[:i]:
            if a["split"] == b["split"]:
                continue
            for x in (a["verbatim"], a["alternatives"][0]):
                for y in (b["verbatim"], b["alternatives"][0]):
                    n = ratio(x.casefold(),y.casefold())
                    worst = max(worst,n)
                    if n >= 90:
                        raise ValueError((x,y,n))
    return worst



# Optional supplementary controls. FLEURS is CC BY 4.0, so these rows never
# enter the CC0 set. Check each clip, including WAV headers, before recognition.
FLEURS = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TSV = "8d266b0545b9efb535cd1c37a176b4772c987b53cc88b25b39d5f5eacc409f8b"
WAVS = {
    "10009971053374752024.wav": "4a588e2a1f444e66d5ccd533371c7452df071a8627a62133a938e6ebef01dda4",
    "10010073088196743714.wav": "aeda734325beba7b803b96ed748f949271b8bb31cd2ed4eeb3d135688bdf3e0e",
    "10028516295292549404.wav": "7452768c8feec7dd0a7420ec386bab490766d588559b69c2934372115b7829b7",
}


def fleurs_controls(archive, metadata, executable):
    """Generate reference-aligned ASR error pairs from a pinned training split."""
    import subprocess
    import tarfile
    data = Path(metadata).read_bytes()
    if hashlib.sha256(data).hexdigest() != TSV:
        raise ValueError("Unexpected metadata")
    refs = {x[1]: (x[0],x[2]) for x in (line.split("\t") for line in data.decode().splitlines())}
    pairs = []
    seen = set()
    ROOT.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,"r|gz") as stream:
        for item in stream:
            name = Path(item.name).name
            if name not in WAVS or not item.isfile() or name in seen:
                continue
            audio = stream.extractfile(item).read(4_000_000)
            if hashlib.sha256(audio).hexdigest() != WAVS[name]:
                raise ValueError("Unexpected FLEURS content")
            seen.add(name)
            wav = ROOT/name
            wav.write_bytes(audio)
            raw = subprocess.check_output([str(executable),"pt",str(wav),"--cpu","--final-only"])
            trace = json.loads(raw)
            if trace["id"] != wav.stem or not trace["final"] or not trace["asr"]:
                raise ValueError("Missing recognition")
            group, ref = refs[name]
            pairs.append(dict(schema=2, id="pt-"+wav.stem,group="fleurs-"+group,
                source=f"google/fleurs@{FLEURS}/pt_br/train",rights="CC-BY-4.0",
                consent="licensed public read speech",language="pt-BR", split="train",
                mode="faithful",category="recognition",audio=name,sha256=WAVS[name],
                spans=[dict(start=0,end=len(ref),language="pt-BR")],verbatim=ref,
                revisions=[dict(ms=trace["audio_ms"],text=trace["asr"],model=trace["model"])],
                prefixes=[], alternatives=[ref],required=[ref],forbidden=[],negatives=[],
                repairs=[],review="unadjudicated ASR alignment",review_required=True))
            if len(seen) == len(WAVS):
                break
    if seen != WAVS.keys():
        raise ValueError("Missing FLEURS training recording")
    (ROOT/"pt_controls.jsonl").write_text("".join(json.dumps(p,ensure_ascii=False)+"\n" for p in pairs))
    return pairs


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    data={k:make_rows(k) for k in SPLITS}
    print("Worst cross-split similarity",audit(sum(data.values(),[])))
    for split, rows in data.items():
        file = ROOT / f"{split}.jsonl"
        file.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
        print(split,len(rows),hashlib.sha256(file.read_bytes()).hexdigest())
