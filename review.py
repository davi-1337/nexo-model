"""Second-stage risk gate. Uses only the public training split and original contrasts."""
import json
from pathlib import Path
import subprocess
import numpy as np
from portable import ROOT, DEST, fit, rows, hashfile, run

BASE_SHA="830f69bcdee6aa14169716372fe5d20fdc82c559df0d46da5d413a4f11e5a203"
B=ROOT/"risk"
EXT=Path("portable/Review.swift")
CLI=Path("portable/risk/main.swift")


def contrasts():
    # Vary the number of live quantities, presence of a named target and speech act.
    for a,b,c in [(21,37,52),(43,36,91),(62,78,84)]:
        for first,loose,clear in [
            (f"O coral tem {a} adultos e {b} crianças.",
             [f"Muda pra {c}.", f"Quis dizer {c}.", f"Na verdade {c}."],
             [f"Vieram {c} pessoas.",f"Quantos tinham {c} anos?",f"O ônibus sai às {c} horas."]),
            (f"The pond has {a} frogs and {b} fish.",
             [f"Make that {c}.",f"I meant {c}.",f"Rather {c}."],
             [f"Another pond has {c} frogs.",f"Do you need {c} nets?",f"The sign reads {c}."]),
            (f"O trailer dura {a} segundos e o anúncio dura {b}.",
             [f"Desculpa, {c}.",f"Seria {c}.",f"Troca por {c}."],
             [f"O anúncio foi visto {c} vezes.",f"Tem {c} versões.",f"Faltam {c} minutos."]),
            (f"Office {a} is near office {b}.",
             [f"That should be {c}.",f"Make it {c}.",f"Sorry, {c}."],
             [f"Visit office {c} too.",f"Room {c} is open.",f"The key costs {c}."]),
        ]:
            for correction in loose:
                yield first+" "+correction,True
            for other in clear:
                yield first+" "+other,False
    for first,rest in [
        ("O vaso é fosco e o copo é transparente.",["Era brilhante.","Muda isso pra opaco.","Esse era opaco."]),
        ("The tent is white and the tarp is yellow.",["That was grey.","Change it to purple.","I meant green."]),
        ("O lago é raso e o poço é fundo.",["Esse é fundo.","É raso.","Ajusta pra fundo."]),
        ("The chair is heavy and the stool is light.",["No, the other one.","This was heavy.","Make that light."])
    ]:
        yield first,False
        for alt in rest:
            yield first+" "+alt,True


def compile_model(name,source):
    path=B/(name+".swift")
    path.write_text(source)
    binary=B/name
    subprocess.run(["swiftc","-O",path,CLI,"-o",binary],check=True)
    return binary


def train():
    B.mkdir(parents=True,exist_ok=True)
    if hashfile(DEST/"Dizfio.swift")!=BASE_SHA:
        raise ValueError("Expected frozen proposal module")
    base=(DEST/"Dizfio.swift").read_text().replace("enum Dizfio {","enum DizfioBase {")+EXT.read_text()
    extractor=compile_model("Features",base+"\nenum ReviewParameters { static let weights=[String:Double]() }")
    data=[(r["verbatim"],r["review_required"]) for r in rows("train")]+list(contrasts())
    features=run(extractor,[s for s,_ in data],"risk")
    names,w,hist=fit([set(f) for f in features],[int(label) for _,label in data])
    scale=float(max(abs(w))/127)
    q=np.rint(w/scale).astype(np.int8)
    weights=",".join(json.dumps(k)+":"+str(int(v)) for k,v in zip(names,q))
    code="\nenum ReviewParameters {\n static let coefficients:[String:Int8]=["+weights+"]\n static let weights=coefficients.mapValues { Double($0)*"+str(scale)+" }\n}\n"
    binary=compile_model("Dizfio",base+code)
    meta=dict(schema=1,base=BASE_SHA,head=len(names),inputs=len(data),
              positives=sum(y for _,y in data),sha256=hashfile(B/"Dizfio.swift"),training=hashfile(ROOT/"train.jsonl"))
    (B/"manifest.json").write_text(json.dumps(meta,indent=2))
    (B/"curve.json").write_text(json.dumps(hist))
    print(meta)
    dev=rows("dev")
    from bench2 import evaluate
    for policy in ["trained","all","base"]:
        pp=run(binary,[r["verbatim"] for r in dev],policy)
        preds=dict(zip([r["id"] for r in dev],pp))
        report,_=evaluate(dev,preds)
        print(policy,[(l,d["exact"],d["review"],d["missed_review"],d["silent_alarm"]) for l,d in report.items()])
        (B/(policy+"-dev.json")).write_text(json.dumps(preds,ensure_ascii=False,indent=2))


if __name__=="__main__":
    train()
