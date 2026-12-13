"""Fit an int8 logistic edit gate and compile it against the exact Swift proposals."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT=Path(".local/v2")
DEST=ROOT/"portable"
CORE=Path("portable/DizfioCore.swift")
CLI=Path("portable/main.swift")


def rows(split):
    return [json.loads(s) for s in (ROOT/(split+".jsonl")).read_text().splitlines()]


def run(bin_path, inputs, action):
    payload="".join(json.dumps(s,ensure_ascii=False)+"\n" for s in inputs)
    lines=subprocess.run([str(bin_path),action],input=payload,text=True,capture_output=True,check=True).stdout.splitlines()
    assert len(inputs)==len(lines)
    return list(map(json.loads,lines))


def compile_swift(files,name):
    p=DEST/name
    subprocess.run(["swiftc","-O",*files,CLI,"-o",p],check=True)
    return p


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit(samples, labels):
    names=sorted(set().union(*samples))
    X=np.array([[f in features for f in names] for features in samples],dtype=np.float64)
    y=np.array(labels,dtype=np.float64)
    w=np.zeros(X.shape[1])
    history=[]
    for step in range(600):
        z=X@w
        grad=X.T@(1/(1+np.exp(-z))-y)/len(y) + .002*w
        if step % 20==0:
            history.append([step,float(np.mean(np.logaddexp(0,z)-y*z))])
        w-=.65*grad
    return names,w,history


def export():
    DEST.mkdir(exist_ok=True,parents=True)
    stub=DEST/"stub.swift"
    stub.write_text("enum DizfioParameters { static let weights=[String:Double](); static let threshold=0.0 }\n")
    proposer=compile_swift([CORE,stub],"propose")
    data=rows("train")
    from contrast import supplemental
    data.extend(dict(verbatim=s, alternatives=[t]) for s,t in supplemental())
    candidates=run(proposer,[r["verbatim"] for r in data],"proposals")
    samples,labels=[],[]
    for r,options in zip(data,candidates):
        goal=r["alternatives"][0]
        source=r["verbatim"]
        for option in options:
            # Positive only for removing a complete true editing error. Reject
            # partial overlap e.g. deleting an unrelated but similarly short word.
            draft=option["draft"]
            d=Levenshtein.distance
            good=d(source,draft)+d(draft,goal)==d(source,goal) or draft==goal
            samples.append(set(option["features"]))
            labels.append(good)
    names,w,history=fit(samples,labels)
    step=float(max(abs(w))/127)
    q=np.rint(w/step).astype(np.int8)
    lines=",".join("\n        "+json.dumps(k,ensure_ascii=False)+":"+str(int(v)) for k,v in zip(names,q))
    code=f"""
enum DizfioParameters {{
    static let threshold = 1.4
    static let coefficients: [String:Int8] = [{lines}
    ]
    static let weights = coefficients.mapValues {{ Double($0) * {step} }}
}}
"""
    path=DEST/"Dizfio.swift"
    path.write_text(CORE.read_text()+code)
    trained=compile_swift([path],"dizfio")
    fp_code=CORE.read_text()+"\nenum DizfioParameters { static let threshold=1.4; static let weights = "+json.dumps(dict(zip(names,w)),ensure_ascii=False).replace("{","[").replace("}","]")+" }\n"
    fp=DEST/"float.swift"
    fp.write_text(fp_code)
    float_bin=compile_swift([fp],"float")
    meta=dict(schema=1,format="Swift int8 logistic proposal gate",features=len(names),
              examples=len(data),proposals=len(labels),positives=sum(labels),threshold=1.4,
              training=hashfile(ROOT/"train.jsonl"),supplemental=hashfile(Path("contrast.py")),source=hashfile(CORE),sha256=hashfile(path))
    print(meta)
    (DEST/"manifest.json").write_text(json.dumps(meta,indent=2))
    (DEST/"curve.json").write_text(json.dumps(history))
    dev=rows("dev")
    inputs=[r["verbatim"] for r in dev]
    for policy,model,action in [("float",float_bin,"trained"),("trained",trained,"trained"),("all",trained,"all"),("rules",trained,"rules")]:
        preds=run(model,inputs,action)
        (ROOT/(policy+"-dev.json")).write_text(json.dumps(dict(zip([r["id"] for r in dev],preds)),ensure_ascii=False,indent=2))
        print(policy)
        for lang in ("pt-BR","en","mixed"):
            group=[(r,p) for r,p in zip(dev,preds) if r["language"]==lang]
            err=[min(Levenshtein.distance(p["text"],t)/len(t) for t in r["alternatives"]) for r,p in group]
            print(lang,len(group),round(float(np.mean(err)),4),err.count(0),sum(p["review"] for _,p in group),
                  "median ms",round(float(np.median([p["ms"] for _,p in group])),4))
    a,b=[json.loads((ROOT/(n+"-dev.json")).read_text()) for n in ("float","trained")]
    print("Quantization changed",sum((a[k]["text"],a[k]["review"])!=(b[k]["text"],b[k]["review"]) for k in a))


def vectors():
    data=json.loads(Path("portable/vectors.json").read_text())
    output=run(DEST/"dizfio",[r["input"] for r in data],"trained")
    for expected,o in zip(data,output):
        if (expected["text"],expected["review"])!=(o["text"],o["review"]):
            raise ValueError((expected,o))
    print(len(data),"vectors passed")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["export","vectors"])
    a=cli.parse_args()
    if a.action=="export":
        export()
    else:
        vectors()
