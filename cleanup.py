"""DizFIO C. Separate CPU experiment trained on CC BY 4.0 text by Abhishek Barali.
See docs/cleanup.md for attribution, invocation, protocol and scope.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

ROOT = Path(".local/c")
SOURCE = ROOT/"train-3337.jsonl"
SHA = "044de2f7804fe9e0fa229a54ca5e3e77ac56763320c3130d6fab12b7e4706aa5"
MODEL = ROOT/"gate.json"
FROZEN = "e3ae20efc9bfb1458f21901b871ab194a4212c09110c9b91ebbd73ea129dca80"
LINE = re.compile(r" +(new paragraph|next paragraph|new line|next line|line break|paragraph break)[.,]? +",re.I)
CASE = re.compile(r"\b(camel|snake|constant|pascal|kebab|screaming snake) case ((?:\w+ +){0,5}\w+)",re.I)
DUP = re.compile(r"(?<!\S)(\S+(?: +\S+){0,35}?)(?: +\1)+(?![\w'])",re.I)
SYMBOLS = {" underscore ":"_", " forward slash ":"/", " backslash ":"\\", " double colon ":"::",
           " question mark":"?", " exclamation mark":"!", " exclamation point":"!", " full stop":".",
           " smiley emoji":" 🙂"," rocket emoji":" 🚀"," fire emoji":" 🔥"," thumbs up emoji":" 👍",
           " heart emoji":" ❤️"," laughing emoji":" 😂"}
STOP = {"to","and","is","in","from","for","at","of","if","with","or","before","after","on","then","as","please","when","but","by"}


def cases(m):
    style=m[1].lower()
    tokens=m[2].split()
    n=next((i for i,t in enumerate(tokens) if t.lower() in STOP),len(tokens))
    if not n:
        return m[0]
    words=[t.lower() for t in tokens[:n]]
    if style in {"snake","constant","kebab","screaming snake"}:
        name=("-" if style=="kebab" else "_").join(words)
        if style in {"constant","screaming snake"}:
            name=name.upper()
    else:
        name="".join(t.capitalize() for t in words)
        if style=="camel":
            name=name[0].lower()+name[1:]
    return " ".join([name]+tokens[n:])


def proposals(s):
    if len(s)>2500:
        return
    for kind,pattern,fn in [
        ("lines",LINE,lambda m:"\n\n" if "paragraph" in m[1].lower() else "\n"),
        ("case",CASE,cases),
        ("duplicate",DUP,lambda m:m[1]),
    ]:
        hits=list(pattern.finditer(s))
        if hits:
            draft=pattern.sub(fn,s)
            if kind=="lines":
                sentence=re.sub(r",(\n+)",r".\1",draft)
                sentence=re.sub(r"\n[a-z]",lambda m:m[0].upper(),sentence)
                if sentence!=draft:
                    yield "sentences",sentence,hits
            if draft!=s:
                yield kind,draft,hits
    draft=s
    hits=[]
    for phrase,token in SYMBOLS.items():
        p=re.compile(re.escape(phrase)+(r"\.?$" if not phrase.endswith(" ") else ""),re.I)
        hits.extend(p.finditer(s))
        draft=p.sub(lambda m: token,draft)
    if hits and draft!=s:
        yield "symbols",draft,hits
    if re.fullmatch(r"[\s.,!?…-]+",s):
        yield "noise","",[]


def features(s,kind,hits):
    attrs={"bias",kind}
    if re.search(r'["“”`]',s):
        attrs.add("quoted")
    if len(hits)>1:
        attrs.add("multiple")
    for m in hits[:5]:
        left=s[:m.start()].rstrip()
        right=s[m.end():].lstrip()
        before=left.split()[-1] if left else "^"
        after=right.split()[0] if right else "$"
        for a in ("before="+before.lower(),"after="+after.lower(),
                  "punct="+str(before[-1] in ".,?!:"),"cap="+str(after[0].isupper()),
                  "ends="+str(m[0].strip()[-1] in ".,?!"),
                  "span="+str(min(4,len(m[0].split()))),
                  "cue="+m[0].strip().lower().split()[0]):
            attrs.add(kind+":"+a)
    return sorted(attrs)


def read_train():
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Unexpected training file")
    rows=[json.loads(line) for line in raw.splitlines()]
    train=[r for r in rows if int(r["persona"][1:])%5]
    dev=[r for r in rows if not int(r["persona"][1:])%5]
    assert not ({r["persona"] for r in train}&{r["persona"] for r in dev})
    seen={r["input"].strip().lower() for r in dev}
    return [r for r in train if r["input"].strip().lower() not in seen],dev


def fit(train):
    import numpy as np
    observations=[]
    counts=Counter()
    for row in train:
        s=row["input"]
        for kind,draft,hits in proposals(s):
            attrs=features(s,kind,hits)
            counts.update(attrs)
            observations.append((attrs,draft==row["output"]))
    names=sorted(k for k,v in counts.items() if v>=3)
    index={k:i for i,k in enumerate(names)}
    X=np.zeros((len(observations),len(index)))
    for i,(attrs,_) in enumerate(observations):
        for k in attrs:
            if k in index:
                X[i,index[k]]=1
    y=np.array([float(label) for _,label in observations])
    w=np.zeros(len(index))
    # Full batch logistic regression. Fixed step from a Hessian norm bound.
    step=1/(0.25*np.linalg.norm(X,2)**2+1)
    for _ in range(400):
        logits=X@w
        w-=step*(X.T@(1/(1+np.exp(-logits))-y)+w)
    print("observations",len(y),"positive",sum(y),"coefficients",len(w))
    return {k:round(float(v),6) for k,v in zip(names,w,strict=True)}


def predict(s,weights,threshold):
    best=s
    for kind,draft,hits in proposals(s):
        if weights is None:
            return draft
        score=sum(weights.get(k,0) for k in features(s,kind,hits))
        if score>=threshold:
            threshold,best=score,draft
    return best


def evaluate(rows,weights,threshold):
    from rapidfuzz.distance import Levenshtein
    edited=matched=damage=exact=0
    distance=0.
    for r in rows:
        s,ref=r["input"],r["output"]
        text=predict(s,weights,threshold)
        edited+=s!=text
        matched+=text==ref and s!=ref
        damage+=text!=ref and s==ref
        exact+=text==ref
        distance+=Levenshtein.distance(text,ref)/max(len(ref),1)
    print(dict(n=len(rows),edited=edited,repaired=matched,changed_clean=damage,exact=exact,distance=round(distance/len(rows),6)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","infer","all"])
    args=p.parse_args()
    if args.mode=="train":
        train,dev=read_train()
        print("train",len(train),"dev",len(dev))
        weights=fit(train)
        for name,w,t in [("copy",{},1),("all",None,0),("gate",weights,0)]:
            print(name,end=" ")
            evaluate(dev,w,t)
        MODEL.write_text(json.dumps(weights,sort_keys=True)+"\n")
        print(hashlib.sha256(MODEL.read_bytes()).hexdigest())
    else:
        weights=None
        if args.mode=="infer":
            raw=MODEL.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=FROZEN:
                raise ValueError("Unexpected coefficients")
            weights=json.loads(raw)
        for raw in sys.stdin:
            s=json.loads(raw)
            if type(s) is not str:
                raise ValueError("Expected JSON string")
            print(json.dumps(dict(text=predict(s,weights,0),review=False),ensure_ascii=False),flush=True)
