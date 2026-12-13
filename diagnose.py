"""Controlled interventions on v1. Never use development inputs as training examples."""
from argparse import ArgumentParser, Namespace
import json

import lab
from lab import ROOT, BASE, mx, load, read, predict, chat, tokens


def intervene(family):
    original = read("train")
    others = [r for r in original if r["group"] != family]
    if len(others) != len(original) - 54:
        raise ValueError(family)
    # Preserve each slot's language and corruption pattern while matching step count.
    replacements = [r for r in original if r["group"] == "train-02"]
    assert family != "train-02"
    it = iter(replacements)
    altered = [next(it) if r["group"] == family else r for r in original]
    assert [r["language"] for r in altered] == [r["language"] for r in original]
    lab.train(Namespace(run="minus-"+family, steps=68, accum=8, resume=False, tiny=None, shuffle=False),
              loader=lambda split: list(altered) if split == "train" else read(split))


def probe(run,full=False):
    path = ROOT/run
    model, tok = load(str(BASE), adapter_path=None if run=="base" else str(path))
    if full:
        if run == "export":
            for _,m in model.named_modules():
                if hasattr(m,"lora_b"):
                    m.scale=2.5
        results=lab.measure(read("dev"),run,lambda text: predict(model,tok,text))
        (ROOT/("full-"+run+".json")).write_text(json.dumps(results,ensure_ascii=False,indent=2))
        return
    rows = [r for r in read("dev") if r["group"]=="dev-06"]
    results = []
    for scale in ([10,7.5,5,2.5] if run=="export" else [0 if run=="base" else 10]):
        for _,m in model.named_modules():
            if hasattr(m,"lora_b"):
                m.scale = scale
        for r in rows:
            s = r["verbatim"]
            out = predict(model,tok,s)
            ids = tokens(tok,chat(s),True)
            prob = mx.softmax(model(mx.array([ids]))[0,-1,:].astype(mx.float32))
            first = tok.encode(r["alternatives"][0],add_special_tokens=False)[0]
            results.append(dict(id=r["id"],scale=scale,input=s,output=out,
                                p_first=float(prob[first]),exact=out==r["alternatives"][0]))
            print(scale,r["id"],round(float(prob[first]),5),out)
    (ROOT/("probe-"+run+".json")).write_text(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    a=ArgumentParser()
    a.add_argument("run")
    a.add_argument("--omit",action="store_true")
    a.add_argument("--full",action="store_true")
    opts=a.parse_args()
    if opts.omit:
        intervene(opts.run)
    else:
        probe(opts.run,opts.full)
