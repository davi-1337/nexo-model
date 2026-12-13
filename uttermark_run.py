"""Run a frozen editor on the public UtterMark texts. No audio, network or private data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time

from portable import ROOT, DEST, run, hashfile

PUBLIC = "c67cefc98ccf608ee01bc094eac4b4ddd1959bfa6e182e8e636544684277cea0"
GERMAN = "cc3099344784f37249654fc6681357fad80098bc4ccf2ee0e43c1293305dfc59"
HARDWARE = "Apple M4 Pro, 24 GiB, macOS 26.7, arm64"
EDITOR = "bc9541d73f0d64f39c2481a02fbdad72cf02645e"
RECIPE = "1a63c05b58470395b9057362299540438fa2fe2d"
REPO = "https://github.com/davi-1337/nexo-model/tree/"+RECIPE
MODELS = {
    "q25": ("Qwen2.5 1.5B Instruct","0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717"),
    "q3": ("Qwen3 1.7B","0e86d9677e519323849eac1bc272caae88567a481ff188c431f70be543d9995f"),
    "q35": ("Qwen3.5 0.8B","f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e"),
    "smol": ("SmolLM3 3B","d501e6193d7eb84e10d3c377007d1fc4b4b2fa08799dd10fa4f6a75033334a70"),
    "refiner": ("AgenticASR Refiner","5f99fc91b86cc8fe7e22194059c88706fdcfa0f6620166e0aa6456ad5c5cc616"),
    "v1": ("Nexo-1 v1 LoRA","c9fe0e1ea614da475e770b8edc32a2ea442534d385ab7d5bbb7403e671f230b6"),
    "direct": ("DizFIO direct LoRA","08d63182f82165efcbe1a746a6ac6b4dcc91f8e1e8ee13393b18b10c339ab819"),
    "targeted": ("DizFIO targeted LoRA","7222ace71040b946a820b6c4e53999cd78d18dd158efded5174e6b294274e21c"),
}
SWIFT = {
    "dizfio-a": ("DizFIO A", "830f69bcdee6aa14169716372fe5d20fdc82c559df0d46da5d413a4f11e5a203"),
    "dizfio-b": ("DizFIO B", "c512d5a5d9d7ca86eac6902d5de58fce4c36273b9f932f2e24d07fa987826d15"),
    "all-edits": ("All admissible edits", "830f69bcdee6aa14169716372fe5d20fdc82c559df0d46da5d413a4f11e5a203"),
    "all-edits-b": ("All edits + percent rule", "c512d5a5d9d7ca86eac6902d5de58fce4c36273b9f932f2e24d07fa987826d15"),
    "native": ("Nexo native", EDITOR),
}


def check(path, expected):
    if hashfile(path) != expected:
        raise ValueError("Unexpected SHA-256: "+str(path))


def inputs(german=None):
    path = german if german else ROOT/"bench.jsonl"
    count = 34 if german else 102
    check(path,GERMAN if german else PUBLIC)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    pairs = [(r["id"],r["verbatim"]) for r in rows]
    if len(pairs)!=count or len(dict(pairs))!=count:
        raise ValueError("Unexpected public inputs")
    random.Random(1337).shuffle(pairs)
    return pairs


def swift(slug, native_path, records):
    name,sha=SWIFT[slug]
    source=REPO
    binary=ROOT/("eval-"+slug)
    if slug=="native":
        sources=[]
        for f in ["Editor.swift","Inspect.swift"]:
            src=subprocess.check_output(["git","-C",native_path,"show",EDITOR+":"+f])
            p=ROOT/f
            p.write_bytes(src)
            sources.append(p)
        source="https://github.com/davi-1337/nexo/tree/"+EDITOR
        method="Nexo native, Natural mode with source-linked edits. Swift 6.3.3, -O."
        mode="linked"
    else:
        risk=slug in ("dizfio-b","all-edits-b")
        src=(ROOT/"risk" if risk else DEST)/"Dizfio.swift"
        check(src,sha)
        sources=[src,Path("portable/risk/main.swift" if risk else "portable/main.swift")]
        mode="all" if slug.startswith("all-edits") else "trained"
        method={"all-edits":"Deterministic first structurally admissible edit at each pass.",
                "all-edits-b":"Deterministic first admissible edit plus B percent rule. Both classifiers bypassed.",
                "dizfio-a":"134 int8 logistic coefficients over bounded Swift edit proposals.",
                "dizfio-b":"Same edit gate plus 19 learned review coefficients and simple percent normalization."}[slug]
        method+=" Swift 6.3.3, -O."
    subprocess.run(["swiftc","-O",*sources,"-o",binary],check=True)
    result=run(binary,["I agreed."]+[s for _,s in records],mode)[1:]
    out={}
    for (key,_),p in zip(records,result,strict=True):
        text=p["draft"] if slug=="native" else p["text"]
        ms=p["microseconds"]/1000 if slug=="native" else p["ms"]
        out[key]=dict(text=text,review=p["review"],ms=ms)
    return out, dict(name=name,source=source,revision=sha,hardware=HARDWARE,method=method)


def mlx(slug, records):
    os.environ["HF_HUB_OFFLINE"]="1"
    from lab import mx, load, generate, chat, tokens
    from evaluate2 import STRONG
    bases=json.loads(Path("bases.json").read_text())
    name,sha=MODELS[slug]
    base=slug if slug in bases else "q25"
    path=Path(".local")/base
    if base=="refiner":
        path=path/"mlx-int4"
    check(path/"model.safetensors", MODELS[base][1])
    adapter=None
    if slug not in bases:
        adapter=Path(".local/export") if slug=="v1" else ROOT/slug
        check(adapter/"adapters.safetensors",sha)
    repo,rev=bases[base]
    source="https://huggingface.co/"+repo+"/tree/"+rev if not adapter else REPO
    if slug=="v1":
        source="https://huggingface.co/davia1337/Nexo-1/tree/ecd11cbf746f84e8aabf2300ff4047214c803f4f"
    model,tok=load(str(path),adapter_path=str(adapter) if adapter else None)
    if base=="smol":
        # The template normally inserts today's date even in non-thinking mode.
        inner=tok._tokenizer
        inner.chat_template=inner.chat_template.replace('strftime_now("%d %B %Y")','"13 December 2026"')
    def predict(s):
        messages=chat(s)
        if not adapter:
            messages[0]["content"]=STRONG
        ids=tokens(tok,messages,True)
        if base=="smol" and "13 December 2026" not in tok.decode(ids):
            raise RuntimeError("Unpinned chat date")
        return generate(model,tok,prompt=ids,max_tokens=96,verbose=False).strip()
    predict("I agreed.")
    out={}
    for key,s in records:
        t=time.perf_counter()
        text=predict(s)
        out[key]=dict(text=text,review=False,ms=(time.perf_counter()-t)*1000)
    method="MLX-LM 0.32.2, int4, greedy, 96 new tokens, "
    method+=("training prompt on Qwen2.5 1.5B + local LoRA." if adapter else "shared two-example editing prompt, non-thinking.")
    if slug=="refiner":
        method+=" Standalone text refiner only, no speech agent."
    if slug=="smol":
        method+=" Template date fixed to 13 December 2026."
    print(slug,"Peak MLX GB",mx.get_peak_memory()/1e9)
    return out,dict(name=name,source=source,revision=sha if adapter else rev,hardware=HARDWARE,method=method)


def run_system(slug,native_path=None,german=None):
    records=inputs(german)
    dest=ROOT/("uttermark-de" if german else "uttermark")
    out,info=swift(slug,native_path,records) if slug in SWIFT else mlx(slug,records)
    dest.mkdir(parents=True,exist_ok=True)
    for key,obj in [(slug+".meta",info),(slug,out)]:
        tmp=dest/(key+".tmp")
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        tmp.replace(dest/(key+".json"))
    print(slug,len(out),hashfile(dest/(slug+".json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("slug",choices=[*MODELS,*SWIFT])
    p.add_argument("--native-path",default="../nexo")
    p.add_argument("--german",type=Path,help="path to the frozen German de.jsonl")
    args=p.parse_args()
    run_system(args.slug,args.native_path,args.german)
