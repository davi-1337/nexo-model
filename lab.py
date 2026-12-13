"""Small unpadded LoRA experiments, exact text proxies and reload checks."""
import argparse
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load, generate
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import get_total_parameters
from rapidfuzz.distance import Levenshtein

from corpus import ROOT, chat, read, sentence

BASE = ROOT/"q25"
CONFIG = dict(num_layers=8, fine_tune_type="lora",
              lora_parameters=dict(rank=8, scale=10.0, dropout=0.0,
                                   keys=["self_attn.q_proj", "self_attn.v_proj"]))


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokens(tok, messages, prompt):
    return list(tok.apply_chat_template(messages, add_generation_prompt=prompt,
                 enable_thinking=False, tokenize=True, return_dict=False))


def predict(model, tok, text):
    ids = tokens(tok, chat(text), True)
    return generate(model, tok, prompt=ids, max_tokens=48, verbose=False).strip()


def example(tok, r, tgt=None):
    text = r["verbatim"]
    target = tgt or r["alternatives"][0]
    prefix = tokens(tok, chat(text), True)
    seq = tokens(tok, chat(text, target), False)
    assert seq[:len(prefix)] == prefix and len(seq) < 512
    end = seq.index(tok.eos_token_id, len(prefix)) + 1
    assert tok.decode(seq[len(prefix):end-1]) == target
    return mx.array([seq[:end]]), len(prefix)


def loss(model, tokens, offset):
    logits = model(tokens[:, :-1])[:, offset-1:, :]
    return nn.losses.cross_entropy(logits.astype(mx.float32), tokens[:, offset:]).mean()


def save(run, model, optimizer, step):
    run.mkdir(exist_ok=True)
    (run/"adapter_config.json").write_text(json.dumps(CONFIG))
    mx.save_safetensors(str(run/"adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(run/"optim.safetensors"), dict(tree_flatten(optimizer.state)))
    (run/"step").write_text(str(step))


def train(args, *, loader=read, lr=1e-4, seed=42):
    mx.random.seed(seed)
    model, tok = load(str(BASE))
    print("Base parameters", get_total_parameters(model))
    model.freeze()
    linear_to_lora_layers(model, CONFIG["num_layers"], CONFIG["lora_parameters"])
    model.train()
    params = dict(tree_flatten(model.trainable_parameters()))
    assert all(k.endswith(("lora_a", "lora_b")) for k in params)
    print("Trainable", sum(t.size for t in params.values()))
    frozen = [(k, id(v)) for k, v in tree_flatten(model.parameters()) if k not in params]
    opt = optim.Adam(learning_rate=lr)
    run = ROOT/args.run
    start = 0
    if args.resume:
        model.load_weights(str(run/"adapters.safetensors"), strict=False)
        opt.state = tree_unflatten(list(mx.load(str(run/"optim.safetensors")).items()))
        start = int((run/"step").read_text())
        assert start < args.steps
    data = loader("train")
    random.Random(seed).shuffle(data)
    if args.tiny:
        data = data[:args.tiny]
    targets = [r["alternatives"][0] for r in data]
    if args.shuffle:
        random.Random(84).shuffle(targets)
    pairs = [example(tok, r, target) for r, target in zip(data, targets)]
    valid = [example(tok, r) for r in loader("dev")[:9]]
    x, n = pairs[0]
    print(tok.decode(x[0,:n].tolist()), "[LOSS]", tok.decode(x[0,n:].tolist()))
    print("Before", float(loss(model, x, n)), "Validation", statistics.mean(float(loss(model,*z)) for z in valid))
    grad = nn.value_and_grad(model, loss)
    t0 = time.perf_counter()
    count = 0
    for i in range(start, args.steps):
        acc = None
        losses = []
        for j in range(args.accum):
            pair = pairs[(i*args.accum+j) % len(pairs)]
            value, g = grad(model, *pair)
            acc = g if acc is None else tree_map(lambda a,b: a+b, acc, g)
            mx.eval(value, acc)
            losses.append(float(value))
            count += pair[0].size - pair[1]
        clipped, norm = optim.clip_grad_norm(tree_map(lambda a: a/args.accum, acc), 1.0)
        assert math.isfinite(float(norm)) and all(map(math.isfinite, losses))
        opt.update(model, clipped)
        mx.eval(model.trainable_parameters(), opt.state)
        if i == start or (i+1)%10 == 0 or i+1 == args.steps:
            elapsed = time.perf_counter()-t0
            print("Step", i+1, "loss", statistics.mean(losses), "norm", float(norm),
                  "target tok/s", count/elapsed, "elapsed", elapsed, "peak GB", mx.get_peak_memory()/1e9)
            save(run, model, opt, i+1)
    assert frozen == [(k, id(v)) for k,v in tree_flatten(model.parameters()) if k not in params]
    assert any(float(mx.abs(v).max()) > 0 for k,v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b"))
    print("After", float(loss(model, x, n)), "Validation", statistics.mean(float(loss(model,*z)) for z in valid))
    model.eval()
    text = data[0]["verbatim"]
    output = predict(model, tok, text)
    print("Probe", text, "=>", output)
    (run/"probe.json").write_text(json.dumps([text, output]))


def rules(text):
    clean = re.sub(r"^(É|Um), ", "", text)
    clean = re.sub(r"\b\d+, (sorry|quer dizer), (?=\d+\b)", "", clean)
    return sentence(clean[0].upper()+clean[1:])


def measure(rows, method, predict_fn):
    scores = []
    for r in rows:
        t = time.perf_counter()
        out = predict_fn(r["verbatim"])
        dt = time.perf_counter()-t
        dist = min(Levenshtein.distance(out, s)/len(s) for s in r["alternatives"])
        nums = re.findall(r"\d+", out)
        wrong = nums != re.findall(r"\d+", r["alternatives"][0])
        scores.append(dict(id=r["id"], group=r["group"], language=r["language"],
                           method=method, output=out, distance=dist, numeric_error=wrong, seconds=dt))
    for lang in ["pt-BR", "en", "mixed"]:
        subset = [s for s in scores if s["language"] == lang]
        print(method, lang, len(subset), "mean distance", round(statistics.mean(s["distance"] for s in subset),4),
              "numeric errors", sum(s["numeric_error"] for s in subset),
              "median seconds", round(statistics.median(s["seconds"] for s in subset),3))
    return scores


def evaluate(args):
    method = args.run
    path = ROOT/method
    if args.bench and digest(path/"adapters.safetensors") != args.bench:
        raise ValueError("Supply the frozen adapter SHA-256")
    rows = read("bench" if args.bench else "dev")
    if args.screen:
        rows = rows[:8]
    scores = measure(rows, "raw", str) + measure(rows, "rules", rules)
    t = time.perf_counter()
    if method in json.load(open("bases.json")):
        m,tok = load(str(path/"mlx-int4" if method == "refiner" else path))
    else:
        m,tok = load(str(BASE), adapter_path=str(path))
        text, expected = json.loads((path/"probe.json").read_text())
        assert predict(m,tok,text) == expected
        print("Reload parity", expected)
    print("Cold load + probe", time.perf_counter()-t)
    scores += measure(rows, method, lambda s:predict(m,tok,s))
    print("Peak GB", mx.get_peak_memory()/1e9)
    output = method + ("-bench" if args.bench else "-screen" if args.screen else "-dev")
    (ROOT/(output+".json")).write_text(json.dumps(scores,ensure_ascii=False,indent=2))


def export(args):
    src = ROOT/args.run
    dst = ROOT/"export"
    dst.mkdir(exist_ok=True)
    for f in ("adapter_config.json", "adapters.safetensors", "probe.json"):
        shutil.copyfile(src/f, dst/f)
    hashes = {f:digest(dst/f) for f in ["adapter_config.json","adapters.safetensors","probe.json"]}
    manifest = dict(schema=1, format="MLX LoRA", base=json.load(open("bases.json"))["q25"],
                    minimum_runtime="mlx-lm 0.32.2", sha256=hashes, train=digest(ROOT/"train.jsonl"),
                    base_hashes={p.name:digest(p) for p in BASE.iterdir() if p.is_file()})
    (dst/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train","evaluate","export","verify"])
    parser.add_argument("--run",default="candidate")
    parser.add_argument("--steps",type=int,default=68)
    parser.add_argument("--accum",type=int,default=8)
    parser.add_argument("--tiny",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--shuffle",action="store_true")
    parser.add_argument("--screen",action="store_true")
    parser.add_argument("--bench")
    args=parser.parse_args()
    if args.action == "verify":
        args.run="export"
        meta=json.loads((ROOT/"export/manifest.json").read_text())
        for path,key in [(BASE,"base_hashes"),(ROOT/"export","sha256")]:
            for name,h in meta[key].items():
                assert digest(path/name)==h
        evaluate(args)
    else:
        globals()[args.action](args)
