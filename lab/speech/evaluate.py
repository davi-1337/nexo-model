"""Tune on development readers, then score a frozen adapter in another process."""
import argparse
import json
import resource
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from corpus import SEED, jsonl, load_rows, norm, sample, sound, write_json
from fetch import DATA, HERE, sha


def metrics(reference, text):
    a, b = norm(reference), norm(text)
    changes = Counter(op.tag for op in Levenshtein.editops(a.split(), b.split()))
    return dict(word_edits=sum(changes.values()), words=len(a.split()), deletions=changes["delete"],
                insertions=changes["insert"], substitutions=changes["replace"],
                char_edits=Levenshtein.distance(a, b), chars=len(a), empty=int(not b))


def summary(rows, name):
    times = [r[name]["ms"] for r in rows]
    totals = {k: sum(r[name][k] for r in rows) for k in
              ["word_edits", "words", "deletions", "insertions", "substitutions", "char_edits", "chars", "empty"]}
    seconds = sum(r["samples"] for r in rows)/16000
    return dict(**totals, clips=len(rows), readers=len({r["speaker"] for r in rows}),
                wer=totals["word_edits"]/totals["words"], cer=totals["char_edits"]/totals["chars"],
                p50_p95_p99_ms=np.percentile(times, [50,95,99]).tolist(), audio_seconds=seconds,
                rtf=sum(times)/1000/seconds)


def paired(rows, baseline="tiny", candidate="adapted"):
    groups = defaultdict(lambda: np.zeros(2))
    count = Counter()
    for r in rows:
        delta = r[candidate]["word_edits"]-r[baseline]["word_edits"]
        count["improved" if delta<0 else "worse" if delta>0 else "tied"] += 1
        groups[r["speaker"]] += [delta, r[baseline]["words"]]
    values = np.stack(list(groups.values()))
    indices = np.random.default_rng(SEED).integers(len(values),size=(10000,len(values)))
    draws = values[indices].sum(axis=1)
    return dict(count, delta_wer=values[:,0].sum()/values[:,1].sum(),
                ci95=np.percentile(draws[:,0]/draws[:,1], [2.5,97.5]).tolist())


def select(split):
    rows = load_rows()
    cap = 24 if split == "dev" else 100
    sides = [sample(rows, split, lang, cap) for lang in ("pt","en")]
    if any(len(s)!=cap for s in sides):
        raise ValueError("Missing evaluation examples")
    return [r for pair in zip(*sides,strict=True) for r in pair]


def timer(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, (time.perf_counter()-start)*1000


def run(split):
    import mlx.core as mx
    from model import adapter_path, base, predict
    out = DATA / "s1"
    setup = json.loads((out / "setup.json").read_text())
    if setup["manifest_sha256"] != sha(DATA / "manifest.jsonl") or not (out / "end.json").exists():
        raise ValueError("Missing matching run")
    if split == "dev":
        arms = {"tiny":None, "step128":out/"128/adapter.safetensors", "step256":out/"256/adapter.safetensors"}
    else:
        chosen = json.loads((DATA / "chosen.json").read_text())
        if chosen["manifest_sha256"]!=setup["manifest_sha256"] or chosen["evaluator"]!=sha(HERE / "evaluate.py"):
            raise ValueError("Frozen run mismatch")
        arms = {"tiny":None, "adapted":adapter_path()}
    models, loads = {}, {}
    warm = sample(load_rows(), "train", "pt", 1)[0]
    for name, path in arms.items():
        models[name], loads[name] = timer(base, checkpoint=path)
        predict(models[name], sound(warm), "pt")
    outputs = []
    for i, r in enumerate(select(split)):
        x = sound(r)
        entry = {k:r[k] for k in ["id","speaker","language","samples","wav","pcm_sha256","text"]}
        names = list(models)
        offset = (i//2 + i%2) % len(names)
        for name in names[offset:] + names[:offset]:
            text, ms = timer(predict, models[name], x, r["language"])
            entry[name] = dict(text=text, ms=ms, **metrics(r["text"], text))
        outputs.append(entry)
        if i%20==0:
            print(split,i,flush=True)
    jsonl(out / f"{split}.jsonl", outputs)
    report = dict(loading_ms=loads, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  mlx_peak_bytes=mx.get_peak_memory(), raw_sha256=sha(out / f"{split}.jsonl"))
    for lang in ["pt","en"]:
        selected = [r for r in outputs if r["language"]==lang]
        report[lang] = {name:summary(selected, name) for name in models}
        if split == "holdout":
            report[lang]["paired"] = paired(selected)
    write_json(out / f"{split}.json", report)
    if split == "dev":
        name = min(["step128","step256"], key=lambda k:report["pt"][k]["wer"]+report["en"][k]["wer"])
        chosen = dict(checkpoint=str(arms[name].relative_to(DATA)), sha256=sha(arms[name]),
                      manifest_sha256=setup["manifest_sha256"], evaluator=sha(HERE / "evaluate.py"),
                      dev_sha256=report["raw_sha256"])
        write_json(DATA / "chosen.json", chosen)
        print(chosen)
    print(json.dumps(report, indent=2))


def app(path):
    """Run the separately built native CLI with the exact same PCM and fixed language."""
    out = DATA / "s1"
    results = [json.loads(line) for line in (out / "holdout.jsonl").read_text().splitlines()]
    rows = select("holdout")
    native = []
    with subprocess.Popen([str(path.resolve()),"fast"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as proc:
        def call(row):
            print(row["id"], row["language"], DATA / row["wav"], file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            if result["id"]!=row["id"]:
                raise ValueError("Out-of-order recording")
            return result
        for lang in ("pt","en"):
            call(sample(load_rows(),"train",lang,1)[0])
        for i,(r,prior) in enumerate(zip(rows,results,strict=True)):
            sound(r)
            if r["id"]!=prior["id"] or r["pcm_sha256"]!=prior["pcm_sha256"]:
                raise ValueError("Changed audio")
            record, ms = timer(call,r)
            prior["fast"] = dict(**record, ms=ms, **metrics(r["text"],record["text"]))
            native.append(prior)
            if i%20==0:
                print("fast",i,flush=True)
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise ValueError("Native decoder failed")
    jsonl(out / "app.jsonl", native)
    report = dict(binary_sha256=sha(path), raw_sha256=sha(out / "app.jsonl"))
    for lang in ("pt","en"):
        cases = [r for r in native if r["language"]==lang]
        report[lang] = dict(fast=summary(cases, "fast"), paired=paired(cases,"fast"),
                            backend=Counter(r["fast"]["backend"] for r in cases))
    write_json(out / "app.json", report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","holdout","app"])
    parser.add_argument("--batch",type=Path)
    args = parser.parse_args()
    if args.split=="app":
        if not args.batch:
            parser.error("Supply the path to the built batch executable")
        app(args.batch)
    else:
        run(args.split)
