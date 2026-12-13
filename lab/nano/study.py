"""Fonlume 2 ASR-450M. Adapt cross-attention on pinned public readings."""

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_audio.stt import load
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "speech"))
from corpus import jsonl, load_rows, sample, sound, write_json
from evaluate import metrics, paired, select, summary, timer
from fetch import DATA, sha
from model import LowRank, flattened
from train import save

OUT = HERE.parents[1] / ".local/v2/nano"
BASE = OUT / "base"
REPO = "mlx-community/cohere-transcribe-2.0-nano-bf16"
REV = "c1deba980735741aa1bbfc82dd915a97aeb04154"
SHA = "bc24faf2d56b6b2f0c2d566d1380905b2974d52a7e0d48f9955bc3fa44af5aaa"
SEED = 214


def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(
        REPO,
        revision=REV,
        token=False,
        local_dir=BASE,
        allow_patterns=["*.json", "*.jinja", "model.safetensors"],
    )


def check():
    if sha(BASE / "model.safetensors") != SHA:
        raise ValueError("Changed base")


def network(adapt=True, checkpoint=None):
    mx.random.seed(SEED)
    m = load(str(BASE))
    m.eval()
    m.freeze()
    m._frontend.config.dither = 0.0
    if adapt:
        for layer in m.model["decoder"].layers:
            for name in ("q_proj", "v_proj"):
                proj = getattr(layer.encoder_attn, name)
                setattr(layer.encoder_attn, name, LowRank(proj, 8))
        variables = flattened(m)
        if not variables or not all(
            k.endswith((".lora_a", ".lora_b")) for k in variables
        ):
            raise ValueError("Unexpected trainable weights")
        if checkpoint:
            weights = mx.load(str(checkpoint))
            if variables.keys() != weights.keys() or any(
                v.shape != weights[k].shape for k, v in variables.items()
            ):
                raise ValueError("Wrong adapter")
            m.load_weights(list(weights.items()), strict=False)
    mx.eval(m.parameters())
    return m


def make_batch(m, rows):
    features, lengths = m._frontend([mx.array(sound(r)) for r in rows])
    dtype = m.model["encoder"].subsampler.layers[0].weight.dtype
    encoded, valid, _ = m.encode(features.astype(dtype), lengths)
    memory = m.model["decoder"].proj(encoded)
    tokens = []
    masks = []
    for row in rows:
        prefix = m.prompt_tokens(row["language"])
        text = row["normalized"]
        ids = m._tokenizer.encode(text, add_special_tokens=False).ids
        if not ids or m._tokenizer.decode(ids).strip() != text:
            raise ValueError("Transcript did not round-trip")
        tokens.append(prefix + ids + [m.config.eos_token_id])
        masks.append([0] * (len(prefix) - 1) + [1] * (len(ids) + 1))
    width = max(map(len, tokens))
    x = mx.array(
        [
            t + [m.config.decoder_config["pad_token_id"]] * (width - len(t))
            for t in tokens
        ]
    )
    mask = mx.array([t + [0] * (width - 1 - len(t)) for t in masks])
    mx.eval(memory, valid)
    return memory, valid, x, mask


def loss(m, memory, valid, x, mask):
    logits = m.decode(x[:, :-1], memory, valid, [None] * len(m.model["decoder"].layers))
    values = nn.losses.cross_entropy(logits.astype(mx.float32), x[:, 1:])
    return ((values * mask).sum(-1) / mask.sum(-1)).mean()


def step(m, opt, batch):
    value, grads = nn.value_and_grad(m, loss)(m, *batch)
    grads, norm = optim.clip_grad_norm(grads, 1.0)
    opt.update(m, grads)
    mx.eval(value, norm, m.trainable_parameters(), opt.state)
    if not math.isfinite(value.item() + norm.item()):
        raise ValueError("Unstable training")
    return [value.item(), norm.item()]


def training_rows():
    rows = load_rows()
    return [
        r
        for pair in zip(
            *(sample(rows, "train", lang, 512) for lang in ("pt", "en")), strict=True
        )
        for r in pair
    ]


def start(folder=None):
    opt = optim.Adam(learning_rate=0.0002)
    m = network(checkpoint=folder / "adapter.safetensors" if folder else None)
    if folder:
        opt.state = tree_unflatten(
            list(mx.load(str(folder / "adam.safetensors")).items())
        )
    return m, opt


def pilot():
    m, opt = start()
    batch = make_batch(m, training_rows()[:4])
    pre = loss(m, *batch).item()
    wrong = loss(m, batch[0][::-1], batch[1][::-1], *batch[2:]).item()
    t = time.monotonic()
    for _ in range(12):
        step(m, opt, batch)
    save(OUT / "pilot", m, opt)
    resumed, newopt = start(OUT / "pilot")
    after = step(m, opt, batch)[0]
    check_loss = step(resumed, newopt, batch)[0]
    other = flattened(resumed)
    same = all(mx.array_equal(v, other[k]).item() for k, v in flattened(m).items())
    report = dict(
        start=pre,
        wrong_audio=wrong,
        after=after,
        reloaded=check_loss,
        exact_resume=same,
        seconds=time.monotonic() - t,
        parameters=sum(v.size for v in flattened(m).values()),
    )
    write_json(OUT / "pilot.json", report)
    print(report, flush=True)
    if not (same and after < pre < wrong):
        raise RuntimeError("Failed pilot")


def identity(rows):
    return dict(
        base=SHA,
        manifest=sha(DATA / "manifest.jsonl"),
        seed=SEED,
        code=sha(Path(__file__)),
        speech={
            f: sha(HERE.parent / "speech" / f)
            for f in ["model.py", "train.py", "evaluate.py", "corpus.py"]
        },
        clips=len(rows),
        hours=sum(r["samples"] for r in rows) / 57600000,
    )


def fit(resume=False):
    rows = training_rows()
    info = identity(rows)
    previous = 0
    steps = []
    folder = None
    if resume:
        old = json.loads((OUT / "latest.json").read_text())
        previous = old["step"]
        folder = OUT / str(previous)
        if info != old["identity"] or any(
            sha(folder / k) != v for k, v in old["hashes"].items()
        ):
            raise ValueError("Checkpoint mismatch")
        steps = old["curve"]
    elif (OUT / "latest.json").exists():
        raise ValueError("Use resume")
    m, opt = start(folder)
    initial = {k: id(v) for k, v in tree_flatten(m.parameters()) if ".lora_" not in k}
    for j in range(previous, len(rows) // 4):
        t = time.monotonic()
        v, n = step(m, opt, make_batch(m, rows[j * 4 : j * 4 + 4]))
        steps.append(dict(step=j + 1, loss=v, norm=n, seconds=time.monotonic() - t))
        if j == 7:
            forecast = sum(r["seconds"] for r in steps) * 32
            print("Initial eight-step forecast in seconds", forecast, flush=True)
            if forecast > 600:
                raise ValueError("Review training budget")
        if (j + 1) % 32 == 0:
            if any(
                id(v) != initial[k]
                for k, v in tree_flatten(m.parameters())
                if k in initial
            ):
                raise RuntimeError("Frozen weights changed")
            hashes = save(OUT / str(j + 1), m, opt)
            log = dict(
                identity=info,
                hashes=hashes,
                step=j + 1,
                curve=steps,
                peak=mx.get_peak_memory(),
            )
            write_json(OUT / "latest.json", log)
            write_json(OUT / str(j + 1) / "state.json", log)
            print(j + 1, v, sum(r["seconds"] for r in steps), flush=True)


def predict(m, x, lang):
    return m.generate(x, language=lang, transcript_mode="verbatim", max_tokens=112).text


def chosen():
    out = json.loads((OUT / "choice.json").read_text())
    f = OUT / str(out["step"]) / "adapter.safetensors"
    if sha(f) != out["sha256"] or sha(OUT / "dev.json") != out["dev"]:
        raise ValueError("Frozen checkpoint changed")
    return f


def evaluate(split):
    rows = training_rows()
    info = identity(rows)
    if split == "dev":
        arms = {"base": None}
        for i in (128, 256):
            path = OUT / str(i)
            state = json.loads((path / "state.json").read_text())
            if (
                state["identity"] != info
                or sha(path / "adapter.safetensors")
                != state["hashes"]["adapter.safetensors"]
            ):
                raise ValueError("Mismatched training")
            arms[str(i)] = path / "adapter.safetensors"
    else:
        arms = {"base": None, "adapted": chosen()}
    models = {}
    report = {"load_ms": {}}
    for name, path in arms.items():
        models[name], report["load_ms"][name] = timer(network, bool(path), path)
        predict(models[name], sound(rows[0]), "pt")
    results = []
    for i, r in enumerate(select(split)):
        y = {
            k: r[k]
            for k in ("id", "speaker", "language", "samples", "pcm_sha256", "text")
        }
        names = list(models)
        start = (i // 2 + i % 2) % len(names)
        x = sound(r)
        for name in names[start:] + names[:start]:
            text, ms = timer(predict, models[name], x, r["language"])
            y[name] = dict(text=text, ms=ms, **metrics(r["text"], text))
        results.append(y)
        if i % 20 == 0:
            print(split, i, flush=True)
    jsonl(OUT / f"{split}.jsonl", results)
    report["raw"] = sha(OUT / f"{split}.jsonl")
    report["peak_mlx"] = mx.get_peak_memory()
    report["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for lang in ("pt", "en"):
        subset = [r for r in results if r["language"] == lang]
        report[lang] = {name: summary(subset, name) for name in models}
        if split == "holdout":
            report[lang]["paired"] = paired(subset, "base", "adapted")
    if split == "holdout":
        report["silent_1s"] = {
            name: predict(m, np.zeros(16000, dtype=np.float32), "auto")
            for name, m in models.items()
        }
    write_json(OUT / f"{split}.json", report)
    if split == "dev":
        pick = min(
            ("128", "256"),
            key=lambda n: sum(report[lang][n]["wer"] for lang in ("pt", "en")),
        )
        write_json(
            OUT / "choice.json",
            dict(step=int(pick), sha256=sha(arms[pick]), dev=sha(OUT / "dev.json")),
        )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=["fetch", "pilot", "train", "resume", "dev", "holdout", "transcribe"],
    )
    p.add_argument("--audio", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--language", choices=["pt", "en", "auto"], default="auto")
    args = p.parse_args()
    if args.stage == "fetch":
        fetch()
    check()
    if args.stage == "pilot":
        pilot()
    if args.stage == "train":
        if not json.loads((OUT / "pilot.json").read_text())["exact_resume"]:
            raise ValueError("Pilot missing")
        fit()
    if args.stage == "resume":
        fit(True)
    if args.stage in {"dev", "holdout"}:
        evaluate(args.stage)
    if args.stage == "transcribe":
        print(
            predict(
                network(checkpoint=args.adapter or chosen()), args.audio, args.language
            )
        )
