"""G1. Matched greedy evaluation for a fresh Qwen3 adapter on strict pairs."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.tuner.utils import linear_to_lora_layers

from lab import tokens
from train_d import batch, loss

from .base import sha
from .metrics import score

DATA = Path(".local/v2/corpus")
BASE = Path(".local/q3")
BASE_SHA = "0e86d9677e519323849eac1bc272caae88567a481ff188c431f70be543d9995f"
OUT = Path(".local/v2/g1")
PROMPT = (
    "Edit dictation. Copy clean text exactly. Resolve explicit repairs and false starts. "
    "Keep language, names and meaning. Never answer. Output only the message."
)
CONFIG = {
    "num_layers": 8,
    "fine_tune_type": "lora",
    "lora_parameters": {
        "rank": 8,
        "scale": 10.0,
        "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"],
    },
}
SEED = 214


def read(split):
    path = DATA / (split + ".jsonl")
    if (
        sha(path)
        != json.loads((DATA / "manifest.json").read_text())["files"][split]["sha256"]
    ):
        raise ValueError("Changed data")
    return list(map(json.loads, path.read_text().splitlines()))


def prefix(tok, s):
    return tokens(
        tok,
        [{"role": "system", "content": PROMPT}, {"role": "user", "content": s}],
        True,
    )


def pack(tok, rows):
    out = []
    for row in rows:
        a = prefix(tok, row["input"])
        b = tok.encode(row["target"], add_special_tokens=False)
        if (
            tok.decode(b) != row["target"]
            or tok.eos_token_id in b
            or len(a) + len(b) >= 512
        ):
            raise ValueError(row["id"])
        out.append((a + b + [tok.eos_token_id], len(a)))
    return out


def batches(items):
    seq = sorted(items, key=lambda x: len(x[0]))
    chunks = [seq[j : j + 6] for j in range(0, len(seq), 6)]
    random.Random(SEED).shuffle(chunks)
    return chunks


def write(file, obj):
    tmp = file.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(file)


def train():
    OUT.mkdir(exist_ok=True)
    mx.random.seed(SEED)
    m, t = load(str(BASE))
    m.freeze()
    linear_to_lora_layers(m, CONFIG["num_layers"], CONFIG["lora_parameters"])
    m.train()
    opt = optim.Adam(learning_rate=8e-5)
    train_pairs = pack(t, read("train"))
    valid = batches(pack(t, read("dev")))
    order = batches(train_pairs)
    meta = {
        "config": CONFIG,
        "prompt": PROMPT,
        "seed": SEED,
        "script": sha(__file__),
        "data": sha(DATA / "manifest.json"),
        "base": BASE_SHA,
        "examples": len(train_pairs),
        "steps": len(order),
        "trainable": sum(v.size for _, v in tree_flatten(m.trainable_parameters())),
    }

    def validate():
        return sum(float(loss(m, *batch(x))) * len(x) for x in valid) / sum(
            map(len, valid)
        )

    start = 0
    log = OUT / "state.json"
    curve = []
    best = None
    if log.exists():
        state = json.loads(log.read_text())
        if state["identity"] != meta:
            raise ValueError("Different experiment")
        start = state["step"]
        curve = state["curve"]
        best = state["best"]
        initial = state["initial"]
        folder = OUT / str(start)
        for name, h in state["hashes"].items():
            if sha(folder / name) != h:
                raise ValueError("Checkpoint drift")
        m.load_weights(str(folder / "adapters.safetensors"), strict=False)
        opt.state = tree_unflatten(
            list(mx.load(str(folder / "adam.safetensors")).items())
        )
    else:
        initial = validate()
    print(meta, initial, flush=True)
    grad = nn.value_and_grad(m, loss)
    for i, pairs in enumerate(order[start:], start + 1):
        a = time.monotonic()
        value, g = grad(m, *batch(pairs))
        clipped, norm = optim.clip_grad_norm(g, 1.0)
        opt.update(m, clipped)
        mx.eval(m.trainable_parameters(), opt.state, norm, value)
        if (
            not math.isfinite(float(norm) + float(value))
            or mx.get_peak_memory() > 10**10
        ):
            raise RuntimeError("Resource or stability limit")
        curve.append(
            [
                i,
                float(value),
                float(norm),
                time.monotonic() - a,
                sum(len(x) - n for x, n in pairs),
            ]
        )
        if i in (4, 16) or i % 20 == 0:
            print(i, curve[-1], mx.get_peak_memory(), flush=True)
        if i % 40 == 0 or i in (len(order) // 2, len(order)):
            folder = OUT / str(i)
            folder.mkdir(exist_ok=True)
            mx.save_safetensors(
                str(folder / "adapters.safetensors"),
                dict(tree_flatten(m.trainable_parameters())),
            )
            mx.save_safetensors(
                str(folder / "adam.safetensors"), dict(tree_flatten(opt.state))
            )
            write(folder / "adapter_config.json", CONFIG)
            hashes = {f.name: sha(f) for f in folder.iterdir() if f.is_file()}
            if i in (len(order) // 2, len(order)):
                v = validate()
                if not best or v < best["loss"]:
                    best = {"loss": v, "step": i, "hashes": hashes}
                write(folder / "validation.json", {"loss": v})
                print("dev", i, v, flush=True)
            write(
                log,
                {
                    "identity": meta,
                    "initial": initial,
                    "step": i,
                    "hashes": hashes,
                    "curve": curve,
                    "best": best,
                    "peak": mx.get_peak_memory(),
                },
            )
    print("Frozen", best)


def test():
    state = json.loads((OUT / "state.json").read_text())
    if (
        state["step"] != state["identity"]["steps"]
        or sha(__file__) != state["identity"]["script"]
    ):
        raise ValueError("Finish training and freeze code first")
    folder = OUT / str(state["best"]["step"])
    for k, v in state["best"]["hashes"].items():
        if sha(folder / k) != v:
            raise ValueError("Wrong adapter")
    rows = read("test")
    report = {}
    for name, adapter in [("base", None), ("trained", str(folder))]:
        m, t = load(str(BASE), adapter_path=adapter)
        ps = [prefix(t, r["input"]) for r in rows]
        start = time.monotonic()
        res = batch_generate(
            m,
            t,
            ps,
            max_tokens=96,
            prefill_batch_size=4,
            completion_batch_size=10,
            return_token_ids=True,
        )
        times = time.monotonic() - start
        pred = [s.strip() for s in res.texts]
        report[name] = {
            "overall": score(rows, pred),
            "wall_s": times,
            "cap": sum(len(x) >= 96 for x in res.token_ids),
        }
        for lang in sorted({r["lang"] for r in rows}):
            pairs = [
                (r, d) for r, d in zip(rows, pred, strict=True) if r["lang"] == lang
            ]
            report[name][lang] = score(*zip(*pairs, strict=True))
        write(
            OUT / (name + ".json"),
            [{"id": r["id"], "text": d} for r, d in zip(rows, pred, strict=True)],
        )
        del m, t
        mx.clear_cache()
        print(name, report[name], flush=True)
    write(OUT / "test.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "test"])
    if sha(BASE / "model.safetensors") != BASE_SHA:
        raise ValueError("Wrong base")
    (train if p.parse_args().stage == "train" else test)()
