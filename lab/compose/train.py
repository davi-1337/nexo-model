"""Continue only the eight low-rank projections of Fonlume 2 Edit on Apple Silicon."""

import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import mlx.optimizers as optim
from data import HERE, PROMPT, SEED, digest, split
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from fonlume import MODELS, validate
from train_d import batch
from v2edit import nanbeige as n
from v2edit.nanbeige_base import SHA

START = ROOT / ".local/v2/released/edit"
OUT = ROOT / ".local/v2/compose/c1"
STEP = 4
LR = 0.00014
EPOCHS = 2


def base(folder=START, pin=None):
    expected = MODELS["edit"][1].copy()
    if pin:
        expected["adapters.safetensors"] = pin
    validate(folder, expected)
    n.DIGEST = expected["adapters.safetensors"]
    n.PROFILES["tuned"] = n.BASE, folder
    return n.open_model("tuned")


def prefix(t, text):
    if not text.strip() or any(x in text for x in ("<|", "<think>", "</think>")):
        raise ValueError("Reserved or empty text")
    s = (
        f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n{text}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    tokens = t.encode(s, add_special_tokens=False)
    assert tokens.count(166101) == 2
    return tokens


def pack(t, rows):
    packed = []
    for r in rows:
        x = prefix(t, r["input"])
        y = t.encode(r["target"], add_special_tokens=False)
        if 166101 in y or len(x) + len(y) > 512 or t.decode(y) != r["target"]:
            raise ValueError(r["family"])
        packed.append((x + y + [166101], len(x)))
    return packed


def batches(packed, epochs):
    rng = random.Random(SEED)
    seq = sorted(packed, key=lambda p: len(p[0]))
    order = []
    for _ in range(epochs):
        chunks = [seq[k : k + STEP] for k in range(0, len(seq), STEP)]
        rng.shuffle(chunks)
        order.extend(chunks)
    return order


def loss(model, x, mask, first):
    # Do not materialize the 166k logits for the common prompt.
    states = model.model(x[:, :-1])[:, first - 1 :]
    scores = model.lm_head(states).astype(mx.float32)
    ce = nn.losses.cross_entropy(scores, x[:, first:])
    return mx.mean((ce * mask).sum(axis=1) / mask.sum(axis=1))


def main():
    if Path.cwd() != ROOT:
        raise ValueError("Run at the repository root")
    n.verify()
    OUT.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1000 * 1024 * 1024)
    mx.random.seed(SEED)
    train, dev = split()
    if (digest(train), digest(dev)) != (
        "86eda5a8500438bbb98120447264b9f10fc8a3faddedc48dd7549dd539ad5476",
        "8276aa8574f6571fec11586f7bf87b5f1d44956f6fbff80688159a6ff87593cf",
    ):
        raise ValueError("Dataset drift")
    m, t = base()
    m.freeze()
    for layer in m.model.layers[-4:]:
        for module in (layer.self_attn.q_proj, layer.self_attn.v_proj):
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
    m.train()
    params = dict(tree_flatten(m.trainable_parameters()))
    assert len(params) == 16 and sum(p.size for p in params.values()) == 425984
    assert all(p.dtype == mx.float32 for p in params.values())
    order = batches(pack(t, train), EPOCHS)
    held = batches(pack(t, dev), 1)
    identity = {
        "seed": SEED,
        "train": digest(train),
        "dev": digest(dev),
        "epochs": EPOCHS,
        "batch": STEP,
        "prompt": PROMPT,
        "initial": n.DIGEST,
        "learning_rate": LR,
        "samples": len(train),
        "script": n.sha(Path(__file__)),
        "recipe": n.sha(HERE / "data.py"),
        "dev_count": len(dev),
        "base_sha256": SHA,
        "params": 425984,
        "steps": len(order),
    }
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.01)
    gradient = nn.value_and_grad(m, loss)

    def evaluate():
        m.eval()
        average = sum(len(b) * float(loss(m, *batch(b))) for b in held) / len(dev)
        m.train()
        if not math.isfinite(average):
            raise ValueError("Invalid validation loss")
        return round(average, 8)

    log = OUT / "run.json"
    if log.exists():
        run = json.loads(log.read_text())
        if run["identity"] != identity:
            raise ValueError("Training inputs changed")
        last = run["checks"][-1]
        folder = OUT / str(last["i"])
        for name, h in last["files"].items():
            if n.sha(folder / name) != h:
                raise ValueError("Checkpoint digest mismatch")
        m.load_weights(str(folder / "adapters.safetensors"), strict=False)
        optimizer.state = tree_unflatten(
            list(mx.load(str(folder / "adam.safetensors")).items())
        )
    else:
        run = {"identity": identity, "start": evaluate(), "checks": [], "steps": []}
    print(
        "Start",
        run["start"],
        "steps",
        len(order),
        "resume",
        len(run["steps"]),
        flush=True,
    )
    start = len(run["steps"])
    for i, rows in enumerate(order[start:], start + 1):
        stamp = time.monotonic()
        value, grads = gradient(m, *batch(rows))
        clipped, norm = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(m, clipped)
        mx.eval(m.trainable_parameters(), optimizer.state, norm, value)
        if not math.isfinite(float(norm) + float(value)) or mx.get_peak_memory() > 12e9:
            raise RuntimeError("Training stability guard")
        info = {
            "i": i,
            "loss": round(float(value), 6),
            "norm": round(float(norm), 6),
            "seconds": round(time.monotonic() - stamp, 4),
            "tokens": sum(len(x) - s for x, s in rows),
        }
        run["steps"].append(info)
        if i < 4 or i % 10 == 0:
            print(info, "peak", mx.get_peak_memory(), flush=True)
        if i % 20 == 0 or i == len(order):
            folder = OUT / str(i)
            folder.mkdir(exist_ok=True)
            shutil.copyfile(
                START / "adapter_config.json", folder / "adapter_config.json"
            )
            mx.save_safetensors(
                str(folder / "adapters.safetensors"),
                dict(tree_flatten(m.trainable_parameters())),
            )
            mx.save_safetensors(
                str(folder / "adam.safetensors"), dict(tree_flatten(optimizer.state))
            )
            files = {p.name: n.sha(p) for p in folder.iterdir() if p.is_file()}
            assert files["adapters.safetensors"] != n.DIGEST
            rec = {"i": i, "loss": evaluate(), "files": files}
            run["checks"].append(rec)
            run["peak"] = mx.get_peak_memory()
            run["best"] = min(run["checks"], key=lambda x: x["loss"])
            run["complete"] = i == len(order)
            n.write(log, run)
            print("Dev", i, rec["loss"], "best step", run["best"]["i"], flush=True)


if __name__ == "__main__":
    main()
