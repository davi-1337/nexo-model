"""Full-information one-step policy optimization. Only the licensed training file is read."""

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

import cleanup
from edit_actions import actions

ROOT = Path(".local/e")
SEEDS = (17, 42, 73)
KL = 0.25


def reward(s, ref, draft, clean_cost):
    if s == draft:
        return 0.0
    if draft == ref:
        return 2.0
    if s == ref:
        return -clean_cost
    before = Levenshtein.distance(s, ref)
    after = Levenshtein.distance(draft, ref)
    gain = max(-1.0, (before - after) / max(before, 1))
    return gain - 0.35


def examples(train):
    records = []
    counts = Counter()
    for row in train:
        choices = actions(row["input"])
        if len(choices) == 1:
            continue
        records.append((choices, row["output"]))
        for _, _, attrs in choices:
            counts.update(attrs)
    names = sorted(k for k, n in counts.items() if n >= 3)
    idx = {k: i for i, k in enumerate(names)}
    shape = (len(records), max(len(c) for c, _ in records))
    x = np.zeros((*shape, len(names)))
    mask = np.zeros(shape, dtype=bool)
    target = np.zeros(shape)
    returns = np.zeros(shape)
    no_cost = np.zeros(shape)
    for i, (choices, ref) in enumerate(records):
        s = choices[0][1]
        label = 0
        for j, (_, draft, attrs) in enumerate(choices):
            mask[i, j] = True
            for k in attrs:
                if k in idx:
                    x[i, j, idx[k]] = 1.0
            if draft == ref:
                label = j
            returns[i, j] = reward(s, ref, draft, 4.0)
            no_cost[i, j] = reward(s, ref, draft, 1.0)
        target[i, label] = 1.0
    return names, x, mask, target, returns, no_cost


def softmax(logits, mask):
    z = np.where(mask, logits, -np.inf)
    exp = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def gradient(probs, rewards, prior, beta=KL):
    # Exact gradient of E_pi[r] - beta * KL(pi || prior) wrt policy logits.
    value = rewards - beta * (
        np.log(np.maximum(probs, 1e-300)) - np.log(np.maximum(prior, 1e-300))
    )
    return probs * (value - (value * probs).sum(axis=1, keepdims=True))


def fit(x, mask, labels, seed, anchor=None):
    rng = np.random.default_rng(seed)
    w = np.zeros(x.shape[-1]) if anchor is None else anchor.copy()
    ref = None if anchor is None else softmax(x @ anchor, mask)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    step = 0
    for _ in range(30):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            rows = order[start : start + 64]
            inputs = x[rows]
            p = softmax(inputs @ w, mask[rows])
            g = (
                labels[rows] - p
                if ref is None
                else gradient(p, labels[rows], ref[rows])
            )
            delta = np.einsum("ijk,ij->k", inputs, g) / len(rows)
            if ref is None:
                delta -= 0.001 * w
            step += 1
            m = 0.9 * m + 0.1 * delta
            v = 0.999 * v + 0.001 * delta**2
            w += 0.03 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if not np.all(np.isfinite(w)):
        raise ValueError("Nonfinite policy")
    return w


def rank(choices, weights):
    if weights is None:
        return choices[min(1, len(choices) - 1)][1]
    return max(choices, key=lambda a: sum(weights.get(k, 0.0) for k in a[2]))[1]


def predict(s, weights):
    return rank(actions(s), weights)


def frozen(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def previous():
    if frozen(cleanup.MODEL) != cleanup.FROZEN:
        raise ValueError("Unexpected C gate")
    return json.loads(cleanup.MODEL.read_bytes())


def train():
    train, dev = cleanup.read_train()
    names, x, mask, target, rewards, neutral = examples(train)
    print(
        "Train/dev",
        len(train),
        len(dev),
        "eligible",
        len(x),
        "choices",
        mask.sum(),
        "features",
        len(names),
    )
    policies = {}
    for seed in SEEDS:
        base = fit(x, mask, target, seed)
        policies[f"imitation-{seed}"] = base
        policies[f"reward-{seed}"] = fit(x, mask, rewards, seed, base)
        policies[f"neutral-{seed}"] = fit(x, mask, neutral, seed, base)
    for kind in ("imitation", "reward", "neutral"):
        policies[kind] = np.mean([policies[f"{kind}-{seed}"] for seed in SEEDS], axis=0)
    models = {
        k: {attr: round(float(v), 7) for attr, v in zip(names, w, strict=True)}
        for k, w in policies.items()
    }
    ROOT.mkdir(exist_ok=True)
    dest = ROOT / "policies.json"
    payload = json.dumps(models, sort_keys=True) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise FileExistsError("Use a fresh checkout for a different policy")
    dest.write_text(payload)
    print("Frozen", frozen(dest))
    c = previous()
    items = [actions(r["input"]) for r in dev]
    for name, weights in {"copy": {}, "C": c, "first": None, **models}.items():
        answers = (
            [cleanup.predict(r["input"], c, 0.0) for r in dev]
            if name == "C"
            else [rank(choices, weights) for choices in items]
        )
        kept = fixed = 0
        dist = []
        for row, out in zip(dev, answers, strict=True):
            s, ref = row["input"], row["output"]
            kept += s == ref == out
            fixed += s != ref and ref == out
            dist.append(Levenshtein.distance(ref, out) / max(1, len(ref)))
        print(
            name, "kept", kept, "fixed", fixed, "mean", round(statistics.fmean(dist), 6)
        )
    return frozen(dest)


def load(sha):
    path = ROOT / "policies.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Unexpected policy")
    return json.loads(raw)


def latency(rows, weights, c):
    for key, fn in [
        ("C", lambda s: cleanup.predict(s, c, 0)),
        ("reward", lambda s: predict(s, weights)),
    ]:
        samples = []
        fn("Please use snake case buffer size.")
        rng = random.Random(42)
        texts = [row["input"] for row in rows]
        for _ in range(5):
            rng.shuffle(texts)
            for s in texts:
                start = time.perf_counter_ns()
                fn(s)
                samples.append((time.perf_counter_ns() - start) / 1e6)
        print(
            key,
            "calls",
            len(samples),
            "ms",
            np.percentile(samples, [50, 95, 99]).round(4).tolist(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["train", "latency"])
    cli.add_argument("--frozen")
    args = cli.parse_args()
    if args.mode == "train":
        train()
    else:
        latency(cleanup.read_train()[1], load(args.frozen)["reward"], previous())
