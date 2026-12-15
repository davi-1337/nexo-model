"""Train the verifier on reference edits and simulated omissions only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import omissions as check

LOCKS = {
    "train": "6be4b5b693d8c14058dffc3b15c6d95fb40b4c6983357fb59f06ea6146b7acad",
    "dev": "3cdf2ef314569cd5c04e451d10d66bc39b3ea9ee29579dd0e91031d388ba5fda",
}
RIDGE = 0.001
SEED = 4088
COVERAGE = 0.99


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples(folder, split):
    path = folder / (split + ".jsonl")
    if sha(path) != LOCKS[split]:
        raise ValueError("Unexpected split")
    return [json.loads(line) for line in path.read_text().splitlines()]


def damaged(entry):
    rng = random.Random(f"{SEED}|{entry['id']}")
    text = entry["target"]
    tokens = check.words(text)
    n = len(tokens)
    if n < 8:
        return
    for name in ("beginning", "end", "middle", "overwrite"):
        size = rng.randint(math.ceil(n / 8), 3 * n // 4)
        i = {"beginning": 0, "end": n - size}.get(name, rng.randint(1, n - size - 1))
        left, right = tokens[:i], tokens[i + size :]
        insert = []
        if name == "overwrite":
            insert = left[-size:] if len(left) >= len(right) else right[:size]
        corrupt = left + insert + right
        if corrupt != tokens and corrupt != check.words(entry["input"]):
            yield name, " ".join(corrupt)


def logistic(x, y):
    """Fit by damped Newton steps. Intercept is unpenalized."""
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    a = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    w = 0.5 / np.bincount(y)[y]
    theta = np.zeros(a.shape[1])
    penalty = np.full(len(theta), RIDGE)
    penalty[0] = 0

    def objective(beta):
        t = a @ beta
        return w @ (np.logaddexp(0, t) - y * t) + 0.5 * penalty @ (beta * beta)

    for _ in range(60):
        p = np.exp(-np.logaddexp(0, -(a @ theta)))
        gradient = a.T @ (w * (p - y)) + penalty * theta
        if np.max(np.abs(gradient)) < 1e-9:
            break
        hessian = (a.T * (w * p * (1 - p))) @ a + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        eta = 1.0
        prev = objective(theta)
        while objective(theta - eta * step) > prev - 1e-4 * eta * (step @ gradient):
            eta *= 0.5
            if eta < 1e-9:
                raise ArithmeticError("No descent")
        theta -= eta * step
    else:
        raise ArithmeticError("Failed to converge")
    coef = theta[1:] / scale
    return coef.tolist(), float(theta[0] - coef @ mean)


def fit(train, dev):
    x, y = [], []
    counts = Counter()
    for record in train:
        a, b = record["input"], record["target"]
        if not b.strip():
            continue
        x.append(check.features(a, b))
        y.append(0)
        for name, bad in damaged(record):
            counts[name] += 1
            x.append(check.features(a, bad))
            y.append(1)
    coefficients, bias = logistic(np.asarray(x, dtype=np.float64), np.array(y))
    doc = {
        "version": 1,
        "features": list(check.FEATURES),
        "coefficients": coefficients,
        "intercept": bias,
        "cutoff": 1.0,
    }
    trial = check.Verifier(doc)
    values = sorted(
        trial.risk(o["input"], o["target"])
        for o in dev
        if o["input"] != o["target"] and o["target"].strip()
    )
    rank = math.ceil(COVERAGE * (len(values) + 1))
    if rank > len(values):
        raise ValueError("Too few independent validation edits")
    doc["cutoff"] = values[rank - 1]
    checker = check.Verifier(doc)
    cases = Counter()
    flags = Counter()
    for record in dev:
        for name, bad in damaged(record):
            cases[name] += 1
            flags[name] += checker.flag(record["input"], bad)
    report = {
        "source_sha256": LOCKS,
        "corruption_seed": SEED,
        "ridge": RIDGE,
        "train": {"nonempty_valid": y.count(0), "damaged": counts},
        "development": {
            "nonempty_edits": len(values),
            "rank": rank,
            "cutoff": doc["cutoff"],
            "rejected_genuine_edits": sum(v > doc["cutoff"] for v in values),
            "damaged": cases,
            "flagged": flags,
        },
        "format": 1,
    }
    return doc, report


def main(args):
    train, dev = (examples(args.records, k) for k in ("train", "dev"))
    if len({r["id"] for r in train + dev}) != len(train) + len(dev):
        raise ValueError("Duplicate example")
    spec, report = fit(train, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "omissions.json"
    dest.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    report["sha256"] = {
        "fit": sha(Path(__file__)),
        "features": sha(Path(check.__file__)),
        "parameters": sha(dest),
    }
    summary = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    (args.out / "verification-training.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
