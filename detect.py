"""A source-only restraint experiment for English text edits, independent of the rewriter."""
from collections import Counter
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from cleanup import read_train, SHA

BASE = Path(".local/detect")
MODEL = BASE / "detector.json"
LEX = re.compile(r"[\w]+(?:['’-][\w]+)*|[^\w\s]")
SIGNALS = [
    r"\b(?:sorry|oops|actually|wait|meant|rather|instead|ignore|scratch|forget|mistake|correction|i mean)\b",
    r"\b(?:new|next|blank) (?:line|paragraph)\b|\bline break\b",
    r"\b(?:email|list|numbered|bullet|number|message|summarize|summary)\b",
    r"\b(?:exclamation|period|slash|dot|hyphen|underscore|colon|quote|comma|parenthesis|bracket|case|emoji)\b",
    r"\b(?:well|um|hmm|uh|ah|erm)\b",
    r"\b(?:first|second|third|lastly|one|two|three)\b",
    r"\b(?:don.t|not|never|without|unless|except|only|might|maybe|perhaps|if)\b",
    r"\b(?:how|what|where|which|when|who|would|can|could|why)\b",
    r"\b(?:say|said|mention|write|type|literal|quote|word|phrase|command)\b",
    r"\b\w+-\s+\w+", r"\S+@\S+", r"[‘“”\x22]", r"[\n\t]", r"\d", r"\?$",
]
MATCHERS = [re.compile(p, re.I) for p in SIGNALS]


def features(text):
    words = LEX.findall(text)
    tokens = ["<s>"] + [re.sub(r"\d+", "#", w.casefold()) for w in words] + ["</s>"]
    seen = set()
    for n in (1, 2, 3):
        items = [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        seen.update("w:"+t for t in items)
        if len(items) > len(set(items)):
            seen.add("repeat:" + str(n))
    for length in (4, 10, 25, 50, 100, 250):
        seen.add("len:" + str(length) + str(len(words) > length))
    for i, pattern in enumerate(MATCHERS):
        count = sum(1 for _ in pattern.finditer(text))
        if count:
            seen.add(f"signal:{i}")
            if count > 1:
                seen.add(f"several:{i}")
    for t in words:
        if len(t) > 1 and t.isupper():
            seen.add("upper")
        if any(c.isupper() for c in t[1:]) and any(c.islower() for c in t):
            seen.add("mixed")
    if not any(c.isalnum() for c in text):
        seen.add("empty")
    return seen


def fit(train):
    # Sparse full-batch logistic regression with L2 regularization. No text
    # from the validation or test split is used to build the vocabulary.
    X = [features(r["input"]) for r in train]
    labels = np.asarray([float(r["input"] != r["output"]) for r in train])
    counts = Counter(f for row in X for f in row)
    names = sorted(f for f, n in counts.items() if n >= 3)
    vocab = {f:i for i,f in enumerate(names)}
    pairs = [(i, vocab[f]) for i,row in enumerate(X) for f in sorted(row) if f in vocab]
    i, j = np.array(pairs).T
    weights = np.zeros(len(names))
    moment, velocity = 0., 0.
    for step in range(1, 151):
        logit = np.bincount(i, weights[j], minlength=len(X))
        error = 1 / (1 + np.exp(-np.clip(logit, -40, 40))) - labels
        gradient = np.bincount(j, error[i], minlength=len(names)) + 2 * weights
        moment, velocity = .9*moment + .1*gradient, .999*velocity + .001*gradient**2
        weights -= .08 * moment/(1-.9**step) / (np.sqrt(velocity/(1-.999**step)) + 1e-8)
    return {k:round(float(v), 6) for k,v in zip(names,weights,strict=True)}


def score(weights, text):
    return round(math.fsum(weights.get(f, 0.) for f in features(text)), 6)


def train_detector():
    train, dev = read_train()
    weights = fit(train)
    clean = sorted(score(weights,r["input"]) for r in dev if r["input"] == r["output"])
    changed = sorted(score(weights,r["input"]) for r in dev if r["input"] != r["output"])
    # A priori target of at least 95% retention on the clean validation slice.
    threshold = clean[math.ceil(.95 * len(clean)) - 1]
    obj = dict(source=SHA, threshold=threshold, weights=weights)
    BASE.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(obj, sort_keys=True, separators=(",",":")).encode()
    MODEL.write_bytes(raw)
    print("inputs",len(train), "features",len(weights),"threshold",threshold)
    print("dev clean held",sum(x<=threshold for x in clean),len(clean),
          "proposals allowed",sum(x>threshold for x in changed),len(changed))
    print("sha256",sha256(raw).hexdigest())


def load(digest):
    raw = MODEL.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Frozen model mismatch")
    obj = json.loads(raw)
    assert obj["source"] == SHA
    return obj


def choose(obj, source, candidate):
    if not isinstance(candidate,str) or not isinstance(source,str):
        raise TypeError("expected strings")
    if source == candidate or len(source)>8192:
        return source
    return candidate if score(obj["weights"],source) > obj["threshold"] else source


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--apply",metavar="SHA256")
    args=parser.parse_args()
    if args.apply:
        model=load(args.apply)
        for line in sys.stdin:
            request=json.loads(line)
            answer=choose(model,request["input"], request["candidate"])
            print(json.dumps(answer,ensure_ascii=False))
    else:
        train_detector()
