"""C4 context curriculum from released training sources. Never read user inputs."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab/corpus"))
import build as b

D = ROOT / ".local/v2"
SEED = 7444
CONFIG = "09df948c11b98a8f97c38998e103a26dbd0c0e930ad8e14fd20101dba3a03fc2"
UPSTREAM = "044de2f7804fe9e0fa229a54ca5e3e77ac56763320c3130d6fab12b7e4706aa5"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def build():
    rng = random.Random(SEED)
    root = D / "v3gpu/editor"
    dest = D / "v3cluster/context"
    dest.mkdir(parents=True, exist_ok=True)
    assert digest(root / "config.json") == CONFIG
    settings = json.loads((root / "config.json").read_text())
    for key, (_, expected) in settings["splits"].items():
        assert digest(root / (key + ".jsonl")) == expected
    train = read(root / "train.jsonl")
    dev = read(root / "dev.jsonl")
    raw = D / "corpus/raw/barali-train.jsonl"
    assert digest(raw) == UPSTREAM
    guard, _ = b.benchmark()
    for split in ("dev", "test", "barali-dev"):
        for r in read(D / "corpus" / (split + ".jsonl")):
            guard.add((r["input"], r["target"]))
    for r in dev:
        guard.add((r["input"], r["target"]))
    extended = {"train": [], "dev": []}
    for r in read(raw):
        x, y = r["input"], r["output"]
        if (
            r["mode"] != "default"
            or r["input_source"] != "authored"
            or not 360 < len(x) <= 3800
            or not 0.5 < len(y) / len(x) < 1.25
            or x.strip() != x
            or y.strip() != y
            or b.BLOCK.search(x + " " + y)
            or not set(re.findall(r"\d+", y)) <= set(re.findall(r"\d+", x))
            or b.fuzz.ratio(x.casefold(), y.casefold()) < 65
            or r["category"] == "wrong_word_right_transcription"
            or guard.hit([x, y])
        ):
            continue
        key = "dev" if int(r["persona"][1:]) % 5 == 0 else "train"
        extended[key].append({"input": x, "target": y})
    for r in extended["dev"]:
        guard.add((r["input"], r["target"]))
    extended["train"] = [
        r for r in extended["train"] if not guard.hit([r["input"], r["target"]])
    ]
    # Extend the context of existing training examples without inventing new facts.
    # Accents are used only as a rough heuristic for sampling written Portuguese.
    pool = [r for r in train if re.search(r"[ãçõáíéúâôêà]", r["input"], re.IGNORECASE)]
    extra = []
    for i in range(320):
        group = rng.sample(pool, 2 + i % 3)
        sep = "\n\n" if i % 2 else " "
        target = sep.join(r["target"] for r in group)
        source = sep.join(r["input"] for r in group) if i % 4 != 0 else target
        if len(source) <= 1100 and not guard.hit([source, target]):
            extra.append({"input": source, "target": target})
    meta = {
        "seed": SEED,
        "prompt": settings["prompt"],
        "longer": {k: len(v) for k, v in extended.items()},
        "joins": len(extra),
        "base_train": len(train),
        "base_dev": len(dev),
        "splits": {},
    }
    for name, rows in (
        ("train", train + extended["train"] + extra),
        ("dev", dev + extended["dev"]),
    ):
        path = dest / (name + ".jsonl")
        data = [
            {"id": str(i), "input": r["input"], "target": r["target"]}
            for i, r in enumerate(rows)
        ]
        b.lines(path, data)
        meta["splits"][name] = [len(data), digest(path)]
    b.lines(dest / "config.json", [meta])
    print(meta, digest(dest / "config.json"))


if __name__ == "__main__":
    build()
