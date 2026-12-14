"""Build Field messages and a continued training blend without any app inputs."""

import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "lab/corpus"))
import build as b


def main():
    v2 = ROOT / ".local/v2"
    local = v2 / "field"
    replay = v2 / "v3cluster/context"
    cfg = json.loads((replay / "config.json").read_text())
    guard, _ = b.benchmark()
    for f in ["dev", "train"]:
        for line in (replay / (f + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            guard.add([r["input"], r["target"]])
    train, dev = [], []
    ids = set()
    for key in ("pt", "en", "mixed"):
        examples = []
        for i, line in enumerate((HERE / (key + ".tsv")).read_text().splitlines(), 1):
            tag, x, y = line.split("\t")
            assert x == x.strip() and y == y.strip() and tag and x and y
            uid = hashlib.sha256((key + "|" + x).encode()).hexdigest()
            if guard.hit([x, y]):
                print("Excluded near duplicate", key, i)
                continue
            assert uid not in ids
            ids.add(uid)
            examples.append(
                {"id": uid, "input": x, "target": y, "category": tag, "language": key}
            )
        examples.sort(key=lambda x: x["id"])
        assert len(examples) >= 45
        dev += examples[:8]
        train += examples[8:]
    for x in dev:
        guard.add([x["input"], x["target"]])
    train = [x for x in train if not guard.hit([x["input"], x["target"]])]
    b.lines(local / "train.jsonl", train)
    b.lines(local / "validation.jsonl", dev)
    dest = local / "context"
    dest.mkdir(exist_ok=True)
    for part, original in (("train", train), ("dev", dev)):
        rows = [
            json.loads(line)
            for line in (replay / (part + ".jsonl")).read_text().splitlines()
        ]
        new = original * 3 if part == "train" else original
        for item in new:
            rows.append(
                {"input": item["input"], "target": item["target"], "id": str(len(rows))}
            )
        if part == "train":
            for item in original:
                if item["input"] != item["target"]:
                    rows.append(
                        {
                            "input": item["target"],
                            "target": item["target"],
                            "id": str(len(rows)),
                        }
                    )
        path = dest / (part + ".jsonl")
        b.lines(path, rows)
        cfg["splits"][part] = [len(rows), hashlib.sha256(path.read_bytes()).hexdigest()]
    cfg["field"] = dict(Counter(x["language"] for x in train))
    cfg["field_validation"] = len(dev)
    cfg["seed"] = 7455
    b.lines(dest / "config.json", [cfg])
    print(cfg, hashlib.sha256((dest / "config.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
