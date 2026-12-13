"""Paired rescoring of frozen candidates, without upstream row information in features."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import detect

FROZEN = "14ac9dcd32db21380e963c0769f0ec4d10efe02d8f98887661744e45d1d6c17d"
ROOT = Path(".local/external")


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def pair(model, rows, path):
    answers = lines(path)
    actual = {r["id"]:r.get("output",r.get("text")) for r in answers}
    if len(answers) != 374 or set(actual) != {r["id"] for r in rows}:
        raise ValueError("Invalid prediction coverage")
    # Source and candidate are the detector's only inputs.
    after = {r["id"]:detect.choose(model,r["input"],actual[r["id"]]) for r in rows}
    return actual,after


def main(paths):
    from external.evaluate import checked
    for name in ["classify_diff.py","score_comparison.py","heldout-374.jsonl"]:
        checked(name)
    sys.path.insert(0,str(ROOT.resolve()))
    from score_comparison import score_one
    model = detect.load(FROZEN)
    rows = lines(ROOT/"heldout-374.jsonl")
    for path in paths:
        print(path.name,sha256(path.read_bytes()).hexdigest(),flush=True)
        for label,system in zip(["original","gated"],pair(model,rows,path),strict=True):
            result=score_one(rows,system)
            print(label,"retained", result["passthrough"]["hits"], "edited", result["edit"]["hits"],
                  "damage",result["damage"]["rows"],flush=True)


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
