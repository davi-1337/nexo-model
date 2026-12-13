"""Run the frozen CPU policy and controls through the verified external scorer."""

import sys
from pathlib import Path

import policy
from external.compare import paired
from external.evaluate import ROOT, checked, records

PINS = {
    "policy.py": "765569f986117c4a850182801f937d7cfac9de1f6faf5c41d765060c95a3bfed",
    "edit_actions.py": "8cab23b0ab816cded2a090d928c1bf0d910aa33fd9c0ebda7047ee00167a2d73",
    "cleanup.py": "8941c9bd22c6f409ef45313d81e1cddf8a0472969df8fbf0642984fcef59be6c",
}
FROZEN = "e15962301711c02794d04f236b7695339fe58723b7e3fecf2b25b70b16147369"


def main():
    for filename, checksum in PINS.items():
        if policy.frozen(Path(filename)) != checksum:
            raise ValueError("Changed source: " + filename)
    models = policy.load(FROZEN)
    previous = policy.previous()
    for name in ("classify_diff.py", "score_comparison.py"):
        checked(name)
    sys.path.insert(0, str(ROOT.resolve()))
    from score_comparison import score_one

    sys.path.pop(0)
    rows = records("heldout-374.jsonl")
    sources = {r["id"]: r["input"] for r in rows}
    if len(sources) != len(rows) or len(rows) != 374:
        raise ValueError("Unexpected input set")
    options = {k: policy.actions(s) for k, s in sources.items()}
    scores = {}
    for name, w in {"copy": {}, "C": previous, "first": None, **models}.items():
        out = (
            {k: policy.cleanup.predict(s, previous, 0) for k, s in sources.items()}
            if name == "C"
            else {k: policy.rank(choices, w) for k, choices in options.items()}
        )
        result = score_one(rows, out)
        if result["scored"] != 374 or result["missing"]:
            raise ValueError("Incomplete output")
        scores[name] = result["per_row"]
        print(
            name,
            "retained",
            result["passthrough"]["hits"],
            "edited",
            result["edit"]["hits"],
            "damage",
            result["damage"]["rows"],
        )
    for label in ("imitation", "neutral", "C"):
        print("reward minus", label)
        paired(rows, scores["reward"], scores[label])


if __name__ == "__main__":
    main()
