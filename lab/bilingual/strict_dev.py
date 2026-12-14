"""Resample seven development records close to a train example. Same families and edits."""

import json
import random

from build_pairs import EDITS, HERE, OUT, SEED, create

# This is a fixed list of original, synthetic development IDs. No benchmark text.
CLOSE = {
    "bi1-dev-cafe-en-0042",
    "bi1-dev-cafe-en-0076",
    "bi1-dev-puzzles-pt-0069",
    "bi1-dev-puzzles-pt-0101",
    "bi1-dev-shelf-pt-0100",
    "bi1-dev-strings-pt-0056",
    "bi1-dev-strings-pt-0116",
}


def resample(out=OUT):
    scenes = {
        s.split("|")[0]: s.split("|")
        for s in (HERE / "scenes.txt").read_text().splitlines()
        if s.startswith("dev-")
    }
    rng = random.Random(SEED + 1)
    rows = list(map(json.loads, (out / "dev.jsonl").read_text().splitlines()))
    seen = set()
    for row in rows:
        if row["id"] not in CLOSE:
            continue
        seen.add(row["id"])
        mode = EDITS[int(row["id"].split("-")[-1]) % len(EDITS)]
        assert row["origin"] == "original-cc0-" + mode
        for _ in range(500):
            x, y = create(rng, scenes[row["family"]], row["lang"], True, mode)
            if all(6 <= len(s.split()) <= 9 for s in [x, y]):
                break
        else:
            raise ValueError("No candidate within the word budget")
        row.update(input=x, target=y, id=row["id"] + "r")
    assert CLOSE == seen
    (out / "dev-strict.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )


if __name__ == "__main__":
    resample()
