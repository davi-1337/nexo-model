"""Audit the local experiment independently of the training and scoring loops."""

import hashlib
import json
import unicodedata
from collections import Counter
from itertools import chain

import numpy as np

from corpus import load_rows, norm, sample, sound, write_json
from evaluate import select
from fetch import ASSETS, DATA, HERE, check, sha

OUT = DATA / "s1"


def ensure(ok, issue):
    if not ok:
        raise ValueError(issue)


def distance(reference, predicted):
    """Unit-cost Levenshtein by dynamic programming for an independent recount."""
    costs = list(range(len(predicted) + 1))
    for i, token in enumerate(reference, 1):
        row = [i]
        for j, other in enumerate(predicted, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (token != other)))
        costs = row
    return costs[-1]


def report(name):
    return json.loads((OUT / f"{name}.json").read_text())


def raw(name):
    return [
        json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines()
    ]


def reader_slice(rows, name):
    edits = sum(r[name]["word_edits"] for r in rows)
    words = sum(r[name]["words"] for r in rows)
    drift = sum(
        any(
            c.isalpha() and "LATIN" not in unicodedata.name(c, "")
            for c in r[name]["text"]
        )
        for r in rows
    )
    return {
        "word_edits": edits,
        "words": words,
        "wer": edits / words,
        "non_latin_letter_clips": drift,
        "exact": sum(r[name]["word_edits"] == 0 for r in rows),
    }


def verify():
    for name in ASSETS:
        check(name)
    rows = load_rows()
    corpus = json.loads((DATA / "corpus.json").read_text())
    for lang in ["pt", "en"]:
        for split in ["train", "dev", "holdout"]:
            counts = corpus["groups"][f"{lang}.{split}"]
            subset = [r for r in rows if r["language"] == lang and r["split"] == split]
            ensure(len(subset) == counts["retained"], "Incorrect retained count")
            ensure(
                sum(r["samples"] for r in subset) == counts["samples"],
                "Incorrect duration",
            )
    for r in rows:
        ensure(len(sound(r)) == r["samples"], "Incorrect recording length")
    setup, end = report("setup"), report("end")
    for name, value in setup["sources"].items():
        folder = HERE.parents[1] / "research" if name.endswith(".md") else HERE
        ensure(sha(folder / name) == value, f"Study code changed at {name}")
    ensure(end["frozen_sha256"] == setup["frozen_sha256"], "Frozen tensors changed")
    ensure(end["final_sha256"] != setup["initial_sha256"], "No training update")
    groups = [sample(rows, "train", lang, 512) for lang in ("pt", "en")]
    order = [r["id"] for r in chain.from_iterable(zip(*groups, strict=True))]
    ensure(order == [r["id"] for r in raw("selection")], "Different training selection")
    log = raw("steps")
    ensure(
        [r["step"] for r in log] == list(range(1, 257)),
        "Incorrect optimization history",
    )
    chosen = json.loads((DATA / "chosen.json").read_text())
    ensure(sha(DATA / chosen["checkpoint"]) == chosen["sha256"], "Adapter mismatch")
    ensure(sha(OUT / "dev.jsonl") == chosen["dev_sha256"], "Different selection data")
    results = {
        "tokens": sum(r["tokens"] for r in log),
        "step_seconds": sum(r["seconds"] for r in log),
        "training_speaker_counts": dict(
            Counter(r["speaker"] for group in groups for r in group)
        ),
        "source_bytes": sum((DATA / n).stat().st_size for n in ASSETS),
    }
    for split in ["dev", "holdout", "app"]:
        path = OUT / f"{split}.jsonl"
        if not path.exists() and split == "app":
            continue
        records = raw(split)
        saved = report(split)
        ensure(sha(path) == saved["raw_sha256"], "Changed score trace")
        targets = select("dev" if split == "dev" else "holdout")
        keys = {
            "dev": ["tiny", "step128", "step256"],
            "holdout": ["tiny", "adapted"],
            "app": ["fast"],
        }[split]
        for r, t in zip(records, targets, strict=True):
            for field in (
                "id",
                "speaker",
                "language",
                "text",
                "pcm_sha256",
                "samples",
                "wav",
            ):
                ensure(r[field] == t[field], f"Changed {field} in evaluation")
            for k in keys:
                expected, text = t["normalized"], norm(r[k]["text"])
                ensure(
                    distance(expected.split(), text.split()) == r[k]["word_edits"],
                    "Word edit mismatch",
                )
                ensure(
                    distance(expected, text) == r[k]["char_edits"],
                    "Character edit mismatch",
                )
                ensure(
                    len(expected.split()) == r[k]["words"]
                    and len(expected) == r[k]["chars"],
                    "Denominator",
                )
        results[split] = {}
        for lang in ["pt", "en"]:
            subset = [r for r in records if r["language"] == lang]
            for k in keys:
                data = saved[lang][k]
                for field in ("word_edits", "words", "char_edits", "chars", "empty"):
                    ensure(
                        sum(r[k][field] for r in subset) == data[field],
                        f"Mismatched {field}",
                    )
                ensure(
                    np.isclose(data["wer"], data["word_edits"] / data["words"]), "WER"
                )
                ensure(
                    np.isclose(data["cer"], data["char_edits"] / data["chars"]), "CER"
                )
            for reader in sorted({r["speaker"] for r in subset}):
                group = [r for r in subset if r["speaker"] == reader]
                results[split][reader] = {k: reader_slice(group, k) for k in keys}
            results[split][lang] = {k: reader_slice(subset, k) for k in keys}
    if "app" in results:
        for with_app, prior in zip(raw("app"), raw("holdout"), strict=True):
            with_app.pop("fast")
            ensure(with_app == prior, "Native comparison changed paired inputs")
    results["audit_sha256"] = hashlib.sha256(
        (HERE / "verify.py").read_bytes()
    ).hexdigest()
    write_json(OUT / "audit.json", results)
    print(
        f"Verified {len(rows)} recordings, {len(order)} training IDs and {len(log)} steps."
    )
    print(
        "Verified score files", [k for k in ["dev", "holdout", "app"] if k in results]
    )


if __name__ == "__main__":
    verify()
