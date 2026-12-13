"""Check replay, language prompts and CUDA transfer without loading a model."""

import json

from check import (
    HERE,
    OUT,
    distance,
    document,
    ensure,
    norm,
    paired,
    rows,
    sha,
    summary,
)
from corpus import write_json


def presentation(records, arms):
    result = {}
    for lang in ["pt", "en"]:
        result[lang] = {}
        for arm in arms:
            texts = [r[arm]["text"].strip() for r in records if r["language"] == lang]
            result[lang][arm] = {
                "count": len(texts),
                "uppercase_initial": sum(t[:1].isupper() for t in texts),
                "any_comma_period_question_exclamation": sum(
                    any(c in t for c in ",.?!") for t in texts
                ),
                "final_mark": sum(t.endswith((".", "?", "!")) for t in texts),
            }
    return result


def readings(name, split, arms):
    path = OUT / f"{name}.jsonl"
    report = document(name)
    ensure(report["raw"] == sha(path), "Different raw trace")
    reference = rows(split)
    compare = rows(name)
    for prior, r in zip(reference, compare, strict=True):
        for k in ["speaker", "language", "id", "samples", "pcm_sha256", "text"]:
            ensure(r[k] == prior[k], "Different reading")
        if "base" in r:
            ensure(r["base"] == prior["base"], "Different control")
        else:
            ensure(
                r["fixed"]["text"] == prior["base"]["text"], "Different known prompt"
            )
        for arm in arms:
            a, b = norm(r["text"]), norm(r[arm]["text"])
            ensure(distance(a.split(), b.split()) == r[arm]["word_edits"], "Word count")
            ensure(distance(a, b) == r[arm]["char_edits"], "Character count")
            ensure(
                r[arm]["words"] == len(a.split()) and r[arm]["chars"] == len(a),
                "Denominator",
            )
    for lang in ["pt", "en"]:
        part = [r for r in compare if r["language"] == lang]
        for arm in arms:
            ensure(report[lang][arm] == summary(part, arm), "Aggregate mismatch")
        ensure(report[lang]["paired"] == paired(part, *arms[:2]), "Wrong interval")
    return presentation(compare, arms)


def replay():
    trace = rows("holdout")
    report = document("replay")
    ensure(sha(OUT / "replay.jsonl") == report["raw"], "Replay hash")
    ensure(sha(OUT / "holdout.jsonl") == report["original"], "Parent hash")
    for original, new in zip(trace, rows("replay"), strict=True):
        ensure(original["id"] == new["id"], "Input order")
        for arm in ["base", "adapted"]:
            original[arm]["ms"] = new[arm]
    for lang in ["pt", "en"]:
        part = [r for r in trace if r["language"] == lang]
        for arm in ["base", "adapted"]:
            ensure(report[lang][arm] == summary(part, arm), "Replay timing")
    return presentation(trace, ["base", "adapted"])


def transfer(name, group):
    trace = rows("cuda/" + group + "-counts")
    report = document("cuda/" + name)[group]
    baseline = [r for r in rows(group + "-counts") if r["arm"] == "base"]
    for a, b in zip(baseline, trace, strict=True):
        for k in ["index", "samples", "words", "chars"]:
            ensure(a[k] == b[k], "Transfer group mismatch")
    for k in [
        "word_edits",
        "char_edits",
        "samples",
        "blocked",
        "empty",
        "words",
        "chars",
        "deletions",
        "insertions",
        "substitutions",
    ]:
        ensure(report[k] == sum(r[k] for r in trace), "Transfer totals")
    return len(trace)


def audit():
    results = {
        "s3": replay(),
        "language": readings("language", "dev", ["auto", "fixed"]),
    }
    if (OUT / "cuda/frozen.json").is_file():
        frozen = document("cuda/frozen")
        cloud = OUT.parent / "cloud/cohere"
        for k, path in {
            "adapter": cloud / "adapter.safetensors",
            "report": cloud / "report.json",
            "code": HERE / "cuda_eval.py",
        }.items():
            ensure(sha(path) == frozen[k], "Changed CUDA inputs")
        ensure(
            frozen["strength"] == 0.25 and frozen["alpha"] == 8 and frozen["rank"] == 4,
            "Scale",
        )
        for k, v in frozen.items():
            ensure(v == document("cuda/run")[k], "Frozen setting changed")
        metadata = json.loads((cloud / "report.json").read_text())
        manifest = cloud.parent / "train.jsonl"
        ensure(
            sha(manifest) == metadata["manifest_sha256"], "Training manifest changed"
        )
        records = [json.loads(s) for s in manifest.read_text().splitlines()]
        ensure(
            [r["id"] for r in records] == [r["id"] for r in rows("train-ids")],
            "Different CUDA training inputs",
        )
        ensure(all(r["split"] == "train" for r in records), "Unapproved partition")
        ensure(
            metadata["checkpoints"]["adapter.safetensors"] == frozen["adapter"],
            "Checkpoint mismatch",
        )
        ensure(
            sum(i["tokens"] for i in metadata["trace"])
            == sum(i["tokens"] for i in document("latest")["trace"]),
            "Training token mismatch",
        )
        results["cuda_transfer"] = {
            group: transfer(name, group)
            for name, group in [
                ("nurc", "nurc"),
                ("edacc", "brazilian"),
                ("edacc", "partner"),
            ]
        }
        results["cuda_dev"] = readings("cuda/dev", "dev", ["base", "quarter", "full"])
        results["cuda_holdout"] = readings(
            "cuda/holdout", "holdout", ["base", "adapted"]
        )
    write_json(OUT / "audit.json", results)
    return sorted(results)


if __name__ == "__main__":
    print(audit())
