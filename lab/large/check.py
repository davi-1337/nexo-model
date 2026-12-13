"""Reconcile all scores and selections on CPU using the independent speech recount."""

import json
import math
import sys

from download import HERE, OUT, sha, verify

sys.path.insert(0, str(HERE.parent / "speech"))
from corpus import load_rows, norm, sample, sound
from evaluate import paired, select, summary
from verify import distance, ensure


def document(name):
    return json.loads((OUT / f"{name}.json").read_text())


def rows(name):
    return [
        json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines()
    ]


def check_train():
    state = document("latest")
    info = state["identity"]
    ensure(state["step"] == 64 and len(state["trace"]) == 64, "Incomplete fitting")
    for name, digest in info["code"].items():
        ensure(sha(HERE.parents[1] / name) == digest, f"Code change for {name}")
    ensure(document("pilot")["exact_resume"], "Failed pilot")
    ensure(document("choice")["identity"] == info, "Decision mismatch")
    ensure(document("choice")["dev"] == sha(OUT / "dev.json"), "Tuning result changed")
    for step in (16, 32, 48, 64):
        saved = document(f"{step}/state")
        ensure(
            saved["identity"] == info and saved["trace"] == state["trace"][:step],
            "Changed resume state",
        )
        for filename, checksum in saved["hashes"].items():
            ensure(sha(OUT / str(step) / filename) == checksum, "Changed checkpoint")
    ensure(
        sha(OUT / "64/adapter.safetensors") == document("choice")["adapter"],
        "Wrong choice",
    )
    all_rows = load_rows()
    groups = [sample(all_rows, "train", lang, 128) for lang in ("pt", "en")]
    expected = [r for pair in zip(*groups, strict=True) for r in pair]
    ensure(
        [r["id"] for r in rows("train-ids")] == [r["id"] for r in expected],
        "Selection mismatch",
    )
    ensure(
        sum(r["samples"] for r in expected) / 16000 == state["audio_seconds"],
        "Training duration changed",
    )
    for i, step in enumerate(state["trace"], 1):
        ensure(
            i == step["step"] and math.isfinite(step["loss"] + step["grad_norm"]),
            "Invalid training trace",
        )
    return {
        "steps": 64,
        "clips": len(expected),
        "audio_seconds": state["audio_seconds"],
        "tokens": sum(r["tokens"] for r in state["trace"]),
        "step_seconds": sum(r["seconds"] for r in state["trace"]),
    }


def check_readings(split):
    report = document(split)
    trace = rows(split)
    ensure(sha(OUT / f"{split}.jsonl") == report["raw"], "Trace hash mismatch")
    for row, expected in zip(trace, select(split), strict=True):
        sound(expected)
        for key in [
            "id",
            "speaker",
            "pcm_sha256",
            "language",
            "text",
            "samples",
            "wav",
        ]:
            ensure(row[key] == expected[key], f"Different reading {key}")
        for arm in report["arms"]:
            target = norm(expected["text"])
            transcript = norm(row[arm]["text"])
            for label, a, b in [
                ("word", target.split(), transcript.split()),
                ("char", target, transcript),
            ]:
                ensure(
                    distance(a, b) == row[arm][label + "_edits"], "Different edit count"
                )
                ensure(len(a) == row[arm][label + "s"], "Different denominator")
    for lang in ["pt", "en"]:
        subset = [r for r in trace if r["language"] == lang]
        for arm in report["arms"]:
            ensure(report[lang][arm] == summary(subset, arm), "Incorrect summary")
        if split == "holdout":
            ensure(
                paired(subset, "base", "adapted") == report[lang]["paired"],
                "Incorrect bootstrap",
            )
    if split == "dev":
        name = min(
            ("quarter", "full"),
            key=lambda arm: sum(report[lang][arm]["wer"] for lang in ("pt", "en")),
        )
        ensure(
            document("choice")["strength"] == report["arms"][name],
            "Incorrect selection",
        )
    return len(trace)


def check_external(name, group, count):
    report = document(name)[group]
    records = rows(group + "-counts")
    for arm in ["base", "adapted"]:
        matching = [r for r in records if r["arm"] == arm]
        ensure(
            len(matching) == len({r["index"] for r in matching}) == count,
            "Missing rows",
        )
        for field in (
            "word_edits",
            "words",
            "char_edits",
            "chars",
            "empty",
            "samples",
            "blocked",
        ):
            ensure(
                sum(r[field] for r in matching) == report[arm][field],
                "Changed transfer counts",
            )
    ensure(
        report["base"]["words"] == report["adapted"]["words"],
        "External denominator mismatch",
    )


if __name__ == "__main__":
    verify()
    print(check_train())
    for split in ("dev", "holdout"):
        print(split, check_readings(split))
    for name, group, count in [
        ("nurc", "nurc", 100),
        ("edacc", "brazilian", 16),
        ("edacc", "partner", 16),
    ]:
        check_external(name, group, count)
        print(group, count)
