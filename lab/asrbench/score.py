"""Audit all S4 pairs and compute a shareable aggregate report on CPU."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from bench import (
    ARMS,
    BASE,
    CHECKSUMS,
    CORPUS,
    DEST,
    LANGUAGES,
    REVISION,
    ROOT,
    WEIGHTS,
    add_noise,
    add_pause,
    controls,
    metrics,
    selected,
    sha,
    sound,
    verify_release,
    waveform_hash,
    write_json,
)
from evaluate import paired, summary
from verify import distance, ensure

from corpus import norm

NUMBER_WORDS = {
    "pt": "dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito dezenove vinte trinta quarenta cinquenta sessenta setenta oitenta noventa",
    "en": "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety",
}
NEGATION = {
    "pt": [
        "não",
        "nunca",
        "nem",
        "ninguém",
        "nada",
        "nenhum",
        "nenhuma",
        "sem",
        "jamais",
    ],
    "en": [
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "nobody",
        "neither",
        "nor",
        "without",
    ],
}
NUMBERS = {lang: set(words.split()) for lang, words in NUMBER_WORDS.items()}
NUMBERS["pt"].update(["duas", "catorze"])


def audit_fields(report):
    ensure(
        report["revision"] == REVISION and report["strengths"] == ARMS, "Wrong release"
    )
    ensure(report["configuration"] == verify_release(), "Configuration mismatch")
    ensure(
        report["corpus"] == CORPUS and report["checksums"] == CHECKSUMS, "Wrong source"
    )
    ensure(report["configuration"]["runtime_weights_sha256"] == BASE, "Runtime digest")
    ensure(
        report["configuration"]["files"]["adapter.safetensors"] == WEIGHTS,
        "Update digest",
    )
    for name, digest in report["sources"].items():
        ensure(sha(ROOT / name) == digest, f"Stale source {name}")


def trace(folder, key, report):
    path = folder / f"{key}.jsonl"
    ensure(sha(path) == report["files"][key], "Corrupt trace")
    return [json.loads(line) for line in path.read_text().splitlines()]


def lexical(ref, hyp, lang):
    def counts(tokens):
        return Counter(t for t in tokens if t in NUMBERS[lang]), Counter(
            t for t in tokens if t in NEGATION[lang]
        )

    numbers, negative = counts(ref)
    output, negative_output = counts(hyp)
    return {
        "number_words": sum(numbers.values()),
        "number_word_matches": sum((numbers & output).values()),
        "negations": sum(negative.values()),
        "negation_matches": sum((negative & negative_output).values()),
    }


def verify_text(record, reference):
    before, after = norm(reference), norm(record["text"])
    scores = metrics(reference, record["text"])
    for label, source, target in [
        ("word", before.split(), after.split()),
        ("char", before, after),
    ]:
        ensure(
            distance(source, target) == scores[label + "_edits"], "Levenshtein mismatch"
        )
    ensure(math.isfinite(record["ms"]) and record["ms"] > 0, "Invalid time")
    return scores


def annotation(r, source):
    result = {**r, "speaker": source["speaker"]}
    reference = source["normalized"].split()
    for arm in ARMS:
        text = r[arm]["text"].strip()
        hyp = norm(text).split()
        scores = verify_text(r[arm], source["text"])
        result[arm] = {
            **r[arm],
            **scores,
            **lexical(reference, hyp, r["language"]),
            "marked": int(any(c in text for c in ".,?!")),
            "upper": int(text[:1].isupper()),
            "exact": int(reference == hyp),
            "last_match": int(reference[-1:] == hyp[-1:]),
        }
    return result


def reading_report(data):
    output = {"paired": paired(data, "base", "released")}
    for arm in ARMS:
        counts = summary(data, arm)
        for field in (
            "marked",
            "upper",
            "exact",
            "last_match",
            "number_words",
            "number_word_matches",
            "negations",
            "negation_matches",
        ):
            counts[field] = sum(r[arm][field] for r in data)
        output[arm] = counts
    output["identical_text"] = sum(
        r["base"]["text"] == r["released"]["text"] for r in data
    )
    output["only_case_or_separators"] = sum(
        r["base"]["text"] != r["released"]["text"]
        and norm(r["base"]["text"]) == norm(r["released"]["text"])
        for r in data
    )
    return output


def readings(data):
    source = selected()
    sections = {
        "original": source[:200],
        "additional": source[200:],
        "noise": source[200:264],
        "pause": source[200:264],
    }
    checks = [
        (name, i, row)
        for name, group in sections.items()
        for i, row in enumerate(group)
    ]
    groups = defaultdict(list)
    for r, (name, i, row) in zip(data, checks, strict=True):
        ensure(
            (r["suite"], r["index"], r["id"], r["language"])
            == (name, i, row["id"], row["language"]),
            "Wrong input order",
        )
        wave = sound(row)
        if name == "noise":
            wave = add_noise(wave, i)
        if name == "pause":
            wave = add_pause(wave)
        ensure(
            len(wave) == r["samples"] and waveform_hash(wave) == r["wave"],
            "PCM mismatch",
        )
        groups[name].append(annotation(r, row))
    groups["matched_clean"] = groups["additional"][:64]
    groups["both_clean"] = groups["original"] + groups["additional"]
    return {
        suite: {
            lang: reading_report([r for r in group if r["language"] == lang])
            for lang in LANGUAGES
        }
        for suite, group in groups.items()
    }


def external(data):
    results = {}
    for name, n in {"nurc": 100, "brazilian": 16, "partner": 16}.items():
        rows = [r for r in data if r["suite"] == name]
        ensure(
            len({r["index"] for r in rows}) == len(rows) == n, "Wrong transfer group"
        )
        results[name] = {"clips": n, "blocked": sum(r["blocked"] for r in rows)}
        for arm in ARMS:
            for r in rows:
                s = r[arm]
                ensure(
                    s["word_edits"]
                    == s["insertions"] + s["deletions"] + s["substitutions"],
                    "Wrong edit count",
                )
                ensure(
                    s["words"] == r["base"]["words"]
                    and s["chars"] == r["base"]["chars"],
                    "Wrong totals",
                )
                ensure("text" not in s and s["ms"] > 0, "Unexpected external record")
            t = {
                k: sum(r[arm][k] for r in rows)
                for k in (
                    "words",
                    "word_edits",
                    "chars",
                    "char_edits",
                    "insertions",
                    "deletions",
                    "substitutions",
                    "empty",
                )
            }
            times = [r[arm]["ms"] for r in rows]
            seconds = sum(r["samples"] for r in rows) / 16000
            results[name][arm] = {
                **t,
                "wer": t["word_edits"] / t["words"],
                "cer": t["char_edits"] / t["chars"],
                "audio_seconds": seconds,
                "rtf": sum(times) / 1000 / seconds,
                "p50_p95_p99_ms": np.percentile(times, [50, 95, 99]).tolist(),
            }
        changes = Counter(
            int(np.sign(r["released"]["word_edits"] - r["base"]["word_edits"]))
            for r in rows
        )
        results[name]["paired"] = {
            "improved": changes[-1],
            "tied": changes[0],
            "worse": changes[1],
        }
    ensure(len(data) == 132, "Transfer count")
    return results


def non_speech(data):
    expected = [
        (lang, kind, wave) for lang in ("auto", "pt", "en") for kind, wave in controls()
    ]
    output = defaultdict(lambda: defaultdict(Counter))
    for r, (lang, kind, wave) in zip(data, expected, strict=True):
        ensure(
            (r["language"], r["kind"], r["samples"], r["blocked"])
            == (lang, kind, len(wave), kind == "zero"),
            "Wrong control",
        )
        for arm in ARMS:
            item = r[arm]
            ensure(
                item["guarded"] == ("" if r["blocked"] else item["raw"]),
                "Guard mismatch",
            )
            for group in [lang, kind, "all"]:
                output[group][arm].update(
                    {
                        "trials": 1,
                        "raw": int(bool(item["raw"].strip())),
                        "guarded": int(bool(item["guarded"].strip())),
                    }
                )
    return output


def decision(primary):
    delta = (
        100 * sum(float(primary[lang]["paired"]["delta_wer"]) for lang in LANGUAGES) / 2
    )
    tests = {"mean_decreased_by_0_25_pp": delta <= -0.25}
    for lang in LANGUAGES:
        before, after = (primary[lang][k] for k in ARMS)
        for field in ("wer", "cer", "empty"):
            tests[lang + "_" + field] = after[field] <= before[field]
        tests[lang + "_p95"] = (
            after["p50_p95_p99_ms"][1] <= 1.2 * before["p50_p95_p99_ms"][1]
        )
        tests[lang + "_rtf"] = after["rtf"] < 1
    return {"mean_wer_delta_pp": delta, "checks": tests, "passed": all(tests.values())}


def compare_published(reading, transfer):
    old = ROOT / "lab/large/results"

    def saved(name):
        return json.loads((old / f"{name}.json").read_text())

    prior = saved("cuda/holdout")

    def match(a, b):
        return all(
            a[k] == b[k]
            for k in (
                "words",
                "word_edits",
                "chars",
                "char_edits",
                "deletions",
                "substitutions",
                "insertions",
                "empty",
            )
        )

    checks = {}
    for lang in LANGUAGES:
        checks[lang] = {
            arm: match(
                reading[lang][arm],
                prior[lang]["adapted" if arm == "released" else "base"],
            )
            for arm in ARMS
        }
    for name in ("nurc", "brazilian", "partner"):
        source = "nurc" if name == "nurc" else "edacc"
        checks[name] = {
            "base": match(transfer[name]["base"], saved(source)[name]["base"]),
            "released": match(
                transfer[name]["released"], saved("cuda/" + source)[name]
            ),
        }
    return checks


def score(folder):
    report = json.loads((folder / "run.json").read_text())
    audit_fields(report)
    main = readings(trace(folder, "readings", report))
    rest = external(trace(folder, "external", report))
    controls_report = non_speech(trace(folder, "controls", report))
    output = {
        "run": report,
        "scorer_sha256": sha(Path(__file__)),
        "readings": main,
        "conversations": rest,
        "no_speech": controls_report,
        "primary": decision(main["additional"]),
        "matched_s3_counts": compare_published(main["original"], rest),
    }
    write_json(folder / "report.json", output)
    print("Primary", output["primary"])
    print("Report", folder.name, sha(folder / "report.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", default="s4")
    arg = cli.parse_args()
    if not arg.run.isalnum():
        cli.error("Invalid run name")
    score(DEST / arg.run)
