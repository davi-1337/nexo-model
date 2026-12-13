"""Paired development-only rerun of known versus unknown language prompts."""

import json

from large import (
    HERE,
    OUT,
    jsonl,
    metrics,
    nano,
    network,
    paired,
    select,
    sha,
    sound,
    summary,
    switch,
    timer,
    transcribe,
    verify,
    write_json,
)


def run():
    verify()
    model = network()
    switch(model, 0)
    warm = sound(nano.training_rows()[0])
    for language in ("pt", "auto"):
        transcribe(model, warm, language)
    prior = OUT / "dev.jsonl"
    if sha(prior) != json.loads((OUT / "dev.json").read_text())["raw"]:
        raise ValueError("Changed development results")
    saved = [json.loads(x) for x in prior.read_text().splitlines()]
    result = []
    for i, (row, original) in enumerate(zip(select("dev"), saved, strict=True)):
        fields = ["id", "language", "speaker", "samples", "text", "pcm_sha256"]
        if any(row[k] != original[k] for k in fields):
            raise ValueError("Changed development input")
        record = {k: row[k] for k in fields}
        wave = sound(row)
        order = [("fixed", row["language"]), ("auto", "auto")]
        if (i // 2 + i % 2) % 2:
            order.reverse()
        for arm, lang in order:
            text, ms = timer(transcribe, model, wave, lang)
            if arm == "fixed" and text != original["base"]["text"]:
                raise ValueError(f"Control transcription drift at {i}")
            record[arm] = {"text": text, "ms": ms, **metrics(row["text"], text)}
        result.append(record)
    path = OUT / "language.jsonl"
    jsonl(path, result)
    report = {
        "raw": sha(path),
        "s3": sha(prior),
        "protocol": sha(HERE.parents[1] / "research/large-language.md"),
    }
    for lang in ("pt", "en"):
        rows = [r for r in result if r["language"] == lang]
        report[lang] = {k: summary(rows, k) for k in ("auto", "fixed")}
        report[lang]["paired"] = paired(rows, "auto", "fixed")
    write_json(OUT / "language.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    run()
