"""Replay an A100-trained adapter on the local quantized S3 base. No tuning."""

import json
import time
from collections import defaultdict
from pathlib import Path

from external import edacc, nurc, reduce_rows
from large import (
    OUT,
    SHA,
    chosen,
    jsonl,
    metrics,
    nano,
    network,
    paired,
    select,
    sha,
    silent,
    sound,
    summary,
    switch,
    timer,
    transcribe,
    verify,
    write_json,
)

CLOUD = OUT.parent / "cloud/cohere"
ADAPTER = CLOUD / "adapter.safetensors"
DIGEST = "9db26e51b43f1a5fc5c36872f64401baa1b14b688b9d69bae718220efba99276"
DEST = OUT / "cuda"
STRENGTH = 0.25


def validate():
    verify()
    report = json.loads((CLOUD / "report.json").read_text())
    if sha(ADAPTER) != DIGEST or chosen() != STRENGTH:
        raise ValueError("Wrong adapter or S3 choice")
    if (report["rank"], report["alpha"], report["trainable"], len(report["trace"])) != (
        4,
        8,
        131072,
        64,
    ):
        raise ValueError("Unexpected adapter training run")
    return {
        "adapter": DIGEST,
        "model": SHA,
        "strength": STRENGTH,
        "rank": 4,
        "alpha": 8,
        "report": sha(CLOUD / "report.json"),
        "code": sha(Path(__file__)),
        "train_seconds": sum(x["seconds"] for x in report["trace"]),
    }


def transfer(model, source):
    scores = defaultdict(list)
    switch(model, STRENGTH)
    for i, (group, lang, wave, reference) in enumerate(source()):
        text, ms = timer(transcribe, model, wave, lang)
        scores[group].append(
            {
                "index": i,
                "samples": len(wave),
                "ms": ms,
                "blocked": int(silent(wave)),
                **metrics(reference, text),
            }
        )
    result = {}
    for group, rows in scores.items():
        jsonl(DEST / f"{group}-counts.jsonl", rows)
        result[group] = reduce_rows(rows)
    write_json(DEST / f"{source.__name__}.json", result)
    print(source.__name__, result, flush=True)


def readings(model, split):
    old = OUT / f"{split}.jsonl"
    if sha(old) != json.loads((OUT / f"{split}.json").read_text())["raw"]:
        raise ValueError("Wrong cached base")
    controls = [json.loads(s) for s in old.read_text().splitlines()]
    strengths = (
        {"quarter": STRENGTH, "full": 1.0} if split == "dev" else {"adapted": STRENGTH}
    )
    trace = []
    for i, (row, prior) in enumerate(zip(select(split), controls, strict=True)):
        keys = ["speaker", "id", "language", "pcm_sha256", "text", "samples", "wav"]
        if any(row[k] != prior[k] for k in keys):
            raise ValueError("Wrong source")
        wave = sound(row)
        record = {k: prior[k] for k in keys + ["base"]}
        for arm in list(strengths)[:: 1 if (i // 2 + i % 2) % 2 == 0 else -1]:
            switch(model, strengths[arm])
            text, ms = timer(transcribe, model, wave, row["language"])
            record[arm] = {"ms": ms, "text": text, **metrics(row["text"], text)}
        trace.append(record)
        if i % 40 == 0:
            print(split, i, flush=True)
    path = DEST / f"{split}.jsonl"
    jsonl(path, trace)
    report = {"arms": strengths, "cached_controls": sha(old), "raw": sha(path)}
    for lang in ("pt", "en"):
        rows = [r for r in trace if r["language"] == lang]
        report[lang] = {k: summary(rows, k) for k in ["base", *strengths]}
        report[lang]["paired"] = paired(rows, "base", next(iter(strengths)))
    write_json(DEST / f"{split}.json", report)
    print(split, report, flush=True)


def run():
    start = time.perf_counter()
    info = validate()
    DEST.mkdir(exist_ok=True)
    write_json(DEST / "frozen.json", info)
    model = network(ADAPTER)
    switch(model, STRENGTH)
    transcribe(model, sound(nano.training_rows()[0]), "pt")
    for source in (edacc, nurc):
        transfer(model, source)
    for split in ("dev", "holdout"):
        readings(model, split)
    write_json(
        DEST / "run.json", {**info, "local_seconds": time.perf_counter() - start}
    )


if __name__ == "__main__":
    run()
