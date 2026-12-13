"""Recheck timings and transcription stability after an interrupted wall clock."""

import json
import time

from large import (
    ADAPTER,
    OUT,
    chosen,
    jsonl,
    nano,
    network,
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
    prior = OUT / "holdout.jsonl"
    controls = {"base": 0, "adapted": chosen()}
    expected = [json.loads(line) for line in prior.read_text().splitlines()]
    if sha(prior) != json.loads((OUT / "holdout.json").read_text())["raw"]:
        raise ValueError("Unverified reference run")
    model = network(ADAPTER)
    warm = sound(nano.training_rows()[0])
    for strength in controls.values():
        switch(model, strength)
        transcribe(model, warm, "pt")
    start, tick = time.time(), time.perf_counter()
    trace = []
    for i, (row, old) in enumerate(zip(select("holdout"), expected, strict=True)):
        wave = sound(row)
        if row["id"] != old["id"] or row["pcm_sha256"] != old["pcm_sha256"]:
            raise ValueError("Input mismatch")
        record = {"id": row["id"]}
        for arm in list(controls)[:: 1 if (i // 2 + i % 2) % 2 == 0 else -1]:
            switch(model, controls[arm])
            text, ms = timer(transcribe, model, wave, row["language"])
            if text != old[arm]["text"]:
                raise ValueError(f"Transcript changed at {i} for {arm}")
            record[arm] = ms
            old[arm]["ms"] = ms
        trace.append(record)
        if i % 40 == 0:
            print(i, flush=True)
    path = OUT / "replay.jsonl"
    report = {
        "wall_seconds": time.time() - start,
        "monotonic_seconds": time.perf_counter() - tick,
        "original": sha(prior),
        "matching_outputs": len(trace) * len(controls),
    }
    jsonl(path, trace)
    report["raw"] = sha(path)
    for lang in ["pt", "en"]:
        rows = [r for r in expected if r["language"] == lang]
        report[lang] = {arm: summary(rows, arm) for arm in controls}
    write_json(OUT / "replay.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    run()
