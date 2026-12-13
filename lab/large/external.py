"""Fixed external speech slices for S3. Store counts, never text or recordings."""

import hashlib
import json
import subprocess
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from large import (
    ADAPTER,
    OUT,
    chosen,
    jsonl,
    metrics,
    nano,
    network,
    sha,
    silent,
    sound,
    switch,
    timer,
    transcribe,
    verify,
    write_json,
)

NURC = OUT.parents[1] / "external/test-00000-of-00017.parquet"
NURC_SHA = "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804"
EDACC = OUT.parent / "transfer/manifest.jsonl"
EDACC_SHA = "4b1c27e076df0ff7e7fc7af83ddb8cc5fddba5bc631dca680bd780a5a8293cac"


def nurc():
    if sha(NURC) != NURC_SHA:
        raise ValueError("Different source shard")
    rows = pq.ParquetFile(NURC).read_row_group(0).to_pylist()
    if len(rows) != 100 or any(r["origin"] != "nurcsp" for r in rows):
        raise ValueError("Invalid NURC-SP selection")
    for row in rows:
        raw = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-map_metadata",
                "-1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=row["audio"]["bytes"],
            capture_output=True,
            check=True,
        ).stdout
        yield (
            "nurc",
            "pt",
            np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768,
            row["text"],
        )


def edacc():
    if sha(EDACC) != EDACC_SHA:
        raise ValueError("Different EdAcc slice")
    for line in EDACC.read_text().splitlines():
        row = json.loads(line)
        pcm, hz = sf.read(EDACC.parent / row["wav"], dtype="int16")
        if (
            hz != 16000
            or hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
            != row["pcm_sha256"]
        ):
            raise ValueError("Changed EdAcc PCM")
        if row["training"] or row["session"] != "EDACC-C55":
            raise ValueError("Unexpected session")
        label = {"Brazilian": "brazilian", "Latin": "partner"}[row["accent"]]
        yield label, "en", pcm.astype(np.float32) / 32768, row["normalized"]


def reduce_rows(rows):
    counts = Counter()
    for r in rows:
        for k in [
            "words",
            "word_edits",
            "chars",
            "char_edits",
            "insertions",
            "deletions",
            "substitutions",
            "empty",
            "blocked",
            "samples",
        ]:
            counts[k] += r[k]
    times = [r["ms"] for r in rows]
    return {
        **counts,
        "n": len(rows),
        "wer": counts["word_edits"] / counts["words"],
        "cer": counts["char_edits"] / counts["chars"],
        "ms_p50_p95_p99": np.percentile(times, [50, 95, 99]).tolist(),
        "rtf": sum(times) * 16 / counts["samples"],
    }


def run():
    verify()
    strengths = {"base": 0, "adapted": chosen()}
    model = network(ADAPTER)
    warm = sound(nano.training_rows()[0])
    for strength in strengths.values():
        switch(model, strength)
        transcribe(model, warm, "pt")
    for name, source in (("edacc", edacc), ("nurc", nurc)):
        scores = defaultdict(list)
        for i, (group, lang, wave, reference) in enumerate(source()):
            if wave.ndim != 1 or not np.isfinite(wave).all() or wave.size == 0:
                raise ValueError("Unusable waveform")
            for arm in list(strengths)[:: 1 if i % 2 == 0 else -1]:
                switch(model, strengths[arm])
                hypothesis, ms = timer(transcribe, model, wave, lang)
                scores[group].append(
                    {
                        "index": i,
                        "arm": arm,
                        "ms": ms,
                        "samples": len(wave),
                        "blocked": int(silent(wave)),
                        **metrics(reference, hypothesis),
                    }
                )
            if i % 20 == 0:
                print(name, i, flush=True)
        report = {}
        for group, rows in scores.items():
            report[group] = {
                arm: reduce_rows([r for r in rows if r["arm"] == arm])
                for arm in strengths
            }
            jsonl(OUT / f"{group}-counts.jsonl", rows)
        write_json(OUT / f"{name}.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    run()
