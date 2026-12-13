"""Frozen speech transfer to the NURC-SP slice. No audio or hypotheses exported."""

import hashlib
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from study import OUT, check, chosen, metrics, network, predict, write_json

SHARD = Path(".local/external/test-00000-of-00017.parquet")


def energy_gate(x):
    # Reject digital silence only. Quiet speech still goes to review.
    return np.max(np.abs(x), initial=0.0) <= 1 / 32768


def transcribe(m, x, lang):
    return "" if energy_gate(x) else predict(m, x, lang)


def run():
    with SHARD.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804"
        ):
            raise ValueError("Changed Tarsila shard")
    check()
    rows = pq.ParquetFile(SHARD).read_row_group(0).to_pylist()
    if len(rows) != 100 or any(r["origin"] != "nurcsp" for r in rows):
        raise ValueError("Unexpected slice")
    models = {"base": network(False), "adapted": network(checkpoint=chosen())}
    results = []
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sample.wav"
        for i, row in enumerate(rows):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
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
                    str(path),
                ],
                input=row["audio"]["bytes"],
                check=True,
            )
            x, hz = sf.read(path, dtype="float32")
            assert hz == 16000
            for name, m in list(models.items())[:: 1 if i % 2 == 0 else -1]:
                for lang in ["pt", "auto"] if name == "base" else ["pt"]:
                    start = time.monotonic()
                    out = transcribe(m, x, lang)
                    elapsed = time.monotonic() - start
                    results.append(
                        dict(
                            id=i,
                            name=name,
                            language=lang,
                            ms=elapsed * 1000,
                            **metrics(row["text"], out),
                        )
                    )
            if i % 20 == 0:
                print(i, flush=True)
    report = {}
    for name, lang in [("base", "pt"), ("base", "auto"), ("adapted", "pt")]:
        subset = [r for r in results if r["name"] == name and r["language"] == lang]
        total = {
            k: sum(r[k] for r in subset)
            for k in ("word_edits", "words", "chars", "char_edits", "empty")
        }
        report[name + "-" + lang] = dict(
            **total,
            wer=total["word_edits"] / total["words"],
            cer=total["char_edits"] / total["chars"],
            ms=np.percentile([r["ms"] for r in subset], [50, 95, 99]).tolist(),
        )
    report["silence"] = {
        str(n): transcribe(models["base"], np.zeros(n, np.float32), "auto")
        for n in (1600, 16000, 80000)
    }
    write_json(OUT / "transfer-rows.json", results)
    write_json(OUT / "transfer.json", report)
    print(report)


if __name__ == "__main__":
    run()
