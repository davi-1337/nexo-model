"""Optional, local-only verification of existing corpus identities. No row output."""

import argparse
import io
import json
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

PROJECT = Path(__file__).resolve().parents[3]
SOURCES = {
    "en": (
        "v2/transfer/edacc.parquet",
        "64354f3e802541733dbca0a6d7c1f0949bb3ccf2b58ae863e9cc87c3e4450b7b",
    ),
    "pt": (
        "external/test-00000-of-00017.parquet",
        "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804",
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, digest):
    with path.open("rb") as f:
        check(
            file_digest(f, "sha256").hexdigest() == digest, "Source checksum mismatch"
        )


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def conversation(local, lang, forbidden):
    name, expected = SOURCES[lang]
    path = local / name
    verify(path, expected)
    rows = iter(records(local / f"v4/mac/base/{lang}.jsonl"))
    unique = set()
    n = overlap = 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=12, columns=["audio.bytes"], use_threads=False
    ):
        for blob in batch.column(0).field("bytes"):
            x, rate = sf.read(io.BytesIO(blob.as_py()), dtype="float32")
            check(x.ndim == 1 and rate in (16000, 32000), "Invalid audio")
            if rate == 32000:
                x = resample_poly(x, 1, 2)
            row = next(rows)
            check(
                row["i"] == n and len(x) == row["samples"],
                "Mismatched waveform inventory",
            )
            pcm = np.rint(x * 32768).clip(-32768, 32767).astype("<i2")
            code = sha256(pcm.tobytes()).hexdigest()
            overlap += int(code in forbidden)
            unique.add(code)
            n += 1
    check(next(rows, None) is None, "Incomplete conversation coverage")
    return {
        "n": n,
        "train_dev_pcm_overlap": overlap,
        "repeated_pcm_rows": n - len(unique),
    }


def audit(local):
    path = PROJECT / "lab/fonlume4/voice_data"
    lock = load(path / "summary.json")["sha256"]
    verify(path / "index.jsonl", lock["ledger"])
    verify(path / "sources.json", lock["sources"])
    spec = load(path / "sources.json")
    rows = list(records(path / "index.jsonl"))
    check(len(rows) == 4224, "Unexpected index")
    forbidden = {r["sha256"] for r in rows}
    raw = local / "v4/voice_data/raw"
    groups = defaultdict(set)
    prompts = set()
    for name in sorted({r["asset"] for r in rows}):
        subset = [r for r in rows if r["asset"] == name]
        src = subset[0]["source"]
        if src == "fleurs":
            tsv = name[:5] + "-train.tsv"
            verify(raw / tsv, spec[tsv]["sha256"])
            values = [
                s.partition("\t")[0]
                for s in (raw / tsv).read_text(encoding="utf-8").splitlines()
            ]
            prompts.update(values[r["row"]] for r in subset)
            continue
        verify(raw / name, spec[name]["sha256"])
        values = (
            pq.ParquetFile(raw / name)
            .read(columns=["speaker_id"], use_threads=False)
            .column(0)
        )
        groups[src].update(str(values[r["row"]].as_py()) for r in subset)

    output = {"training_speaker_codes": {k: len(v) for k, v in groups.items()}}
    summary = load(local / "v4/replay/results/readings/summary.json")
    for lang in ("pt", "en"):
        # Archived source metadata is needed because the fresh count-only
        # logs remap readers to per-split ordinals. Ignore archived scores.
        old = local / f"v2/v3field/s7official/{lang}.json"
        meta = load(old)
        check(
            meta["source"] == summary["sources"][lang], "Mismatched locked test source"
        )
        verify(old.with_suffix(".jsonl"), meta["predictions_sha256"])
        data = list(records(old.with_suffix(".jsonl")))
        readers = {str(r["speaker"]) for r in data}
        current = summary["audit"][lang]
        check(
            len(data) == current["recordings"]
            and len(readers) == current["speakers"]
            and sum(r["samples"] for r in data) == current["samples"],
            "Different test inventory",
        )
        output["readings_" + lang] = {
            "n": len(data),
            "train_dev_pcm_overlap": sum(r["pcm_sha256"] in forbidden for r in data),
            "reader_codes": len(readers),
            "mls_shared_reader_codes": len(groups["mls"] & readers)
            if lang == "pt"
            else None,
        }
        locale = "pt_br" if lang == "pt" else "en_us"
        test = list(records(local / f"v4/replay/results/clean/{locale}-clean.jsonl"))
        output["fleurs_" + lang] = {
            "n": len(test),
            "train_dev_prompt_overlap": sum(str(r["sid"]) in prompts for r in test),
            "repeated_clean_pcm_rows": len(test) - len({r["pcm_sha256"] for r in test}),
        }
        output["conversation_" + lang] = conversation(local, lang, forbidden)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, default=PROJECT / ".local")
    print(json.dumps(audit(p.parse_args().local), indent=2, sort_keys=True))
