"""Prepare a separate, evaluation-only EdAcc conversational slice on CPU."""

import argparse
import hashlib
import io
import shutil
from collections import Counter
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from corpus import Duplicates, fingerprint, jsonl, load_rows, norm, quality, write_json
from fetch import DATA, sha

ROOT = DATA.parent / "transfer"
REV = "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66"
FILE = "validation-00005-of-00006-976f2f011d30d486.parquet"
URL = f"https://huggingface.co/datasets/edinburghcstr/edacc/resolve/{REV}/data/{FILE}"
DIGEST = "64354f3e802541733dbca0a6d7c1f0949bb3ccf2b58ae863e9cc87c3e4450b7b"
ATTRIBUTION = (
    "Sanabria et al. (2023), Edinburgh International Accents of English Corpus"
)
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
SOURCE = ROOT / "edacc.parquet"
GROUP = "EDACC-C55"
SPEAKERS = {"EDACC-C55-B": "Brazilian", "EDACC-C55-A": "Latin"}


def materialize(fetch):
    ROOT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        if not fetch:
            raise FileNotFoundError(
                "Run transfer.py --fetch to obtain the public validation shard"
            )
        tmp = ROOT / "edacc.parquet.part"
        with urlopen(URL, timeout=120) as stream, tmp.open("wb") as out:
            shutil.copyfileobj(stream, out, 1 << 20)
        if sha(tmp) != DIGEST:
            raise ValueError("Unexpected EdAcc source digest")
        tmp.replace(SOURCE)
    if sha(SOURCE) != DIGEST:
        raise ValueError("Changed EdAcc validation shard")
    return pq.ParquetFile(SOURCE)


def prepare(fetch):
    source = materialize(fetch)
    seen = Duplicates()
    corpus = load_rows()
    for r in corpus:
        seen.inspect(r["pcm_sha256"], int(r["energy128"], 16), r["normalized"])
    columns = ["speaker", "accent", "text", "audio"]
    counts = {speaker: Counter() for speaker in SPEAKERS}
    rows = []
    index = -1
    for batch in source.iter_batches(batch_size=16, columns=columns):
        for r in batch.to_pylist():
            index += 1
            speaker = r["speaker"]
            if speaker not in SPEAKERS:
                continue
            if SPEAKERS[speaker] != r["accent"]:
                raise ValueError("Accent label changed")
            stats = counts[speaker]
            stats["input"] += 1
            x, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float64")
            if x.ndim != 1 or rate != 32000 or not np.isfinite(x).all():
                raise ValueError("Unexpected EdAcc waveform")
            pcm = (
                np.rint(resample_poly(x, 1, 2) * 32768)
                .clip(-32768, 32767)
                .astype("<i2")
            )
            reference = norm(r["text"])
            reason = quality(pcm, reference)
            if reason:
                stats[reason] += 1
                continue
            digest = hashlib.sha256(pcm.tobytes()).hexdigest()
            reason = seen.inspect(digest, fingerprint(pcm), reference)
            if reason:
                stats[reason] += 1
                continue
            if stats["kept"] >= 16:
                stats["over_cap"] += 1
                continue
            stats["kept"] += 1
            stats["samples"] += len(pcm)
            key = f"edacc-05-{index:04d}"
            out = ROOT / f"{key}.wav"
            sf.write(out, pcm, 16000, subtype="PCM_16")
            replay, hz = sf.read(out, dtype="int16")
            if hz != 16000 or not np.array_equal(replay, pcm):
                raise ValueError("Re-encoded PCM mismatch")
            rows.append(
                {
                    "id": key,
                    "speaker": speaker,
                    "session": GROUP,
                    "language": "en",
                    "source_row": index,
                    "accent": r["accent"],
                    "text": r["text"],
                    "normalized": reference,
                    "split": "transfer_dev",
                    "training": False,
                    "samples": len(pcm),
                    "pcm_sha256": digest,
                    "wav": out.name,
                    "license": "CC-BY-SA-4.0",
                    "source": URL,
                }
            )
    if (
        len(rows) != 32
        or counts["EDACC-C55-B"]["input"] != 96
        or counts["EDACC-C55-A"]["input"] != 98
    ):
        raise ValueError("Unexpected selected conversation")
    jsonl(ROOT / "manifest.jsonl", rows)
    report = {
        "attribution": ATTRIBUTION,
        "source": URL,
        "source_sha256": DIGEST,
        "source_rows": index + 1,
        "license": LICENSE,
        "speaker_counts": counts,
        "changes": "C55 selection, 32 to 16 kHz resampling, reduced metadata, normalized reference alongside original",
        "seconds": sum(r["samples"] for r in rows) / 16000,
        "manifest_sha256": sha(ROOT / "manifest.jsonl"),
        "comparisons": len(corpus),
        "compared_manifest": sha(DATA / "manifest.jsonl"),
    }
    write_json(ROOT / "audit.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    prepare(parser.parse_args().fetch)
