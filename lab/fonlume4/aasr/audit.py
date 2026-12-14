"""Private train/development overlap checks. Retain counts and split hashes only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import run

import corpus

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
from overlap import Index

LOCAL = corpus.ROOT / ".local"
EDITOR = [
    "v2/v3cluster/context/train.jsonl",
    "v2/v3cluster/context/dev.jsonl",
    "v4/text_data/train.jsonl",
    "v4/text_data/dev.jsonl",
    "v4/extension/train-extra.jsonl",
    "v4/extension/train.jsonl",
    "v4/extension/dev.jsonl",
]
ASR = [
    "v2/v3gpu/s6output/train.jsonl",
    "v2/v3cluster/s7output/train.jsonl",
    "v2/v3field/s8output/train.jsonl",
    "v4/voice_data/pack/train.jsonl",
    "v4/voice_data/pack/dev.jsonl",
]


def fingerprint(pcm):
    """Match the 128 temporal energy bins in ../voice_data/curate.py."""
    x = np.frombuffer(pcm, dtype="<i2")
    bins = x[: len(x) // 128 * 128].astype(np.float32).reshape(128, -1)
    power = np.mean(bins**2, axis=1)
    return int.from_bytes(np.packbits(power > np.median(power)).tobytes(), "big")


def audio_signatures(rows):
    pairs = []
    long = 0
    for row in rows:
        x = run.signal(row)
        long += int(x.size > 35 * 16000)
        pcm = np.rint(x * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        pairs.append((hashlib.sha256(pcm).hexdigest(), fingerprint(pcm)))
    return pairs, long


def envelopes(pcm, records, pairs):
    matches = set()
    with pcm.open("rb") as f:
        for row in records:
            f.seek(2 * row["offset"])
            raw = f.read(2 * row["samples"])
            if (
                len(raw) != 2 * row["samples"]
                or hashlib.sha256(raw).hexdigest() != row["sha256"]
            ):
                raise ValueError("Training PCM mismatch")
            signature = fingerprint(raw)
            for i, (_, other) in enumerate(pairs):
                if (signature ^ other).bit_count() <= 7:
                    matches.add(i)
    return len(matches)


def split(path, refs, pairs):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {"sha256": corpus.sha(path), "rows": len(data)}
    if pairs is None:
        index = Index(data)
    else:
        texts = [row.get("normalized", row.get("raw")) for row in data]
        if not all(isinstance(text, str) and text for text in texts):
            raise ValueError("Missing training transcript")
        index = Index({"input": s, "target": s} for s in texts)
        hashes = {row.get("pcm_sha256", row.get("sha256")) for row in data}
        if None not in hashes:
            result["exact_pcm16"] = sum(digest in hashes for digest, _ in pairs)
        if path.parent.name == "pack":
            result["envelope_hamming_at_most_7"] = envelopes(
                path.parent / "audio.pcm", data, pairs
            )
    result.update(index.compare(refs))
    return result


def audit():
    rows = corpus.cases()
    refs = {r.id: {"input": r.oral, "reference": r.clean} for r in rows}
    pairs, long = audio_signatures(rows)
    checks = {}
    for name in EDITOR + ASR:
        path = LOCAL / name
        checks[name] = split(path, refs, pairs if name in ASR else None)
        print(f"{name}: {checks[name]['rows']} rows audited", flush=True)
    out = {"revision": corpus.REV, "test_rows": len(rows), "over_35s": long, "splits": checks}
    corpus.atomic(corpus.PRIVATE / "overlap.json", out)


if __name__ == "__main__":
    audit()
