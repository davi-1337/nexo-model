"""Replay public conversational shards locally. Write counts, not speech or transcripts."""

import argparse
import hashlib
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly

from voice_runtime import load_voice, transcribe

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / ".local"
SOURCES = {
    "pt": (
        "nilc-nlp/TARSILA-ASR/resolve/2785788cf674adc35caf83c297942dab3592a1b8/data/test-00000-of-00017.parquet",
        "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804",
        TEMP / "external/test-00000-of-00017.parquet",
        3654,
    ),
    "en": (
        "edinburghcstr/edacc/resolve/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66/data/validation-00005-of-00006-976f2f011d30d486.parquet",
        "64354f3e802541733dbca0a6d7c1f0949bb3ccf2b58ae863e9cc87c3e4450b7b",
        TEMP / "v2/transfer/edacc.parquet",
        1641,
    ),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_or_verify(lang, download):
    import urllib.request

    url, digest, path, _ = SOURCES[lang]
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve("https://huggingface.co/datasets/" + url, tmp)
        if sha(tmp) != digest:
            raise ValueError("Wrong shard file")
        tmp.replace(path)
    if sha(path) != digest:
        raise ValueError("Wrong shard file")


def samples(lang):
    _, _, path, n = SOURCES[lang]
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != n:
        raise ValueError("Unexpected shard length")
    index = 0
    for batch in source.iter_batches(batch_size=50):
        for r in batch.to_pylist():
            x, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if rate not in (16000, 32000) or not x.size or x.ndim != 1:
                raise ValueError(f"Unexpected audio in {lang} {index}")
            if rate == 32000:
                x = resample_poly(x, 1, 2)
            ref = r["text"]
            if lang == "pt":
                assert r["origin"] == "nurcsp"
                # Adjacent clips form artificial blocks for sensitivity analysis.
                # Speaker identities are absent from the released Parquet shard.
                block, known = index // 50, index < 100
            else:
                block = int(r["speaker"].split("-")[1][1:])
                known = block == 55
                ref = re.sub(r"<[A-Z-]+>", " ", ref)
            yield index, block, known, np.ascontiguousarray(x), ref
            index += 1
    assert index == n


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def counts(reference, response):
    a, b = normalize(reference), normalize(response)
    ops = Levenshtein.editops(a.split(), b.split())
    return {
        "words": len(a.split()),
        "edits": len(ops),
        "insertions": sum(op.tag == "insert" for op in ops),
        "deletions": sum(op.tag == "delete" for op in ops),
        "chars": len(a),
        "char_edits": Levenshtein.distance(a, b),
        "empty": int(not b),
        "exact": int(a == b),
    }


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--base", type=Path, default=TEMP / "v2/large/base")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--language", nargs="+", choices=("pt", "en"), default=["pt", "en"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lang in args.language:
        fetch_or_verify(lang, args.fetch)
    for name, digest in json.loads((ROOT / "lab/large/assets.json").read_text())[
        "files"
    ].items():
        if name != "README.md" and sha(args.base / name) != digest:
            raise ValueError("Base model hash mismatch")
    settings = {
        "adapter": sha(args.adapter) if args.adapter else None,
        "strength": args.strength,
        "script": sha(Path(__file__)),
        "runtime": sha(Path(__file__).with_name("voice_runtime.py")),
        "limit": args.limit,
    }
    lock = args.out / "settings.json"
    if lock.exists() and json.loads(lock.read_text()) != settings:
        raise ValueError("Cannot resume a changed run")
    lock.write_text(json.dumps(settings, indent=2) + "\n")
    start = time.perf_counter()
    model = load_voice(args.base, args.adapter, args.strength)
    print("loaded seconds", round(time.perf_counter() - start, 2), flush=True)
    for lang in args.language:
        result = args.out / (lang + ".jsonl")
        done = 0
        if result.exists():
            for line in result.read_text().splitlines():
                if json.loads(line)["i"] != done:
                    raise ValueError("Incomplete prefix")
                done += 1
        with result.open("a") as fd:
            for i, block, old, x, ref in samples(lang):
                if i < done:
                    continue
                if args.limit and i >= args.limit:
                    break
                begin = time.perf_counter()
                hyp = transcribe(model, x, lang)
                ms = (time.perf_counter() - begin) * 1000
                c = counts(ref, hyp)
                item = {
                    "i": i,
                    "block": block,
                    "old": old,
                    "samples": len(x),
                    "ms": ms,
                    **c,
                }
                print(json.dumps(item, allow_nan=False), file=fd, flush=True)
                if (i + 1) % 100 == 0:
                    print(
                        lang,
                        i + 1,
                        "elapsed",
                        round(time.perf_counter() - start, 1),
                        "peak",
                        mx.get_peak_memory(),
                        flush=True,
                    )
                    mx.clear_cache()
    print(
        "finished",
        round(time.perf_counter() - start, 2),
        mx.get_peak_memory(),
        flush=True,
    )


if __name__ == "__main__":
    main()
