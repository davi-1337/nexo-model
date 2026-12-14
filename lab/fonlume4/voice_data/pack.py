"""Build or verify the exact FonLume 4 voice pack from training splits only."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import time
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "sources.json").read_text())
RATE = 16000
SPLITS = ("train", "dev")
INDEX = HERE / "index.jsonl"
BLOCK = 1 << 20


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def dump(path, data):
    with path.open("w", encoding="utf-8") as f:
        for r in data:
            print(json.dumps(r, ensure_ascii=False, sort_keys=True), file=f)


def load(path):
    with path.open(encoding="utf-8") as f:
        for l in f:
            yield json.loads(l)


def get(raw, filename, fetch):
    info = FILES[filename]
    path = raw / filename
    if not re.search(r"/train[.-]", info["path"]):
        raise ValueError(f"Expected a training split in {filename}")

    def validate(x):
        if x.stat().st_size != info["size"] or checksum(x) != info["sha256"]:
            raise ValueError(f"Invalid source {filename}")

    if path.exists() or not fetch:
        validate(path)
        return
    url = f"https://huggingface.co/datasets/{info['repo']}/resolve/{info['revision']}/{info['path']}"
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as src, part.open("wb") as f:
                while chunk := src.read(BLOCK):
                    f.write(chunk)
            validate(part)
            os.replace(part, path)
            print("Verified", filename, flush=True)
            return
        except (OSError, ValueError):
            part.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def verify_inputs(raw, fetch):
    raw.mkdir(exist_ok=True, parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda name: get(raw, name, fetch), FILES))


def key(text):
    return "".join(
        re.findall(r"[^\W_]+", unicodedata.normalize("NFKD", text).casefold())
    )


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def labels(raw, filename):
    if filename.endswith(".tar.gz"):
        lang = filename[:2]
        tsv = raw / (filename[:5] + "-train.tsv")
        with tsv.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                sid, name, text, norm, _, n, _ = line.strip().split("\t")
                yield {
                    "asset": filename,
                    "row": i,
                    "source": "fleurs",
                    "language": lang,
                    "locale": filename[:5],
                    "uid": name,
                    "group": sid,
                    "normalized": clean(text),
                    "norm": clean(norm),
                    "duration": int(n) / RATE,
                }
        return
    import pyarrow.parquet as pq

    mls = filename.startswith("pt-")
    fields = (
        ["id", "speaker_id", "transcript", "chapter_id", "audio_duration"]
        if mls
        else ["audio_id", "speaker_id", "text", "meeting_id", "begin_time", "end_time"]
    )
    for i, r in enumerate(
        pq.ParquetFile(raw / filename).read(columns=fields).to_pylist()
    ):
        text = r["transcript"] if mls else r["text"]
        yield {
            "asset": filename,
            "row": i,
            "source": "mls" if mls else "ami",
            "language": "pt" if mls else "en",
            "locale": "pt_br" if mls else "en",
            "uid": str(r["id"] if mls else r["audio_id"]),
            "speaker": str(r["speaker_id"]),
            "group": str(r["chapter_id"] if mls else r["meeting_id"]),
            "duration": r["audio_duration"] if mls else r["end_time"] - r["begin_time"],
            "normalized": clean(text.lower()),
        }


def waveforms(raw, filename, selected):
    """Iterate selected source row numbers without loading entire shards."""
    if filename.endswith(".tar.gz"):
        want = {
            r["uid"]: r["row"] for r in labels(raw, filename) if r["row"] in selected
        }
        with tarfile.open(raw / filename, "r|gz", bufsize=BLOCK) as tar:
            for item in tar:
                name = Path(item.name).name
                if name in want and item.isfile():
                    yield want.pop(name), tar.extractfile(item).read()
        if want:
            raise ValueError(f"Missing clips in {filename}")
        return
    import pyarrow.parquet as pq

    f = pq.ParquetFile(raw / filename)
    start = 0
    for batch in f.iter_batches(
        columns=["audio.bytes"], batch_size=48, use_threads=False
    ):
        audio = batch.column(0).field("bytes")
        for j in range(len(audio)):
            if start + j in selected:
                yield start + j, audio[j].as_py()
        start += len(audio)


def convert(blob, label):
    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if x.ndim != 1 or rate not in (RATE, 48000):
        raise ValueError("Unsupported waveform")
    if rate != RATE:
        from scipy.signal import resample_poly

        x = resample_poly(x, 1, 3)
    sec = len(x) / RATE
    if not 2 <= sec <= 25 or abs(sec - label["duration"]) > 0.25:
        return None, "duration"
    if not 4 <= len(label["normalized"]) / sec <= 25:
        return None, "density"
    if not np.isfinite(x).all() or np.mean(x * x) < 1.0e-5:
        return None, "quiet"
    if np.count_nonzero(np.abs(x) >= 0.999) > 0.002 * len(x):
        return None, "clipping"
    power = np.mean(x[: len(x) // 640 * 640].reshape(-1, 640) ** 2, axis=1)
    if np.mean(power > max(1.0e-6, np.mean(power) * 0.01)) < 0.32:
        return None, "sparse"
    return np.rint(x * 32768).clip(-32768, 32767).astype("<i2").tobytes(), None


def ledger(r, pcm):
    meta = {k: r[k] for k in ("asset", "row", "language", "locale", "source", "split")}
    h = digest(pcm)
    return dict(
        meta,
        id="fv4-" + h[:20],
        sha256=h,
        samples=len(pcm) // 2,
        text_sha256=digest(r["normalized"].encode("utf-8")),
    )


def rebuild(raw, out):
    index = list(load(INDEX))
    lookup = defaultdict(dict)
    for item in index:
        if item["asset"] not in FILES or item["split"] not in SPLITS:
            raise ValueError("Unknown source or split")
        lookup[item["asset"]][item["row"]] = item
    with tempfile.TemporaryDirectory(dir=out) as work:
        cache = Path(work)

        def decode(filename):
            want = lookup[filename]
            rows = {r["row"]: r for r in labels(raw, filename) if r["row"] in want}
            for i, blob in waveforms(raw, filename, want):
                r = rows[i]
                r["split"] = want[i]["split"]
                pcm, err = convert(blob, r)
                if err or ledger(r, pcm) != want[i]:
                    raise ValueError(
                        f"Reconstruction failed for {filename} / {i}: {err}"
                    )
                (cache / want[i]["id"]).write_bytes(pcm)
                want[i]["normalized"] = r["normalized"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(decode, lookup))
        n = 0
        with (cache / "audio.pcm").open("wb") as audio:
            for split in SPLITS:
                public = []
                for r in index:
                    if r["split"] != split:
                        continue
                    audio.write((cache / r["id"]).read_bytes())
                    entry = {
                        k: r[k]
                        for k in (
                            "id",
                            "language",
                            "locale",
                            "source",
                            "split",
                            "samples",
                            "sha256",
                            "normalized",
                        )
                    }
                    public.append(dict(entry, offset=n))
                    n += entry["samples"]
                dump(cache / f"{split}.jsonl", public)
        paths = verify(cache)
        for filename in paths:
            os.replace(cache / filename, out / filename)


def verify(out, pcm_path=None):
    index = list(load(INDEX))
    n = 0
    seen_audio = set()
    seen_text = set()
    with (pcm_path or out / "audio.pcm").open("rb") as f:
        pos = 0
        for split in SPLITS:
            for r in load(out / f"{split}.jsonl"):
                item = index[pos]
                pos += 1
                k = key(r["normalized"])
                if (
                    split != r["split"]
                    or item["split"] != split
                    or r["offset"] != n
                    or not k
                    or not 2 * RATE <= r["samples"] <= 25 * RATE
                    or r["sha256"] in seen_audio
                    or k in seen_text
                ):
                    raise ValueError(f"Row {pos} violates pack constraints")
                if (
                    any(
                        item[field] != r[field]
                        for field in (
                            "id",
                            "language",
                            "locale",
                            "source",
                            "samples",
                            "sha256",
                        )
                    )
                    or digest(r["normalized"].encode("utf-8")) != item["text_sha256"]
                    or digest(f.read(2 * r["samples"])) != r["sha256"]
                ):
                    raise ValueError(f"Row {pos} does not match the lock")
                n += r["samples"]
                seen_audio.add(r["sha256"])
                seen_text.add(k)
        if pos != len(index) or f.read(1):
            raise ValueError("Incorrect pack length")
    print(
        f"Verified {pos} clips, {n / (RATE * 3600):.3f} hours, {2 * n} bytes",
        flush=True,
    )
    return ("audio.pcm", "train.jsonl", "dev.jsonl")


def flac(out, unpack):
    target = "audio.pcm" if unpack else "audio.flac"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / target
        _convert_flac(out, unpack, staged)
        if unpack:
            verify(out, staged)
        os.replace(staged, out / target)


def _convert_flac(out, unpack, staged):
    if unpack:
        with (
            sf.SoundFile(out / "audio.flac") as src,
            staged.open("wb") as stream,
        ):
            if (src.channels, src.samplerate, src.subtype) != (1, RATE, "PCM_16"):
                raise ValueError("Invalid audio.flac")
            for data in src.blocks(blocksize=BLOCK, dtype="int16"):
                stream.write(data.astype("<i2", copy=False).tobytes())
    else:
        with (
            sf.SoundFile(
                staged,
                mode="w",
                samplerate=RATE,
                channels=1,
                format="FLAC",
                subtype="PCM_16",
            ) as dst,
            (out / "audio.pcm").open("rb") as stream,
        ):
            while data := stream.read(BLOCK):
                dst.write(np.frombuffer(data, "<i2"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["build", "verify", "unpack", "compress"])
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="download missing training inputs anonymously",
    )
    args = p.parse_args()
    if args.mode == "build":
        verify_inputs(args.raw, args.fetch)
        args.out.mkdir(exist_ok=True, parents=True)
        rebuild(args.raw, args.out)
        return
    if args.mode == "unpack":
        flac(args.out, True)
        return
    verify(args.out)
    if args.mode == "compress":
        flac(args.out, False)


if __name__ == "__main__":
    main()
