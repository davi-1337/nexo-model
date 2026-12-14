"""Download the locked inputs, or build interleaved S7 speech training data offline."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent import futures
from pathlib import Path

LOCK = Path(__file__).with_name("sources_s7.json")
SPEC = json.loads(LOCK.read_text(encoding="utf-8"))
RATE = 16_000
SEED = 315
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate(path, spec):
    if (
        not path.is_file()
        or path.stat().st_size != spec["size"]
        or sha(path) != spec["sha256"]
    ):
        raise ValueError(f"Missing or damaged input: {path.name}")


def download(raw, name):
    info = SPEC["files"][name]
    if "url" in info:
        url = info["url"]
    else:
        origin = SPEC["datasets"][info["language"]]
        url = f"https://huggingface.co/datasets/{origin['repo']}/resolve/{origin['revision']}/{info['path']}"
    dest = raw / name
    part = raw / (name + ".partial")
    if dest.exists():
        try:
            validate(dest, info)
            return
        except ValueError:
            pass
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={"Accept-Encoding": "identity", "User-Agent": "Fonlume-S7/1"},
            )
            digest = hashlib.sha256()
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                part.open("wb") as out,
            ):
                if response.status != 200:
                    raise OSError("Unexpected HTTP status")
                while data := response.read(2**20):
                    out.write(data)
                    digest.update(data)
                    if out.tell() > info["size"]:
                        raise ValueError("Oversize input")
            if (
                part.stat().st_size != info["size"]
                or digest.hexdigest() != info["sha256"]
            ):
                raise ValueError("File integrity check failed")
            part.replace(dest)
            print(f"Verified {name} ({info['size']} bytes)", flush=True)
            return
        except (OSError, ValueError) as exc:
            part.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(
                    f"Could not fetch {name}: {type(exc).__name__}"
                ) from None
            print(f"Retry {attempt + 1} for {name}", flush=True)
            time.sleep(2**attempt)


def fetch(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda name: download(raw, name), SPEC["files"]))
    print("All 20 training shards and the reader lookup passed SHA-256.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download and verify only")
    parser.add_argument("--root", type=Path, default=Path("/workspace/corpus"))
    parser.add_argument("--fleurs", type=Path, default=Path("/workspace/fleurs"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.root)
    else:
        prepare(args.root, args.fleurs, args.workers)


def normalize(text, language):
    text = unicodedata.normalize(
        "NFC", text.lower().replace("’", "'").replace("‘", "'")
    )
    pattern = r"[^\W_]+(?:'[^\W_]+)*" if language == "en" else r"[^\W_]+"
    return " ".join(re.findall(pattern, text))


def key(text):
    return text.replace("'", "").replace(" ", "")


def references(folder):
    blocked = set()
    for locale, info in SPEC["fleurs"].items():
        path = folder / (locale + ".tsv")
        if sha(path) != info["sha256"]:
            raise ValueError(f"Unexpected FLEURS test split: {locale}")
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != info["rows"]:
            raise ValueError("Incorrect FLEURS row count")
        for line in lines:
            _, _, _, ref, _, _, _ = line.split("\t")
            blocked.add(key(normalize(ref, locale[:2])))
    return blocked


def plan(raw, blocked, accents, excluded):
    """Reserve a seeded, speaker-limited candidate pool before decoding audio."""
    import pyarrow.parquet as pq

    tasks = []
    for language, cap in (("pt", 4096), ("en", 256)):
        rng = random.Random(SEED)
        speakers = defaultdict(list)
        files = {}
        text_column = "transcript" if language == "pt" else "text"
        for name, spec in SPEC["files"].items():
            if spec.get("language") != language:
                continue
            parquet = pq.ParquetFile(raw / name)
            fields = ["id", "speaker_id", "chapter_id", text_column]
            if language == "pt":
                fields.append("audio_duration")
            if not set(fields + ["audio"]).issubset(parquet.schema_arrow.names):
                raise ValueError(f"Wrong schema for {name}")
            table = parquet.read(columns=fields, use_threads=False)
            files[name] = [
                parquet.metadata.row_group(i).num_rows
                for i in range(parquet.num_row_groups)
            ]
            for index, row in enumerate(table.to_pylist()):
                speaker = str(row["speaker_id"])
                text = normalize(row[text_column], language)
                if key(text) in blocked:
                    excluded[language]["fleurs"] += 1
                    continue
                if len(text.split()) < 3 or not 5 <= len(text) <= 480:
                    excluded[language]["text"] += 1
                    continue
                if language == "pt" and not 2 <= row["audio_duration"] <= 22:
                    excluded[language]["duration"] += 1
                    continue
                speakers[speaker].append(
                    {
                        "id": str(row["id"]),
                        "language": language,
                        "split": "train",
                        "speaker": speaker,
                        "chapter": str(row["chapter_id"]),
                        "source": name,
                        "row": index,
                        "normalized": text,
                        "accent": accents.get(speaker, "unknown")
                        if language == "pt"
                        else "unlabeled",
                    }
                )
        selected = defaultdict(dict)
        for speaker in sorted(speakers):
            rows = speakers[speaker]
            rng.shuffle(rows)
            excluded[language]["candidate_cap"] += max(0, len(rows) - cap)
            for item in rows[:cap]:
                selected[item["source"]][item["row"]] = item
        for name, sizes in files.items():
            first = 0
            for start in range(0, len(sizes), 4):
                groups = list(range(start, min(start + 4, len(sizes))))
                last = first + sum(sizes[i] for i in groups)
                rows = [
                    selected[name][i] for i in range(first, last) if i in selected[name]
                ]
                if rows:
                    tasks.append((name, groups, first, rows))
                first = last
    return tasks


def convert(blob, text):
    import numpy as np
    import soundfile as sf

    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if x.ndim != 1 or rate not in (RATE, 48_000):
        raise ValueError("Expected mono Opus or FLAC at 16 or 48 kHz")
    if rate != RATE:
        from scipy.signal import resample_poly

        x = resample_poly(x, 1, 3)
    seconds = len(x) / RATE
    if not 2 <= seconds <= 22:
        return None, "duration"
    if not 3.5 <= len(text) / seconds <= 30:
        return None, "density"
    if not np.isfinite(x).all() or np.mean(x * x) < 1e-6:
        return None, "energy"
    if np.count_nonzero(np.abs(x) >= 0.999) > 0.005 * len(x):
        return None, "clipping"
    pcm = np.rint(x * 32768).clip(-32768, 32767).astype("<i2").tobytes()
    return pcm, None


def decode(job):
    import pyarrow.parquet as pq

    raw, scratch, task = job
    name, groups, first, rows = task
    shard = pq.ParquetFile(raw / name)
    audio = shard.read_row_groups(groups, columns=["audio.bytes"], use_threads=False)[
        "audio"
    ]
    part = f"{name}-{first}.pcm"
    accepted = []
    dropped = Counter()
    with (scratch / part).open("wb") as out:
        for item in rows:
            blob = audio[item["row"] - first].as_py()["bytes"]
            pcm, reason = convert(blob, item["normalized"])
            if reason:
                dropped[reason] += 1
                continue
            digest = hashlib.sha256(pcm).hexdigest()
            item.update(
                samples=len(pcm) // 2,
                sha256=digest,
                pcm_sha256=digest,
                part=part,
                start=out.tell(),
            )
            out.write(pcm)
            accepted.append(item)
    return rows[0]["language"], accepted, dropped


def balanced(rows, language):
    rng = random.Random(SEED)
    speakers = defaultdict(list)
    for row in rows:
        speakers[row["speaker"]].append(row)
    for group in speakers.values():
        rng.shuffle(group)
    ordered = []
    # Exhaust Brazilian-labeled speakers before a fallback to other Portuguese readers.
    for priority in [True, False]:
        current = sorted(
            k
            for k, v in speakers.items()
            if v and ((language == "en" or v[0]["accent"] == "pt_br") == priority)
        )
        while current:
            rng.shuffle(current)
            ordered.extend(speakers[k].pop() for k in current)
            current = [k for k in current if speakers[k]]
    return ordered


def choose(rows, excluded):
    seen_audio, seen_text, seen_ids = set(), set(), set()
    final = {}
    for lang in ("pt", "en"):
        kept = []
        for item in balanced(rows[lang], lang):
            text = key(item["normalized"])
            if (
                item["sha256"] in seen_audio
                or text in seen_text
                or item["id"] in seen_ids
            ):
                excluded[lang]["duplicate"] += 1
                continue
            seen_audio.add(item["sha256"])
            seen_text.add(text)
            seen_ids.add(item["id"])
            kept.append(item)
        final[lang] = kept
    for n in (16384, 12288):
        if min(map(len, final.values())) < n:
            continue
        pairs = [r for pair in zip(final["pt"][:n], final["en"][:n]) for r in pair]
        if sum(r["samples"] for r in pairs) > 100 * 3600 * RATE:
            for lang, items in final.items():
                excluded[lang]["reserve"] = len(items) - n
            return pairs
    raise ValueError(
        f"Insufficient usable hours: {[(k, len(v)) for k, v in final.items()]}"
    )


def aggregate(rows):
    speakers = Counter(r["speaker"] for r in rows)
    frames = sum(r["samples"] for r in rows)
    return {
        "clips": len(rows),
        "samples": frames,
        "hours": frames / RATE / 3600,
        "speakers": len(speakers),
        "largest_speaker_clips": max(speakers.values()),
        "accent_counts": dict(Counter(r["accent"] for r in rows)),
    }


def pack(root, scratch, rows, excluded):
    from contextlib import ExitStack

    files = {}
    digest = hashlib.sha256()
    partial = {}
    with ExitStack() as stack:
        for name in ("audio.pcm", "train.jsonl", "index.jsonl"):
            partial[name] = scratch / name
        pcm, train, public = [
            stack.enter_context(p.open("wb")) for p in partial.values()
        ]
        for row in rows:
            part = row.pop("part")
            if part not in files:
                files[part] = stack.enter_context((scratch / part).open("rb"))
            source = files[part]
            source.seek(row.pop("start"))
            data = source.read(row["samples"] * 2)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Temporary PCM checksum mismatch")
            row["offset"] = pcm.tell() // 2
            pcm.write(data)
            digest.update(data)
            train.write(
                (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode()
            )
            public.write(
                (
                    json.dumps(
                        {k: v for k, v in row.items() if k != "normalized"},
                        sort_keys=True,
                    )
                    + "\n"
                ).encode()
            )
    stats = {
        "schema": 1,
        "seed": SEED,
        "sample_rate": RATE,
        "clips": len(rows),
        "hours": sum(r["samples"] for r in rows) / RATE / 3600,
        "languages": {
            lang: aggregate([r for r in rows if r["language"] == lang])
            for lang in ("pt", "en")
        },
        "excluded": excluded,
        "audio_sha256": digest.hexdigest(),
        "train_sha256": sha(partial["train.jsonl"]),
        "index_sha256": sha(partial["index.jsonl"]),
        "sources_sha256": sha(LOCK),
        "builder_sha256": sha(Path(__file__)),
    }
    for name, path in partial.items():
        path.replace(root / name)
    report = scratch / "summary.json"
    report.write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report.replace(root / "summary.json")
    return stats


def prepare(root, fleurs, workers):
    import multiprocessing
    import tempfile

    start = time.monotonic()
    if not 1 <= workers <= 64:
        raise ValueError("Expected 1 to 64 workers")
    raw = root / "raw"
    blocked = references(fleurs)
    names = list(SPEC["files"])
    with futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda n: validate(raw / n, SPEC["files"][n]), names))
    with (raw / "accents.csv").open(encoding="utf-8") as file:
        accents = {r["speaker"]: r["accent"] for r in csv.DictReader(file)}
    excluded = {"pt": Counter(), "en": Counter()}
    tasks = plan(raw, blocked, accents, excluded)
    print(
        f"Validated inputs. Decoding {len(tasks)} jobs with {workers} workers.",
        flush=True,
    )
    candidates = {"pt": [], "en": []}
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as folder:
        scratch = Path(folder)
        with futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for i, (lang, good, bad) in enumerate(
                pool.map(decode, ((raw, scratch, t) for t in tasks)), 1
            ):
                candidates[lang].extend(good)
                excluded[lang].update(bad)
                if i % 15 == 0 or i == len(tasks):
                    print(
                        f"Decoded {i}/{len(tasks)} in {time.monotonic() - start:.1f}s.",
                        flush=True,
                    )
        ordered = choose(candidates, excluded)
        print(f"Writing {len(ordered)} clips…", flush=True)
        stats = pack(root, scratch, ordered, excluded)
    print(json.dumps(stats, indent=2, sort_keys=True), flush=True)
    print(f"Completed in {time.monotonic() - start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
