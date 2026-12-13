"""Build a local transcription corpus from verified public readings."""
import csv
import hashlib
import io
import json
import random
import re
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from rapidfuzz.fuzz import ratio

from fetch import ASSETS, DATA, HERE, check, sha

SEED = 137
RAW = DATA / "raw"
PT_DEV = {"11995", "12707", "12710", "13069"}


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
    tmp.replace(path)


def portuguese():
    with (RAW / "accents.csv").open() as f:
        brazil = {r["speaker"] for r in csv.DictReader(f) if r["accent"] == "pt_br"}
    refs = {}
    for subset in ["train", "dev"]:
        lines = (RAW / f"pt-{subset}.txt").read_text().splitlines()
        refs[subset] = dict(line.split("\t", 1) for line in lines)
    for asset, info in ASSETS.items():
        if not asset.endswith(".tar.gz"):
            continue
        source = "train" if "/train/audio/" in info["url"] else "dev"
        reader, book, _ = Path(asset).name.split("_")
        if reader not in brazil:
            raise ValueError("Missing pt_br majority label")
        split = "train" if source == "train" else ("dev" if reader in PT_DEV else "holdout")
        with tarfile.open(DATA / asset, "r|gz") as tar:
            for entry in tar:
                if not entry.isfile() or not entry.name.endswith(".flac"):
                    continue
                key = Path(entry.name).stem
                if not re.fullmatch(rf"{reader}_{book}_\d+", key):
                    raise ValueError("Unexpected speaker or book")
                yield "pt", source, split, reader, book, key, refs[source][key], asset, tar.extractfile(entry).read()


def english():
    for source in ["train", "dev"]:
        asset = f"raw/en-{source}-0.parquet"
        pqf = pq.ParquetFile(DATA / asset)
        speakers = sorted(set(pqf.read(columns=["speaker_id"]).column(0).to_pylist()))
        dev = set(speakers[::2])
        for batch in pqf.iter_batches(batch_size=32):
            for r in batch.to_pylist():
                reader = r["speaker_id"]
                chapter = str(r["chapter_id"])
                if not re.fullmatch(rf"{reader}-{chapter}-\d+", r["id"]):
                    raise ValueError("Unexpected speaker or chapter")
                split = "train" if source == "train" else ("dev" if reader in dev else "holdout")
                yield "en", source, split, str(reader), chapter, r["id"], r["text"], asset, r["audio"]["bytes"]


def quality(pcm, text):
    if pcm.ndim != 1 or not 2 * 16000 <= len(pcm) <= 21 * 16000:
        return "duration_or_channels"
    signal = pcm.astype(np.float32) / 32768
    if np.mean(signal ** 2) < 1e-6:
        return "low_energy"
    if np.mean(np.abs(signal) >= 0.999) > .005:
        return "clipping"
    if len(text.split()) < 3 or not 4 <= len(text) / (len(pcm) / 16000) <= 28:
        return "transcription_rate"
    return None


def fingerprint(pcm):
    # 128 median-thresholded energy bins, independent of a constant gain.
    frames = pcm[:len(pcm) // 128 * 128].astype(np.float32).reshape(128, -1)
    energy = np.mean(frames ** 2, axis=1)
    return int.from_bytes(np.packbits(energy > np.median(energy)).tobytes(), "big")


class Duplicates:
    def __init__(self):
        self.exact = set()
        self.envelopes = defaultdict(list)
        self.trigrams = defaultdict(list)

    def inspect(self, digest, fp, text):
        if digest in self.exact:
            return "pcm_repeat"
        bands = [(i, (fp >> i) & 65535) for i in range(0, 128, 16)]
        if any((fp ^ other).bit_count() <= 7 for band in bands for other in self.envelopes[band]):
            return "similar_envelope"
        words = text.split()
        keys = {tuple(words[i:i+3]) for i in range(len(words) - 2)}
        for other in {s for key in keys for s in self.trigrams[key]}:
            if ratio(text, other) >= 92:
                return "similar_text"
        self.exact.add(digest)
        for band in bands:
            self.envelopes[band].append(fp)
        for key in keys:
            self.trigrams[key].append(text)
        return None


def audit(rows):
    seen = {}
    ids = set()
    for r in rows:
        if r["id"] in ids:
            raise ValueError("Repeated ID")
        ids.add(r["id"])
        if (r["split"] == "train") != (r["upstream_split"] == "train"):
            raise ValueError("Training source mismatch")
        for field in ["speaker", "book_or_chapter", "pcm_sha256", "normalized"]:
            if seen.setdefault((field, r[field]), r["split"]) != r["split"]:
                raise ValueError(f"Overlapping {field}")


def sample(rows, split, lang, cap):
    rng = random.Random(SEED)
    by_speaker = defaultdict(list)
    for row in rows:
        if row["split"] == split and row["language"] == lang:
            by_speaker[row["speaker"]].append(row)
    readers = sorted(by_speaker)
    for reader in readers:
        rng.shuffle(by_speaker[reader])
    rng.shuffle(readers)
    result = []
    while readers and len(result) < cap:
        for reader in readers:
            result.append(by_speaker[reader].pop())
        readers = [r for r in readers if by_speaker[r]]
    return result[:cap]


def load_rows():
    path = DATA / "manifest.jsonl"
    report = json.loads((DATA / "corpus.json").read_text())
    if report["manifest_sha256"] != sha(path) or report["assets_sha256"] != sha(HERE / "assets.json"):
        raise ValueError("Changed manifest or source lock")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    audit(rows)
    return rows


def sound(row):
    pcm, hz = sf.read(DATA / row["wav"], dtype="int16")
    if hz != 16000 or pcm.ndim != 1 or hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest() != row["pcm_sha256"]:
        raise ValueError("Audio mismatch")
    return pcm.astype(np.float32) / 32768


def build():
    for name in ASSETS:
        if name.startswith("raw/"):
            check(name)
    (DATA / "wav").mkdir(exist_ok=True)
    seen = Duplicates()
    rows, rejected = [], []
    counts = defaultdict(Counter)
    for src in (portuguese, english):
        for lang, source, split, speaker, book, key, text, asset, raw in src():
            group = f"{lang}.{split}"
            counts[group]["input"] += 1
            pcm, hz = sf.read(io.BytesIO(raw), dtype="int16")
            if hz != 16000:
                raise ValueError("Unexpected sample rate")
            normalized = norm(text)
            reason = quality(pcm, normalized)
            digest = hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
            if reason is None:
                fp = fingerprint(pcm)
                reason = seen.inspect(digest, fp, normalized)
            if reason:
                counts[group][reason] += 1
                rejected.append(dict(id=key, group=group, reason=reason))
                continue
            name = f"wav/{key}.wav"
            sf.write(DATA / name, pcm, 16000, subtype="PCM_16")
            rows.append(dict(schema=1, id=key, language=lang, locale="pt-BR" if lang=="pt" else "en",
                             locale_basis="BRSpeech classifier" if lang=="pt" else "source",
                             speaker=f"{lang}-{speaker}", book_or_chapter=f"{lang}-{book}", split=split,
                             upstream_split=source, text=text, normalized=normalized, source=asset,
                             license="CC-BY-4.0", wav=name, samples=len(pcm),
                             pcm_sha256=digest, energy128=f"{fp:032x}"))
            counts[group]["retained"] += 1
            counts[group]["samples"] += len(pcm)
    audit(rows)
    rows.sort(key=lambda r:r["id"])
    for group in counts:
        selected = [r for r in rows if f"{r['language']}.{r['split']}" == group]
        counts[group]["readers"] = len({r["speaker"] for r in selected})
        counts[group]["hours"] = round(counts[group]["samples"] / 57600000, 5)
    jsonl(DATA / "manifest.jsonl", rows)
    jsonl(DATA / "excluded.jsonl", rejected)
    report = dict(groups=counts, manifest_sha256=sha(DATA / "manifest.jsonl"), assets_sha256=sha(HERE / "assets.json"))
    write_json(DATA / "corpus.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
