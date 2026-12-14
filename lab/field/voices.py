"""Lock public speech IDs locally before GPU rental and reconstruct only those rows."""

import argparse
import hashlib
import io
import json
import re
import shutil
import tarfile
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SRC = json.loads((HERE / "voice_sources.json").read_text())
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
AUDIO = {
    "pt_br": "49c6a02a57576f99bd0e6e51aacebfdea9a0bd2cee146e5d20cdceac56e9be9e",
    "en_us": "5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5",
}
BLOCK = re.compile(
    r"@|https?://|www\.|\d{4,}|\b(?:my name|meu nome|password|senha|postcode|passport|social security|chamo-me|phone number|morada|address|código postal)\b",
    re.IGNORECASE,
)


def sha(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def key(x):
    return "".join(re.findall(r"\w+", unicodedata.normalize("NFC", x.casefold())))


def priority(x):
    return hashlib.sha256(("field-808/" + x).encode()).digest()


def wave(blob):
    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if rate == 8000:
        x = resample_poly(x, 2, 1)
    elif rate != 16000:
        raise ValueError("Unexpected sample rate")
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or (x * x).mean() < 1e-6
        or (abs(x) >= 0.999).mean() > 0.01
    ):
        raise ValueError("Unusable waveform")
    return np.clip(np.rint(x * 32512), -32512, 32767).astype("<i2").tobytes()


def fetch(root, include_audio):
    root.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            root / n,
            f"https://huggingface.co/datasets/{v['repo']}/resolve/{v['rev']}/{v['path']}",
            v["sha256"],
        )
        for n, v in SRC.items()
    ]
    if include_audio:
        for lang, digest in AUDIO.items():
            jobs.append(
                (
                    root / (lang + ".tar.gz"),
                    f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/{lang}/audio/train.tar.gz",
                    digest,
                )
            )

    def get(job):
        path, url, digest = job
        if path.exists() and sha(path) == digest:
            return
        for i in range(3):
            try:
                with urlopen(url, timeout=100) as response, path.open("wb") as dest:
                    shutil.copyfileobj(response, dest, 1024**2)
                if sha(path) == digest:
                    return
            except OSError:
                if i == 2:
                    raise
        raise ValueError(path.name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(get, jobs))


def table(root, lang, split):
    raw = (root / f"{lang}-{split}.tsv").read_text().splitlines()
    return [line.split("\t") for line in raw]


def load_phone(root):
    data = {}
    for n, v in SRC.items():
        if sha(root / n) != v["sha256"]:
            raise ValueError("Wrong source revision")
        data[n] = pq.read_table(
            root / n, columns=["audio", "transcription", "intent_class"]
        ).to_pylist()
    return data


def select(root, tables, tokenizer, out):
    tok = Tokenizer.from_file(str(tokenizer))
    used = set()
    keys = set()
    rows = []
    for locale in AUDIO:
        for split in ("test", "dev"):
            for sid, _, raw, norm, *_ in table(tables, locale, split):
                keys.update((key(raw), key(norm)))
                used.add(sid)

    def good(text):
        ids = tok.encode(text, add_special_tokens=False).ids
        return (
            3 <= len(ids) <= 105
            and tok.decode(ids) == text
            and key(text) not in keys
            and 3 <= len(text.split()) <= 65
        )

    for locale in AUDIO:
        count = 0
        # Deliberately retain orthography and dates. No benchmark audio is opened.
        for sid, name, text, norm, _, ns, _ in sorted(
            table(tables, locale, "train"),
            key=lambda x: (not any(c.isdigit() for c in x[2]), priority(x[1])),
        ):
            if (
                sid in used
                or not 3 * 16000 <= int(ns) <= 19 * 16000
                or not good(text)
                or key(text) != key(norm)
                or not text[0].isupper()
                or text[-1] not in ".?!"
                or any(ord(c) > 512 for c in text)
            ):
                continue
            keys.add(key(text))
            used.add(sid)
            rows.append(
                {
                    "id": name,
                    "source": "fleurs",
                    "locale": locale,
                    "language": locale[:2],
                    "normalized": text,
                    "split": "train",
                }
            )
            count += 1
            if count == 512:
                break
        if count != 512:
            raise ValueError((locale, count))
    phones = load_phone(root)
    pcm = set()
    counts = Counter()
    for file in sorted(phones):
        locale = file.split("-")[1] + "-" + file.split("-")[2].split(".")[0]
        target = {"en-AU": 85, "en-GB": 85, "en-US": 86, "pt-PT": 256}[locale]
        buckets = {}
        for i, r in enumerate(phones[file]):
            x = unicodedata.normalize("NFC", " ".join(r["transcription"].split()))
            if BLOCK.search(x) or not good(x):
                continue
            try:
                data = wave(r["audio"]["bytes"])
            except ValueError:
                continue
            duration = len(data) / 32000
            if not 2 <= duration <= 18 or not 4 <= len(x) / duration <= 25:
                continue
            digest = hashlib.sha256(data).hexdigest()
            buckets.setdefault(str(r["intent_class"]), []).append((i, x, digest))
        for b in buckets.values():
            b.sort(key=lambda r: priority(str(r[0])))
        while any(buckets.values()) and counts[locale] < target:
            for k in sorted(buckets):
                if not buckets[k] or counts[locale] >= target:
                    continue
                i, x, digest = buckets[k].pop()
                if key(x) in keys or digest in pcm:
                    continue
                pcm.add(digest)
                keys.add(key(x))
                counts[locale] += 1
                rows.append(
                    {
                        "id": file + "/" + str(i),
                        "source": "minds14",
                        "locale": locale,
                        "language": locale[:2],
                        "normalized": x,
                        "split": "train",
                    }
                )
        if counts[locale] != target:
            raise ValueError((locale, counts[locale]))
    assert len(rows) == 1536
    out.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    )
    print("Selected", Counter(r["locale"] for r in rows), sha(out))


def pack(root, locked, dest):
    rows = [json.loads(x) for x in locked.read_text().splitlines()]
    phones = load_phone(root)
    waves = {}
    for r in rows:
        if r["source"] == "minds14":
            file, i = r["id"].split("/")
            item = phones[file][int(i)]
            assert key(item["transcription"]) == key(r["normalized"])
            waves[r["id"]] = wave(item["audio"]["bytes"])

    def extract(locale):
        file = root / (locale + ".tar.gz")
        assert sha(file) == AUDIO[locale]
        names = {r["id"] for r in rows if r["locale"] == locale}
        with tarfile.open(file, "r|gz", bufsize=2**20) as handle:
            for item in handle:
                name = Path(item.name).name
                if item.isfile() and name in names and item.size < 2**22:
                    try:
                        waves[name] = wave(handle.extractfile(item).read())
                    except ValueError as err:
                        if str(err) != "Unusable waveform":
                            raise
                        waves[name] = None

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(extract, AUDIO))
    if len(waves) != len(rows):
        raise ValueError("Missing recordings")
    clean = {
        k: [r for r in rows if r["locale"] == k and waves[r["id"]] is not None]
        for k in AUDIO
    }
    limit = min(map(len, clean.values())) // 16 * 16
    print(
        "Passed waveform checks",
        {k: len(v) for k, v in clean.items()},
        "using",
        limit,
        "each",
        flush=True,
    )
    assert limit >= 384
    rows = [r for k in AUDIO for r in clean[k][:limit]] + [
        r for r in rows if r["source"] == "minds14"
    ]
    dest.mkdir(exist_ok=True, parents=True)
    used = set()
    totals = Counter()
    with (
        (dest / "audio.pcm").open("wb") as pcm,
        (dest / "train.jsonl").open("w") as file,
    ):
        for r in rows:
            blob = waves[r["id"]]
            digest = hashlib.sha256(blob).hexdigest()
            assert digest not in used
            used.add(digest)
            r.update(offset=pcm.tell() // 2, samples=len(blob) // 2, sha256=digest)
            pcm.write(blob)
            totals[r["locale"]] += len(blob) // 2
            print(json.dumps(r, ensure_ascii=False, sort_keys=True), file=file)
    print("samples", totals, sha(dest / "train.jsonl"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path(".local/v2/field/raw"))
    ap.add_argument("--tables", type=Path, default=Path(".local/v2/corpus/raw"))
    ap.add_argument(
        "--tokenizer", type=Path, default=Path(".local/v2/large/base/tokenizer.json")
    )
    ap.add_argument("--lock", type=Path, default=Path(".local/v2/field/voices.jsonl"))
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch(a.raw, bool(a.pack))
    if a.pack:
        pack(a.raw, a.lock, a.pack)
    else:
        select(a.raw, a.tables, a.tokenizer, a.lock)
