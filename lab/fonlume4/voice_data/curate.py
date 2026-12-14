"""Select train-only rows using the local experiment archive for exclusion.

The public builder uses the resulting audited ledger. These controls cannot
recreate or prove the training data of a third-party base model.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pack
from rapidfuzz.fuzz import ratio
from tokenizers import Tokenizer

SENSITIVE = re.compile(
    r"@|https?://|\d{6,}|\b(?:my name|meu nome|password|senha|postcode|passport|"
    r"social security|chamo-me|phone number|morada|e-mail|email address|código postal)\b",
    re.IGNORECASE,
)
SEED = "fonlume4-pt-en-voices-1"
LANGS = ("en", "pt")


def canonical(s):
    nfkd = unicodedata.normalize("NFKD", s.casefold())
    return " ".join(
        re.findall(r"[^\W_]+", "".join(c for c in nfkd if not unicodedata.combining(c)))
    )


def triples(s):
    w = s.split()
    return set(zip(w, w[1:], w[2:]))


def fingerprint(pcm):
    x = np.frombuffer(pcm, dtype="<i2")
    bins = x[: len(x) // 128 * 128].astype(np.float32).reshape(128, -1)
    power = np.mean(bins**2, axis=1)
    return int.from_bytes(np.packbits(power > np.median(power)).tobytes(), "big")


def bands(fp):
    for i in range(0, 128, 16):
        yield (i, (fp >> i) & 65535)


class Block:
    def __init__(self):
        self.groups = set()
        self.names = set()
        self.audio = set()
        self.texts = set()
        self.trigrams = defaultdict(list)
        self.envelopes = defaultdict(list)
        self.counts = Counter()
        self.files = {}

    def ban_text(self, text):
        s = canonical(text)
        k = s.replace(" ", "")
        if not k or k in self.texts:
            return
        self.texts.add(k)
        for tri in triples(s):
            self.trigrams[tri].append(s)

    def text_conflict(self, text):
        s = canonical(text)
        if s.replace(" ", "") in self.texts:
            return "duplicate_text"
        for tri in triples(s):
            for other in self.trigrams.get(tri, ()):
                if abs(len(s) - len(other)) <= 0.08 * (len(s) + len(other)) and ratio(
                    s, other, score_cutoff=92
                ):
                    return "similar_text"
        return None

    def ban_pcm(self, digest, fp):
        self.audio.add(digest)
        if fp is not None:
            for b in bands(fp):
                self.envelopes[b].append(fp)

    def audio_conflict(self, digest, fp):
        if digest in self.audio:
            return "duplicate_pcm"
        if any(
            (fp ^ other).bit_count() <= 7
            for b in bands(fp)
            for other in self.envelopes.get(b, ())
        ):
            return "similar_envelope"
        return None

    def add_file(self, path):
        self.files[path.relative_to(path.parent.parent).as_posix()] = pack.checksum(
            path
        )

    def populate(self, archive, work):
        for name in (
            "v3gpu/s6output/train.jsonl",
            "v3cluster/s7output/train.jsonl",
            "v3field/s8output/train.jsonl",
            "speech/manifest.jsonl",
            "transfer/manifest.jsonl",
            "v3field/s7official/pt.jsonl",
            "v3field/s7official/en.jsonl",
            "v3field/fleurs_s8/en_us.jsonl",
            "v3field/fleurs_s8/pt_br.jsonl",
        ):
            self.add_file(archive / name)
            for r in pack.load(archive / name):
                self.counts[name.split("/")[0] + "/" + name.split("/")[1]] += 1
                self.names.add(str(r.get("name", r.get("id"))))
                if r.get("sid") is not None:
                    self.groups.add(str(r["sid"]))
                if text := r.get("normalized", r.get("raw")):
                    self.ban_text(text)
                if digest := r.get("pcm_sha256", r.get("sha256")):
                    fp = int(r["energy128"], 16) if r.get("energy128") else None
                    self.ban_pcm(digest, fp)

        for locale in ("pt_br", "en_us"):
            for split in ("test", "dev"):
                path = archive / f"corpus/raw/{locale}-{split}.tsv"
                self.add_file(path)
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        sid, name, raw, norm, *_ = line.rstrip().split("\t")
                        self.groups.add(sid)
                        self.names.add(name)
                        self.ban_text(raw)
                        self.ban_text(norm)
                        self.counts[f"fleurs/{locale}/{split}"] += 1
            for r in pack.labels(work / "raw", locale + ".tar.gz"):
                if r["uid"] in self.names:
                    self.groups.add(r["group"])

        path = archive / "corpus/raw/tarsila.csv"
        self.add_file(path)
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.ban_text(row["ref"])
                self.ban_text(row["ref_norm"])
                self.counts["tarsila"] += 1
        for path in sorted((work / "guards").glob("*.json")):
            self.add_file(path)
            values = json.loads(path.read_text())
            domain = path.name.split("-")[0]
            self.counts[domain] += len(values)
            for text in values:
                self.ban_text(text)
        for family, n in {
            "edacc": 19137,
            "multilingual_librispeech": 4049,
            "librispeech_asr": 11126,
        }.items():
            if self.counts[family] != n:
                raise ValueError((family, self.counts[family], n))


def quality(r, block, accents, tok):
    s = r["normalized"]
    if r["source"] == "ami" and not re.fullmatch(r"[EIT]S[0-9]{4}[a-d]", r["group"]):
        return "non_scenario"
    if r["uid"] in block.names:
        return "prior_id"
    if r["source"] == "fleurs":
        if r["group"] in block.groups:
            return "prior_prompt"
        if pack.key(s) != pack.key(r["norm"]):
            return "label_mismatch"
        if not re.search(r'[.?!]["”)]?$', s):
            return "incomplete"
    if r["source"] == "mls" and r["speaker"] not in accents:
        return "accent"
    if not 2 <= r["duration"] <= 25:
        return "duration"
    if (
        not 4 <= len(s.split())
        or len(set(s.split())) < 3
        or len(s) > 490
        or SENSITIVE.search(s)
    ):
        return "text"
    if r["source"] == "ami" and re.search(r"(?:^|\s)-|-(?:\s|$)", s):
        return "incomplete"
    if conflict := block.text_conflict(s):
        return conflict
    ids = tok.encode(s, add_special_tokens=False).ids
    if not 3 <= len(ids) <= 160 or tok.decode(ids) != s:
        return "tokens"
    r["tokens"] = len(ids)
    return None


def order(r):
    return pack.digest(f"{SEED}/{r['asset']}/{r['row']}".encode())


def screen(raw, filename, accents, tok, block):
    reasons = Counter()
    rows = {}
    for r in pack.labels(raw, filename):
        bad = quality(r, block, accents, tok)
        if bad:
            reasons[bad] += 1
        else:
            rows[r["row"]] = r
    # Limit a very prolific single narrator before decoding.
    if filename.startswith("pt-"):
        keep = {}
        by = Counter()
        for r in sorted(rows.values(), key=order):
            if by[r["speaker"]] < 1200:
                keep[r["row"]] = r
                by[r["speaker"]] += 1
            else:
                reasons["pool_cap"] += 1
        rows = keep
    accepted = []
    for index, blob in pack.waveforms(raw, filename, rows):
        r = rows[index]
        pcm, why = pack.convert(blob, r)
        if why:
            reasons[why] += 1
            continue
        r["fp"] = fingerprint(pcm)
        r["sha256"] = pack.digest(pcm)
        r["samples"] = len(pcm) // 2
        if why := block.audio_conflict(r["sha256"], r["fp"]):
            reasons[why] += 1
            continue
        accepted.append(r)
    reasons["eligible"] = len(accepted)
    print(
        filename, dict(reasons), len({r.get("speaker") for r in accepted}), flush=True
    )
    return accepted, reasons


def round_robin(rows):
    slots = Counter()

    def priority(r):
        speaker = r.get("speaker", r["group"])
        slots[speaker] += 1
        return slots[speaker], order(r)

    return sorted(sorted(rows, key=order), key=priority)


def choose(rows, block, train_per_lang, dev_per_lang):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["source"], r["language"]].append(r)
    groups = [{r["group"] for r in buckets["fleurs", lang]} for lang in LANGS]
    common = sorted(
        groups[0] & groups[1], key=lambda g: pack.digest((SEED + g).encode())
    )
    if len(common) < dev_per_lang:
        raise ValueError(f"Only {len(common)} parallel FLEURS groups")
    dev = set(common[:dev_per_lang])
    accepted = []
    reasons = Counter()
    for lang in LANGS:
        for split, n in (("dev", dev_per_lang), ("train", train_per_lang)):
            flowers = round_robin(
                [
                    r
                    for r in buckets["fleurs", lang]
                    if (r["group"] in dev) == (split == "dev")
                ]
            )
            supplement = (
                []
                if split == "dev"
                else round_robin(buckets[("ami" if lang == "en" else "mls"), lang])
            )
            for r in flowers + supplement:
                why = block.text_conflict(r["normalized"]) or block.audio_conflict(
                    r["sha256"], r["fp"]
                )
                if why:
                    reasons[why] += 1
                    continue
                block.ban_text(r["normalized"])
                block.ban_pcm(r["sha256"], r["fp"])
                r["split"] = split
                accepted.append(r)
                n -= 1
                if n == 0:
                    break
            if n:
                raise ValueError(f"Not enough {lang} {split} clips: need {n} more")
    result = sorted(accepted, key=lambda r: (pack.SPLITS.index(r["split"]), order(r)))
    return result, reasons


def publish(rows, block, reasons, excluded, tok, output):
    manifest = []
    for r in rows:
        info = {
            k: r[k]
            for k in (
                "asset",
                "row",
                "language",
                "locale",
                "source",
                "split",
                "samples",
                "sha256",
            )
        }
        manifest.append(
            dict(
                info,
                id="fv4-" + r["sha256"][:20],
                text_sha256=pack.digest(r["normalized"].encode()),
            )
        )
    output.mkdir(exist_ok=True, parents=True)
    pack.dump(output / "index.jsonl", manifest)
    summary = {}
    for split in pack.SPLITS:
        for lang in LANGS:
            for src in ("fleurs", "ami", "mls"):
                part = [
                    r
                    for r in rows
                    if (r["split"], r["language"], r["source"]) == (split, lang, src)
                ]
                if not part:
                    continue
                speakers = Counter(r.get("speaker") for r in part)
                summary[f"{split}/{lang}/{src}"] = {
                    "clips": len(part),
                    "seconds": round(sum(r["samples"] for r in part) / pack.RATE, 3),
                    "speakers": None if src == "fleurs" else len(speakers),
                    "max_per_speaker": None
                    if src == "fleurs"
                    else max(speakers.values()),
                    "max_tokens": max(r["tokens"] for r in part),
                    "max_seconds": round(
                        max(r["samples"] for r in part) / pack.RATE, 5
                    ),
                }
    pack.save_json(
        output / "summary.json",
        {
            "seed": SEED,
            "selected": summary,
            "prior_counts": block.counts,
            "source_screening": reasons,
            "during_selection": excluded,
            "sha256": {
                "ledger": pack.checksum(output / "index.jsonl"),
                "sources": pack.checksum(pack.HERE / "sources.json"),
                "tokenizer": pack.checksum(tok),
                "exclusions": pack.digest(
                    json.dumps(block.files, sort_keys=True).encode()
                ),
            },
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--train-per-lang", type=int, default=2048)
    ap.add_argument("--dev-per-lang", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    raw = args.work / "raw"
    for k in pack.FILES:
        if k.endswith(".tsv"):
            pack.get(raw, k, False)
    tokpath = args.archive / "large/base/tokenizer.json"
    tok = Tokenizer.from_file(str(tokpath))
    path = args.archive / "speech/raw/accents.csv"
    if (
        pack.checksum(path)
        != "e4858e45715bf6b286f7ac2b97fba4800c75290eff5bb233defddec8a3745058"
    ):
        raise ValueError("Unexpected accent metadata")
    with path.open(encoding="utf-8") as f:
        accents = {
            r["speaker"]
            for r in csv.DictReader(f)
            if r["accent"] == "pt_br" and float(r["majority_share"]) >= 0.95
        }
    block = Block()
    block.populate(args.archive, args.work)
    print("Prior exclusions", dict(block.counts), flush=True)
    rows = []
    reasons = {}

    def run(k):
        pack.get(raw, k, False)
        return k, screen(raw, k, accents, tok, block)

    assets = sorted(
        (k for k in pack.FILES if not k.endswith(".tsv")),
        key=lambda k: (not k.startswith("pt-"), k),
    )
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for k, (picked, counts) in pool.map(run, assets):
            reasons[k] = counts
            rows.extend(picked)
    picked, excluded = choose(rows, block, args.train_per_lang, args.dev_per_lang)
    publish(picked, block, reasons, excluded, tokpath, args.output)


if __name__ == "__main__":
    main()
