"""Immutable downloads. Benchmark texts are read only by the exclusion index."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".local/v2/corpus"
RAW = OUT / "raw"
DCD = "a587a62960bc40b24c717c2524d03062c9208ffa"
SEM = "2cd0650752f35687d780ac08b0279a8c364e1a87"
FLEURS = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
HUB = "https://huggingface.co/datasets/"
GH = "https://raw.githubusercontent.com/"
BARALI = GH + "AbhishekBarali/dictation-cleanup-dataset/" + DCD + "/"
# The optional third field reuses a local copy only after hash verification.
FILES = {
    "barali-train.jsonl": (
        BARALI + "train-3337.jsonl",
        "044de2f7804fe9e0fa229a54ca5e3e77ac56763320c3130d6fab12b7e4706aa5",
        ".local/c/train-3337.jsonl",
    ),
    "barali-heldout.jsonl": (
        BARALI + "heldout-374.jsonl",
        "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4",
        ".local/external/heldout-374.jsonl",
    ),
    "aasr.jsonl": (
        HUB
        + "Andrew0425/AASR-Bench/resolve/802577d4ee1424653b0152e9e37b7b4a1fa5efbf/data/benchmark.jsonl",
        "09ea7a9977b9e6633ca1c8e1cb3f5e717f5c35b5364d8355ba37d92eff92eecc",
        ".local/external/aasr-benchmark.jsonl",
    ),
    "tarsila.csv": (
        "https://media.githubusercontent.com/media/nilc-nlp/tarsila-asr/2996a60ca6ba17064eb508f0f010405030979f71/h100/tarsila-asr-index.csv",
        "a601335a1802fa46fda19a176150f598964c42bb488a657e43ab1b9c5455dbfa",
        ".local/external/index.csv",
    ),
    "uttermark-de.jsonl": (
        GH
        + "davi-1337/uttermark/934b1ce3eb71e6555e773c16da9265ec3f2a1d7f/data/de.jsonl",
        "cc3099344784f37249654fc6681357fad80098bc4ccf2ee0e43c1293305dfc59",
        "../uttermark/data/de.jsonl",
    ),
}
for split, digest in (
    ("train", "951d315f3bbd6da226b504dc899af47eb24b2127c62813cef1b2b60330fc5eeb"),
    ("validation", "76164fb85490b9a5cfdebe9ebe94562f2926b5a50a47e2a30400bcb5bdac936c"),
    ("test", "bda031784e94d3d7a644f54adff27ee324819c2936b8ea6a278ee517f6aa80e7"),
):
    FILES[f"sem-{split}.jsonl"] = (
        f"{HUB}semfence/ptbr-sentences/resolve/{SEM}/data/{split}.jsonl",
        digest,
        None,
    )
for locale, split, digest in (
    (
        "pt_br",
        "train",
        "8d266b0545b9efb535cd1c37a176b4772c987b53cc88b25b39d5f5eacc409f8b",
    ),
    (
        "en_us",
        "train",
        "3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852",
    ),
    (
        "pt_br",
        "dev",
        "69a60f2ef2964da22ac38c3fe223a5ff5d59b9d7fb8ccfcc7003737fc7a1f69c",
    ),
    (
        "en_us",
        "dev",
        "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
    ),
    (
        "pt_br",
        "test",
        "4a7b8ae8ce07c355dcd2cf087a6486c7c3ab931d751b9a9218a9ee0cd798964b",
    ),
    (
        "en_us",
        "test",
        "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca",
    ),
):
    FILES[f"{locale}-{split}.tsv"] = (
        f"{HUB}google/fleurs/resolve/{FLEURS}/data/{locale}/{split}.tsv",
        digest,
        None,
    )


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path, want):
    if checksum(path) != want:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def prepare(fetch=False):
    RAW.mkdir(exist_ok=True, parents=True)
    for name, (url, want, cache) in FILES.items():
        dest = RAW / name
        if fetch and not dest.is_file():
            partial = dest.with_suffix(".part")
            if cache and (ROOT / cache).is_file() and checksum(ROOT / cache) == want:
                shutil.copyfile(ROOT / cache, partial)
            else:
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--retry",
                        "3",
                        "--max-time",
                        "180",
                        url,
                        "--output",
                        str(partial),
                    ],
                    check=True,
                )
            verify(partial, want)
            partial.replace(dest)
        verify(dest, want)


def records(name):
    with (RAW / name).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fleurs(locale, split):
    with (RAW / f"{locale}-{split}.tsv").open(encoding="utf-8") as stream:
        for line in stream:
            idx, _, text, *_ = line.rstrip("\n").split("\t")
            yield idx, text


def reserved():
    """Return only public evaluation material. Private prompts never enter here."""
    import corpus
    import corpus2

    for split, n in [("dev", [3, 3, 2]), ("bench", [3] * 3)]:
        for name, rows in [
            ("nexo-v1", corpus.rows(split, getattr(corpus, split.upper()), n)),
            ("nexo-v2", corpus2.make_rows(split)),
            ("uttermark-de", records("uttermark-de.jsonl") if split == "bench" else []),
        ]:
            for row in rows:
                yield (
                    name + "-" + split,
                    [row["verbatim"], *row["alternatives"], *row.get("negatives", [])],
                )
    for row in records("barali-heldout.jsonl"):
        yield "barali-heldout", [row["input"], row["expected"]]
    for row in records("aasr.jsonl"):
        yield "aasr", [row["oral"], row["clean"]]
    for split in ("test", "validation"):
        for row in records("sem-" + split + ".jsonl"):
            yield "sem-" + split, [row["text"]]
    for locale in ("pt_br", "en_us"):
        for split in ("dev", "test"):
            for _, text in fleurs(locale, split):
                yield locale + "-" + split, [text]
    with (RAW / "tarsila.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            yield "tarsila", [row["ref"]]
