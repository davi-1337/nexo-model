"""Prepare private AASR English research inputs. Network access requires --fetch."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
PREVIOUS = ROOT / ".local/external"
PRIVATE = ROOT / ".local/v4/aasr"
AUDIO = PRIVATE / "audio"
REV = "802577d4ee1424653b0152e9e37b7b4a1fa5efbf"
URL = f"https://huggingface.co/datasets/Andrew0425/AASR-Bench/resolve/{REV}/"
# Keep identical to external/evaluate.py. Do not import the legacy model or dependencies.
LOCK = {
    "aasr-benchmark.jsonl": (
        "data/benchmark.jsonl",
        "09ea7a9977b9e6633ca1c8e1cb3f5e717f5c35b5364d8355ba37d92eff92eecc",
    ),
    "aasr-sums": (
        "metadata/sha256sums.txt",
        "5e20ca82e2ebe8970dc90f7c681b7f39fd7a64b9bc1bcd0417eb2054f2f9410c",
    ),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def private_dir(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Expected a private local directory (mode 0700)")


def atomic(path, obj):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def materialize(path, resource, digest, fetch, legacy=None):
    for candidate in (path, legacy):
        if (
            candidate
            and candidate.is_file()
            and not candidate.is_symlink()
            and sha(candidate) == digest
        ):
            return candidate
    if not fetch:
        raise ValueError(
            "Local data missing or corrupt. Recheck the terms before using --fetch"
        )
    for attempt in range(4):
        if attempt:
            time.sleep(2**attempt)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            result = subprocess.run(
                [
                    "curl",
                    "-q",
                    "--fail",
                    "--silent",
                    "--location",
                    "--proto",
                    "=https",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "90",
                    "--max-filesize",
                    "16777216",
                    "--output",
                    str(temp),
                    URL + resource,
                ],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if result.returncode == 0 and sha(temp) == digest:
                temp.replace(path)
                return path
        finally:
            temp.unlink(missing_ok=True)
    raise OSError("Failed download or checksum")


@dataclass(frozen=True, repr=False)
class Case:
    digest: str
    key: str
    scene: str
    voice: str
    oral: str
    clean: str
    legacy: int | None = field(default=None)

    @property
    def id(self):
        return hashlib.sha256(("aasr-en:" + self.digest).encode()).hexdigest()[:24]

    @property
    def path(self):
        return AUDIO / (self.id + ".wav")


def cases(fetch=False):
    paths = {
        n: materialize(PRIVATE / n, *lock, fetch, PREVIOUS / n) for n, lock in LOCK.items()
    }
    sums = {
        k: v
        for v, k in (
            line.split(maxsplit=1) for line in paths["aasr-sums"].read_text().splitlines()
        )
    }
    data = [json.loads(s) for s in paths["aasr-benchmark.jsonl"].read_bytes().splitlines()]
    if Counter(r["language"] for r in data) != {"en": 407, "zh": 510}:
        raise ValueError("Unexpected language split")
    used, selected = Counter(), []
    for r in data:
        if r["language"] != "en":
            continue
        key = "data/" + r["audio"]
        if not re.fullmatch(r"data/audio/[\w.-]+\.wav", key) or not re.fullmatch(
            "[0-9a-f]{64}", sums[key]
        ):
            raise ValueError("Invalid asset metadata")
        scene = r["scene"]
        old = None
        if used[scene] < 5:
            old = used.total()
            used[scene] += 1
        selected.append(Case(sums[key], key, scene, r["voice_id"], r["oral"], r["clean"], old))
    if (
        used.total() != 40
        or len({r.id for r in selected}) != 407
        or len({r.voice for r in selected}) != 8
    ):
        raise ValueError("Unexpected audio split")
    return selected


def audio_path(case, fetch=False):
    previous = PREVIOUS / f"en-{case.legacy}.wav" if case.legacy is not None else None
    return materialize(case.path, case.key, case.digest, fetch, previous)


def read_pcm(path):
    # Many original files use ffmpeg's streaming sentinel in both chunk lengths.
    # Their SHA-256 has already passed. Bound reads by the real file size.
    size = path.stat().st_size
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (
            1,
            2,
            24000,
            "NONE",
        ):
            raise ValueError("Unexpected audio format")
        frames = f.getnframes()
        raw = f.readframes(min(frames, size))
    if frames == 0x7FFFFFFF:
        with path.open("rb") as f:
            header = f.read(size - len(raw))
        if header[:8] != b"RIFF\xff\xff\xff\xff" or header[-8:] != b"data\xff\xff\xff\xff":
            raise ValueError("Unrecognized streamed audio header")
        frames = len(raw) // 2
    if not frames or len(raw) != 2 * frames or raw.count(b"\x00") == len(raw):
        raise ValueError("Empty, truncated or silent audio")
    return raw


def check(case, fetch):
    path = audio_path(case, fetch)
    frames = len(read_pcm(path)) // 2
    return frames, path.parent == PREVIOUS


def prepare(fetch, workers):
    private_dir(PRIVATE)
    private_dir(AUDIO)
    data = cases(fetch)
    frames, legacy, errors = [], 0, Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(check, row, fetch) for row in data]
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                size, old = job.result()
                frames.append(size)
                legacy += int(old)
            except (ValueError, OSError, EOFError, wave.Error) as err:
                errors[type(err).__name__] += 1
            if i % 25 == 0 or i == len(data):
                print(
                    f"{i}/{len(data)} checked, {len(frames)} valid, {errors.total()} failed",
                    flush=True,
                )
    if errors:
        raise SystemExit(f"Preparation incomplete. Counts by failure type {dict(errors)}")
    report = {
        "revision": REV,
        "clips": len(frames),
        "legacy_cache_hits": legacy,
        "seconds": sum(frames) / 24000,
        "max_seconds": max(frames) / 24000,
        "min_seconds": min(frames) / 24000,
        "voice_groups": len({c.voice for c in data}),
        "scenes": len({c.scene for c in data}),
        "identical_pairs": sum(c.clean == c.oral for c in data),
        "ordered_sha256": hashlib.sha256("".join(c.digest for c in data).encode()).hexdigest(),
    }
    atomic(PRIVATE / "corpus.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing public inputs for private evaluation",
    )
    args.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    options = args.parse_args()
    prepare(options.fetch, options.workers)
