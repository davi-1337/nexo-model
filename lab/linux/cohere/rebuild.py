"""Reconstruct the 256 training WAVs from verified public source archives on CPU."""

import argparse
import hashlib
import io
import os
import sys
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from manifest import MANIFEST, PREP, ROOT, verified

LOCK = "b055584507379615cc5c99c20ca0f97896724d38d7fa23c0baab299a63a4c732"


def sources(names, fetch):
    speech = ROOT / "lab/speech"
    sys.path.insert(0, str(speech))
    cache = Path(os.environ.get("SPEECH_DATA", ROOT / ".local/v2/speech"))
    # Only newly downloaded inputs use the preparation folder.
    os.environ["SPEECH_DATA"] = str(PREP)
    from fetch import check, download, sha

    if sha(speech / "assets.json") != LOCK:
        raise ValueError("Source lock differs from the public speech study")
    for name in sorted(names):
        path = cache / name
        if not path.exists():
            path = PREP / name
        if fetch and not path.exists():
            download(name)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing cached {name}. Use --fetch for public sources."
            )
        check(name, path)
        yield name, path


def clips(path, wanted):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r|gz") as archive:
            for item in archive:
                key = Path(item.name).stem
                if item.isfile() and item.name.endswith(".flac") and key in wanted:
                    yield key, archive.extractfile(item).read()
    elif path.name == "en-train-0.parquet":
        batches = pq.ParquetFile(path).iter_batches(
            columns=["id", "audio"], batch_size=32
        )
        for batch in batches:
            for record in batch.to_pylist():
                if record["id"] in wanted:
                    yield record["id"], record["audio"]["bytes"]
    else:
        raise ValueError("Unexpected training source")


def decode(source, digest):
    pcm, hz = sf.read(source, dtype="int16")
    if (
        hz != 16000
        or pcm.ndim != 1
        or hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest() != digest
    ):
        raise ValueError("Decoded waveform differs from the selected recording")
    return pcm


def rebuild(fetch=False):
    rows = verified(MANIFEST.read_bytes())
    names = {row["source"] for row in rows}
    (PREP / "wav").mkdir(exist_ok=True)
    count = samples = 0
    for name, path in sources(names, fetch):
        wanted = {r["id"]: r for r in rows if r["source"] == name}
        seen = set()
        for key, data in clips(path, wanted):
            if key in seen:
                raise ValueError(f"Repeated source ID {key}")
            row = wanted[key]
            pcm = decode(io.BytesIO(data), row["pcm_sha256"])
            output = PREP / row["wav"]
            temporary = output.with_suffix(".tmp")
            sf.write(temporary, pcm, 16000, format="WAV", subtype="PCM_16")
            samples += len(decode(temporary, row["pcm_sha256"]))
            temporary.replace(output)
            seen.add(key)
        if seen != wanted.keys():
            raise ValueError(f"Missing training recordings in {name}")
        count += len(seen)
    print(f"Verified {count} WAVs, {samples} samples, {len(names)} source files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing public training archives"
    )
    rebuild(parser.parse_args().fetch)
