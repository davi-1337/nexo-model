"""Build a minimal offline S5 archive from the exact pre-audited S3 selection."""

import gzip
import hashlib
import io
import json
import tarfile
import wave
from pathlib import Path

from manifest import MANIFEST, PREP, ROOT, verified

HERE = Path(__file__).resolve().parent
DEST = ROOT / ".local/v2/v3gpu/asr_inputs.tgz"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload():
    data = MANIFEST.read_bytes()
    rows = verified(data)
    yield "train.jsonl", data
    for name in ("train.py", "train_s5.py", "S5.md"):
        yield name, (HERE / name).read_bytes()
    yield "assets.json", (ROOT / "lab/speech/assets.json").read_bytes()
    for row in rows:
        path = PREP / row["wav"]
        if (
            row["license"] != "CC-BY-4.0"
            or row["split"] != "train"
            or path.is_symlink()
        ):
            raise ValueError("Unexpected input")
        with wave.open(str(path), "rb") as f:
            if f.getparams()[:3] != (1, 2, 16000):
                raise ValueError("Unexpected PCM format")
            pcm = f.readframes(f.getnframes())
        if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError("Changed recording")
        # Keep only format and PCM. Discard all original file metadata.
        out = io.BytesIO()
        with wave.open(out, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        yield row["wav"], out.getvalue()


def run():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temp = DEST.with_suffix(".tmp")
    expected = {}
    with (
        temp.open("wb") as fp,
        gzip.GzipFile(
            fileobj=fp, mode="wb", mtime=0, compresslevel=1, filename=""
        ) as gz,
        tarfile.open(fileobj=gz, mode="w|") as output,
    ):
        for name, data in payload():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            output.addfile(info, io.BytesIO(data))
            expected[name] = hashlib.sha256(data).hexdigest()
    with tarfile.open(temp, "r|gz") as packed:
        found = {
            f.name: hashlib.sha256(packed.extractfile(f).read()).hexdigest()
            for f in packed
            if f.isfile()
        }
    if found != expected or len(found) != 261:
        raise ValueError("Wrong archive contents")
    temp.replace(DEST)
    print(
        json.dumps(
            {
                "bytes": DEST.stat().st_size,
                "sha256": sha(DEST),
                "script": sha(HERE / "train_s5.py"),
                "files": len(found),
            }
        )
    )


if __name__ == "__main__":
    run()
