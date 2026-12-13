"""Verify or fetch the pinned public MLX model anonymously."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".local/v2/large"
BASE = OUT / "base"
LOCK = json.loads((HERE / "assets.json").read_text())
SHA = LOCK["files"]["model.safetensors"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(fetch=False):
    for name, digest in LOCK["files"].items():
        path = BASE / name
        if not path.exists() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            link = f"https://huggingface.co/{LOCK['repo']}/resolve/{LOCK['revision']}/{name}"
            with urlopen(link, timeout=120) as stream, tmp.open("wb") as file:
                shutil.copyfileobj(stream, file, 1048576)
            if sha(tmp) != digest:
                raise ValueError(f"Download mismatch for {name}")
            tmp.replace(path)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Wrong or missing local file {name}")
    if sorted(p.name for p in BASE.glob("*.safetensors")) != ["model.safetensors"]:
        raise ValueError("Unexpected model file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    verify(parser.parse_args().fetch)
    print("Verified", LOCK["repo"], LOCK["revision"], SHA)
