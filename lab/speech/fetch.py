"""Download only the pinned public assets, without using a Hub login."""
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SPEECH_DATA", HERE.parents[1] / ".local/v2/speech")).resolve()
ASSETS = json.loads((HERE / "assets.json").read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(name, path=None):
    path = path or DATA / name
    if sha(path) != ASSETS[name]["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {name}")


def download(name):
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        check(name)
        return
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(ASSETS[name]["url"], timeout=90) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            check(name, tmp)
            tmp.replace(path)
            print(name, path.stat().st_size, flush=True)
            break
        except (OSError, ValueError):
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, ASSETS))
    print(f"Verified {len(ASSETS)} files")
