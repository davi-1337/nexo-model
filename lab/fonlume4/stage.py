"""Prepare the two editor runs or verify their exact tokenized input files."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research/fonlume4/results"


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify_editor(folder, name):
    run = json.loads((RESULTS / "edit-training.json").read_bytes())[name]
    expected = run["identity"]["data"]
    if json.loads((folder / "manifest.json").read_bytes()) != expected:
        raise ValueError(f"Unexpected token manifest for {name}")
    for split, obj in expected["splits"].items():
        if digest(folder / f"{split}.jsonl") != obj["sha256"]:
            raise ValueError(f"Invalid {name} {split} examples")
    return expected["splits"]


def verify_speech(folder, key):
    run = json.loads((RESULTS / "voice-training.json").read_bytes())["clean"]
    for filename, sha in run["identity"][key].items():
        if digest(folder / filename) != sha:
            raise ValueError(f"Mismatched speech file {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prepare", "check", "speech", "cohere"])
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--data", type=Path, default=ROOT / ".local/v4")
    args = parser.parse_args()
    if args.task in ("speech", "cohere"):
        model = args.task == "cohere"
        verify_speech(
            args.workspace / ("cohere" if model else "audio"),
            "base" if model else "data",
        )
        print("Verified speech", "backbone" if model else "manifests")
        return

    if args.task == "prepare":
        import editor_train

        editor_train.t.BASE = args.workspace / "nanbeige"
    for folder, kind, name in (
        ("editor", "text_data", "drop"),
        ("extra", "extension", "extended"),
    ):
        dest = args.workspace / folder
        if args.task == "prepare":
            if dest.exists() and any(dest.iterdir()):
                raise ValueError(f"Use an empty destination for {folder}")
            editor_train.prepare(args.data / kind, dest)
        splits = verify_editor(dest, name)
        print("Verified", name, {s: v["rows"] for s, v in splits.items()})


if __name__ == "__main__":
    main()
