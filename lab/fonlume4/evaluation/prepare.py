"""Download frozen public evaluation resources and isolate text-only requests."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / ".local/v4/evaluation"
DC = "a587a62960bc40b24c717c2524d03062c9208ffa"
KDB = "f9aff97553f0db5152a8c2f4b3a07ac6c8f02bd1"
PREFIX = {
    "dc": f"https://raw.githubusercontent.com/AbhishekBarali/dictation-cleanup-dataset/{DC}/",
    "kanso": f"https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1/resolve/{KDB}/",
}
EXPECTED = {"dc": 374, "kanso": 1500, "transfer": 144}
FILES = {
    "dc/heldout-374.jsonl": "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4",
    "dc/scoring/classify_diff.py": "f88c701cc960a2606d880d97e6d8b007d81c1fa473916ac7211cba4e89f431ca",
    "dc/scoring/score_comparison.py": "11348bdb77554274b8edaced8277e0a7712963bbf69f689ee3ae6a06aa10b8da",
    "dc/model-outputs/heldout-374/flow-ft.jsonl": "9a8133ddbf40e5e34cb1aaf970bdd772eccfeaed02c90d791ce1573f4d93878a",
    "kanso/data/test.jsonl": "11d50683b081248b84c37f09f3488c060634d3aac07fb1fc62db3a29cace1b2b",
    "kanso/scripts/score.py": "d9c910035a43856f3d2f1fe17678ef72d3fd9526d93d3b2f4bb6040b7254e54c",
    "kanso/scripts/run_models.py": "d8a28259ca6c055ab4df2fe8a17b9c23035b25491fa0c4c29b35cad9efd531a2",
    "kanso/results/koi-1.0.jsonl": "d8ce3882c0a51c63906f02504b1c73a33ee2a8ed3fbe58376ea03ea27ee95bf7",
    "kanso/results/satori-1.0.jsonl": "8390da96fd48d3a2996ffd035ea738316d98c5c4812655fee77f21dabd90c636",
    "kanso/LICENSE.md": "d7c3f048286f34216975016214e5c190fa57df5accdfdc49949fc62cdb2ed8e9",
    "kanso/NOTICE": "a5a8f8ea897758c82bc5acfb22d360f36a4c6ca55d1b18cb37f690e81d67274a",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(key, fetch=False):
    path = CACHE / key
    if fetch and not path.exists():
        origin, name = key.split("/", 1)
        with urlopen(PREFIX[origin] + name, timeout=40) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != FILES[key]:
            raise ValueError("Wrong download for " + key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sha(path) != FILES[key]:
        raise ValueError("Changed file " + key)
    return path


def read(path):
    rows = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        uid = row["id"]
        if not isinstance(uid, str) or uid in rows or not uid:
            raise ValueError("Missing or duplicate ID")
        rows[uid] = row
    return rows


def reference(name):
    if name == "dc":
        path = checked("dc/heldout-374.jsonl")
    elif name == "kanso":
        path = checked("kanso/data/test.jsonl")
    elif name == "transfer":
        path = HERE / "transfer.jsonl"
        if sha(path) != (HERE / "transfer.sha256").read_text().strip():
            raise ValueError("Changed transfer reference")
    else:
        raise ValueError("Unknown test")
    rows = read(path)
    if len(rows) != EXPECTED[name] or len(
        {row["input"] for row in rows.values()}
    ) != len(rows):
        raise ValueError("Evaluation size or input uniqueness changed")
    return rows


def mkin(name):
    rows = reference(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (name + "-inputs.jsonl")
    data = "".join(
        json.dumps(
            {"id": idx, "input": row["input"]}, ensure_ascii=True, separators=(",", ":")
        )
        + "\n"
        for idx, row in rows.items()
    )
    path.write_text(data, encoding="ascii")
    print(name, len(rows), sha(path))
    if name == "kanso":
        source = checked("kanso/scripts/run_models.py")
        value = next(
            ast.literal_eval(n.value)
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") == "SYSTEM_PROMPT"
        )
        (CACHE / "kanso-prompt.txt").write_text(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download any missing public resources"
    )
    parser.add_argument("--suites", nargs="+", default=list(EXPECTED), choices=EXPECTED)
    args = parser.parse_args()
    for filename in FILES:
        if filename.split("/")[0] in args.suites:
            checked(filename, args.fetch)
    for suite in args.suites:
        mkin(suite)
