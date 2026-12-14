"""Blind dictation evaluation CLI. No editor imports or network access."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import HERE, cases, paired, report

LOCAL = HERE / ".local"
RECORD = LOCAL / "freeze.json"
FILES = (
    "PROTOCOL.md",
    "dev.cards",
    "test.cards",
    "rules.py",
    "benchmark.py",
    "audit.py",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def identity():
    return {name: digest(HERE / name) for name in FILES}


def freeze(name, artifacts):
    if RECORD.exists():
        raise ValueError("Freeze already exists. Keep the original run immutable.")
    receipt = json.loads((LOCAL / "audit.json").read_text())
    if receipt["benchmark"] != identity():
        raise ValueError("Run the audit on the final benchmark before freezing.")
    record = {
        "name": name,
        "benchmark": identity(),
        "artifacts": {str(p.resolve(strict=True)): digest(p) for p in artifacts},
    }
    dump(RECORD, record)
    print("Frozen", name, "artifacts", len(record["artifacts"]))


def frozen():
    if not RECORD.is_file():
        raise ValueError("Freeze the candidate before using test.")
    data = json.loads(RECORD.read_text())
    if data["benchmark"] != identity() or not data["artifacts"]:
        raise ValueError("Benchmark identity changed.")
    for path, expected in data["artifacts"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Frozen implementation changed.")
    return data


def predictions(path, items):
    if str(path) == "copy":
        return {c.id: {"text": c.source} for c in items}
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or row["id"] in rows
            or not isinstance(row.get("text"), str)
            or not isinstance(row.get("review", False), bool)
        ):
            raise ValueError("Malformed or duplicate prediction")
        ms = row.get("ms")
        if ms is not None and (
            type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0
        ):
            raise ValueError("Invalid duration")
        rows[row["id"]] = row
    if set(rows) != {c.id for c in items}:
        raise ValueError("Nonmatching IDs. Include every case exactly once.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("freeze")
    cmd.add_argument("--name", required=True)
    cmd.add_argument("--artifact", action="append", type=Path, required=True)
    for key in ("export", "score"):
        cmd = sub.add_parser(key)
        cmd.add_argument("--split", choices=("dev", "test"), default="dev")
        cmd.add_argument("--out", type=Path, required=True)
        if key == "score":
            cmd.add_argument("--predictions", type=Path, required=True)
            cmd.add_argument("--against", type=Path, default=Path("copy"))
    args = parser.parse_args()
    if args.command == "freeze":
        return freeze(args.name, args.artifact)
    receipt = frozen() if args.split == "test" else None
    items = cases(args.split)
    if args.command == "export":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "".join(json.dumps(c.public, ensure_ascii=False) + "\n" for c in items)
        )
        print("Exported", len(items), args.split, "inputs")
        return
    result = report(items, predictions(args.predictions, items))
    baseline = report(items, predictions(args.against, items))
    result["paired"] = paired(baseline, result)
    result["baseline"] = args.against.name
    result["split"] = args.split
    result["predictions_sha256"] = (
        digest(args.predictions) if str(args.predictions) != "copy" else "copy"
    )
    if receipt:
        result["benchmark"] = receipt["benchmark"]
        result["freeze"] = digest(RECORD)
    dump(args.out, result)
    print(json.dumps(result["overall"]))
    print(json.dumps(result["paired"]))


if __name__ == "__main__":
    main()
