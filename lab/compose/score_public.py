"""Score saved CUDA predictions and eight recorded peers on all public cleanup rows."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from external import evaluate as official

official.ROOT = ROOT / ".local/external"
ADAPTERS = {
    "C1": "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e",
    "C2": "9ad89364adf439e8c997fce4c0bf5957a0e76b191dd54bb2d7670f1bb8084578",
}
TEST = "heldout-374.jsonl"


def unpack(path, references, name):
    rows = {}
    hashes = set()
    fallbacks = edits = tokens = 0
    if name in official.PEERS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]*", name):
        raise ValueError("Invalid or duplicate model label")
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        idx = row["id"]
        if idx not in references or idx in rows:
            raise ValueError("Unknown or duplicate prediction ID")
        if not isinstance(row["output"], str) or (
            not row["output"] and not row["fallback"]
        ):
            raise ValueError("Expected output or a copy of the input")
        if (
            type(row["fallback"]) is not bool
            or type(row["tokens"]) is not int
            or row["tokens"] < 0
        ):
            raise ValueError("Missing or invalid CUDA decoding metadata")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid adapter digest")
        hashes.add(row["sha256"])
        if row["fallback"]:
            ref = references[idx]
            if row["output"] != ref["input"]:
                raise ValueError("A fallback must preserve the input")
            fallbacks += 1
            edits += int(ref["input"] != ref["expected"])
        tokens += row["tokens"]
        rows[idx] = row["output"]
    if rows.keys() != references.keys() or len(hashes) != 1:
        raise ValueError("Missing predictions or mixed adapter identities")
    digest = hashes.pop()
    if name.upper() in ADAPTERS and digest != ADAPTERS[name.upper()]:
        raise ValueError("Wrong candidate adapter")
    return rows, {
        "name": name,
        "adapter_sha256": digest,
        "predictions_sha256": official.digest(path),
        "generated_tokens": tokens,
        "fallbacks": fallbacks,
        "fallbacks_on_edit_rows": edits,
        "fallbacks_on_clean_rows": fallbacks - edits,
    }


def compare(path, name):
    refs = {r["id"]: r for r in official.records(TEST)}
    if (
        len(refs) != 374
        or sum(r["input"] == r["expected"] for r in refs.values()) != 184
    ):
        raise ValueError("Wrong held-out dataset")
    if len(official.PEERS) != 8:
        raise ValueError("Expected eight frozen peer files")
    predictions, info = unpack(path, refs, name)
    scorer = official.checked("score_comparison.py")
    official.checked("classify_diff.py")
    command = [sys.executable, "-B", scorer, "--set", official.checked(TEST)]
    with tempfile.TemporaryDirectory() as folder:
        # Escape Unicode line separators without normalizing the model's text.
        clean = Path(folder) / "candidate.jsonl"
        clean.write_text(
            "".join(
                json.dumps({"id": idx, "output": predictions[idx]}) + "\n"
                for idx in refs
            )
        )
        command += ["--label", name, "--outputs", clean]
        for label in official.PEERS:
            command += [
                "--label",
                label,
                "--outputs",
                official.checked(f"compare/{label}.jsonl"),
            ]
        scores = json.loads(subprocess.check_output([*command, "--json"]))
    if set(scores) != {name, *official.PEERS}:
        raise ValueError("Unexpected official scorer labels")
    order = []
    for label, result in scores.items():
        if result["scored"] != 374 or result["missing"] or result["damage"]["n"] != 374:
            raise ValueError("Incomplete scoring")
        if result["passthrough"]["n"] != 184 or result["edit"]["n"] != 190:
            raise ValueError("Scoring split changed")
        clean_hits = result["passthrough"]["hits"]
        edit_hits = result["edit"]["hits"]
        order.append(
            {
                "name": label,
                "clean": clean_hits,
                "edits": edit_hits,
                "clean_plus_edits": clean_hits + edit_hits,
                "damage": result["damage"]["rows"],
                "words_lost": result["damage"]["total_words_lost"],
            }
        )
    order.sort(key=lambda r: (-r["clean_plus_edits"], r["name"]))
    return {
        "benchmark": "Dictation Cleanup heldout-374",
        "source": official.CLEANUP,
        "candidate": info,
        "peers_sha256": official.PEERS,
        "files_sha256": {
            k: official.FILES[k][1]
            for k in (TEST, "score_comparison.py", "classify_diff.py")
        },
        "script_sha256": official.digest(Path(__file__)),
        "ordering": "Clean plus edits is a local sorting aid. The official scorer reports separate rates.",
        "generation": "CUDA candidate uses greedy decoding with a batch cap and copies input on empty or unterminated outputs. Peers use recorded predictions.",
        "table": order,
        "official": scores,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.predictions, args.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2)
        writer.write("\n")
    print(result["ordering"])
    print("model                  clean/184  edits/190  sum  damage/374  words lost")
    for row in result["table"]:
        print(
            f"{row['name']:<22} {row['clean']:>9} {row['edits']:>10} "
            f"{row['clean_plus_edits']:>4} {row['damage']:>11} {row['words_lost']:>11}"
        )
    print(json.dumps(result["candidate"]))


if __name__ == "__main__":
    main()
