"""Offline text and speech probes for a fixed DizFIO B export. Run at repository root."""

from collections import Counter
from hashlib import file_digest
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
import sys

from rapidfuzz.distance import Levenshtein

ROOT = Path(".local/external")
FROZEN = "c512d5a5d9d7ca86eac6902d5de58fce4c36273b9f932f2e24d07fa987826d15"
CLEANUP = "https://raw.githubusercontent.com/AbhishekBarali/dictation-cleanup-dataset/a587a62960bc40b24c717c2524d03062c9208ffa/"
AASR = "https://huggingface.co/datasets/Andrew0425/AASR-Bench/resolve/802577d4ee1424653b0152e9e37b7b4a1fa5efbf/"
TARSILA = "https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/resolve/2785788cf674adc35caf83c297942dab3592a1b8/"
FILES = {
    "score_comparison.py": (CLEANUP + "scoring/score_comparison.py", "11348bdb77554274b8edaced8277e0a7712963bbf69f689ee3ae6a06aa10b8da"),
    "classify_diff.py": (CLEANUP + "scoring/classify_diff.py", "f88c701cc960a2606d880d97e6d8b007d81c1fa473916ac7211cba4e89f431ca"),
    "heldout-374.jsonl": (CLEANUP + "heldout-374.jsonl", "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4"),
    "aasr-benchmark.jsonl": (AASR + "data/benchmark.jsonl", "09ea7a9977b9e6633ca1c8e1cb3f5e717f5c35b5364d8355ba37d92eff92eecc"),
    "aasr-sums": (AASR + "metadata/sha256sums.txt", "5e20ca82e2ebe8970dc90f7c681b7f39fd7a64b9bc1bcd0417eb2054f2f9410c"),
}


# Recorded predictions, evaluated using the same grader as our local output.
PEERS = {
    "flow-ft": "9a8133ddbf40e5e34cb1aaf970bdd772eccfeaed02c90d791ce1573f4d93878a",
    "gemma4-e2b": "6b624977e9edde0ee132ffe49e77c07ecfa605f56d1c081bd4c9a12fe81cacaf",
    "qwen35-08b-base": "67e8b17712dbc0dac7c7b32a9043b4177cc06c5b25a4b0b3e64a63295a3859c7",
    "qwen35-9b": "c2253dab7f51aee5283e292d24200eebeded2214731308202ace48082d4821e9",
    "s1-mini-ours": "a650f9a423da30fd31875bb99c7c50815f6ed4df5a49198832bc85f751d498bb",
    "s1-mini-own": "e353f8d093e38fb27422f5e1e40f6f20c817404f6b708bd87865448ec61ff70c",
    "sotto-lfm25-ours": "abec0cb6d313e6eca7bc1e30e454ce2af4466ba2efd07d12ec3ce712960a7c4a",
    "sotto-lfm25-own": "bac7678c2e700b9746eeac198899441375b615fdde2edb20aaac1468f7f76587",
}
for key, sha in PEERS.items():
    path = "model-outputs/heldout-374/" + key + ".jsonl"
    FILES[f"compare/{key}.jsonl"] = (CLEANUP + path, sha)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def checked(name, fetch=False):
    url, sha = FILES[name]
    path = ROOT / name
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".partial")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", partial], check=True)
        if digest(partial) != sha:
            raise ValueError("Download hash failed for " + name)
        partial.rename(path)
        return path
    if digest(path) != sha:
        raise ValueError("Hash failed for " + name)
    return path


def editor():
    source = Path(".local/v2/risk/Dizfio.swift")
    if digest(source) != FROZEN:
        raise ValueError("Unexpected model. Regenerate with make dizfio")
    subprocess.run(["swiftc", "-O", source, "portable/risk/main.swift", "-o", ROOT / "editor"], check=True)


def predict(inputs, command=None):
    blob = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inputs)
    stream = subprocess.check_output(command or [ROOT / "editor"], input=blob, text=True)
    outputs = [json.loads(x) for x in stream.split("\n") if x]
    if not all(isinstance(x.get("text"), str) and isinstance(x.get("review"), bool) for x in outputs):
        raise ValueError("Invalid prediction schema")
    if len(outputs) != len(inputs):
        raise ValueError("Incomplete batch")
    return outputs


def records(name):
    return [json.loads(line) for line in checked(name).read_text().splitlines() if line.strip()]


def cleanup(extra=()):
    rows = records("heldout-374.jsonl")
    if len(set(r["id"] for r in rows)) != 374 or sum(r["input"] == r["expected"] for r in rows) != 184:
        raise ValueError("Unexpected data scope")
    inputs = [x["input"] for x in rows]
    models = [("DizFIO B", None), *extra]
    args = [sys.executable, "-B", checked("score_comparison.py"), "--set", checked("heldout-374.jsonl")]
    checked("classify_diff.py")
    for label, command in models + [("Copy", [])]:
        if label == "Copy":
            predictions = inputs
        else:
            outputs = predict(inputs, command)
            predictions = [x["text"] for x in outputs]
            print(label, "review requests", sum(x["review"] for x in outputs), flush=True)
        path = ROOT / (label.replace(" ", "_") + ".jsonl")
        path.write_text("".join(json.dumps({"id": r["id"], "output": t}) + "\n"
                                for r, t in zip(rows, predictions, strict=True)))
        args += ["--label", label, "--outputs", path]
    for key in PEERS:
        args += ["--label", key, "--outputs", checked(f"compare/{key}.jsonl")]
    raw = subprocess.check_output(args + ["--json"])
    (ROOT / "scores.json").write_bytes(raw)
    print("system / retained of 184 / edited correctly of 190 / damaged of 374")
    for name, result in json.loads(raw).items():
        if result["scored"] != 374 or result["missing"]:
            raise ValueError("Incomplete grading")
        print(name, result["passthrough"]["hits"], result["edit"]["hits"], result["damage"]["rows"])


def distance(pairs):
    return round(sum(Levenshtein.distance(x, ref) / max(1, len(ref)) for x, ref in pairs) / len(pairs), 6)


def compare(rows, inputs, command=None):
    out = predict(inputs, command)
    targets = [r["clean"] for r in rows]
    result = {"n": len(out), "review": sum(x["review"] for x in out)}
    for label, texts in [("input", inputs), ("edited", [x["text"] for x in out])]:
        pairs = list(zip(texts, targets, strict=True))
        result[label] = {"exact": sum(x == ref for x, ref in pairs), "distance": distance(pairs)}
    return result


def aasr_text(extra=()):
    data = records("aasr-benchmark.jsonl")
    if Counter(x["language"] for x in data) != {"en": 407, "zh": 510}:
        raise ValueError("Unexpected language mix")
    for lang in ["en", "zh"]:
        rows = [r for r in data if r["language"] == lang]
        for name, command in [("DizFIO B", None), *extra]:
            print("AASR oral", lang, name, compare(rows, [r["oral"] for r in rows], command), flush=True)


def aasr_audio():
    used = Counter()
    for r in records("aasr-benchmark.jsonl"):
        if r["language"] != "en" or used[r["scene"]] >= 5:
            continue
        used[r["scene"]] += 1
        yield r


def fetch_en():
    sums = {name: digest for digest, name in (line.split(maxsplit=1) for line in checked("aasr-sums").read_text().splitlines())}
    for i, r in enumerate(aasr_audio()):
        key = "data/" + r["audio"]
        if not re.fullmatch(r"data/audio/[\w.-]+\.wav", key):
            raise ValueError(key)
        FILES[f"en-{i}.wav"] = (AASR + key, sums[key])
    if len([k for k in FILES if k.startswith("en-")]) != 40:
        raise ValueError("Expected 40 English recordings")


SHARD = "test-00000-of-00017.parquet"
FILES[SHARD] = (TARSILA + "data/" + SHARD, "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804")
PRED = "https://media.githubusercontent.com/media/nilc-nlp/tarsila-asr/2996a60ca6ba17064eb508f0f010405030979f71/h100/"
TEST_INDEX = "tarsila-asr-index.csv"
TARSILA_OUTPUTS = {
    "sidleal__whisper-tarsila-asr-large3-v1-75k.csv": "4ae02f50cd7d5a6ecdd8401526fe5c01eec0be276156915ea96dc488a4ba315d",
    "openai__whisper-large-v3.csv": "dc042d9cf7d3b9162a9676e22d0a9bc94d83fb69d8af1c90dca9caf24189a647",
}
FILES["index.csv"] = (PRED + TEST_INDEX, "a601335a1802fa46fda19a176150f598964c42bb488a657e43ab1b9c5455dbfa")
for name, sha in TARSILA_OUTPUTS.items():
    FILES[name] = (PRED + name, sha)
SPEECH = {
    "pt": ("ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb", ["--small"]),
    "en": ("60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe", []),
}


def replay(exe, code, payload):
    wav = ROOT / "clip.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-ac", "1",
                    "-ar", "16000", "-map_metadata", "-1", "-c:a", "pcm_s16le", wav],
                   input=payload, check=True)
    sha, options = SPEECH[code]
    try:
        run = subprocess.run([exe, code, wav, "--final-only", *options], capture_output=True, text=True)
        row = json.loads(run.stdout)
        if not row["final"] or row["model"] != sha or row["language"] != code or row["cpu"]:
            raise ValueError("Unrecognized replay")
        if run.returncode != (1 if not row["asr"] else 0):
            raise RuntimeError("Recognition failed")
        return row["asr"]
    finally:
        wav.unlink(missing_ok=True)


def word_errors(targets, inputs):
    def words(text):
        return re.findall(r"\w+", text.casefold())
    pairs = [(words(ref), words(src)) for ref, src in zip(targets, inputs, strict=True)]
    if any(not a for a, _ in pairs):
        raise ValueError("Unexpected empty reference")
    errors = [Levenshtein.distance(ref, src) for ref, src in pairs]
    total = sum(len(ref) for ref, _ in pairs)
    return {"errors": sum(errors), "words": total,
            "micro": round(sum(errors) / total, 6),
            "macro": round(sum(e / len(ref) for e, (ref, _) in zip(errors, pairs)) / len(pairs), 6)}


def pt_group():
    import pyarrow.parquet as pq
    data = pq.ParquetFile(checked(SHARD)).read_row_group(0).to_pylist()
    if len(data) != 100 or not all(x["origin"] == "nurcsp" for x in data):
        raise ValueError("Unexpected first group")
    return data


def published_speech():
    def first_group(name):
        with checked(name).open(newline="") as f:
            return list(islice(csv.DictReader(f), 100))
    data = pt_group()
    index = first_group("index.csv")
    for row, entry in zip(data, index, strict=True):
        if row["text"] != entry["ref"] or abs(row["duration"] - float(entry["duration"])) > 0.001:
            raise ValueError("Reference does not match")
    for name in TARSILA_OUTPUTS:
        predictions = first_group(name)
        if [x["idx"] for x in index] != [x["idx"] for x in predictions]:
            raise ValueError("Unaligned published output")
        print(name, word_errors([r["text"] for r in data], [x["out"] for x in predictions]))


def speech(exe, code):
    if code == "pt":
        data = pt_group()
        clips = (x["audio"]["bytes"] for x in data)
        targets = [x["text"] for x in data]
    else:
        fetch_en()
        data = list(aasr_audio())
        clips = (checked(f"en-{i}.wav").read_bytes() for i in range(len(data)))
        targets = [x["clean"] for x in data]
    inputs = []
    for recording in clips:
        inputs.append(replay(exe, code, recording))
        if len(inputs) % 10 == 0:
            print(code, "processed", len(inputs), flush=True)
    out = predict(inputs)
    if code == "en":
        print("AASR en audio", compare(data, inputs))
    print(code, "clips", len(inputs), "empty", inputs.count(""), "review", sum(x["review"] for x in out))
    print("ASR", word_errors(targets, inputs))
    print("ASR + DizFIO B", word_errors(targets, [x["text"] for x in out]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch-text", "fetch-audio", "text", "pt", "en", "published-pt"])
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--candidate", type=Path, help="Optional Python JSONL editor with infer and all modes")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.candidate and args.action != "text":
        parser.error("additional model accepts text only")
    if args.action.startswith("fetch"):
        for key in list(FILES):
            if key not in {SHARD, "index.csv", *TARSILA_OUTPUTS} or args.action == "fetch-audio":
                checked(key, fetch=True)
        if args.action == "fetch-audio":
            fetch_en()
            for key in FILES:
                if key.startswith("en-"):
                    checked(key, fetch=True)
    elif args.action == "published-pt":
        published_speech()
    else:
        editor()
        if args.action == "text":
            extra = []
            if args.candidate:
                if digest(args.candidate) != "8941c9bd22c6f409ef45313d81e1cddf8a0472969df8fbf0642984fcef59be6c":
                    raise ValueError("Expected the frozen cleanup.py")
                if digest(Path(".local/c/gate.json")) != "e3ae20efc9bfb1458f21901b871ab194a4212c09110c9b91ebbd73ea129dca80":
                    raise ValueError("Expected the frozen DizFIO C gate")
                extra = [("DizFIO C", [sys.executable, args.candidate, "infer"]),
                         ("Ungated", [sys.executable, args.candidate, "all"])]
            cleanup(extra)
            aasr_text(extra)
        else:
            if not args.replay:
                parser.error("provide --replay pointing to a built speech CLI")
            speech(args.replay, args.action)
