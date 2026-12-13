"""Run the released D adapter on both immutable UtterMark text tracks offline."""

import argparse
import json
import random
import time
from pathlib import Path

from mlx_lm import stream_generate

from release_d import STAGE, verify
from train_d import BASE, load, prefix
from uttermark_run import GERMAN, HARDWARE, PUBLIC, ROOT, check, hashfile

HUB = "c822f6cb0f95de2dd76b9c5321e0188fd445808d"
BUNDLE = "7198f15ead127db3b6ad929acfa9e436bf8291d746adb2ad82a449ed198fe887"


def inputs(data, german):
    path = data / ("de.jsonl" if german else "bench.jsonl")
    check(path, GERMAN if german else PUBLIC)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    pairs = [(r["id"], r["verbatim"]) for r in rows]
    if len(pairs) != (34 if german else 102) or len(dict(pairs)) != len(pairs):
        raise ValueError("Unexpected row count or duplicate ID")
    random.Random(1337).shuffle(pairs)
    return pairs


def decode(model, tok, s):
    ids = prefix(tok, s)
    pieces = []
    for step in stream_generate(
        model, tok, prompt=ids, max_tokens=max(384, len(ids) + 128)
    ):
        pieces.append(step.text)
    return (
        "".join(pieces).strip(),
        step.finish_reason == "length",
        step.generation_tokens,
    )


def track(model, tok, pairs, dest):
    decode(model, tok, "I agreed.")
    out = {}
    capped = 0
    longest = 0
    for key, s in pairs:
        start = time.perf_counter()
        text, hit, count = decode(model, tok, s)
        out[key] = {
            "text": text,
            "review": False,
            "ms": (time.perf_counter() - start) * 1000,
        }
        capped += hit
        longest = max(longest, count)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "dizfio-d.json"
    path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    meta = {
        "name": "DizFIO D",
        "source": "https://huggingface.co/davia1337/DizFIO/tree/" + HUB,
        "revision": HUB,
        "hardware": HARDWARE,
        "sha256": hashfile(path),
        "method": "Released English LoRA on Qwen2.5 1.5B int4. MLX-LM 0.32.2, greedy batch one, D training prompt, max(384, prompt tokens + 128), no review.",
    }
    (dest / "dizfio-d.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        dest, len(out), "cap hits", capped, "longest", longest, "digest", meta["sha256"]
    )


def run(data, folder):
    check(folder / "SHA256SUMS", BUNDLE)
    verify(folder)
    core = inputs(data, False)
    german = inputs(data, True)
    model, tok = load(str(BASE), adapter_path=str(folder))
    track(model, tok, core, ROOT / "uttermark")
    track(model, tok, german, ROOT / "uttermark-de")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path, help="UtterMark data folder")
    cli.add_argument("--folder", type=Path, default=STAGE)
    args = cli.parse_args()
    run(args.data, args.folder)
