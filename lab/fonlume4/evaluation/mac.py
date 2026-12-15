"""Replay a pinned text suite on the demo's MLX model and record private predictions.

Run from the model repository with the demo's interpreter. See README.md.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from prepare import CACHE, EXPECTED, checked, read, sha

LOCK = {
    "dc": "b578b8baf0bee73598446628de66a1bf4b7d4dd428ab2f64e244baac07ef0a89",
    "kanso": "19b60c90fc44f00b45a8451906f56c0c34122b0e8712a6f56a956c980802c096",
    "transfer": "79f1ca371ac68efe477e7b690fd3672b74634b0fffdd4f036fd2806f2c2c9643",
}
TOKENIZER = "91f4aec9f1fafb9924659bc3d843130bd3b092418327f31a998156aa07aa44b7"
ORIGINAL = "https://huggingface.co/Nanbeige/Nanbeige4.3-3B/resolve/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12/tokenizer_config.json"
SEED = 4029
WINDOWS = (0, 5, 10, 16, 20)
WARM = "the draft is ready"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(test):
    path = CACHE / (test + "-inputs.jsonl")
    if sha(path) != LOCK[test]:
        raise ValueError("Changed inputs")
    rows = read(path)
    if len(rows) != EXPECTED[test] or any(
        set(v) != {"id", "input"} for v in rows.values()
    ):
        raise ValueError("Expected only test IDs and inputs")
    return rows


def template(fetch=False):
    """Restore only the original chat template omitted from the MLX conversion."""
    path = CACHE / "upstream-tokenizer.json"
    if fetch and not path.exists():
        from urllib.request import urlopen

        with urlopen(ORIGINAL, timeout=40) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != TOKENIZER:
            raise ValueError("Unknown upstream tokenizer")
        path.write_bytes(data)
    if not path.is_file() or sha(path) != TOKENIZER:
        raise ValueError("Re-run with --fetch-template for the pinned tokenizer")
    return json.loads(path.read_bytes())["chat_template"]


def prompt():
    code = ast.parse(checked("kanso/scripts/run_models.py").read_text())
    return next(
        ast.literal_eval(n.value)
        for n in code.body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "SYSTEM_PROMPT"
    )


def spec(args):
    modules = ["model_layers.py", "inference.py", "rewrite_engine.py"]
    files = ["router.safetensors", "adapter_config.json", "adapters.safetensors"]
    backbone = sorted(args.base.glob("*.safetensors")) + [
        args.base / f
        for f in ("config.json", "tokenizer_config.json", "tokenizer.json")
    ]
    if len(backbone) <= 3:
        raise ValueError("Missing MLX base")
    return {
        "task": args.test,
        "mode": args.mode,
        "limit": args.limit,
        "windows": list(WINDOWS) if args.mode == "speed" else None,
        "seed": SEED,
        "test_sha256": LOCK[args.test],
        "runner_sha256": file_digest(Path(__file__)),
        "demo": {name: file_digest(args.demo / name) for name in modules},
        "base": {p.name: file_digest(p) for p in backbone},
        "weights": {name: file_digest(args.weights / name) for name in files},
        "system": platform.mac_ver()[0],
        "processor": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("mlx", "mlx-lm", "transformers", "numpy")
        },
        "template_sha256": TOKENIZER if args.mode == "benchmark" else None,
        "kanso_prompt": prompt() if args.mode == "benchmark" else None,
    }


def bind(folder, identity):
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "replay.json"
    if config.exists():
        if json.loads(config.read_text()) != identity:
            raise ValueError("Replay settings changed. Choose another output folder.")
    else:
        if any(folder.iterdir()):
            raise ValueError("Expected a fresh replay folder")
        config.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def matched(engine, instruction):
    """Keep the fixed prompt, flags and wrapper removal of the benchmark runner."""
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    if engine.editor.policy in {"late", "split"}:
        raise ValueError("This replay requires shared offsets")
    sampler = make_sampler(temp=0)
    upstream = template()

    def generate(source, cap=256):
        start = time.perf_counter()
        template = engine.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": source},
            ],
            chat_template=upstream,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        mx.reset_peak_memory()
        chunks = []
        first = last = None
        for part in stream_generate(
            engine.editor._target,
            engine.tokenizer,
            prompt=template,
            sampler=sampler,
            max_tokens=cap,
        ):
            if first is None:
                first = time.perf_counter() - start
            chunks.append(part.text)
            last = part
        raw = "".join(chunks)
        text = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()
        return {
            "output": text,
            "seconds": time.perf_counter() - start,
            "first_token_seconds": first,
            "generation_tokens": last.generation_tokens if last else 0,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "finish_reason": last.finish_reason if last else "empty",
        }

    generate(WARM, 32)
    return generate


def native(engine, text, window, direct):
    start = time.perf_counter()
    result = engine.rewrite(text, window=window, direct=direct)
    return {
        "output": result,
        "seconds": time.perf_counter() - start,
        "action": (engine.last_decision or {}).get("action", "direct"),
        **engine.decode_stats,
    }


def order(n):
    items = list(WINDOWS)
    random.Random(SEED + n).shuffle(items)
    return items


def speed(engine, source, n):
    reports = {}
    for window in order(n):
        rec = native(engine, source, window, True)
        text = rec.pop("output")
        rec["digest"] = hashlib.sha256(text.encode()).hexdigest()
        reports[str(window)] = rec
    return {"windows": reports}


def profile(rows):
    import numpy as np

    summary = {}
    for window in WINDOWS:
        items = [r["windows"][str(window)] for r in rows]
        times = np.array([x["seconds"] for x in items])
        summary[str(window)] = {
            "n": len(items),
            "identical_to_serial": sum(
                x["digest"] == r["windows"]["0"]["digest"]
                for x, r in zip(items, rows, strict=True)
            ),
            "p50_ms": float(np.median(times) * 1000),
            "p95_ms": float(np.quantile(times, 0.95) * 1000),
            "total_s": float(times.sum()),
            **{
                k: sum(x[k] for x in items)
                for k in ("calls", "proposed", "accepted", "emitted")
            },
            "fallbacks": sum(x["action"] == "review" for x in items),
        }
    return summary


def execute(args):
    import mlx.core as mx
    import numpy as np

    sys.path.insert(0, str(args.demo.resolve()))
    from inference import WINDOW, Engine
    from model_layers import editor

    rows = list(pinned(args.test).values())[: args.limit]
    identity = spec(args)
    bind(args.out, identity)
    target = args.out / ("speed.jsonl" if args.mode == "speed" else args.test + ".pred")
    saved = list(read(target).values()) if target.exists() else []
    done = len(saved)
    if [r["id"] for r in saved] != [r["id"] for r in rows[:done]]:
        raise ValueError("Expected an exact prediction prefix")
    if done < len(rows):
        # Load the editor only. Use the same native model and decoder as the demo.
        engine = Engine.__new__(Engine)
        engine.emit = lambda event: None
        start = time.perf_counter()
        engine.editor, engine.tokenizer, engine.router = editor(
            args.base.resolve(), args.weights.resolve(), engine.emit
        )
        print("Loaded in", round(time.perf_counter() - start, 2), "seconds", flush=True)
        if args.mode == "benchmark":
            decode = matched(engine, identity["kanso_prompt"])
        else:
            for width in WINDOWS if args.mode == "speed" else [WINDOW]:
                native(engine, WARM, width, True)
        mx.reset_peak_memory()
        with target.open("a") as stream:
            for n, row in enumerate(rows[done:], done):
                text = row["input"]
                if args.mode == "benchmark":
                    record = decode(text)
                elif args.mode == "speed":
                    record = speed(engine, text, n)
                else:
                    record = native(engine, text, WINDOW, False)
                record["id"] = row["id"]
                print(
                    json.dumps(record, ensure_ascii=False, allow_nan=False),
                    file=stream,
                    flush=True,
                )
                saved.append(record)
                if (n + 1) % 25 == 0 or n + 1 == len(rows):
                    print("Complete", n + 1, "of", len(rows), flush=True)
    if args.mode == "speed":
        summary = profile(saved)
    else:
        timings = [r["seconds"] for r in saved]
        summary = {
            "n": len(saved),
            "p50_ms": float(np.median(timings) * 1000),
            "p95_ms": float(np.quantile(timings, 0.95) * 1000),
            "total_s": float(sum(timings)),
            "capped_or_review": sum(
                r.get("finish_reason") == "length" or r.get("action") == "review"
                for r in saved
            ),
        }
    result = {"spec": identity, "results": summary, "predictions_sha256": sha(target)}
    (args.out / "profile.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test", choices=LOCK)
    cli.add_argument("mode", choices=("native", "benchmark", "speed"))
    for key in ("out", "demo", "weights", "base"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--limit", type=int, help="Write a separate pilot run")
    cli.add_argument("--fetch-template", action="store_true")
    args = cli.parse_args()
    if args.mode == "benchmark":
        template(args.fetch_template)
    if args.mode == "benchmark" and args.test != "kanso":
        cli.error("The fixed benchmark chat template is specific to Kanso")
    if args.limit is not None and not 0 < args.limit <= EXPECTED[args.test]:
        cli.error("Invalid prefix limit")
    execute(args)
