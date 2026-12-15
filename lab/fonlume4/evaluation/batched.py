"""Paired four-bit MLX text evaluation, with one recurrent cache per logical layer."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import mac

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import editor_core as core
from choose import choose


def selected(root):
    if (root / "report.json").exists():
        run = choose("editor", [root])["runs"][0]
        return root / str(run["step"]), False, run["files"]
    if mac.file_digest(root / "adapters.safetensors") != core.C4:
        raise ValueError("Unrecognized previous model")
    names = ("adapters.safetensors", "adapter_config.json")
    return root, True, {n: mac.file_digest(root / n) for n in names}


def assemble(base, folder, old):
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters
    from mlx_lm.utils import load_model
    from model_layers import Router, editor
    from transformers import LlamaTokenizer

    cfg = json.loads((folder / "adapter_config.json").read_text())
    if cfg.get("fine_tune_type") == "dense_delta":
        model, tok, router = editor(base, folder, lambda _: None)
        return model, tok, router
    expected = dict(core.CONFIG)
    if old:
        expected["num_layers"] = 4
        expected["lora_parameters"] = {
            **core.CONFIG["lora_parameters"],
            "keys": ["self_attn.q_proj", "self_attn.v_proj"],
        }
    if expected != cfg:
        raise ValueError("Unexpected LoRA layout")
    model, _ = load_model(base, trust_remote_code=False)
    load_adapters(model, str(folder))
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    tok = LlamaTokenizer.from_pretrained(base, local_files_only=True)
    return model, tok, None if old else Router(folder)


def batches(rows, tok, previous, task, max_batch):
    data = []
    for uid, record in rows.items():
        text = record["input"]
        head = core.prompt(text, core.PREVIOUS if previous else core.PROMPT)
        ids = tok.encode(head, add_special_tokens=False)
        if ids.count(166101) != 2 or len(ids) > 3968:
            raise ValueError("Unsafe tokenization")
        data.append((uid, text, ids))
    data.sort(key=lambda b: len(b[2]))
    start = 0
    while start < len(data):
        end = start + 1
        while (
            end < len(data)
            and end - start < max_batch
            and (end - start + 1) * len(data[end][2]) <= 8192
        ):
            end += 1
        longest = len(data[end - 1][2])
        cap = (
            256
            if task == "kanso"
            else min(4096 - longest, max(128, min(2048, longest + 64)))
        )
        yield data[start:end], cap
        start = end


def finish(uid, source, raw, probs, ended, n_tokens):
    if probs is None:
        direct = raw.strip() if ended and raw.strip() else source
        text, action = direct, "generate"
    else:
        direct = raw if ended else source
        text, action = core.resolve(source, raw, probs, ended)
    return {
        "id": uid,
        "output": text,
        "direct": direct,
        "action": action,
        "complete": ended,
        "tokens": n_tokens,
    }


def decode(runner, batch, cap):
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache

    model, tok, router = runner
    width = max(len(r[-1]) for r in batch)
    padding = [width - len(x[-1]) for x in batch]
    inputs = mx.array([[0] * n + row[2] for row, n in zip(batch, padding, strict=True)])
    if len(model.make_cache()) != 44:
        raise ValueError("Expected two loops of 22 layers")
    cache = [BatchKVCache(padding) for _ in range(44)]
    done = [False] * len(batch)
    values = [[] for _ in batch]
    probs = [None] * len(batch)
    for step in range(cap):
        states = model.model(inputs, cache=cache)[:, -1, :]
        if step == 0 and router is not None:
            feat = mx.fast.layer_norm(
                states.astype(mx.float32), weight=None, bias=None, eps=1e-5
            )
            probs = mx.softmax(feat @ router.weight.T + router.bias, axis=-1).tolist()
        inputs = mx.argmax(model.lm_head(states), axis=-1).reshape(-1, 1)
        for i, t in enumerate(inputs.flatten().tolist()):
            if done[i]:
                continue
            if t == 166101:
                done[i] = True
            else:
                values[i].append(t)
        if all(done):
            break
    return [
        finish(uid, src, tok.decode(ids, skip_special_tokens=False), p, ended, len(ids))
        for (uid, src, _), ids, p, ended in zip(batch, values, probs, done, strict=True)
    ]


def store(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in data:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    tmp.replace(path)


def evaluate(args):
    sys.path.insert(0, str(args.demo.resolve()))
    weights, old, files = selected(args.weights)
    suite = args.test
    rows = mac.pinned(suite)
    identity = {
        "task": suite,
        "base": mac.file_digest(args.base / "model.safetensors"),
        "tokenizer": mac.file_digest(args.base / "tokenizer.json"),
        "inputs": mac.LOCK[suite],
        "weights": files,
        "demo": mac.sha(args.demo / "model_layers.py"),
        "previous": old,
        "runner": mac.sha(Path(__file__)),
        "policy": mac.sha(Path(core.__file__)),
        "batch": args.batch,
        "max_prompt_slots": 8192,
        "versions": {
            k: importlib.metadata.version(k) for k in ("mlx", "mlx-lm", "transformers")
        },
    }
    dest = args.out / (suite + "-batches")
    mac.bind(dest, identity)
    runner = assemble(args.base.resolve(), weights.resolve(), old)
    begin = time.perf_counter()
    results = []
    for i, (batch, cap) in enumerate(batches(rows, runner[1], old, suite, args.batch)):
        path = dest / f"{i:04d}.jsonl"
        if path.is_file():
            saved = core.jsonlines(path)
        else:
            saved = decode(runner, batch, cap)
            store(path, saved)
        if [r["id"] for r in saved] != [r[0] for r in batch]:
            raise ValueError("Incomplete or mismatched batch")
        results.extend(saved)
        print(
            suite,
            len(results),
            "/",
            len(rows),
            round(time.perf_counter() - begin, 2),
            flush=True,
        )
    if len(results) != len(rows) or set(rows) != {r["id"] for r in results}:
        raise ValueError("Mismatched outputs")
    store(args.out / (suite + ".details"), results)
    for field, suffix in [("output", ""), ("direct", "-direct")]:
        if field == "direct" and old:
            continue
        store(
            args.out / (suite + suffix + ".pred"),
            [{"id": r["id"], "output": r[field]} for r in results],
        )
    print("Cap fallbacks", sum(not r["complete"] for r in results), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test", choices=mac.LOCK)
    cli.add_argument("--batch", type=int, default=24)
    for k in ("base", "weights", "demo", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    if not 1 <= args.batch <= 32:
        cli.error("Expected 1 to 32 rows per batch")
    evaluate(args)
