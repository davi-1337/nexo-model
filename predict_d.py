"""Batch generation. Inputs are immutable and never include labels in prompts."""

import argparse
import json
import time

from mlx_lm.generate import batch_generate

from train_d import BASE, BASE_SHA, OUT, cleanup, digest, load, mx, prefix


def predict(model, tok, pairs):
    prompts = [prefix(tok, s) for _, s in pairs]
    budgets = [max(384, len(p) + 128) for p in prompts]
    response = batch_generate(
        model,
        tok,
        prompts,
        max_tokens=budgets,
        prefill_batch_size=4,
        completion_batch_size=12,
        prefill_step_size=512,
        return_token_ids=True,
        verbose=True,
    )
    print(
        "generated",
        len(prompts),
        "at cap",
        sum(len(ids) >= n for ids, n in zip(response.token_ids, budgets, strict=True)),
    )
    return [
        {"id": k, "text": text.strip()}
        for (k, _), text in zip(pairs, response.texts, strict=True)
    ]


def run(split, expected):
    if (
        digest(BASE / "model.safetensors") != BASE_SHA
        or digest(OUT / "adapters.safetensors") != expected
    ):
        raise ValueError("Unexpected weights")
    config = "4c5d985c2acb8768a13e5192e1af5b65fde2adaaa79308e5a5fdf3f1c9966cf8"
    if digest(OUT / "adapter_config.json") != config:
        raise ValueError("Unexpected adapter configuration")
    model, tok = load(str(BASE), adapter_path=str(OUT))
    if split == "dev":
        rows = cleanup.read_train()[1]
    else:
        from external.evaluate import records

        rows = records("heldout-374.jsonl")
    pairs = [(r["id"], r["input"]) for r in rows]
    t = time.perf_counter()
    outputs = predict(model, tok, pairs)
    assert len({x["id"] for x in outputs}) == len(pairs)
    path = OUT / (split + ".jsonl")
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in outputs)
    )
    print(
        split,
        len(outputs),
        "elapsed",
        time.perf_counter() - t,
        "peakGB",
        mx.get_peak_memory() / 1e9,
        "SHA",
        digest(path),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "heldout"])
    parser.add_argument("frozen")
    args = parser.parse_args()
    if args.split == "dev" and (OUT / "defer-dev").exists():
        print("Development generation deferred")
    else:
        run(args.split, args.frozen)
