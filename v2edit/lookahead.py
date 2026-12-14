"""Draft from the dictated string, check every token against Nanbeige's causal logits."""

import argparse
import math
import sys
import time

from .nanbeige import (
    LIMIT,
    OUT,
    open_model,
    prefix,
    read,
    score,
    suggest,
    verify,
    write,
)


def draft(source, emitted, window):
    if not emitted:
        return source[:window]
    for length in range(min(8, len(emitted)), 0, -1):
        suffix = emitted[-length:]
        for end in range(len(source), length - 1, -1):
            if source[end - length : end] == suffix:
                return source[end : end + window]
    return []


def accept(proposal, greedy):
    if len(greedy) != len(proposal) + 1:
        raise ValueError("Missing verifier logits")
    for i, token in enumerate(proposal):
        if token != greedy[i]:
            return greedy[: i + 1], len(proposal) - i
    return greedy, 0


def preview(model, tok, text, window=16, *, instruction=None, budget=LIMIT):
    import mlx.core as mx
    from mlx_lm.models.cache import trim_prompt_cache

    try:
        pending = (
            prefix(tok, text, instruction, budget, 1536)
            if instruction
            else prefix(tok, text)
        )
    except ValueError:
        return text
    cache = model.make_cache()
    joined = tok.encode(tok.decode(pending) + text, add_special_tokens=False)
    source = joined[len(pending) :] if joined[: len(pending)] == pending else []
    output = []
    while len(output) < budget:
        block = draft(source, output, min(window, budget - len(output) - 1))
        ids = mx.array([pending + block])
        states = model.model(ids, cache=cache)
        scores = model.lm_head(states[:, -(len(block) + 1) :])
        greedy = mx.argmax(scores, axis=-1)[0].tolist()
        keep, rewind = accept(block, greedy)
        if rewind and trim_prompt_cache(cache, rewind) != rewind:
            raise ValueError("Unexpected cache length")
        if tok.eos_token_id in keep:
            output.extend(keep[: keep.index(tok.eos_token_id)])
            return tok.decode(output).strip() or text
        output.extend(keep)
        pending = [keep[-1]]
    return text


def run(model, tok, profile):
    rows = read("test")
    funcs = [suggest, preview]
    texts = [[], []]
    latency = [[], []]
    for f in funcs:
        f(model, tok, "Um teste.")
    for i, r in enumerate(rows):
        for j in (i % 2, 1 - i % 2):
            start = time.monotonic()
            result = funcs[j](model, tok, r["input"])
            latency[j].append((time.monotonic() - start) * 1000)
            texts[j].append(result)
        if i % 12 == 11:
            print(i + 1, [round(sum(s) / len(s)) for s in latency], flush=True)
    result = {
        "profile": profile,
        "window": 16,
        "disagreements": [
            r["id"] for r, a, b in zip(rows, *texts, strict=True) if a != b
        ],
    }
    for f, preds, ms in zip(funcs, texts, latency, strict=True):
        result[f.__name__] = {
            "score": score(rows, preds),
            "ms": {
                str(p): round(sorted(ms)[math.ceil(len(ms) * p / 100) - 1], 2)
                for p in (50, 95, 99)
            },
            "elapsed_s": sum(ms) / 1000,
        }
    write(OUT / f"lookahead-{profile}.json", result)
    write(
        OUT / f"timings-{profile}.json",
        [
            {"id": r["id"], "serial": a, "preview": b, "ms": [u, v]}
            for r, a, b, u, v in zip(rows, *texts, *latency, strict=True)
        ],
    )
    print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("bench", "suggest"))
    p.add_argument("--profile", choices=("compact", "tuned"), default="tuned")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    if args.extended:
        from .nanbeige import extended

        extended()
    verify()
    m, t = open_model(args.profile)
    if args.stage == "bench":
        run(m, t, ("n2-" if args.extended else "") + args.profile)
    else:
        for line in sys.stdin:
            print(preview(m, t, line.rstrip("\n")), flush=True)


if __name__ == "__main__":
    main()
