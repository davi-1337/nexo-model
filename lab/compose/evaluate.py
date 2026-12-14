"""Paired comparison on the C1 development situations with no hidden reference in decoding."""

import json
import os
import shutil
import statistics
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from data import split
from rapidfuzz.distance import Levenshtein
from train import OUT, base, n, prefix

from v2edit.lookahead import accept, draft, preview
from v2edit.metrics import score
from v2edit.review import review


def generate(m, t, text, budget=288, serial=False):
    import mlx.core as mx
    from mlx_lm.models.cache import trim_prompt_cache

    pending = prefix(t, text)
    if len(pending) + budget > 1536:
        return text, True
    source = t.encode(text, add_special_tokens=False)
    cache = m.make_cache()
    output = []
    while len(output) < budget:
        proposal = draft(
            source, output, min(budget - len(output) - 1, 0 if serial else 16)
        )
        states = m.model(mx.array([pending + proposal]), cache=cache)
        logits = m.lm_head(states[:, -(len(proposal) + 1) :])
        greedy = mx.argmax(logits, axis=-1)[0].tolist()
        keep, rewind = accept(proposal, greedy)
        if rewind and trim_prompt_cache(cache, rewind) != rewind:
            raise ValueError("Unexpected cache position")
        if 166101 in keep:
            output.extend(keep[: keep.index(166101)])
            result = t.decode(output).strip()
            return result or text, not result
        output.extend(keep)
        pending = keep[-1:]
    return text, True


def summarize(rows, guesses, times):
    subset = [
        (r["target"], g)
        for r, g in zip(rows, guesses, strict=True)
        if r["input"] != r["target"]
    ]
    distances = [Levenshtein.distance(t, g) / max(len(t), 1) for t, g in subset]
    return {
        **score(rows, guesses),
        "median_edit_only": round(statistics.median(distances), 5),
        "mean_edit_only": round(statistics.mean(distances), 5),
        "warm_ms": round(statistics.median(times), 2) if times else None,
    }


def main():
    import mlx.core as mx

    n.verify()
    info = json.loads((OUT / "run.json").read_text())
    assert info["complete"] and info["best"]["loss"] < info["start"]
    best = info["best"]
    isolated = OUT / "selected"
    isolated.mkdir(exist_ok=True)
    for name in ("adapter_config.json", "adapters.safetensors"):
        shutil.copyfile(OUT / str(best["i"]) / name, isolated / name)
    _, rows = split()
    inputs = [r["input"] for r in rows]
    values = {"copy": inputs}
    timings = {}
    caps = {}
    for name in ["n2", "prompt", "c1"]:
        if name == "c1":
            model, tok = base(isolated, best["files"]["adapters.safetensors"])
        else:
            model, tok = base()
        results = []
        times = []
        hit = 0
        for s in ["Play it, um, again.", *inputs]:
            start = time.perf_counter()
            if name == "n2":
                result = preview(model, tok, s)
            else:
                result, capped = generate(model, tok, s)
                hit += capped
            times.append((time.perf_counter() - start) * 1000)
            results.append(result)
        values[name] = results[1:]
        timings[name] = times[1:]
        caps[name] = hit
        print(name, summarize(rows, values[name], timings[name]), flush=True)
        del model
        mx.clear_cache()
    values["guard"] = [
        review(s, x)["suggestion"] for s, x in zip(inputs, values["n2"], strict=True)
    ]
    out = {k: summarize(rows, g, timings.get(k)) for k, g in values.items()}
    by_example = [
        {**r, **{k: v[j] for k, v in values.items() if k != "copy"}}
        for j, r in enumerate(rows)
    ]
    n.write(
        OUT / "development.json",
        {
            "candidates": out,
            "capped": caps,
            "pairs": by_example,
            "step": best["i"],
            "script": n.sha(Path(__file__)),
        },
    )
    print("Complete", caps)


if __name__ == "__main__":
    main()
