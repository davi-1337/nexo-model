"""Matched N2 and Fonlume 3 Compose public text-only stress tests. The editor copies out-of-scope long inputs."""

import argparse
import json
import sys
from pathlib import Path

from mlx_lm.generate import batch_generate

from external.evaluate import checked, records
from uttermark_run import GERMAN, PUBLIC, check

from . import nanbeige as n
from .nanbeige import LIMIT, OUT, open_model, prefix, score, verify, write


def decode(m, t, inputs, *, compose=False, extended=False):
    from .compose import PROMPT

    limit = 288 if extended else LIMIT
    outputs = list(inputs)
    accepted = []
    for i, text in enumerate(inputs):
        if len(t.encode(text, add_special_tokens=False)) >= limit:
            continue
        try:
            tokens = (
                prefix(t, text, PROMPT, limit, 1536) if compose else prefix(t, text)
            )
            accepted.append((i, tokens))
        except ValueError:
            continue
    caps = empty = 0
    accepted.sort(key=lambda p: len(p[1]))
    for start in range(0, len(accepted), 120):
        ids, ps = zip(*accepted[start : start + 120], strict=True)
        res = batch_generate(
            m,
            t,
            list(ps),
            max_tokens=limit,
            prefill_batch_size=4,
            completion_batch_size=10,
            return_token_ids=True,
        )
        for index, generated, tokens in zip(ids, res.texts, res.token_ids, strict=True):
            if len(tokens) >= limit:
                caps += 1
            elif generated.strip():
                outputs[index] = generated.strip()
            else:
                empty += 1
    return outputs, {
        "bypassed": len(inputs) - len(accepted),
        "caps": caps,
        "empty": empty,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.extended and not args.compose:
        parser.error("Extended context requires Compose")
    kind = "compose" if args.compose else "edit"
    destination = OUT / (
        "c1-extended.json"
        if args.extended
        else "c1-external.json"
        if args.compose
        else "n2-external.json"
    )
    um = Path("../uttermark")
    check(
        um / "scoring.py",
        "b7fbb230c7ef130efc59c6f979250c4186031f18314da3aeca6369ba4540a26f",
    )
    checked("classify_diff.py")
    sys.path[:0] = [
        str(checked("score_comparison.py").parent.resolve()),
        str(um.resolve()),
    ]
    import scoring
    from score_comparison import score_one

    from fonlume import MODELS, validate

    folder = Path(".local/v2/released") / kind
    validate(folder, MODELS[kind][1])
    n.PROFILES["tuned"] = (n.BASE, folder)
    n.DIGEST = MODELS[kind][1]["adapters.safetensors"]
    verify()
    m, t = open_model("tuned")

    def run(inputs):
        return decode(m, t, inputs, compose=args.compose, extended=args.extended)

    report = {}
    if args.compose:
        rows = n.read("test")
        pred, stats = run([r["input"] for r in rows])
        report["original"] = {"stats": stats, "score": score(rows, pred)}
        print("short", report["original"], flush=True)
    for label, checksum in [("bench", PUBLIC), ("de", GERMAN)]:
        f = um / "data" / (label + ".jsonl")
        check(f, checksum)
        rows = list(map(json.loads, f.read_text().splitlines()))
        pred, stats = run([r["verbatim"] for r in rows])
        out = {
            r["id"]: {"text": d, "review": False}
            for r, d in zip(rows, pred, strict=True)
        }
        report[label] = dict(**stats, scores=scoring.summary(scoring.scores(rows, out)))
        print(label, report[label], flush=True)
        write(destination, report)
    rows = records("heldout-374.jsonl")
    pred, stats = run([r["input"] for r in rows])
    res = score_one(rows, {r["id"]: d for r, d in zip(rows, pred, strict=True)})
    if res["scored"] != 374 or res["missing"]:
        raise ValueError("Incomplete coverage")
    report["cleanup"] = dict(
        **stats,
        keep=res["passthrough"]["hits"],
        fix=res["edit"]["hits"],
        damage=res["damage"]["rows"],
    )
    print("cleanup", report["cleanup"], flush=True)
    write(destination, report)
    rows = [r for r in records("aasr-benchmark.jsonl") if r["language"] == "en"]
    pred, stats = run([r["oral"] for r in rows])
    measures = score([{"input": r["oral"], "target": r["clean"]} for r in rows], pred)
    report["aasr-en"] = {"fallback": stats, "measures": measures}
    print("aasr-en", report["aasr-en"], flush=True)
    write(destination, report)


if __name__ == "__main__":
    main()
