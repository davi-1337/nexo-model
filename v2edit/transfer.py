"""N2 public text-only stress tests. The editor copies out-of-scope long inputs."""

import json
import sys
from pathlib import Path

from mlx_lm.generate import batch_generate

from external.evaluate import checked, records
from uttermark_run import GERMAN, PUBLIC, check

from . import nanbeige as n
from .nanbeige import LIMIT, OUT, open_model, prefix, score, verify, write


def decode(m, t, inputs):
    outputs = list(inputs)
    accepted = []
    for i, text in enumerate(inputs):
        if len(t.encode(text, add_special_tokens=False)) >= LIMIT:
            continue
        try:
            accepted.append((i, prefix(t, text)))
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
            max_tokens=LIMIT,
            prefill_batch_size=4,
            completion_batch_size=10,
            return_token_ids=True,
        )
        for index, generated, tokens in zip(ids, res.texts, res.token_ids, strict=True):
            if len(tokens) >= LIMIT:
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

    folder = Path(".local/v2/released/edit")
    validate(folder, MODELS["edit"][1])
    n.PROFILES["tuned"] = (n.BASE, folder)
    n.DIGEST = MODELS["edit"][1]["adapters.safetensors"]
    verify()
    m, t = open_model("tuned")
    report = {}
    for label, checksum in [("bench", PUBLIC), ("de", GERMAN)]:
        f = um / "data" / (label + ".jsonl")
        check(f, checksum)
        rows = list(map(json.loads, f.read_text().splitlines()))
        pred, stats = decode(m, t, [r["verbatim"] for r in rows])
        out = {
            r["id"]: {"text": d, "review": False}
            for r, d in zip(rows, pred, strict=True)
        }
        report[label] = dict(**stats, scores=scoring.summary(scoring.scores(rows, out)))
        print(label, report[label], flush=True)
        write(OUT / "n2-external.json", report)
    rows = records("heldout-374.jsonl")
    pred, stats = decode(m, t, [r["input"] for r in rows])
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
    write(OUT / "n2-external.json", report)
    rows = [r for r in records("aasr-benchmark.jsonl") if r["language"] == "en"]
    pred, stats = decode(m, t, [r["oral"] for r in rows])
    measures = score([{"input": r["oral"], "target": r["clean"]} for r in rows], pred)
    report["aasr-en"] = {"fallback": stats, "measures": measures}
    print("aasr-en", report["aasr-en"], flush=True)
    write(OUT / "n2-external.json", report)


if __name__ == "__main__":
    main()
