"""Text-only transfer to previously released tasks, no leaderboard submissions."""

import json
import sys
from pathlib import Path

from mlx_lm import load
from mlx_lm.generate import batch_generate

from external.evaluate import checked, records
from uttermark_run import GERMAN, PUBLIC, check

from .metrics import score
from .rewrite import BASE, BASE_SHA, OUT, prefix, sha, write


def open_model(folder):
    if (
        sha(BASE / "model.safetensors") != BASE_SHA
        or sha(folder / "adapters.safetensors")
        != "57035baa1966454e3f84632b5b3e2029520ff45d051ea13299e51ffe069bcf66"
        or sha(folder / "adapter_config.json")
        != "c83f37327743c3c66562b27cfb489bbeca6520fc9b27dd31610e4ee98ce69513"
    ):
        raise ValueError("Expected frozen G1")
    return load(str(BASE), adapter_path=str(folder))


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

    m, t = open_model(OUT / "167")
    report = {}

    def decode(label, inputs):
        cache = OUT / (label + "-g1.json")
        if cache.exists():
            return json.loads(cache.read_text())
        ps = [prefix(t, s) for s in inputs]
        results = batch_generate(
            m,
            t,
            ps,
            max_tokens=[max(384, len(p) + 128) for p in ps],
            prefill_batch_size=4,
            completion_batch_size=10,
            return_token_ids=True,
        )
        outputs = [v.strip() for v in results.texts]
        if len(outputs) != len(inputs):
            raise ValueError("incomplete batch")
        res = {
            "predictions": outputs,
            "caps": sum(
                len(q) >= max(384, len(p) + 128)
                for p, q in zip(ps, results.token_ids, strict=True)
            ),
        }
        write(cache, res)
        return res

    for label, checksum in [("bench", PUBLIC), ("de", GERMAN)]:
        f = um / "data" / (label + ".jsonl")
        check(f, checksum)
        rows = list(map(json.loads, f.read_text().splitlines()))
        pred = decode(label, [r["verbatim"] for r in rows])
        out = {
            r["id"]: {"text": d, "review": False}
            for r, d in zip(rows, pred["predictions"], strict=True)
        }
        report[label] = {
            "caps": pred["caps"],
            "scores": scoring.summary(scoring.scores(rows, out)),
        }
        print(label, report[label], flush=True)
        write(OUT / "external.json", report)
    rows = records("heldout-374.jsonl")
    pred = decode("external", [r["input"] for r in rows])
    res = score_one(
        rows, {r["id"]: d for r, d in zip(rows, pred["predictions"], strict=True)}
    )
    if res["scored"] != 374 or res["missing"]:
        raise ValueError("Incomplete coverage")
    report["cleanup"] = {
        "keep": res["passthrough"]["hits"],
        "fix": res["edit"]["hits"],
        "damage": res["damage"]["rows"],
        "caps": pred["caps"],
    }
    write(OUT / "external.json", report)
    print(report["cleanup"], flush=True)
    rows = records("aasr-benchmark.jsonl")
    for lang in ("en", "zh"):
        subset = [r for r in rows if r["language"] == lang]
        pred = decode("aasr-" + lang, [r["oral"] for r in subset])
        stats = score(
            [{"input": r["oral"], "target": r["clean"]} for r in subset],
            pred["predictions"],
        )
        report["aasr-" + lang] = dict(
            stats, caps=pred["caps"], exact=stats["fix"] + stats["keep"]
        )
        print(lang, report["aasr-" + lang], flush=True)
        write(OUT / "external.json", report)


if __name__ == "__main__":
    main()
