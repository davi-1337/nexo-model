"""Run the frozen policies on new scenarios and the upstream 374-row diagnostic."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from external.evaluate import checked, records

from .actions import choices
from .base import ROOT, sha
from .metrics import paired, score
from .model import Editor
from .train import CORPUS, read, write

RUN = ROOT / "e4-214"


def evaluate():
    torch.set_num_threads(3)
    report = {}
    info = json.loads((RUN / "report.json").read_text())
    for name, digest in info["code"].items():
        p = (
            Path(name)
            if name in {"cleanup.py", "edit_actions.py"}
            else Path("v2edit") / name
        )
        if sha(p) != digest:
            raise ValueError("Code changed " + str(p))
    for k, v in info["data"].items():
        if sha(CORPUS / (k + ".jsonl")) != v:
            raise ValueError("Wrong corpus")
    funcs = {
        "copy": lambda s: s,
        "first": lambda s: choices(s)[-1 if len(choices(s)) == 1 else 1][1],
    }
    report["load_ms"] = {}
    for name in ("selected", "contextual"):
        if info[name] != json.loads((RUN / name / "config.json").read_text()):
            raise ValueError("Configuration changed")
        a = time.monotonic()
        funcs[name] = Editor(RUN / name)
        report["load_ms"][name] = (time.monotonic() - a) * 1e3
    preds = {}
    for subset in ("dev", "barali-dev", "test"):
        rows = read(subset)
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(rows):
            raise ValueError("Duplicate ID")
        result = report[subset] = {}
        for name, fn in funcs.items():
            p = [fn(r["input"]) for r in rows]
            result[name] = {"all": score(rows, p)}
            for lang in {r["lang"] for r in rows}:
                pairs = [
                    (r, a) for r, a in zip(rows, p, strict=True) if r["lang"] == lang
                ]
                result[name][lang] = score(*zip(*pairs, strict=True))
            if subset == "test":
                preds[name] = p
                result[name]["vs_copy"] = paired(rows, preds["copy"], p)
        if subset == "test":
            write(
                RUN / "predictions.json",
                [
                    {"id": id_, **{k: v[i] for k, v in preds.items()}}
                    for i, id_ in enumerate(ids)
                ],
            )
            print("Authored", result, flush=True)
    report["timing"] = {}
    for name in ("selected", "contextual"):
        fn = funcs[name]
        times = []
        active = []
        for i in range(3):
            for j, r in enumerate(rows):
                a = time.perf_counter_ns()
                got = fn(r["input"])
                dt = (time.perf_counter_ns() - a) / 1e6
                assert got == preds[name][j]
                times.append(dt)
                if len(choices(r["input"])) > 1:
                    active.append(dt)
        report["timing"][name] = {
            "calls": len(times),
            "active": len(active),
            "all_ms": np.percentile(times, [50, 95, 99]).tolist(),
            "active_ms": np.percentile(active, [50, 95, 99]).tolist(),
        }
    for f in ("classify_diff.py", "score_comparison.py"):
        checked(f)
    sys.path.insert(0, str(checked("score_comparison.py").parent.resolve()))
    from score_comparison import score_one

    sys.path.pop(0)
    public = records("heldout-374.jsonl")
    report["external"] = {}
    for name, fn in funcs.items():
        out = {r["id"]: fn(r["input"]) for r in public}
        res = score_one(public, out)
        if res["scored"] != 374 or res["missing"]:
            raise ValueError("Bad coverage")
        write(RUN / (name + "-374.json"), out)
        report["external"][name] = {
            "keep": res["passthrough"]["hits"],
            "fix": res["edit"]["hits"],
            "damage": res["damage"]["rows"],
        }
    print(report["timing"], report["external"])
    write(RUN / "evaluation.json", report)


if __name__ == "__main__":
    evaluate()
