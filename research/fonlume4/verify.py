"""Check every numeric table in paper.md against public logs, without any model."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1] / "lab" / "fonlume4"


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def inputs(name):
    return json.loads((LAB / (name + ".json")).read_bytes())


def tables():
    doc = (ROOT / "paper.md").read_text(encoding="utf-8")
    return [
        [
            [k.strip().replace("−", "-") for k in row.strip("|").split("|")]
            for row in block.splitlines()[2:]
        ]
        for block in doc.split("\n\n")
        if block.startswith("|")
    ]


def same(actual, expected):
    if actual != expected:
        raise ValueError(f"Found {actual!r}, expected {expected!r}")


def check_training(text, fits, speech):
    original = inputs("text_data/manifest")["splits"]
    expanded = inputs("extension/manifest")["files"]
    for row, names in zip(
        text[:4],
        (("dictation-cleanup",), ("nexocorpus",), ("messages", "field"), ("contrast",)),
        strict=True,
    ):
        same(
            row[1:],
            [
                f"{sum(original[part]['source'].get(k, 0) for k in names):,}"
                for part in ("train", "dev")
            ],
        )
    for i, mix in ((4, original), (6, expanded)):
        same(text[i][1:], [f"{mix[p]['rows']:,}" for p in ("train", "dev")])
    same(
        text[5][1:], [f"{expanded['train']['rows'] - original['train']['rows']:,}", "0"]
    )
    logs = load("edit-training")
    order = (
        "lora",
        "dense",
        "late",
        "tied",
        "drop",
        "split",
        "extended-first",
        "extended",
    )
    for row, method in zip(fits, order, strict=True):
        report = logs[method]
        identity = report["identity"]
        for split, info in identity["data"]["splits"].items():
            data = expanded if method.startswith("extended") else original
            same(info["source_sha256"], data[split]["sha256"])
        best = min(report["history"], key=lambda v: (v["objective"], v["step"]))
        same(report["best"], best)
        same(
            row[1:],
            [
                f"{identity['trainable'] / 1e6:.2f} M",
                str(best["step"]),
                f"{best['objective']:.5f}",
                f"{best['accuracy']:.1%}",
                f"{report['train_eval_seconds']:.1f}",
            ],
        )
    selected = inputs("voice_data/summary")["selected"]
    data = [
        selected["train/" + key]
        for key in ("pt/mls", "pt/fleurs", "en/ami", "en/fleurs")
    ]
    total = {k: sum(r[k] for r in data) for k in ("clips", "seconds")}
    for row, source in zip(speech, [*data, total], strict=True):
        same(row[2:], [f"{source['clips']:,}", f"{source['seconds'] / 3600:.3f}"])


def check_edits(dc, transfer):
    d = load("dictation-cleanup")["systems"]
    for row, model in zip(
        dc, ("copy", "C4", "Direct", "FonLume4", "Checked", "flow-ft"), strict=True
    ):
        tracks = d[model]["tracks"]
        same(
            row[1:],
            [
                str(tracks["edit"]["exact"]),
                str(tracks["clean"]["exact"]),
                str(sum(t["word_loss"] for t in tracks.values())),
                f"{sum(t['words_lost'] for t in tracks.values()):,}",
            ],
        )
    data = load("transfer")["systems"]
    for row, lang in zip(transfer, ("pt", "en", "mix", None), strict=True):
        values = []
        for track in ("edit", "clean"):
            for system in ("C4", "Checked"):
                group = data[system]
                group = group["languages"][lang] if lang else group["tracks"]
                values.append(f"{group[track]['exact']} / {group[track]['n']}")
        same(row[1:], values)
    verifier = load("verification-training")
    same(
        verifier["source_sha256"],
        {
            k: v["sha256"]
            for k, v in inputs("extension/manifest")["files"].items()
            if k in ("train", "dev")
        },
    )
    for name, key in (("fit", "fit"), ("omissions", "features")):
        path = LAB / "preservation" / (name + ".py")
        same(hashlib.sha256(path.read_bytes()).hexdigest(), verifier["sha256"][key])


def check_asr(table):
    fleurs = load("fleurs")["cells"]
    books = load("audiobooks")["tests"]
    talk = load("conversation")["shards"]
    cells = [
        (fleurs[lang + "-" + setting], "clean")
        for setting in ("clean", "noise")
        for lang in ("pt_br", "en_us")
    ]
    cells.extend((books[lang], "adapted_minus_base") for lang in ("pt", "en"))
    cells.extend((talk[lang]["all"], "clean") for lang in ("pt", "en"))
    for row, (cell, name) in zip(table, cells, strict=True):
        comparison = cell["comparisons"][name]
        lo, hi = comparison["paired_95pct_ci"]["wer_pp"]
        values = [
            cell["arms"][comparison[k]]["wer_pct"] for k in ("reference", "candidate")
        ]
        same(
            row[1:],
            [
                f"{cell['recordings']:,}",
                *(f"{x:.3f}" for x in values),
                f"{comparison['wer_pp']:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
            ],
        )
    same(
        sum(v["recordings"] for i, (v, _) in enumerate(cells) if i not in (2, 3)), 10671
    )


def selections():
    for task in ("edit", "voice"):
        runs = load(task + "-training")
        choice = load(task + "-selection")
        for r in choice["runs"]:
            log = runs[r["method"]]
            same(log["selected_files_verified"], True)
            same(log["hash"], r["report_sha256"])
            same(log["best"]["step"], r["step"])
            same(log["best"]["objective"], r["objective"])
            best = log["best"]
            expected = (
                best["files"]
                if task == "edit"
                else {"adapter.safetensors": best["sha256"]}
            )
            same(expected, r["files"])
        same(
            min(choice["runs"], key=lambda r: (r["objective"], r["trainable"]))[
                "method"
            ],
            choice["selected"],
        )
    index = json.loads((ROOT.parent / "release.json").read_bytes())["fonlume4"]
    same(len(index), 5)
    for item in index.values():
        if not re.fullmatch("[a-f0-9]{40}", item["revision"]):
            raise ValueError("Unpinned Hub artifact")


def check_distances():
    report = load("character-distance")
    script = LAB / "diagnostics/distance.py"
    path = ROOT / "results/dictation-cleanup.json"
    same(hashlib.sha256(script.read_bytes()).hexdigest(), report["script_sha256"])
    same(hashlib.sha256(path.read_bytes()).hexdigest(), report["frozen_report_sha256"])
    original = load("dictation-cleanup")["systems"]
    source = (LAB / "diagnostics/distance.md").read_text(encoding="utf-8")
    table = next(p for p in source.split("\n\n") if p.startswith("| System"))
    names = ("copy", "C4", "Direct", "FonLume4", "Checked", "flow-ft")
    for name, line in zip(names, table.splitlines()[2:], strict=True):
        total = report["all"]["systems"][name]
        for key in ("exact", "operations", "above_100"):
            same(
                sum(report[track]["systems"][name][key] for track in ("clean", "edit")),
                total[key],
            )
        same(total["exact"], sum(t["exact"] for t in original[name]["tracks"].values()))
        cells = [v.strip() for v in line.strip("|").split("|")]
        same(
            cells[1:],
            [
                f"{total['operations']:,}",
                f"{100 * total['operations'] / report['all']['reference_chars']:.3f}%",
                f"{total['p95']:.2f}",
                str(total["above_100"]),
                f"{total['largest']['operations']:,}",
            ],
        )
    same(
        report["all"]["reference_chars"],
        sum(report[track]["reference_chars"] for track in ("clean", "edit")),
    )


def main():
    text, fits, dc, transfer, speech, asr = tables()
    check_training(text, fits, speech)
    check_edits(dc, transfer)
    check_asr(asr)
    check_distances()
    selections()
    print(
        "Verified 6 tables, 2 selection records, 5 release pins and both verifier source hashes."
    )


if __name__ == "__main__":
    main()
