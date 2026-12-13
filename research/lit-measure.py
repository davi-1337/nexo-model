"""Regenerate the local result tables used by this review from saved JSON.

Run from any directory using Python 3.12. No data downloads or inference.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def record(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Bad table")
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def best(grid):
    for row in grid:
        if (
            row["utility"]
            != row["fix"] - 4 * (row["clean"] - row["keep"]) - row["wrong"]
        ):
            raise ValueError("Utility changed")
    return max(grid, key=lambda x: (x["utility"], x["keep"], x["threshold"]))


def rewards():
    rows = []
    for group in ("strict", "expanded"):
        for kind in ("lexical", "context"):
            row = [group, kind]
            for seed in (214, 215, 216):
                report = record(f"research/results/edit-{seed}.json")
                if report["seed"] != seed or report["fit_veto"]:
                    raise ValueError("Different protocol")
                scores = [
                    best(report[group][kind + "-" + branch])
                    for branch in ("supervised", "reward")
                ]
                if any((r["edit"], r["clean"]) != (213, 218) for r in scores):
                    raise ValueError("Unmatched development set")
                row.append(" / ".join(str(x["utility"]) for x in scores))
            rows.append(row)
    table(["Training data", "Features", "Seed 214", "Seed 215", "Seed 216"], rows)


def recognition():
    tiny = record("lab/speech/results/holdout.json")
    app = record("lab/speech/results/app.json")
    nano = record("lab/nano/results/holdout.json")
    rows = []
    for name, result, field in (
        ("Whisper Tiny", tiny, "tiny"),
        ("Whisper Tiny with adapter", tiny, "adapted"),
        ("App Fast", app, "fast"),
        ("Cohere Nano", nano, "base"),
        ("Cohere Nano with adapter", nano, "adapted"),
    ):
        row = [name]
        for language in ("pt", "en"):
            data = result[language][field]
            if data["clips"] != 100 or data["words"] != tiny[language]["tiny"]["words"]:
                raise ValueError("Unmatched speech counts")
            wer = data["word_edits"] / data["words"]
            if abs(wer - data["wer"]) > 1e-8:
                raise ValueError("Unexpected WER definition")
            row.extend(
                (
                    f"{100 * wer:.2f}%",
                    " / ".join(f"{value:.1f}" for value in data["p50_p95_p99_ms"]),
                )
            )
        rows.append(row)
    table(["System", "PT WER", "PT ms", "EN WER", "EN ms"], rows)


def editing():
    finite = record("research/results/edit-evaluation.json")["test"]
    rewrite = record("research/results/rewrite-test.json")
    rows = []
    for name, scores in (
        ("Copy", finite["copy"]["all"]),
        ("First permitted proposal", finite["first"]["all"]),
        ("Selected lexical model", finite["selected"]["all"]),
        ("Contextual comparator", finite["contextual"]["all"]),
        ("Qwen3 before tuning", rewrite["base"]["overall"]),
        ("Qwen3 with LoRA", rewrite["trained"]["overall"]),
    ):
        if (scores["edit"], scores["clean"]) != (48, 60):
            raise ValueError("Unexpected test counts")
        rows.append(
            [
                name,
                scores["keep"],
                scores["fix"],
                scores["wrong"],
                scores["number_or_negation"],
                scores["utility"],
            ]
        )
    table(
        ["Editor", "Kept /60", "Fixed /48", "Wrong edit", "Risk flag", "Utility"], rows
    )


if __name__ == "__main__":
    rewards()
    recognition()
    editing()
