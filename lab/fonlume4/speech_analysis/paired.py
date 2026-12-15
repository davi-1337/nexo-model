"""Independent post hoc audit. Consume count-only logs and print aggregates only."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
SEED = 271828
DRAWS = 20000


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def logs(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f]


def matrix(rows):
    result = []
    for row in rows:
        w, c, e, h = row["words"], row["chars"], row["edits"], row["char_edits"]
        i = row["ins"] if "ins" in row else row["insertions"]
        d = row["delete"] if "delete" in row else row["deletions"]
        s = row.get("sub", e - i - d)
        check(
            all(type(n) is int and n >= 0 for n in (w, c, e, h, i, d, s)),
            "Invalid count",
        )
        check(
            i + d + s == e and d + s <= w and (w == 0) == (c == 0),
            "Broken alignment counts",
        )
        result.append((w, c, e, h, i, d, s))
    return np.asarray(result, dtype=np.int64)


def verify(a, arm):
    words, chars, edits, cedits, ins, delete, sub = a.sum(axis=0)
    for k, v in (
        ("words", words),
        ("chars", chars),
        ("edits", edits),
        ("char_edits", cedits),
        ("ins", ins),
        ("delete", delete),
        ("sub", sub),
    ):
        check(v == arm[k], "Aggregate mismatch for " + k)
    check(abs(100 * edits / words - arm["wer_pct"]) < 1e-9, "WER mismatch")
    check(abs(100 * cedits / chars - arm["cer_pct"]) < 1e-9, "CER mismatch")


def cell(a, b):
    check(
        a.shape == b.shape and np.array_equal(a[:, :2], b[:, :2]), "Reference mismatch"
    )
    return np.column_stack([a[:, :2], b[:, 2:] - a[:, 2:]])


def rates(x):
    check(np.all(x[..., 0:2] > 0), "Empty denominator")
    return 100 * x[..., 2:4] / x[..., 0:2]


def clustered(table, keys):
    check(len(table) == len(keys), "Group mismatch")
    _, group = np.unique(keys, return_inverse=True)
    totals = np.zeros((group.max() + 1, table.shape[1]), dtype=np.int64)
    np.add.at(totals, group, table)
    return totals


def exact_intervals(totals):
    """Exact finite bootstrap distribution via occupancy multiplicities."""
    m = len(totals)
    check(2 <= m <= 7, "Expected 2 to 7 clusters")
    vals = []
    weights = []
    for sample in combinations_with_replacement(range(m), m):
        counts = Counter(sample)
        weight = math.factorial(m) // math.prod(
            math.factorial(n) for n in counts.values()
        )
        weights.append(weight)
        vals.append(totals[list(sample)].sum(0))
    check(sum(weights) == m**m, "Incomplete bootstrap support")
    grid = rates(np.asarray(vals))
    intervals = []
    for x in grid.T:
        order = x.argsort()
        cum = np.cumsum(np.asarray(weights)[order])
        idx = np.searchsorted(cum, np.array([0.025, 0.975]) * (m**m))
        intervals.append(x[order[idx]].tolist())
    return intervals


def intervals(totals):
    n = len(totals)
    if n < 2:
        return None
    if n <= 7:
        return exact_intervals(totals)
    rng = np.random.default_rng(SEED)
    draws = np.concatenate(
        [
            rng.multinomial(n, np.ones(n) / n, size=min(256, DRAWS - start)) @ totals
            for start in range(0, DRAWS, 256)
        ]
    )
    return np.quantile(rates(draws), [0.025, 0.975], axis=0).T.tolist()


def compare(a, b, groups):
    table = cell(a, b)
    total = table.sum(axis=0)
    blocks = clustered(table, groups)
    ci = intervals(blocks)
    point = rates(total)
    answer = {
        "n": len(a),
        "clusters": len(blocks),
        "words": int(total[0]),
        "chars": int(total[1]),
        "word_edits": int(total[2]),
        "character_edits": int(total[3]),
        "insertions": int(total[4]),
        "deletions": int(total[5]),
        "substitutions": int(total[6]),
        "wer_pp": float(point[0]),
        "cer_pp": float(point[1]),
        "paired_95pct": ci,
        "empty_references": int((a[:, 0] == 0).sum()),
        "edits_on_empty_references": int(table[a[:, 0] == 0, 2].sum()),
        "clusters_with_more_errors": int((blocks[:, 2] > 0).sum()),
    }
    if len(blocks) > 1:
        rest = rates(total[None, :] - blocks)[:, 0]
        answer["leave_cluster_out_wer_range_pp"] = [
            float(rest.min()),
            float(rest.max()),
        ]
    return answer


def influence(a, b, groups):
    table = cell(a, b)
    idx = table[:, 2].argmax()
    keep = np.arange(len(table)) != idx
    worst = table[idx]
    return {
        "worst_word_delta": int(worst[2]),
        "worst_insertions_delta": int(worst[4]),
        "worst_reference_words": int(worst[0]),
        "worst_character_delta": int(worst[3]),
        "without_worst": compare(a[keep], b[keep], np.asarray(groups)[keep]),
    }


def conversation(root):
    report = load(root / "reports/conversation.json")
    result = {}
    for lang in ("en", "pt"):
        all_rows = {
            m: logs(root / f"mac/{m}/{lang}.jsonl")
            for m in ("base", "clean", "voice", "s8")
        }
        baseline = all_rows["base"]
        check(
            [r["i"] for r in baseline] == list(range(len(baseline))), "Incomplete shard"
        )
        groups = np.array([r["block"] for r in baseline])
        fresh = np.array([not r["old"] for r in baseline])
        matrices = {}
        for name, rows in all_rows.items():
            check(
                all(
                    all(
                        row[k] == base[k]
                        for k in ("i", "block", "old", "samples", "words", "chars")
                    )
                    for row, base in zip(rows, baseline, strict=True)
                ),
                "Unpaired conversation",
            )
            matrices[name] = matrix(rows)
            for split, mask in (
                ("all", np.ones(len(rows), bool)),
                ("new", fresh),
                ("previous", ~fresh),
            ):
                locked = report["shards"][lang][split]
                check(
                    len(np.unique(groups[mask])) == locked["groups"]
                    and mask.sum() == locked["recordings"],
                    "Conversation coverage",
                )
                verify(matrices[name][mask], locked["arms"][name])
        output = {}
        for left, right in (
            ("base", "clean"),
            ("base", "voice"),
            ("clean", "voice"),
            ("base", "s8"),
        ):
            a, b = matrices[left], matrices[right]
            v = compare(a, b, groups)
            if right == "voice":
                v.update(influence(a, b, groups))
            if left == "base" and right == "clean":
                if lang == "pt":
                    v["block_length_sensitivity"] = {
                        str(n): intervals(
                            clustered(cell(a, b), np.arange(len(a)) // n)
                        )[0]
                        for n in (25, 50, 100, 200)
                    }
                v["new_only"] = compare(a[fresh], b[fresh], groups[fresh])
            output[right + "_minus_" + left] = v
        result[lang] = output
    settings = {m: load(root / f"mac/{m}/settings.json") for m in all_rows}
    result["same_runtime_base_clean"] = (
        settings["base"]["runtime"] == settings["clean"]["runtime"]
    )
    result["same_runtime_clean_voice"] = (
        settings["clean"]["runtime"] == settings["voice"]["runtime"]
    )
    return result


def fleurs(root):
    frozen = load(root / "reports/fleurs.json")
    result = {}
    for mode in ("clean", "noise"):
        pairs = {}
        for locale in ("pt_br", "en_us"):
            key = locale + "-" + mode
            locked = frozen["cells"][key]
            rows = {
                m: logs(root / f"replay/results/{m}/{key}.jsonl")
                for m in ("clean", "voice")
            }
            sids = [r["sid"] for r in rows["clean"]]
            check(
                len(sids) == locked["recordings"]
                and len(set(sids)) == locked["groups"],
                "FLEURS coverage",
            )
            check(
                all(
                    all(a[k] == b[k] for k in ("name", "sid", "pcm_sha256", "base"))
                    for a, b in zip(*rows.values(), strict=True)
                ),
                "Unpaired FLEURS",
            )
            for name, items in rows.items():
                a = matrix([r["base"] for r in items])
                b = matrix([r["adapted"] for r in items])
                verify(a, locked["arms"]["base/" + name])
                verify(b, locked["arms"][name])
                if name == "clean":
                    by_prompt = {}
                    for sid, row in zip(sids, cell(a, b), strict=True):
                        by_prompt.setdefault(sid, np.zeros_like(row))[:] += row
                    pairs[locale] = by_prompt
        pt, en = pairs.values()
        strata = [
            sorted(set(pt) & set(en)),
            sorted(set(pt) - set(en)),
            sorted(set(en) - set(pt)),
        ]
        rng = np.random.default_rng(SEED)
        sums = np.zeros((2, DRAWS, 7), dtype=np.int64)
        for ids in strata:
            n = len(ids)
            if not n:
                continue
            matrices = [
                np.stack([p[k] for k in ids]) if ids[0] in p else None for p in (pt, en)
            ]
            for start in range(0, DRAWS, 256):
                w = rng.multinomial(n, np.ones(n) / n, size=min(256, DRAWS - start))
                for i, array in enumerate(matrices):
                    if array is not None:
                        sums[i, start : start + len(w)] += w @ array
        point = np.mean([rates(sum(d.values())) for d in (pt, en)], axis=0)
        check(
            abs(
                float(point[0])
                - frozen["macro"][mode]["comparisons"]["clean"]["wer_pp"]
            )
            < 1e-9,
            "FLEURS macro mismatch",
        )
        result[mode] = {
            "wer_pp": float(point[0]),
            "cer_pp": float(point[1]),
            "paired_95pct": np.quantile(
                rates(sums).mean(axis=0), [0.025, 0.975], axis=0
            ).T.tolist(),
            "shared_prompts": len(strata[0]),
        }
    return result


def readings(root):
    folder = root / "replay/results/readings"
    locked = load(folder / "summary.json")
    rows = [
        r for p in sorted((folder / "private").glob("rank-*.jsonl")) for r in logs(p)
    ]
    result = {}
    for lang in ("pt", "en"):
        x = [r for r in rows if r["lang"] == lang]
        test = locked["tests"][lang]
        check(
            sorted(r["index"] for r in x) == list(range(test["recordings"])),
            "Incomplete audiobook trial",
        )
        groups = [r["speaker"] for r in x]
        check(len(set(groups)) == test["groups"], "Reader coverage")
        a, b = (matrix([r[m] for r in x]) for m in ("base", "adapted"))
        verify(a, test["arms"]["base"])
        verify(b, test["arms"]["adapted"])
        result[lang] = compare(a, b, groups)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT / ".local/v4")
    root = p.parse_args().root
    result = {
        "conversation": conversation(root),
        "readings": readings(root),
        "fleurs": fleurs(root),
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
