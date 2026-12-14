"""Grade frozen edit outputs without dropping refusals, empty strings or fallbacks."""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import transfer
from prepare import CACHE, DC, EXPECTED, HERE, KDB, checked, read, reference, sha
from rapidfuzz.distance import Levenshtein

DRAWS = 10_000
SEED = 20261214
ROUTES = {"keep", "rewrite", "copy", "edit", "empty", "drop", "pass", "review"}
DC_PEER = "dc/model-outputs/heldout-374/flow-ft.jsonl"
KDB_PEERS = ["koi-1.0", "satori-1.0"]
DC_WORD = re.compile(r"[a-z0-9']+")


def outputs(path, refs):
    rows = read(path)
    if refs.keys() != rows.keys():
        raise ValueError("Every test ID must appear exactly once")
    for uid, item in rows.items():
        if not isinstance(item.get("output"), str):
            raise TypeError(
                "Expected an output string, including for empty predictions"
            )
        if item.get("input", refs[uid]["input"]) != refs[uid]["input"]:
            raise ValueError("Prediction was generated on a different input")
    return rows


def official(suite, preds):
    """Use only the digest-verified upstream code with a sanitized prediction file."""
    with TemporaryDirectory(dir=CACHE) as tmp:
        tmp = Path(tmp)
        fields = ("id", "output", "error", "finish_reason")
        p = tmp / "run.jsonl"
        p.write_text(
            "".join(
                json.dumps({k: v[k] for k in fields if k in v}, ensure_ascii=True)
                + "\n"
                for v in preds.values()
            )
        )
        if suite == "dc":
            checked("dc/scoring/classify_diff.py")
            script = checked("dc/scoring/score_comparison.py")
            cmd = [
                sys.executable,
                "-B",
                "-E",
                "-s",
                script,
                "--set",
                checked("dc/heldout-374.jsonl"),
                "--label",
                "run",
                "--outputs",
                p,
                "--json",
            ]
            info = json.loads(subprocess.check_output(cmd, cwd=tmp))["run"]
            if info["scored"] != 374 or info["missing"]:
                raise ValueError("Incomplete Dictation Cleanup result")
            info["damage"].pop("worst", None)
        else:
            script = checked("kanso/scripts/score.py")
            out = tmp / "official.json"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    script,
                    "--dataset",
                    checked("kanso/data/test.jsonl"),
                    "--predictions",
                    p,
                    "--output",
                    out,
                ],
                check=True,
                cwd=tmp,
            )
            info = json.loads(out.read_text())
        info["scorer_sha256"] = sha(script)
        return info


def grade_dc(row, text):
    def words(s):
        return Counter(DC_WORD.findall(s.lower()))

    lost = (words(row["expected"]) & words(row["input"])) - words(text)
    return {
        "exact": int(text == row["expected"]),
        "word_loss": int(bool(lost)),
        "words_lost": sum(lost.values()),
    }


def count_summary(records):
    """Integers denote counts, rates use fractions, edit distance uses max length."""
    result = {"n": len(records)}
    for k in records[0]:
        if k in ("category", "group", "language", "track"):
            continue
        values = [r[k] for r in records]
        if k in ("nced", "wer", "added", "punct", "cap", "starts"):
            result["mean_" + k] = sum(values) / len(values)
        else:
            result[k] = sum(values)
    return result


def partition(by_id, field):
    groups = defaultdict(list)
    for item in by_id.values():
        groups[item[field]].append(item)
    return {key: count_summary(rows) for key, rows in sorted(groups.items())}


def prepare_metrics(suite, refs, preds, scores):
    stats = {}
    kdb = {r["id"]: r for r in scores.pop("rows", [])}
    for uid, row in refs.items():
        body = preds[uid]["output"]
        answer = row["expected" if suite == "dc" else "reference"]
        if suite == "dc":
            values = grade_dc(row, body)
        elif suite == "kanso":
            values = {
                k: kdb[uid][k] for k in ("wer", "added", "punct", "cap", "starts")
            }
            values["exact"] = int(" ".join(answer.split()) == " ".join(body.split()))
            if values["exact"] != kdb[uid]["exact"]:
                raise ValueError("Kanso scorer mismatch")
        else:
            values = transfer.evaluate(row, body)
        stats[uid] = {
            "category": row["category"],
            "group": row["persona" if suite == "dc" else "group"],
            "language": row.get("language", "en"),
            "track": row.get("track", "clean" if row["input"] == answer else "edit"),
            "changed": int(row["input"] != body),
            "empty": int(not body.strip()),
            "nced": Levenshtein.normalized_distance(answer, body),
            **values,
        }
    return stats


def evaluate(suite, refs, preds, digest):
    scores = official(suite, preds) if suite != "transfer" else {}
    stats = prepare_metrics(suite, refs, preds, scores)
    track = partition(stats, "track")
    answer = {
        "predictions_sha256": digest,
        "tracks": track,
        "categories": partition(stats, "category"),
        "category_by_track": {
            task: partition(
                {i: item for i, item in stats.items() if item["track"] == task},
                "category",
            )
            for task in track
        },
    }
    # Never copy free-form fields into a public report.
    for key in ("fallback", "truncated", "error"):
        present = [bool(r[key]) for r in preds.values() if key in r]
        if present:
            answer[key] = {"available": len(present), "flagged": sum(present)}
    for key in ("decision", "action", "route"):
        labeled = {
            i: str(r[key]).lower()
            for i, r in preds.items()
            if str(r.get(key, "")).lower() in ROUTES
        }
        if labeled:
            answer[key] = dict(sorted(Counter(labeled.values()).items()))
            answer[key + "_by_track"] = {
                task: partition(
                    {
                        i: {**stats[i], "category": route}
                        for i, route in labeled.items()
                        if stats[i]["track"] == task
                    },
                    "category",
                )
                for task in track
            }
    if suite == "dc":
        total = count_summary(list(stats.values()))
        if any(
            track[k]["exact"] != scores[j]["hits"] or track[k]["n"] != scores[j]["n"]
            for k, j in (("edit", "edit"), ("clean", "passthrough"))
        ) or (
            total["word_loss"] != scores["damage"]["rows"]
            or total["words_lost"] != scores["damage"]["total_words_lost"]
        ):
            raise ValueError(
                "Official Dictation Cleanup metrics differ from the recount"
            )
        answer["length"] = partition(
            {uid: {**s, "category": refs[uid]["bucket"]} for uid, s in stats.items()},
            "category",
        )
        answer["official"] = scores
    elif suite == "kanso":
        answer["official"] = scores
    else:
        answer["languages"] = {
            lang: partition(
                {k: v for k, v in stats.items() if v["language"] == lang}, "track"
            )
            for lang in ("pt", "en", "mix")
        }
        by_group = defaultdict(list)
        for v in stats.values():
            by_group[v["group"]].append(v["exact"])
        answer["pairs_exact"] = sum(all(pair) for pair in by_group.values())
    return answer, stats


def bootstrap(rows, strata=False, draws=DRAWS):
    """Resample complete clusters and recompute a paired ratio in each draw."""
    # rows = [(group, language, observation vector), ...]
    rng = np.random.default_rng(SEED)
    by_stratum = defaultdict(dict)
    d = len(rows[0][2])
    for group, language, vec in rows:
        cell = by_stratum[language if strata else "all"]
        cell.setdefault(group, np.zeros(d + 1))
        cell[group] += np.array([1, *vec])
    matrices = [
        np.array([c[k] for k in sorted(c)]) for _, c in sorted(by_stratum.items())
    ]
    result = np.zeros((draws, d + 1))
    for matrix in matrices:
        n = len(matrix)
        # Count occurrences of each sampled cluster, limiting peak memory.
        for start in range(0, draws, 256):
            batch = min(draws - start, 256)
            selection = rng.integers(n, size=(batch, n)) + n * np.arange(batch)[:, None]
            multiplicity = np.bincount(selection.ravel(), minlength=batch * n).reshape(
                batch, n
            )
            result[start : start + batch] += multiplicity @ matrix
    return np.quantile(result[:, 1:] / result[:, :1], [0.025, 0.975], axis=0)


def paired(suite, left, right, select, metrics):
    subset = [k for k, r in left.items() if select(r)]
    if not subset:
        raise ValueError("Empty evaluation subset")
    deltas = []
    for k in subset:
        row = left[k]
        values = [row[m] - right[k][m] for m in metrics]
        deltas.append((row["group"], row["language"], values))
    intervals = bootstrap(deltas, strata=suite == "transfer")
    result = {"n": len(subset), "clusters": len({d[0] for d in deltas})}
    for i, key in enumerate(metrics):
        diffs = [r[2][i] for r in deltas]
        result[key] = {
            "delta": sum(diffs) / len(diffs),
            "ci95": intervals[:, i].tolist(),
            "increased": sum(v > 0 for v in diffs),
            "decreased": sum(v < 0 for v in diffs),
            "tied": sum(v == 0 for v in diffs),
        }
    return result


def contrasts(suite, left, right):
    if suite == "dc":
        answer = {
            "all": paired(
                suite, left, right, lambda _: True, ["word_loss", "nced", "words_lost"]
            )
        }
        metrics = ["exact", "word_loss", "nced"]
    elif suite == "kanso":
        answer = {}
        metrics = ["exact", "wer", "added", "punct", "nced"]
    else:
        answer = {}
        metrics = [
            "exact",
            "lexical_exact",
            "anchors_without_stale",
            "word_loss",
            "stale",
            "nced",
        ]
        for lang in ("pt", "en", "mix"):
            for task in ("clean", "edit"):

                def selected(row, lang=lang, task=task):
                    return row["language"] == lang and row["track"] == task

                answer[lang + "_" + task] = paired(
                    suite, left, right, selected, metrics
                )
    for task in sorted({r["track"] for r in left.values()}):
        answer[task] = paired(
            suite, left, right, lambda r, task=task: r["track"] == task, metrics
        )
    return answer


def run(suite, candidates, baseline):
    refs = reference(suite)
    if suite == "transfer":
        transfer.validate(refs)
    registered = dict(candidates)
    peers = {}
    if suite == "dc":
        peers["flow-ft"] = checked(DC_PEER)
    if suite == "kanso":
        peers = {key: checked("kanso/results/" + key + ".jsonl") for key in KDB_PEERS}
    if len(registered) != len(candidates) or set(registered) & {"copy", *peers}:
        raise ValueError("Duplicate or reserved label")
    if baseline not in registered:
        raise ValueError("Missing baseline")
    data = {
        "suite": suite,
        "rows": len(refs),
        "source_revision": {
            "dc": DC,
            "kanso": KDB,
            "transfer": sha(HERE / "transfer.jsonl"),
        }[suite],
        "script_sha256": sha(Path(__file__)),
        "transfer_metrics_sha256": sha(HERE / "transfer.py"),
        "bootstrap": {
            "seed": SEED,
            "draws": DRAWS,
            "level": "persona" if suite == "dc" else "group",
            "pairing": "same rows, left minus right, proportions except words_lost",
            "strata": "language" if suite == "transfer" else "none",
        },
        "systems": {},
        "paired": {},
    }
    details = {}
    for label, path in {**registered, **peers, "copy": None}.items():
        if path is not None:
            preds = outputs(path, refs)
            digest = sha(path)
        else:
            preds = {uid: {"id": uid, "output": r["input"]} for uid, r in refs.items()}
            digest = None
        data["systems"][label], details[label] = evaluate(suite, refs, preds, digest)
    for name in registered:
        for other in [baseline, *peers, "copy"]:
            if other != name:
                data["paired"][name + " minus " + other] = contrasts(
                    suite, details[name], details[other]
                )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=EXPECTED)
    p.add_argument(
        "--run",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABEL", "PREDICTIONS"),
    )
    p.add_argument("--baseline", default="C4")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = run(
        args.suite, [(label, Path(path)) for label, path in args.run], args.baseline
    )
    args.out.write_text(
        json.dumps(results, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    for name, scores in results["systems"].items():
        headline = {key: (s["exact"], s["n"]) for key, s in scores["tracks"].items()}
        print(
            name,
            headline,
            "word_loss",
            scores.get("official", {}).get("damage", {}).get("rows"),
        )
