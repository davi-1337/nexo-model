"""Read frozen predictions locally. Export post-hoc counts only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK = {
    "dc": "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4",
    "dc_input": "b578b8baf0bee73598446628de66a1bf4b7d4dd428ab2f64e244baac07ef0a89",
    "dc_c4": "e149b1290f57c0703e0915fec274116ddcfdf7369c64a065af4af6aee04958e8",
    "dc_extended": "f34e7e8411cd1416f889a9e6c615d1c3a79db5c1557faf68d64b6f6d8142016e",
    "transfer": "b14cff76e298b5b47043848c2015269f7cab011161ce428dafa543f667df9021",
    "transfer_input": "79f1ca371ac68efe477e7b690fd3672b74634b0fffdd4f036fd2806f2c2c9643",
    "transfer_c4": "ea62269564c29608938b205f75b3d44bd4a824af5e4e592b2680f8aba4fd4409",
    "transfer_extended": "dc86242c6ff418a3b875a93b50bdf1954b57acd2408400c240b2ae2cf68b2b02",
    "transfer_drop": "b4c53178d095f000bb86130f76e2bf453b0892282d44ce28db1bc5980112eccd",
    "transfer_scorer": "12e52213e9cfcd8c115f0f891230792da9e16cb56887939d23c8b0798d76a24a",
}
LOCAL = ROOT / ".local"
SCORER = HERE.parent / "evaluation/transfer.py"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_bytes(path, key):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == LOCK[key], "revision mismatch: " + key)
    return data


read_bytes(SCORER, "transfer_scorer")
spec = importlib.util.spec_from_file_location("transfer", SCORER)
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


def load(path, key):
    data = read_bytes(path, key)
    items = list(map(json.loads, data.splitlines()))
    by_id = {item["id"]: item for item in items}
    check(
        len(items) == len(by_id) == (374 if key.startswith("dc") else 144),
        "invalid coverage",
    )
    return by_id


def align(suite):
    dc = suite == "dc"
    data = LOCAL / "v4/evaluation"
    refs = load(
        data / "dc/heldout-374.jsonl" if dc else SCORER.with_suffix(".jsonl"), suite
    )
    supplied = load(data / (suite + "-inputs.jsonl"), suite + "_input")
    check(
        supplied.keys() == refs.keys()
        and all(r["input"] == supplied[i]["input"] for i, r in refs.items()),
        "reference and supplied inputs differ",
    )
    if not dc:
        transfer.validate(refs)
    else:
        check(
            not any(r.get("accepted") for r in refs.values()),
            "additional references require explicit handling",
        )
    runs = {}
    for name in ("c4", "extended") if dc else ("c4", "extended", "drop"):
        path = LOCAL / "v4/results" / name / "transfer.details"
        if dc:
            path = LOCAL / (
                "v2/v3cluster/c4-predictions.jsonl"
                if name == "c4"
                else "v4/replay/bf/results/extended/dc.details"
            )
        runs[name] = load(path, suite + "_" + name)
        check(refs.keys() == runs[name].keys(), "prediction ids differ")
    rows = []
    for uid, ref in refs.items():
        x = ref["input"]
        y = ref["expected" if dc else "reference"]
        out = {"c4": runs["c4"][uid]["output"]}
        routes = {}
        for name, route, direct in [
            ("extended", "routed", "direct"),
            ("drop", "drop", "drop_direct"),
        ]:
            if name not in runs:
                continue
            log = runs[name][uid]
            act = log["action"]
            check(log["complete"] is True, "decoder did not emit EOS")
            check(
                act in ("keep", "edit")
                and log["output"] == (x if act == "keep" else log["direct"]),
                "unexpected routing",
            )
            out[direct], out[route] = log["direct"], log["output"]
            routes[route] = act
        bucket = ref.get("bucket", "under_50")
        if bucket == "800_plus":
            bucket = "500_plus"
        row = {
            "track": "clean" if x == y else "edit",
            "category": ref["category"],
            "bucket": bucket,
            "language": ref.get("language", "en"),
            "length": len(x.split()),
            "scores": {name: grade(ref, text, dc) for name, text in out.items()},
            "actions": routes,
            "override": out["direct"] != out["routed"],
        }
        rows.append(row)
    return rows


def official_tokens(s):
    return re.findall("[a-z0-9']+", s.lower())


def grade(ref, out, dc):
    """Official retention multiset, checked against independent Unicode tokenization."""
    x = ref["input"]
    y = ref["expected" if dc else "reference"]
    token = official_tokens if dc else transfer.tokens
    retained = Counter(token(x)) & Counter(token(y))
    lost = retained - Counter(token(out))
    count = sum(lost.values())
    denom = sum(retained.values())
    pred, target = transfer.tokens(out), transfer.tokens(y)
    kept = Counter(transfer.tokens(x)) & Counter(target)
    missing = kept - Counter(pred)
    absent = missing.keys() - set(pred)
    suffix = bool(pred) and len(pred) < len(target) and pred == target[-len(pred) :]
    # Exploratory severity screen. Never changes the official warning count.
    severe = count >= 20 and count * 2 >= denom
    measures = {
        "exact": out == y,
        "copied": out == x,
        "lexical_exact": pred == target,
        "warnings": bool(count),
        "lost": count,
        "retained": denom,
        "large": severe,
        "large_tokens": count if severe else 0,
        "large_suffix": severe and suffix,
        "large_suffix_tokens": count if severe and suffix else 0,
        "official_only": bool(count) and not missing,
        "count_only": bool(count) and bool(missing) and not absent,
        "absent_type": bool(count) and bool(absent),
        "unicode_only": not count and bool(missing),
        "digit_loss": bool(
            (Counter(re.findall(r"\d+", x)) & Counter(re.findall(r"\d+", y)))
            - Counter(re.findall(r"\d+", out))
        ),
        "reference_tokens": len(target),
        "output_tokens": len(pred),
    }
    if not dc:
        m = transfer.evaluate(ref, out)
        check(count == m["words_lost"], "transfer token count mismatch")
        measures.update(
            stale=m["stale"],
            anchor_failure=1 - m["anchors_without_stale"],
            missing_anchor=bool(m["missing_anchors"]),
            warned_and_missing=bool(count and m["missing_anchors"]),
            warned_and_failed=bool(count and not m["anchors_without_stale"]),
        )
    return measures


def partition(rows, key):
    return {k: [r for r in rows if r[key] == k] for k in sorted({r[key] for r in rows})}


def totals(rows, keys):
    return {
        name: {key: sum(r["scores"][name][key] for r in rows) for key in keys}
        for name in rows[0]["scores"]
    }


def transitions(rows, previous, candidate):
    pairs = [(r["scores"][previous], r["scores"][candidate]) for r in rows]
    return {
        "gains": sum(a["exact"] == 0 and b["exact"] for a, b in pairs),
        "regressions": sum(a["exact"] and not b["exact"] for a, b in pairs),
        "regressions_with_loss": sum(a["exact"] and b["warnings"] for a, b in pairs),
        "warnings_added": sum(not a["warnings"] and b["warnings"] for a, b in pairs),
        "warnings_resolved": sum(a["warnings"] and not b["warnings"] for a, b in pairs),
    }


def transitions_for(rows):
    comparison = {
        "routed_vs_c4": ("c4", "routed"),
        "routed_vs_direct": ("direct", "routed"),
    }
    if "drop" in rows[0]["scores"]:
        comparison.update(
            routed_vs_drop=("drop", "routed"),
            direct_vs_drop_direct=("drop_direct", "direct"),
        )
    return {k: transitions(rows, *arms) for k, arms in comparison.items()}


def profile(rows, full=False):
    keys = ["exact", "warnings", "lost"]
    if full:
        keys = list(rows[0]["scores"]["routed"])
    return {
        "n": len(rows),
        "models": totals(rows, keys),
        "paired": transitions_for(rows),
        "keep_decisions": sum(r["actions"]["routed"] == "keep" for r in rows),
        "overrides": sum(r["override"] for r in rows),
    }


def warning_tail(rows, name):
    scores = [r["scores"][name] for r in rows]
    amounts = sorted((m["lost"] for m in scores if m["warnings"]), reverse=True)
    return {
        "median_given_warning": median(amounts) if amounts else None,
        "worst": amounts[0] if amounts else 0,
        "top_five_tokens": sum(amounts[:5]),
        "loss_per_1000_retained": 1000
        * sum(amounts)
        / sum(m["retained"] for m in scores),
        "sensitivity": {
            str(threshold): sum(
                s["lost"] >= 20 and 100 * s["lost"] >= threshold * s["retained"]
                for s in scores
            )
            for threshold in (25, 50, 75)
        },
    }


def analyze(suite):
    rows = align(suite)
    result = {
        "n": len(rows),
        "models": totals(rows, rows[0]["scores"]["routed"].keys()),
        "tail": {name: warning_tail(rows, name) for name in rows[0]["scores"]},
        "tracks": {},
    }
    for track, g in partition(rows, "track").items():
        summary = profile(g, full=True)
        summary["categories"] = {
            cat: profile(rr) for cat, rr in partition(g, "category").items()
        }
        axis = "bucket" if suite == "dc" else "language"
        summary[axis] = {cat: profile(rr) for cat, rr in partition(g, axis).items()}
        changed = [r for r in g if r["override"]]
        summary["overridden_rows"] = profile(changed, full=True) if changed else None
        result["tracks"][track] = summary
    if suite == "dc":
        result["paired_on_large_rows"] = {
            selection: totals(
                [r for r in rows if r["scores"][selection]["large"]],
                ["exact", "warnings", "lost", "large", "large_tokens"],
            )
            for selection in ("c4", "direct", "routed")
        }
        result["input_lengths_whitespace"] = {
            bucket: [min(r["length"] for r in group), max(r["length"] for r in group)]
            for bucket, group in partition(rows, "bucket").items()
        }
        result["large_by_bucket"] = {
            k: totals(group, ["large", "large_tokens", "large_suffix"])
            for k, group in partition(rows, "bucket").items()
        }
        result["large_by_category"] = {
            k: totals(group, ["large", "large_tokens", "large_suffix"])
            for k, group in partition(rows, "category").items()
            if any(r["scores"]["routed"]["large"] for r in group)
        }
        result["routed_worst_counts"] = {
            k: max(rows, key=lambda r: r["scores"]["routed"]["lost"])["scores"][
                "routed"
            ][k]
            for k in (
                "lost",
                "retained",
                "large_suffix",
                "reference_tokens",
                "output_tokens",
            )
        }
    else:
        result["routed_by_category"] = {
            k: totals(
                group, ["warnings", "warned_and_missing", "anchor_failure", "stale"]
            )["routed"]
            for k, group in partition(rows, "category").items()
        }
    return result


def report():
    return {
        "analysis": "post-hoc, frozen outputs, no tuning",
        "sha256": LOCK,
        "severity": "at least 20 retained tokens absent and at least half of all retained multiplicities",
        "dc": analyze("dc"),
        "transfer": analyze("transfer"),
    }


if __name__ == "__main__":
    summary = report()
    (HERE / "aggregate.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    for suite in ("dc", "transfer"):
        print(
            suite,
            {
                k: (v["warnings"], v["lost"])
                for k, v in summary[suite]["models"].items()
            },
        )
