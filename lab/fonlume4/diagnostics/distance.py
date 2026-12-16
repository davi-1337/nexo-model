"""Secondary analysis of frozen outputs. Aggregate text distances and sensitivity."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
sys.path.insert(0, str(LAB / "evaluation"))
from prepare import checked, reference, sha
from score import DC_PEER, DRAWS, SEED, outputs

MODELS = ("copy", "C4", "Direct", "FonLume4", "Checked", "flow-ft")
SELECTED = MODELS.index("Checked")


def prepare(raw):
    locked = ROOT / "research/fonlume4/results/dictation-cleanup.json"
    scores = json.loads(locked.read_bytes())
    refs = reference("dc")
    systems = {"copy": {key: row["input"] for key, row in refs.items()}}
    paths = {**raw, "flow-ft": checked(DC_PEER)}
    if set(paths) != set(MODELS) - {"copy"}:
        raise ValueError("Missing system or duplicate system label")
    for name, path in paths.items():
        if sha(path) != scores["systems"][name]["predictions_sha256"]:
            raise ValueError("Unexpected prediction bytes for " + name)
        systems[name] = {key: row["output"] for key, row in outputs(path, refs).items()}

    def make(key, ref):
        target = ref["expected"]
        values = [systems[name][key] for name in MODELS]
        return {
            "group": ref["persona"],
            "track": "clean" if ref["input"] == target else "edit",
            "errors": [Levenshtein.distance(t, target) for t in values],
            "target": len(target),
            "lengths": list(map(len, values)),
        }

    rows = [make(k, v) for k, v in refs.items()]
    for j, name in enumerate(MODELS):
        for track, metrics in scores["systems"][name]["tracks"].items():
            count = sum(row["errors"][j] == 0 for row in rows if row["track"] == track)
            if count != metrics["exact"]:
                raise ValueError("Exact counts differ from the paper")
    return rows, sha(locked)


def interval(series):
    return np.quantile(series, [0.025, 0.975]).tolist()


def leave_one_out(differences, length):
    """Minimum and maximum paired changes after deleting one common cluster."""
    den = length.sum() - length
    valid = den > 0
    if not valid.any():
        return None
    pp = 100 * (differences.sum() - differences[valid]) / den[valid]
    return [float(pp.min()), float(pp.max())]


def summarize(rows, draws=DRAWS, seed=SEED):
    """Sample all systems jointly. The denominator is the same reference length."""
    grouped = sorted({r["group"] for r in rows})
    n = len(grouped)
    membership = np.array([[int(g == r["group"]) for r in rows] for g in grouped])
    edits = np.asarray([r["errors"] for r in rows], dtype=np.int64)
    targets = np.asarray([r["target"] for r in rows], dtype=np.int64)
    sizes = np.array([r["lengths"] for r in rows])
    if not targets.sum() or np.any(edits < 0):
        raise ValueError("Invalid distance counts")
    # A draw repeats a complete persona, including empty targets if present.
    rng = np.random.default_rng(seed)
    samples = rng.integers(n, size=(draws, n))
    cluster_edits = membership @ edits
    cluster_targets = membership @ targets
    weighted_counts = cluster_edits[samples].sum(axis=1)
    weights = cluster_targets[samples].sum(axis=1)
    valid = weights > 0
    rates = 100 * weighted_counts[valid] / weights[valid, None]
    table, paired = {}, {}
    for j, name in enumerate(MODELS):
        errors = edits[:, j]
        worst = int(np.argmax(errors))
        table[name] = {
            "exact": int((errors == 0).sum()),
            "operations": int(errors.sum()),
            "cer_pct": float(100 * errors.sum() / targets.sum()),
            "cer_95pct_interval": interval(rates[:, j]),
            "median": float(np.median(errors)),
            "p95": float(np.quantile(errors, 0.95)),
            "above_100": int((errors > 100).sum()),
            "largest": {
                "operations": int(errors[worst]),
                "output_chars": int(sizes[worst, j]),
                "target_chars": int(targets[worst]),
            },
        }
        if j == SELECTED:
            continue
        delta = edits[:, SELECTED] - errors
        max_influence = int(np.argmax(np.abs(delta)))
        keep = np.arange(len(rows)) != max_influence
        paired[name] = {
            "better": int((delta < 0).sum()),
            "tie": int((delta == 0).sum()),
            "worse": int((delta > 0).sum()),
            "cer_pp": float(100 * delta.sum() / targets.sum()),
            "cer_95pct_interval_pp": interval(rates[:, SELECTED] - rates[:, j]),
            "drop_one_message_pp": leave_one_out(delta, targets),
            "drop_one_persona_pp": leave_one_out(membership @ delta, cluster_targets),
            "excluding_largest_absolute_difference": {
                "checked_operations": int(edits[keep, SELECTED].sum()),
                "other_operations": int(errors[keep].sum()),
                "reference_chars": int(targets[keep].sum()),
            },
        }
    return {
        "records": len(rows),
        "groups": n,
        "reference_chars": int(targets.sum()),
        "valid_draws": int(valid.sum()),
        "systems": table,
        "checked_minus_other": paired,
    }


def report(rows, digest):
    return {
        "protocol": "Post-hoc character edit distance on frozen Dictation Cleanup predictions",
        "paired_unit": "persona",
        "draws": DRAWS,
        "seed": SEED,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_report_sha256": digest,
        "all": summarize(rows),
        **{
            track: summarize([r for r in rows if r["track"] == track])
            for track in ("edit", "clean")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c4", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--routed", type=Path, required=True)
    parser.add_argument("--checked", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records, digest = prepare(
        {
            "C4": args.c4,
            "Direct": args.direct,
            "FonLume4": args.routed,
            "Checked": args.checked,
        }
    )
    result = report(records, digest)
    args.out.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("Verified", result["all"]["records"], "messages and", len(MODELS), "systems.")
