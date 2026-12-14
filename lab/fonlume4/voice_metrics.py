"""Aggregate count-only FLEURS and local conversation runs on CPU.

All differences are candidate minus reference, in percentage points.
For interfaces and bootstrap assumptions see VOICE-METRICS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

# Frozen test coverage in ../linux/cohere/FLEURS.md and conversation.py.
FLEURS = {"pt_br": (919, 349, 21471), "en_us": (647, 350, 14571)}
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
SOURCE_HASHES = {
    "pt_br": [
        "4a7b8ae8ce07c355dcd2cf087a6486c7c3ab931d751b9a9218a9ee0cd798964b",
        "968d1b68a90132ca1f044f664866418b0db0351a93601a671d5637016da4f49b",
    ],
    "en_us": [
        "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca",
        "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356",
    ],
}
SHARDS = {"pt": 3654, "en": 1641}
CONDITIONS = ("clean", "noise")
DRAWS = 10_000
SEED = 505
COUNTS = (
    "words",
    "chars",
    "edits",
    "ins",
    "delete",
    "sub",
    "char_edits",
    "empty",
    "exact",
)
CHUNKS = ("chunks", "capped")
RATES = ("wer", "cer")
BUDGET_PP = 0.05


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def valid_hash(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def distinct(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(path, hashes):
    raw = path.read_bytes()
    hashes[path.name] = digest(raw)
    return raw.decode("utf-8")


def records(folder, stem, hashes):
    path = folder / f"{stem}.jsonl"
    for i, line in enumerate(read(path, hashes).splitlines(), 1):
        try:
            r = json.loads(line, object_pairs_hook=distinct)
            require(type(r) is dict, "expected a JSON object")
        except ValueError as e:
            raise ValueError(f"{path.name} line {i}: {e}") from e
        yield r


def natural(n):
    return type(n) is int and 0 <= n <= 2**31 - 1


def validate(r, *, chunks):
    required = COUNTS + (CHUNKS if chunks else ())
    require(type(r) is dict and set(r) == set(required), "unexpected score fields")
    require(all(natural(r[k]) for k in required), "invalid nonnegative count")
    w, c = r["words"], r["chars"]
    require((c == 0) == (w == 0) and c >= 2 * w - 1, "invalid reference length")
    require(r["edits"] == r["ins"] + r["sub"] + r["delete"], "inconsistent edit count")
    require(r["sub"] + r["delete"] <= w, "too many reference edits")
    n = w + r["ins"] - r["delete"]
    require(r["edits"] <= max(w, n), "impossible word distance")
    require(r["empty"] == int(n == 0), "empty flag disagrees with length")
    require(
        r["exact"] == int(r["edits"] == 0) == int(r["char_edits"] == 0),
        "inconsistent exact match",
    )
    require(not r["empty"] or r["char_edits"] == c, "empty response distance")
    if chunks:
        require(
            w and r["chunks"] > 0 and r["capped"] <= r["chunks"],
            "invalid FLEURS length or cap",
        )
    return r


def aggregate(scores):
    """Account for every recording, including empty reference insertions."""
    totals = Counter()
    for row in scores:
        totals.update(row)
    require(totals["words"] > 0, "no reference words in slice")
    return {
        **totals,
        "wer_pct": 100 * totals["edits"] / totals["words"],
        "cer_pct": 100 * totals["char_edits"] / totals["chars"],
        "exact_pct": 100 * totals["exact"] / len(scores),
        "empty_references": sum(r["words"] == 0 for r in scores),
        "insertions_on_empty_references": sum(
            r["ins"] for r in scores if r["words"] == 0
        ),
    }


def paired(left, right):
    deltas = [b["edits"] - a["edits"] for a, b in zip(left, right, strict=True)]
    return {
        "better": sum(d < 0 for d in deltas),
        "worse": sum(d > 0 for d in deltas),
        "same_word_edits": deltas.count(0),
        "edits_saved": -sum(d for d in deltas if d < 0),
        "edits_added": sum(d for d in deltas if d > 0),
        "net_edits": sum(deltas),
    }


def counts_by_group(groups, arms):
    """Each column is additive across all readings of the same group."""
    columns = list(arms.values())
    require(all(len(col) == len(groups) for col in columns), "unpaired records")
    values = {}
    for i, group in enumerate(groups):
        scores = [rows[i] for rows in columns]
        first = scores[0]
        row = [first["words"], first["chars"]]
        for s in scores:
            require((s["words"], s["chars"]) == tuple(row[:2]), "reference mismatch")
            row.extend((s["edits"], s["char_edits"]))
        if group not in values:
            values[group] = np.zeros(len(row), dtype=np.int64)
        values[group] += row
    return values


def resample(cells, rng, draws):
    """Retain clustering and pair every shared group across the supplied cells.

    A stratum consists of the group IDs present in exactly the same cells.
    Resample within each stratum and reuse those weights for all of its arms.
    """
    membership = {}
    for cell, groups in cells.items():
        for group in groups:
            membership.setdefault(group, []).append(cell)
    strata = {}
    for group in sorted(membership):
        strata.setdefault(tuple(membership[group]), []).append(group)
    totals = {
        k: np.zeros((draws, len(next(iter(values.values())))), dtype=np.int64)
        for k, values in cells.items()
    }
    for keys, ids in strata.items():
        n = len(ids)
        blocks = {k: np.stack([cells[k][i] for i in ids]) for k in keys}
        for start in range(0, draws, 256):
            count = min(256, draws - start)
            indices = rng.integers(n, size=(count, n))
            indices += np.arange(count)[:, None] * n
            weights = np.bincount(indices.ravel(), minlength=count * n).reshape(
                count, n
            )
            for k in keys:
                totals[k][start : start + count] += weights @ blocks[k]
    output = {}
    for key, table in totals.items():
        denominators = table[:, None, :2]
        numerators = table[:, 2:].reshape(draws, -1, 2)
        output[key] = np.divide(
            numerators * 100.0,
            denominators,
            out=np.full(numerators.shape, np.nan),
            where=denominators > 0,
        )
    return output


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return None
    return np.percentile(valid, [2.5, 97.5], method="linear").tolist()


def metrics(point, draws):
    return {
        **{k + "_pp": float(point[i]) for i, k in enumerate(RATES)},
        "paired_95pct_ci": {
            k + "_pp": interval(draws[:, i]) if draws is not None else None
            for i, k in enumerate(RATES)
        },
        "valid_draws": int(np.isfinite(draws).all(axis=1).sum())
        if draws is not None
        else 0,
    }


def evaluate(groups, arms, comparisons, samples):
    """Return a printable report and retain paired draws for macro contrasts."""
    summary = {k: aggregate(v) for k, v in arms.items()}
    rates = {k: np.array([s["wer_pct"], s["cer_pct"]]) for k, s in summary.items()}
    samples = {k: samples[:, i, :] for i, k in enumerate(arms)}
    differences = {}
    out = {}
    for name, (before, after) in comparisons.items():
        point = rates[after] - rates[before]
        ci = samples[after] - samples[before] if len(set(groups)) > 1 else None
        differences[name] = (point, ci)
        out[name] = {
            "reference": before,
            "candidate": after,
            "paired": paired(arms[before], arms[after]),
            **metrics(point, ci),
        }
    return {
        "recordings": len(groups),
        "groups": len(set(groups)),
        "arms": summary,
        "comparisons": out,
    }, differences


def metadata(task, draws, seed, hashes):
    here = Path(__file__)
    protocol = here.with_name("protocol.md")
    return {
        "task": task,
        "script_sha256": digest(here.read_bytes()),
        "protocol_sha256": digest(protocol.read_bytes()) if protocol.exists() else None,
        "input_sha256": hashes,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "normalization": "NFC, casefold, Unicode word runs joined by spaces, spaces included in CER",
        "metrics": "100 * total edits / total reference length. Deltas are candidate minus reference in percentage points.",
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "rng": "PCG64",
            "ci": "two-sided percentile 95%, linear interpolation",
        },
    }


def compare_models(models, paired_base):
    """Candidate minus its own base and every subsequent candidate minus earlier ones."""
    refs = {m: ("base/" + m if paired_base else "base", m) for m in models}
    for first, second in combinations(models, 2):
        refs[second + "-vs-" + first] = (first, second)
    require(len(refs) == len(models) * (len(models) + 1) // 2, "ambiguous model names")
    return refs


def read_fleurs(folder, hashes, locale, condition):
    rows = {}
    for row in records(folder, locale + "-" + condition, hashes):
        fields = {"sid", "name", "base", "adapted"}
        require(
            set(row) in (fields, fields | {"pcm_sha256"}), "unexpected FLEURS fields"
        )
        if "pcm_sha256" in row:
            require(valid_hash(row["pcm_sha256"]), "invalid PCM hash")
        sid, name = row["sid"], row["name"]
        require(type(sid) is str and sid.strip() and sid == sid.strip(), "invalid sid")
        require(
            type(name) is str and re.fullmatch(r"[\w.-]+\.wav", name),
            "invalid WAV name",
        )
        require(name not in rows, "duplicate recording")
        scores = [validate(row[k], chunks=True) for k in ("base", "adapted")]
        for key in ("words", "chars", "chunks"):
            require(scores[0][key] == scores[1][key], "unpaired FLEURS " + key)
        rows[name] = row
    order = [rows[k] for k in sorted(rows)]
    identity = [
        (
            r["name"],
            r["sid"],
            r["base"]["words"],
            r["base"]["chars"],
            r["base"]["chunks"],
        )
        for r in order
    ]
    coverage = (
        len(order),
        len({r["sid"] for r in order}),
        sum(r["base"]["words"] for r in order),
    )
    require(
        coverage == FLEURS[locale], f"incomplete FLEURS coverage {locale}: {coverage}"
    )
    pcm = [r["pcm_sha256"] for r in order if "pcm_sha256" in r]
    require(len(pcm) in (0, len(order)), "partial PCM hash coverage")
    return identity, [r["base"] for r in order], [r["adapted"] for r in order], pcm


def read_sidecar(folder, hashes, locale, condition):
    stem = locale + "-" + condition
    path = folder / (stem + ".json")
    if not path.exists():
        return None
    info = json.loads(read(path, hashes), object_pairs_hook=distinct)
    size = FLEURS[locale][0]
    expected = {
        "revision": REVISION,
        "rows": size,
        "cap": 192,
        "batch": 64,
        "locale": locale,
        "snr": 12 if condition == "noise" else None,
        "source": [size, *SOURCE_HASHES[locale]],
        "counts": hashes[stem + ".jsonl"],
    }
    require(
        type(info) is dict
        and set(info) == set(expected) | {"seconds", "weights", "peak", "script"},
        "unexpected FLEURS metadata",
    )
    for name, value in expected.items():
        require(info[name] == value, "FLEURS sidecar mismatch in " + name)
    require(
        valid_hash(info["script"]) and valid_hash(info["weights"]),
        "invalid model or script digest",
    )
    t = info["seconds"]
    require(
        type(t) in (float, int) and math.isfinite(t) and t > 0, "invalid elapsed time"
    )
    require(type(info["peak"]) is int and info["peak"] >= 0, "invalid memory counter")
    return info


def base_audit(arms, models, summaries):
    baseline = next(iter(models))
    reference = "base/" + baseline
    report = {}
    for name in list(models)[1:]:
        candidate = "base/" + name
        count = Counter()
        changed = 0
        for a, b in zip(arms[reference], arms[candidate], strict=True):
            if a != b:
                changed += 1
                count.update(k for k in a if a[k] != b[k])
        report[name] = {
            "different_recordings": changed,
            "fields": dict(count),
            **{
                rate + "_pp": summaries[candidate][rate + "_pct"]
                - summaries[reference][rate + "_pct"]
                for rate in RATES
            },
        }
    return {
        "reference_run": baseline,
        "vs_reference": report,
        "identical_counts": None
        if not report
        else all(r["different_recordings"] == 0 for r in report.values()),
    }


def contrast(noise, clean):
    """Excess noise penalty for one model comparison, paired across conditions."""
    return metrics(noise[0] - clean[0], noise[1] - clean[1])


def gate(noisy, clean):
    # Equality is inclusive. Compensate only for IEEE rounding at the boundary.
    noise_ok = noisy <= -BUDGET_PP + 1e-12
    clean_ok = {locale: diff <= BUDGET_PP + 1e-12 for locale, diff in clean.items()}
    return {
        "noise_macro": noise_ok,
        "clean_by_language": clean_ok,
        "passed": noise_ok and all(clean_ok.values()),
    }


def fleurs(models, *, draws=DRAWS, seed=SEED):
    hashes = {m: {} for m in models}
    runs = {m: {} for m in models}
    audio = {}
    comparisons = compare_models(models, True)
    cells = {}
    groups = {}
    arms = {}
    for locale in FLEURS:
        locked = None
        for condition in CONDITIONS:
            cell = locale + "-" + condition
            arms[cell] = {}
            for m, folder in models.items():
                identity, base, adapted, pcm = read_fleurs(
                    folder, hashes[m], locale, condition
                )
                runs[m][cell] = read_sidecar(folder, hashes[m], locale, condition)
                require(
                    audio.setdefault(cell, pcm) == pcm,
                    "PCM inputs differ across models",
                )
                if locked is None:
                    locked = identity
                require(
                    identity == locked,
                    "FLEURS recording, sentence, reference or chunk mismatch",
                )
                arms[cell]["base/" + m] = base
                arms[cell][m] = adapted
            groups[cell] = [r[1] for r in locked]
            cells[cell] = counts_by_group(groups[cell], arms[cell])
        require(
            all(
                a != b
                for a, b in zip(
                    audio[locale + "-clean"], audio[locale + "-noise"], strict=True
                )
            ),
            "noise PCM matches clean input",
        )
    require(len({bool(v) for v in audio.values()}) == 1, "inconsistent PCM coverage")
    reports = [r for run in runs.values() for r in run.values() if r is not None]
    if reports:
        require(
            len(reports) == len(models) * len(cells), "partial FLEURS sidecar coverage"
        )
        require(len({r["script"] for r in reports}) == 1, "FLEURS script changed")
        for run in runs.values():
            require(
                len({r["weights"] for r in run.values()}) == 1, "FLEURS model changed"
            )
    samples = resample(cells, np.random.Generator(np.random.PCG64(seed)), draws)
    results, diffs, audits = {}, {}, {}
    for key in cells:
        results[key], diffs[key] = evaluate(
            groups[key], arms[key], comparisons, samples[key]
        )
        audits[key] = base_audit(arms[key], models, results[key]["arms"])
    macro = {}
    for condition in CONDITIONS:
        pair = [loc + "-" + condition for loc in FLEURS]
        macro[condition] = {
            "arms": {
                arm: {
                    rate + "_pct": float(
                        np.mean([results[c]["arms"][arm][rate + "_pct"] for c in pair])
                    )
                    for rate in RATES
                }
                for arm in arms[pair[0]]
            },
            "comparisons": {},
        }
        diffs["macro-" + condition] = {}
        for comp in comparisons:
            point, ci = [
                np.mean([diffs[c][comp][i] for c in pair], axis=0) for i in (0, 1)
            ]
            macro[condition]["comparisons"][comp] = metrics(point, ci)
            diffs["macro-" + condition][comp] = point, ci
    penalties = {
        place: {
            comp: contrast(diffs[place + "-noise"][comp], diffs[place + "-clean"][comp])
            for comp in comparisons
        }
        for place in (*FLEURS, "macro")
    }
    decisions = {
        m: gate(
            macro["noise"]["comparisons"][m]["wer_pp"],
            {
                loc: results[loc + "-clean"]["comparisons"][m]["wer_pp"]
                for loc in FLEURS
            },
        )
        for m in models
    }
    meta = metadata("FLEURS test", draws, seed, hashes)
    meta.update(
        {
            "expected_corpus_revision": REVISION,
            "sidecars": runs if reports else None,
            "pcm_digests_present": all(audio.values()),
            "models_compared": list(models),
            "expected_noise_snr_db": 12,
            "noise_verified_from_audio": False,
            "unit": "sentence ID, stratified by locale availability, shared weights across readings, conditions and arms",
            "shared_sentence_ids": len(
                set.intersection(*(set(g) for g in groups.values()))
            ),
            "macro": "arithmetic mean of locale rates within each draw",
            "protocol_threshold_pp": BUDGET_PP,
            "protocol_rule": "Point estimates only. Noise macro delta <= -0.05 pp and each clean locale delta <= +0.05 pp.",
        }
    )
    return {
        "metadata": meta,
        "base_identical": None
        if len(models) < 2
        else all(a["identical_counts"] for a in audits.values()),
        "base_audit": audits,
        "cells": results,
        "macro": macro,
        "noise_minus_clean_delta": penalties,
        "protocol": decisions,
    }


def read_settings(folder, hashes, is_base):
    obj = json.loads(read(folder / "settings.json", hashes), object_pairs_hook=distinct)
    require(
        type(obj) is dict
        and set(obj) == {"script", "runtime", "adapter", "strength", "limit"},
        "unexpected conversation settings",
    )
    for name in ("script", "runtime", "adapter"):
        if is_base and name == "adapter":
            require(obj[name] is None, "expected unadapted conversation baseline")
        else:
            require(
                valid_hash(obj[name]),
                "invalid " + name + " hash",
            )
    require(
        type(obj["strength"]) in (int, float) and math.isfinite(obj["strength"]),
        "invalid adapter strength",
    )
    limit = obj["limit"]
    require(
        limit is None or (natural(limit) and limit >= max(SHARDS.values())),
        "limited conversation run",
    )
    return obj


def read_conversation(folder, hashes, lang):
    rows = []
    for r in records(folder, lang, hashes):
        require(
            set(r)
            == {
                "i",
                "block",
                "old",
                "samples",
                "ms",
                "words",
                "chars",
                "edits",
                "insertions",
                "deletions",
                "empty",
                "exact",
                "char_edits",
            },
            "unexpected conversation fields",
        )
        idx, block = r["i"], r["block"]
        require(
            natural(idx) and idx == len(rows),
            "incomplete, duplicate or unordered record index",
        )
        require(
            natural(block) and (lang != "pt" or block == idx // 50),
            "invalid conversation block",
        )
        require(
            r["old"] is (idx < 100 if lang == "pt" else block == 55),
            "invalid exposure flag",
        )
        require(natural(r["samples"]) and r["samples"] > 0, "invalid sample count")
        require(
            type(r["ms"]) in (int, float) and math.isfinite(r["ms"]) and r["ms"] >= 0,
            "invalid latency",
        )
        score = {k: r[k] for k in COUNTS if k in r}
        score.update(ins=r["insertions"], delete=r["deletions"])
        require(
            all(natural(score[k]) for k in ("edits", "ins", "delete")),
            "invalid edit counts",
        )
        score["sub"] = score["edits"] - score["ins"] - score["delete"]
        validate(score, chunks=False)
        identity = (idx, block, r["old"], r["samples"], r["words"], r["chars"])
        rows.append((identity, score, r["ms"]))
    require(len(rows) == SHARDS[lang], "incomplete conversation shard " + lang)
    return rows


def timing(values, seconds):
    return {
        "decode_seconds": sum(values) / 1000,
        "real_time_factor": sum(values) / (1000 * seconds),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def conversation(base, models, *, draws=DRAWS, seed=SEED):
    folders = {"base": base, **models}
    hashes = {m: {} for m in folders}
    settings = {m: read_settings(p, hashes[m], m == "base") for m, p in folders.items()}
    require(
        len({s["script"] for s in settings.values()}) == 1,
        "conversation code changed",
    )
    comparisons = compare_models(models, False)
    rng = np.random.Generator(np.random.PCG64(seed))
    shards = {}
    for lang in SHARDS:
        runs = {m: read_conversation(p, hashes[m], lang) for m, p in folders.items()}
        identities = [r[0] for r in runs["base"]]
        require(
            all([r[0] for r in run] == identities for run in runs.values()),
            "conversation pairing mismatch",
        )
        shards[lang] = {}
        for part, old in (("all", None), ("new", False), ("previous", True)):
            indices = [
                i
                for i, ident in enumerate(identities)
                if old is None or ident[2] is old
            ]
            require(indices, "empty conversation slice")
            groups = [identities[i][1] for i in indices]
            arms = {m: [run[i][1] for i in indices] for m, run in runs.items()}
            samples = resample({part: counts_by_group(groups, arms)}, rng, draws)[part]
            record, _ = evaluate(groups, arms, comparisons, samples)
            seconds = sum(identities[i][3] for i in indices) / 16000
            record.update(
                {
                    "audio_seconds": seconds,
                    "timing": {
                        m: timing([run[i][2] for i in indices], seconds)
                        for m, run in runs.items()
                    },
                }
            )
            shards[lang][part] = record
        # Record the first call per shard separately from subsequent decodes.
        # Loading is logged by conversation.py and cannot be inferred here.
        for m, run in runs.items():
            full = shards[lang]["all"]["timing"][m]
            full["first_call_ms"] = run[0][2]
            full["after_first"] = timing(
                [r[2] for r in run[1:]], sum(r[0][3] for r in run[1:]) / 16000
            )
    meta = metadata("Conversation shard diagnostics", draws, seed, hashes)
    meta.update(
        {
            "settings": settings,
            "same_runtime": len({s["runtime"] for s in settings.values()}) == 1,
            "pt": "Tarsila-ASR NURC-SP test shard 0, contiguous 50-clip blocks as a sensitivity analysis. First 100 clips previously inspected.",
            "en": "EdAcc validation shard 5, conversation clusters. C55 previously inspected. Uppercase nonlexical annotations removed upstream.",
            "inference": "Intervals unavailable for fewer than two groups. Zero-denominator draws excluded. No correction for unknown or recurring speakers.",
            "timing": "Transcription calls include first decode and exclude model loading, file I/O and scoring.",
        }
    )
    return {"metadata": meta, "shards": shards}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("fleurs", "conversation"))
    parser.add_argument("--base", type=Path, help="Conversation baseline directory")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument(
        "--out", type=Path, required=True, help="New aggregate JSON file"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if (args.task == "conversation") != (args.base is not None):
        parser.error("Use --base only and always for conversation")
    models = {}
    for spec in args.model:
        name, _, folder = spec.partition("=")
        if (
            not folder
            or not re.fullmatch(r"[a-zA-Z0-9_.-]+", name)
            or name in models
            or name == "base"
            or "-vs-" in name
        ):
            parser.error(
                "Each --model needs a distinct NAME=DIR without reserved base or -vs-"
            )
        models[name] = Path(folder)
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")
    if args.task == "fleurs":
        result = fleurs(models, seed=args.seed)
        if result["base_identical"] is False:
            print(
                "WARNING: frozen-base counts differ. Inspect base_audit. Comparisons use each run's own base."
            )
        summary = result["macro"]["noise"]["comparisons"]
    else:
        result = conversation(args.base, models, seed=args.seed)
        if not result["metadata"]["same_runtime"]:
            print(
                "WARNING: runtime hashes differ. Verify that decoding and parameters are unchanged."
            )
        summary = {k: v["new"]["comparisons"] for k, v in result["shards"].items()}
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
