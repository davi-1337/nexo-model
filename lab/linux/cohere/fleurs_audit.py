"""Recompute scores, test coverage and paired uncertainty without inference."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from fleurs import CAP, FILES, REV, S5, checked, normalize, s, score, t

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[2] / ".local/v2"
DRAWS = 10_000


def bootstrap(clusters):
    """Return the candidate minus base, in percentage points, resampling sentence IDs."""
    a = np.asarray(list(clusters.values()), dtype=np.int64)
    rng = np.random.default_rng(505)
    draws = rng.integers(len(a), size=(DRAWS, len(a)))
    totals = a[draws].sum(axis=1)
    return {
        key: np.percentile(100 * totals[:, i] / totals[:, i + 1], [2.5, 97.5]).tolist()
        for i, key in [(0, "wer_pp"), (2, "cer_pp")]
    }


def numbers(text):
    return re.findall(r"\d+", text)


def ending(text):
    text = text.rstrip().rstrip("\"'”’») ]").rstrip()
    return text[-1] if text.endswith((".", "!", "?")) else ""


def years(text):
    return re.findall(r"\b[12]\d{3}\b", text)


def marks(text):
    return re.findall(r"[.,?!:;]", text)


def references(tsv, manifest, locale, candidate="s5", train=None):
    n, tab, _ = FILES[locale]
    checked(tsv, tab)
    if candidate == "s7":
        if train is None:
            from fleurs_s7 import train_texts

            train, _ = train_texts(manifest)
    else:
        if candidate == "s6":
            from fleurs_s6 import MANIFEST

            checked(manifest, MANIFEST)
            field = "raw"
        elif candidate == "s5":
            checked(manifest, s.MANIFEST)
            field = "normalized"
        else:
            raise ValueError("Unknown candidate")
        train = {
            normalize(json.loads(line)[field])
            for line in manifest.read_text().splitlines()
        }
    rows = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        sid, name, raw, ref, _, ns, _ = line.split("\t")
        if normalize(ref) in train or normalize(raw) in train:
            raise ValueError(
                f"Complete transcript overlaps {candidate} training: {name}"
            )
        rows[name] = (sid, raw, ref, int(ns))
    if len(rows) != n:
        raise ValueError("Wrong number of test names")
    return rows


def audit(
    folder, tsv, manifest, locale, candidate="s5", noise_db=None, verify_audio=False
):
    arms = ("base", candidate)
    train = None
    pcm = None
    if candidate == "s7":
        import fleurs_s7 as seven

        train, stats = seven.train_texts(manifest)
        if verify_audio:
            wave_rows = seven.f.load(tsv.parent, locale)
            seven.mark_inputs(wave_rows, train, noise_db)
            pcm = {r["name"]: (r["clean_sha256"], r["pcm_sha256"]) for r in wave_rows}
            del wave_rows
    elif noise_db is not None or verify_audio:
        raise ValueError("Audio hash verification and added noise require S7 outputs")
    refs = references(tsv, manifest, locale, candidate, train)
    report = json.loads((folder / (locale + ".json")).read_text())
    meta = report["metadata"]
    expected = {
        "revision": REV,
        "strength": 1,
        "cap": CAP,
        "adapter_sha256": S5,
        "base_sha256": t.WEIGHTS,
        "train_sha256": s.TRAIN,
        "script_sha256": t.sha(HERE / "fleurs.py"),
        "s5_sha256": t.sha(HERE / "train_s5.py"),
    }
    if candidate == "s6":
        from fleurs_s6 import FLEURS, MANIFEST, TRAIN_S6, verify

        expected.update(
            adapter_sha256=verify(manifest.parent),
            s6_sha256=TRAIN_S6,
            manifest_sha256=MANIFEST,
            fleurs_sha256=FLEURS,
            script_sha256=t.sha(HERE / "fleurs_s6.py"),
        )
    if candidate == "s7":
        expected.update(
            adapter_sha256=seven.verify(manifest.parent),
            s6_sha256=seven.TRAIN_S6,
            s7_sha256=t.sha(seven.TRAIN_S7),
            fleurs_sha256=seven.FLEURS,
            script_sha256=t.sha(HERE / "fleurs_s7.py"),
            manifest_sha256=t.sha(manifest),
            noise_db=noise_db,
            noise_method=seven.NOISE if noise_db is not None else None,
            batch=64,
            **stats,
        )
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f"Wrong {key}")
    if (report["recordings"], report["tsv_sha256"], report["audio_sha256"]) != FILES[
        locale
    ]:
        raise ValueError("Corpus metadata mismatch")
    predictions = folder / (locale + ".jsonl")
    checked(predictions, report["predictions_sha256"])
    pairs = Counter(better=0, worse=0, same=0, changed=0)
    diagnostics = {
        arm: Counter(digit_exact=0, digit_ref=0, ending_exact=0, ending_ref=0)
        for arm in arms
    }
    scores = {arm: Counter() for arm in arms}
    clusters = {}
    samples = mismatches = 0
    for line in predictions.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        sid, raw, ref, ns = refs.pop(record["name"])
        if candidate == "s7":
            hashes = (record["clean_sha256"], record["pcm_sha256"])
            if not all(re.fullmatch(r"[0-9a-f]{64}", item) for item in hashes):
                raise ValueError("Malformed PCM hash")
            if (hashes[0] == hashes[1]) != (noise_db is None):
                raise ValueError("Unexpected audio perturbation")
            if pcm is not None and pcm[record["name"]] != hashes:
                raise ValueError("Audio hash mismatch")
        if sid != record["sid"]:
            raise ValueError("Sentence identity mismatch")
        samples += record["samples"]
        mismatches += int(record["samples"] != ns)
        for arm in arms:
            result = record[arm]
            text = result["text"]
            metrics = score(ref, text)
            metrics.update(chunks=result["chunks"], capped=result["capped"])
            if any(result[k] != v for k, v in metrics.items()):
                raise ValueError("Prediction and recorded edit counts disagree")
            scores[arm].update(metrics)
            diagnostics[arm].update(
                digit_ref=int(bool(numbers(raw))),
                digit_exact=int(bool(numbers(raw)) and numbers(raw) == numbers(text)),
                ending_ref=int(bool(ending(raw))),
                ending_exact=int(bool(ending(raw)) and ending(raw) == ending(text)),
                year_ref=int(bool(years(raw))),
                year_exact=int(bool(years(raw)) and years(raw) == years(text)),
                marks_exact=int(marks(raw) == marks(text)),
                raw_exact=int(raw.strip() == text.strip()),
            )
        a, b = record["base"], record[candidate]
        delta = b["edits"] - a["edits"]
        pairs["better" if delta < 0 else "worse" if delta > 0 else "same"] += 1
        pairs["changed"] += int(a["text"] != b["text"])
        cluster = clusters.setdefault(sid, np.zeros(4, dtype=np.int64))
        cluster += (delta, a["words"], b["char_edits"] - a["char_edits"], a["chars"])
    if refs or len(clusters) != report["sentences"] or pairs != report["paired"]:
        raise ValueError("Incomplete or inconsistent paired coverage")
    if (
        samples / 16000 != report["seconds"]
        or mismatches != report["sample_count_mismatches"]
    ):
        raise ValueError("Reported duration mismatch")
    for arm, totals in scores.items():
        totals["wer_pct"] = 100 * totals["edits"] / totals["words"]
        totals["cer_pct"] = 100 * totals["char_edits"] / totals["chars"]
        if dict(totals) != report[arm]:
            raise ValueError("Aggregate mismatch")
    return {
        **(
            {
                "candidate": "s7",
                "noise_db": noise_db,
                "pcm_recomputed": pcm is not None,
                **stats,
            }
            if candidate == "s7"
            else {}
        ),
        "locale": locale,
        "recordings": report["recordings"],
        "sentences": len(clusters),
        "seconds": report["seconds"],
        "overlapping_train_transcripts": 0,
        "paired": pairs,
        "diagnostics": diagnostics,
        "scores": scores,
        "draws": DRAWS,
        "paired_95pct_ci": bootstrap(clusters),
        "wer_pp": scores[candidate]["wer_pct"] - scores["base"]["wer_pct"],
        "cer_pp": scores[candidate]["cer_pct"] - scores["base"]["cer_pct"],
        "predictions_sha256": report["predictions_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=("s5", "s6", "s7"), default="s5")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--data", type=Path, default=V2 / "corpus/raw")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path)
    source.add_argument("--training", type=Path)
    parser.add_argument("--noise-db", type=float)
    parser.add_argument("--verify-audio", action="store_true")
    parser.add_argument(
        "--locale",
        "--locales",
        dest="locales",
        nargs="+",
        choices=[*FILES, "both"],
        default=list(FILES),
    )
    args = parser.parse_args()
    if "both" in args.locales:
        args.locales = list(FILES)
    if args.folder is None:
        stem = "fleurs_" + args.candidate
        if args.candidate == "s7":
            from fleurs_s7 import folder_name

            stem = folder_name(args.noise_db)
        args.folder = V2 / "v3gpu" / stem
    if args.training is not None:
        args.manifest = args.training / "train.jsonl"
    if args.manifest is None:
        args.manifest = V2 / (
            "asrprep/train.jsonl"
            if args.candidate == "s5"
            else f"v3gpu/{args.candidate}output/train.jsonl"
        )
    results = []
    for locale in args.locales:
        tsv = args.data / (locale + "-test.tsv")
        if not tsv.exists():
            tsv = args.data / (locale + ".tsv")
        results.append(
            audit(
                args.folder,
                tsv,
                args.manifest,
                locale,
                args.candidate,
                args.noise_db,
                args.verify_audio,
            )
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
