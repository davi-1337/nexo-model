"""Replay the final S5 adapter on locked S4 inputs. Default to a CPU preflight.

From nexo-model, use .local/v2/nano/env/bin/python -B lab/asrbench/compare_s5.py
with --check or --run s5. Add --noise for the 64 matched 10 dB transformations,
or run --run s5noise --noise-only separately. No release or training changes.

Compare each language and conversation group separately. The external groups are
the first 100 NURC-SP samples in Tarsila-ASR and 16 turns for each participant
in one EdAcc session. They are small diagnostics, not official full test scores.
Only the S4 additional readings use a paired reader bootstrap. Noise reuses 64
of these recordings. Controls never enter a WER denominator. Both prior arms
are cached. Timing across runs is descriptive and cannot establish a speedup.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import bench as s4
import numpy as np
import score
from bench import LOCAL, ROOT, sha
from download import verify
from evaluate import paired, summary
from verify import ensure

from corpus import norm

HISTORY = s4.DEST / "s4"
CANDIDATE = LOCAL / "v3gpu/s5output"
TRAIN = LOCAL / "cloud/train.jsonl"
TRAIN_SHA = "0138d56c49b79d8eadfcfed0648ba22e0d4f72619e2d6a4a0566235a6cc921ea"
S4_SHA = "922600f5a5ee93d62d09495342392d786c12dd768d9463eb27f710b8eacd018e"
TORCH_SHA = "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"
NURC_SHA = "0481425f2c800bafa1cc4ed3825cacd507d8b323e02bd065b2bb25213bfaf804"
EDACC_SHA = "4b1c27e076df0ff7e7fc7af83ddb8cc5fddba5bc631dca680bd780a5a8293cac"
ARMS = (*s4.ARMS, "s5")
STRENGTH = 1.0
TRANSFER = {"nurc": 100, "brazilian": 16, "partner": 16}
LEXICAL = (
    "marked",
    "upper",
    "exact",
    "last_match",
    "number_words",
    "number_word_matches",
    "negations",
    "negation_matches",
)


def load(path):
    return json.loads(path.read_text())


def candidate(folder):
    state = load(folder / "report.json")
    files = ROOT / "lab/linux/cohere"
    expected = {
        "study": "S5",
        "step": 64,
        "trainable": 131072,
        "rank": 4,
        "alpha": 8,
        "manifest_sha256": TRAIN_SHA,
        "batch_size": 4,
        "script_sha256": sha(files / "train_s5.py"),
        "train_sha256": sha(files / "train.py"),
        "snr_db": [9, 13, 18, 24],
        "seed": 505,
        "weights": {"clean_kl": 0.2, "noise_kl": 0.6, "confirmed_ce": 0.2},
    }
    for field, value in expected.items():
        ensure(state[field] == value, f"Unexpected S5 {field}")
    ensure(state["sha256"]["model.safetensors"] == TORCH_SHA, "Training base changed")
    ensure([t["step"] for t in state["trace"]] == list(range(1, 65)), "Missing steps")
    digest = sha(folder / "adapter.safetensors")
    ensure(
        state["checkpoints"]["adapter.safetensors"] == digest and digest != s4.WEIGHTS,
        "Wrong final S5 weights",
    )
    return {
        **expected,
        "adapter_sha256": digest,
        "report_sha256": sha(folder / "report.json"),
        "training_base_sha256": TORCH_SHA,
        "strength": STRENGTH,
    }


def preflight():
    ensure(sha(HISTORY / "report.json") == S4_SHA, "S4 aggregate changed")
    prior = load(HISTORY / "report.json")
    run = prior["run"]
    ensure(load(HISTORY / "run.json") == run, "S4 receipt changed")
    ensure(sha(Path(score.__file__)) == prior["scorer_sha256"], "S4 scorer changed")
    score.audit_fields(run)
    ensure(all(version(k) == v for k, v in run["runtime"].items()), "Runtime changed")
    ensure(
        sha(ROOT / "lab/large/assets.json")
        == "eb803c30d4a0698863895c432ddd688c32377b860c8896dd975d4d866f0f9730",
        "Base lock",
    )
    verify()
    ensure(sha(TRAIN) == TRAIN_SHA, "Wrong training manifest")
    ensure(
        sha(LOCAL.parent / "external/test-00000-of-00017.parquet") == NURC_SHA,
        "Tarsila-ASR shard changed",
    )
    ensure(sha(LOCAL / "transfer/manifest.jsonl") == EDACC_SHA, "EdAcc slice changed")
    # selected() validates unique PCM, text, reader and chapter separation from
    # every non-holdout record. Bind the exact CUDA training rows to that pool.
    tests = s4.selected()[200:]
    source = {r["id"]: r for r in s4.load_rows() if r["split"] == "train"}
    train = [json.loads(s) for s in TRAIN.read_text().splitlines()]
    ensure(len({r["id"] for r in train}) == len(train) == 256, "Training size")
    for row in train:
        ensure(row.items() <= source[row["id"]].items(), "Training pool mismatch")
    data = {key: score.trace(HISTORY, key, run) for key in run["files"]}
    ensure(
        score.external(data["external"]) == prior["conversations"], "External counts"
    )
    ensure(score.non_speech(data["controls"]) == prior["no_speech"], "Control counts")
    return prior, data, tests, train


def read_wave(row, src):
    wave = s4.sound(src)
    if row["suite"] == "noise":
        wave = s4.add_noise(wave, row["index"])
    ensure(
        row["id"] == src["id"]
        and row["language"] == src["language"]
        and row["samples"] == len(wave)
        and s4.waveform_hash(wave) == row["wave"],
        "S4 reading or waveform mismatch",
    )
    return wave


def reading_fields(ref, text, language):
    a, b = norm(ref).split(), norm(text).split()
    return {
        **s4.metrics(ref, text),
        **score.lexical(a, b, language),
        "marked": int(any(c in text for c in ".,?!")),
        "upper": int(text.strip()[:1].isupper()),
        "exact": int(a == b),
        "last_match": int(a[-1:] == b[-1:]),
    }


def reading_rows(rows, tests, suites):
    for suite in suites:
        subset = tests if suite == "additional" else tests[:64]
        prior = [r for r in rows if r["suite"] == suite]
        for i, (row, src) in enumerate(zip(prior, subset, strict=True)):
            ensure(row["index"] == i, "Wrong reading order")
            wave = read_wave(row, src)
            result = {k: row[k] for k in ("index", "suite", "language", "samples")}
            result["speaker"] = src["speaker"]
            for arm in s4.ARMS:
                raw = row[arm]
                result[arm] = {
                    **reading_fields(src["text"], raw["text"], row["language"]),
                    "ms": raw["ms"],
                }
            yield result, wave, src["text"]


def transfer_rows(records, train):
    # Import the unchanged S4 reader only on the explicit MLX path.
    from large import silent

    from external import edacc, nurc

    training_text = {row["normalized"] for row in train}
    training_wave = {r["pcm_sha256"] for r in train}
    streams = (
        (i, payload) for reader in (nurc, edacc) for i, payload in enumerate(reader())
    )
    for row, (i, (group, lang, wave, reference)) in zip(records, streams, strict=True):
        ensure(
            (
                row["suite"],
                row["index"],
                row["language"],
                row["samples"],
                row["blocked"],
            )
            == (group, i, lang, len(wave), bool(silent(wave))),
            "Transfer alignment",
        )
        ensure(
            wave.ndim == 1 and 0 < len(wave) <= 560000 and np.isfinite(wave).all(),
            "Invalid transfer audio",
        )

        pcm = (wave * 32768).astype("<i2").tobytes()
        text = norm(reference)
        ensure(
            hashlib.sha256(pcm).hexdigest() not in training_wave
            and text not in training_text,
            "Transfer overlap",
        )
        ensure(
            row["base"]["words"] == len(text.split())
            and row["base"]["chars"] == len(text),
            "Transfer reference changed",
        )
        yield dict(row), wave, reference


def control_rows(records, decode=None):
    inputs = (
        (lang, kind, wave)
        for lang in ("auto", "pt", "en")
        for kind, wave in s4.controls()
    )
    for row, (lang, kind, wave) in zip(records, inputs, strict=True):
        result = {k: row[k] for k in ("kind", "language", "samples", "blocked")}
        for arm in s4.ARMS:
            result[arm] = {k: bool(row[arm][k].strip()) for k in ("raw", "guarded")}
        if decode:
            raw = decode(wave, lang, guard=False)
            guarded = decode(wave, lang) if row["blocked"] else raw
            result["s5"] = {"raw": bool(raw.strip()), "guarded": bool(guarded.strip())}
        else:
            result["s5"] = result["released"]
        yield result


def control_report(rows):
    ensure(len(rows) == 36, "Expected 36 controls")
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for arm in ARMS:
            for key in ("all", row["kind"], row["language"]):
                groups[key][arm].update({"trials": 1, **row[arm]})
    return groups


def comparisons(rows, reading):
    output = {}
    for arm in ARMS:
        totals = summary(
            rows if reading else [{**r, "speaker": None} for r in rows], arm
        )
        if not reading:
            totals.pop("readers")
        else:
            totals.update(
                {field: sum(row[arm][field] for row in rows) for field in LEXICAL}
            )
        output[arm] = totals
    for arm in s4.ARMS:
        delta = [r["s5"]["word_edits"] - r[arm]["word_edits"] for r in rows]
        result = {
            "improved": sum(x < 0 for x in delta),
            "tied": delta.count(0),
            "worse": sum(x > 0 for x in delta),
            "delta_wer_pp": 100 * (output["s5"]["wer"] - output[arm]["wer"]),
            "delta_cer_pp": 100 * (output["s5"]["cer"] - output[arm]["cer"]),
        }
        if reading:
            result["delta_wer_pp_ci95"] = [
                100 * x for x in paired(rows, arm, "s5")["ci95"]
            ]
        output[f"s5_minus_{arm}"] = result
    return output


def statistics(rows, controls, prior, suites, noise_only):
    results = {"conversations": {}, "readings": {}}
    groups = defaultdict(list)
    for row in rows:
        groups[row["suite"]].append(row)
    if not noise_only:
        results["no_speech"] = control_report(controls)
        for name, size in TRANSFER.items():
            ensure(len(groups[name]) == size, "Missing conversation")
            results["conversations"][name] = comparisons(groups[name], False)
    if "noise" in suites and "additional" in suites:
        groups["matched_clean"] = groups["additional"][:64]
        suites = (*suites, "matched_clean")
    for suite in suites:
        output = results["readings"][suite] = {}
        for lang in s4.LANGUAGES:
            segment = [r for r in groups[suite] if r["language"] == lang]
            ensure(
                len(segment) == (100 if suite == "additional" else 32),
                "Missing reading",
            )
            output[lang] = comparisons(segment, True)
            for arm in s4.ARMS:
                ensure(
                    output[lang][arm] == prior["readings"][suite][lang][arm],
                    "Baseline reading counts changed",
                )
    if "additional" in suites:
        results["mean_additional_wer_delta_pp"] = {
            arm: sum(
                x["s5_minus_" + arm]["delta_wer_pp"]
                for x in results["readings"]["additional"].values()
            )
            / 2
            for arm in s4.ARMS
        }
    return results


def smoke(prior, data, tests):
    # Identity comparison catches scoring and alignment regressions without MLX.
    # No synthetic S5 estimates are printed or persisted.
    suites = ("additional", "noise")
    rows = [{**r, "s5": r["released"]} for r in data["external"]]
    for row, _, _ in reading_rows(data["readings"], tests, suites):
        rows.append({**row, "s5": row["released"]})
    checks = statistics(
        rows, list(control_rows(data["controls"])), prior, suites, False
    )
    for family in checks["conversations"], *checks["readings"].values():
        for pair in family.values():
            ensure(
                pair["s5"] == pair["released"]
                and pair["s5_minus_released"]["tied"] == pair["released"]["clips"],
                "Identity comparison failed",
            )
    for group, counts in prior["no_speech"].items():
        ensure(checks["no_speech"][group]["s5"] == counts["released"], "Guard counts")


def run(args, started, prior, data, tests, train, info):
    from large import mx, network, restore, switch, transcribe

    suites = (
        ("noise",)
        if args.noise_only
        else (("additional", "noise") if args.noise else ("additional",))
    )
    out = s4.DEST / args.run
    out.mkdir(parents=True, exist_ok=False)
    provenance = {
        "s4_report_sha256": S4_SHA,
        "s4_traces": prior["run"]["files"],
        "s4_sources": prior["run"]["sources"],
        "s4_revision": s4.REVISION,
        "runtime": prior["run"]["runtime"],
        "runtime_weights_sha256": s4.BASE,
        "s4_strengths": s4.ARMS,
        "s4_adapter_sha256": s4.WEIGHTS,
        "corpus_sha256": s4.CORPUS,
        "tarsila_sha256": NURC_SHA,
        "edacc_sha256": EDACC_SHA,
        "script_sha256": sha(Path(__file__)),
        "candidate": info,
        "requested_readings": suites,
        "speech_mode": "known language, greedy verbatim, max 112 tokens, digital silence gate",
        "timing": "Historical S4 baseline. Cross-run times are descriptive.",
        "design": "S4 regression slices. Each conversation group is descriptive. "
        "Readings use 10000 paired reader bootstrap samples. "
        "Non-speech controls are excluded from WER.",
    }
    s4.write_json(out / "plan.json", provenance)
    external = [] if args.noise_only else list(transfer_rows(data["external"], train))
    model, load_ms = s4.timer(network, s4.RELEASE / "adapter.safetensors")
    warm = s4.sound(s4.sample(s4.load_rows(), "train", "pt", 1)[0])
    switch(model, s4.ARMS["released"])
    transcribe(model, warm, "pt")
    # S4 saved counts only for conversations. Recheck one fixed turn per group
    # and one reading per language to catch a changed decoder or preprocessing.
    probes = []
    for name in TRANSFER if external else ():
        probes.append(next(x for x in external if x[0]["suite"] == name))
    readings = reading_rows(data["readings"], tests, suites)
    probes.extend([next(readings), next(readings)])
    for row, wave, reference in probes:
        result = s4.metrics(reference, transcribe(model, wave, row["language"]))
        ensure(
            all(row["released"][k] == v for k, v in result.items()), "S4 parity failed"
        )
    print("S4 parity probes passed", len(probes), flush=True)
    restore(model, args.candidate / "adapter.safetensors")
    ensure(candidate(args.candidate) == info, "Candidate changed during load")
    switch(model, STRENGTH)
    _, warm_ms = s4.timer(transcribe, model, warm, "pt")

    def decode(wave, lang, guard=True):
        return transcribe(model, wave, lang, guard=guard)

    rows, controls = [], []
    trace = out / "counts.jsonl"

    def elapsed():
        return time.monotonic() - started

    with trace.open("x") as stream:

        def record(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        def measure(source, reading):
            for row, wave, ref in source:
                text, ms = s4.timer(transcribe, model, wave, row["language"])
                fields = (
                    reading_fields(ref, text, row["language"])
                    if reading
                    else s4.metrics(ref, text)
                )
                ensure(
                    fields["words"] == row["base"]["words"]
                    and fields["chars"] == row["base"]["chars"],
                    "Reference mismatch",
                )
                row["s5"] = {**fields, "ms": ms}
                record({k: v for k, v in row.items() if k != "speaker"})
                rows.append(row)
                if len(rows) % 40 == 0:
                    print(
                        "speech", len(rows), "seconds", round(elapsed(), 1), flush=True
                    )

        measure(external, False)
        if not args.noise_only:
            for row in control_rows(data["controls"], decode):
                record({"suite": "controls", **row})
                controls.append(row)
            print("controls", len(controls), "seconds", round(elapsed(), 1), flush=True)

        for suite in suites:
            measure(reading_rows(data["readings"], tests, (suite,)), True)
            if suite == "additional" and args.noise:
                core = statistics(rows, controls, prior, ("additional",), False)
                s4.write_json(out / "core.json", {**core, "run": provenance})

    scores = statistics(rows, controls, prior, suites, args.noise_only)
    provenance.update(
        elapsed_seconds=elapsed(),
        load_released_ms=load_ms,
        warm_s5_ms=warm_ms,
        peak_mlx_bytes=mx.get_peak_memory(),
        parity_probes=len(probes),
        counts_sha256=sha(trace),
        speech_cases=len(rows),
        controls=len(controls),
    )
    s4.write_json(out / "report.json", {**scores, "run": provenance})
    for name, group in [
        ("conversation", scores["conversations"]),
        *scores["readings"].items(),
    ]:
        for part, results in group.items():
            print(
                name,
                part,
                "WER %",
                {k: round(100 * results[k]["wer"], 4) for k in ARMS},
            )
    if controls:
        print(
            "Non-speech guarded",
            {k: scores["no_speech"]["all"][k]["guarded"] for k in ARMS},
        )
    print("Report", out / "report.json", "seconds", round(elapsed(), 1), flush=True)


def main():
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="CPU preflight only (default)"
    )
    mode.add_argument(
        "--run", metavar="NAME", help="Run MLX offline in a new directory"
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--noise", action="store_true", help="Append 64 S4 noisy readings"
    )
    group.add_argument(
        "--noise-only", action="store_true", help="Only those 64 noisy readings"
    )
    cli.add_argument("--candidate", type=Path, default=CANDIDATE)
    args = cli.parse_args()
    if args.run is not None and not args.run.isalnum():
        cli.error("Use an alphanumeric run name")
    prior, data, tests, train = preflight()
    if not args.run:
        smoke(prior, data, tests)
        print(
            "CPU preflight passed for S4 files, counts, training split and paired scorer."
        )
        print("No MLX run. Conversation audio is decoded again during the real run.")
        if (args.candidate / "report.json").is_file() or args.candidate != CANDIDATE:
            print("S5 verified", candidate(args.candidate)["adapter_sha256"])
        else:
            print("S5 candidate not yet present.")
        return
    run(args, start, prior, data, tests, train, candidate(args.candidate))


if __name__ == "__main__":
    main()
