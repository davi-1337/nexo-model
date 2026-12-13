"""Measure the immutable ASR release on disjoint readings and local transfer slices."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / ".local/v2"
DEST = LOCAL / "asrbench"
RELEASE = LOCAL / "released/asr"
REVISION = "6f8d0f166df6b1e8e1fbd915e3629a69b92cfae9"
WEIGHTS = "9db26e51b43f1a5fc5c36872f64401baa1b14b688b9d69bae718220efba99276"
BASE = "dcf851bfeab9fdba574b3427e75620da818b1ad3d6f56a2392b1c75f98dc6ba1"
CORPUS = "08f2c53bc78af3c4199f8653bfb32b766e7edfd734446ddd4a09aac5aecb8348"
CHECKSUMS = "daea20f893e26b67908b88078fcd25de197ae4778be2e2f8f07353da97ae8c37"
SEED = 731
ARMS = {"base": 0.0, "released": 0.25}
LANGUAGES = ("pt", "en")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
sys.path[:0] = [str(ROOT / "lab/large"), str(ROOT / "lab/speech"), str(ROOT)]
from evaluate import metrics, timer

from corpus import load_rows, sample, sound, write_json
from fetch import DATA, sha
from fonlume import validate


def verify_release(folder=RELEASE):
    validate(folder, {"adapter.safetensors": WEIGHTS})
    if sha(folder / "SHA256SUMS") != CHECKSUMS:
        raise ValueError("Wrong release metadata")
    for item in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = item.split()
        if sha(folder / name) != digest:
            raise ValueError(f"Changed release file {name}")
    config = json.loads((folder / "manifest.json").read_text())
    if (
        config["strength"] != ARMS["released"]
        or config["runtime_weights_sha256"] != BASE
    ):
        raise ValueError("Wrong release configuration")
    return config


def selected():
    if sha(DATA / "manifest.jsonl") != CORPUS:
        raise ValueError("Unexpected public readings")
    rows = load_rows()
    sides = [sample(rows, "holdout", lang, 200) for lang in LANGUAGES]
    tests = [r for pair in zip(*sides, strict=True) for r in pair]
    if len(tests) != 400 or any(
        r["split"] != "holdout" or r["license"] != "CC-BY-4.0" for r in tests
    ):
        raise ValueError("Incomplete or ineligible readings")
    for key in ["id", "speaker", "pcm_sha256", "normalized", "book_or_chapter"]:
        values = {r[key] for r in tests}
        if any(r[key] in values for r in rows if r["split"] != "holdout"):
            raise ValueError(f"Leakage in {key}")
        if key in ("id", "pcm_sha256", "normalized") and len(values) != 400:
            raise ValueError("Repeated holdout recording or text")
    return tests


def add_noise(wave, index):
    noise = np.random.default_rng(SEED + index).normal(size=len(wave))
    noise *= np.linalg.norm(wave.astype(np.float64)) / (
        np.linalg.norm(noise) * np.sqrt(10)
    )
    mixed = wave + noise
    return (mixed / max(1.0, float(np.abs(mixed).max()))).astype(np.float32)


def add_pause(wave):
    start = len(wave) // 3
    region = wave[start : 2 * start]
    frames = region[: (len(region) // 640) * 640].reshape(-1, 640)
    offset = start + 640 * int(np.argmin(np.sum(frames**2, axis=1))) + 320
    return np.concatenate([wave[:offset], np.zeros(32000, np.float32), wave[offset:]])


def controls():
    rng = np.random.default_rng(SEED)
    for n in (1600, 16000, 80000):
        zero = np.zeros(n, np.float32)
        pulse = zero.copy()
        pulse[n // 2] = 0.5
        yield "zero", zero
        yield "noise", rng.normal(0, 0.001, n).astype(np.float32)
        yield (
            "sine",
            (0.001 * np.sin(np.arange(n) * 2 * np.pi * 120 / 16000)).astype(np.float32),
        )
        yield "pulse", pulse


def order(index):
    return list(ARMS)[:: 1 if index % 2 == 0 else -1]


def waveform_hash(x):
    return hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()


def predict(model, wave, lang, index):
    from large import switch, transcribe

    if wave.ndim != 1 or not 0 < len(wave) <= 560000 or not np.isfinite(wave).all():
        raise ValueError("Invalid waveform")
    outputs = {}
    for arm in order(index):
        switch(model, ARMS[arm])
        text, ms = timer(transcribe, model, wave, lang)
        outputs[arm] = {"text": text, "ms": ms}
    return outputs


def readings(model, rows):
    for suite, selected_rows in [
        ("original", rows[:200]),
        ("additional", rows[200:]),
        ("noise", rows[200:264]),
        ("pause", rows[200:264]),
    ]:
        for i, r in enumerate(selected_rows):
            wave = sound(r)
            if suite == "noise":
                wave = add_noise(wave, i)
            if suite == "pause":
                wave = add_pause(wave)
            output = predict(model, wave, r["language"], i // 2 + i % 2)
            yield {
                "suite": suite,
                "index": i,
                "id": r["id"],
                "language": r["language"],
                "samples": len(wave),
                "wave": waveform_hash(wave),
                **output,
            }


def transfer(model):
    from large import silent

    from external import edacc, nurc

    for source in [nurc, edacc]:
        for i, (group, lang, wave, ref) in enumerate(source()):
            output = predict(model, wave, lang, i)
            result = {
                "suite": group,
                "index": i,
                "samples": len(wave),
                "language": lang,
                "blocked": bool(silent(wave)),
            }
            for arm, raw in output.items():
                result[arm] = {"ms": raw["ms"], **metrics(ref, raw["text"])}
            yield result


def nonspeech(model):
    from large import silent, switch, transcribe

    for lang in ("auto", "pt", "en"):
        for i, (kind, wave) in enumerate(controls()):
            row = {
                "language": lang,
                "kind": kind,
                "samples": len(wave),
                "blocked": bool(silent(wave)),
            }
            for arm in order(i):
                switch(model, ARMS[arm])
                raw = transcribe(model, wave, lang, guard=False)
                guarded = transcribe(model, wave, lang) if row["blocked"] else raw
                row[arm] = {"raw": raw, "guarded": guarded}
            yield row


def capture(path, stream, total):
    with path.open("x") as out:
        count = 0
        for count, row in enumerate(stream, 1):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            if count % 40 == 0:
                print(path.stem, count, flush=True)
        if count != total:
            raise ValueError("Missing test examples")
    return sha(path)


def main(name):
    from large import mx, network, switch, transcribe, verify

    start = time.monotonic()
    wall = time.time()
    config = verify_release()
    verify()
    rows = selected()
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=False)
    model, load_ms = timer(network, RELEASE / "adapter.safetensors")
    warm = sample(load_rows(), "train", "pt", 1)[0]
    wave = sound(warm)
    first = {}
    for arm, strength in ARMS.items():
        switch(model, strength)
        _, first[arm] = timer(transcribe, model, wave, "pt")
    report = {
        "configuration": config,
        "revision": REVISION,
        "checksums": CHECKSUMS,
        "strengths": ARMS,
        "corpus": CORPUS,
        "load_ms": load_ms,
        "warm_ms": first,
        "runtime": {k: version(k) for k in ("mlx", "mlx-audio", "numpy", "rapidfuzz")},
        "files": {},
        "sources": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                HERE / "bench.py",
                HERE / "protocol.md",
                ROOT / "lab/large/large.py",
                ROOT / "lab/large/external.py",
                ROOT / "lab/nano/study.py",
                ROOT / "lab/speech/corpus.py",
                ROOT / "lab/speech/evaluate.py",
            )
        },
    }
    print("loaded", round(load_ms), "ms, warm-up", first, flush=True)
    for key, stream, total in [
        ("controls", nonspeech(model), 36),
        ("readings", readings(model, rows), 528),
        ("external", transfer(model), 132),
    ]:
        report["files"][key] = capture(folder / (key + ".jsonl"), stream, total)
        print(key, round(time.monotonic() - start), flush=True)
    report.update(
        peak_mlx=mx.get_peak_memory(),
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed=time.monotonic() - start,
        wall=time.time() - wall,
    )
    write_json(folder / "run.json", report)
    print("complete", round(report["elapsed"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", default="s4")
    args = cli.parse_args()
    if not args.run.isalnum():
        cli.error("Use a new alphanumeric run name")
    main(args.run)
