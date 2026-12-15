"""Offline English AASR diagnostics. Only anonymous edit counts leave memory."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path

import metrics
import numpy as np
from scipy.signal import resample_poly

import corpus

HERE = Path(__file__).resolve().parent
KEYS = {"speech", "editor", "s8", "c4"}
FILES = {
    "speech": {"model.safetensors", "config.json", "tokenizer.json", "processor_config.json"},
    "editor": {"model.safetensors", "config.json", "tokenizer.model"},
    "s8": {"adapter.safetensors"},
    "c4": {"adapters.safetensors", "adapter_config.json", "router.safetensors", "omissions.json"},
}


def signal(case):
    pcm = corpus.read_pcm(corpus.audio_path(case))
    wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)
    wave = resample_poly(wave, 2, 3)
    if wave.dtype != np.float32 or wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Invalid input waveform")
    return wave


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def model_paths(arg):
    raw = arg if arg.lstrip().startswith("{") else Path(arg).read_text(encoding="utf-8")
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict) or set(value) != KEYS:
        raise ValueError("Expected an object with speech, editor, s8 and c4 directories")
    paths = {}
    for key, folder in value.items():
        path = Path(folder)
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f"Expected absolute model directory for {key}")
        paths[key] = path.resolve(strict=True)
    return paths


def fingerprint(paths, allowed):
    """Bind a local run to the bytes used by the native loader."""
    hashes = {}
    for key, directory in paths.items():
        names = allowed[key]
        if not names.issuperset(FILES[key]):
            raise ValueError("Unexpected demo asset layout")
        for name in sorted(names):
            path = directory / name
            if name in FILES[key] or path.exists():
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing or empty {key}/{name}")
                hashes[key + "/" + name] = corpus.sha(path)
    return hashes


def runtime(demo, paths, allowed):
    return {
        "revision": corpus.REV,
        "benchmark_sha256": corpus.LOCK["aasr-benchmark.jsonl"][1],
        "checksums_sha256": corpus.LOCK["aasr-sums"][1],
        "weights_sha256": fingerprint(paths, allowed),
        "runtime_sha256": {
            name: corpus.sha(demo / name)
            for name in ("inference.py", "rewrite_engine.py", "model_layers.py", "omissions.py")
        },
        "diagnostics_sha256": {
            name: corpus.sha(HERE / name) for name in ("corpus.py", "metrics.py", "run.py")
        },
        "libraries": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "mlx", "mlx-lm", "mlx-audio", "transformers")
        },
        "language": "en",
        "sampling_rate": 16000,
    }


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def checked(counts):
    if not isinstance(counts, dict) or set(counts) != set(metrics.SYSTEMS):
        raise ValueError("Invalid observation")
    for obs in counts.values():
        if set(obs) != set(metrics.FIELDS) or any(
            type(v) is not int or v < 0 for v in obs.values()
        ):
            raise ValueError("Invalid counts")
        if (
            not obs["words"]
            or not obs["chars"]
            or max(obs["exact"], obs["words_exact"], obs["empty"]) > 1
        ):
            raise ValueError("Invalid reference lengths or indicator")
    return counts


def one(engine, case):
    audio = signal(case)
    recognized = engine.transcribe(audio, "en")
    result = engine.rewrite(recognized)
    oracle_edit = engine.rewrite(case.oral)
    return checked(metrics.row_counts(case.oral, case.clean, recognized, oracle_edit, result))


def evaluate(folder, spec, data, load, limit=407):
    """Save one checked record at a time. Reuse requires an identical snapshot."""
    lock = folder / "protocol.json"
    observations = folder / "counts"
    corpus.private_dir(observations)
    if lock.exists():
        if json.loads(lock.read_bytes()) != spec:
            raise ValueError(
                "Changed model, code, library or evaluation data. Select a fresh --run"
            )
    elif any(observations.glob("*.json")):
        raise ValueError("Cannot verify prior observations")
    else:
        corpus.atomic(lock, spec)
    key = digest(spec)
    saved, engine = {}, None
    for case in data[:limit]:
        path = observations / (case.id + ".json")
        if path.exists():
            counts = json.loads(path.read_bytes(), object_pairs_hook=unique)
            checksum = counts.pop("sha256")
            if checksum != digest([key, case.id, counts]):
                raise ValueError("Invalid checkpoint checksum")
            saved[case.id] = checked(counts)
        else:
            if engine is None:
                engine = load()
            counts = one(engine, case)
            saved[case.id] = counts
            corpus.atomic(path, {"sha256": digest([key, case.id, counts]), **counts})
        if len(saved) % 10 == 0 or len(saved) == limit:
            print(f"Verified {len(saved)}/{limit} observations", flush=True)
    result = metrics.report(data, saved)
    result["protocol_sha256"] = key
    filename = "report.json" if result["complete"] else "partial.json"
    corpus.atomic(folder / filename, result)
    for system, row in result["overall"]["systems"].items():
        print(
            f"{system:18} exact {row['exact']}/{len(saved)}   WER {row['wer']:.3%}   CER {row['cer']:.3%}"
        )
    print(folder / filename)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=corpus.ROOT.parent / "fonlume-3-demo")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--cache", type=Path, help="Offline cache verified by demo assets.prepare"
    )
    source.add_argument(
        "--models", help="Trusted native directory mapping as JSON or a JSON file"
    )
    parser.add_argument("--run", default="native", help="Private run label. Reuse to resume")
    parser.add_argument(
        "--limit", type=int, default=407, help="Prefix length for a resumable smoke run"
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 407 or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.run):
        parser.error("Invalid limit or run label")
    demo = args.demo.expanduser().resolve(strict=True)
    sys.path.insert(0, str(demo))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import assets
    import inference

    data = corpus.cases()
    corpus.private_dir(corpus.PRIVATE)
    folder = corpus.PRIVATE / "runs" / args.run
    corpus.private_dir(folder)
    with (folder / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = (
            model_paths(args.models)
            if args.models
            else assets.prepare(args.cache, lambda _: None, offline=True)
        )
        spec = runtime(demo, paths, assets._ALLOWED)
        evaluate(
            folder, spec, data, lambda: inference.Engine(paths, lambda _: None), args.limit
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Resume with the same command")
    except Exception as error:  # noqa: BLE001
        # Tokenizer exceptions can contain decoded text. Never echo their payload.
        sys.exit(
            f"AASR stopped ({type(error).__name__}). Check paths, checksums and run identity"
        )
