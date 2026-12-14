"""Paired S7 FLEURS evaluation on original or deterministically noisy test audio."""

import argparse
import hashlib
import json
import math
import time
import traceback
from collections import Counter
from pathlib import Path

import fleurs as f
import train_s6 as s6
from train import np, torch

TRAIN_S6 = "0a558b0ac7e49b9c74afb614c9477e6e0e84b47712e9ec17cf771d98cfe30a8e"
TRAIN_S7 = Path(__file__).with_name("train_s7.py")
NOISE = "PCG64 normal, SHA-256 of S7/ plus WAV name, centered and scaled by RMS"
FLEURS = "73d842e6407c856b450c71c077cf0b3a42f092b532f94b074972301cbae2f81a"
t = f.t


def verify(path):
    report = json.loads((path / "report.json").read_text())
    checks = {
        "study": "S7",
        "sha256": s6.BASE,
        "split": "train",
        "script_sha256": t.sha(TRAIN_S7),
        "manifest_sha256": t.sha(path / "train.jsonl"),
    }
    for key, value in checks.items():
        if report[key] != value:
            raise ValueError(f"Unexpected training {key}")
    f.checked(Path(s6.__file__), TRAIN_S6)
    f.checked(Path(t.__file__), f.s.TRAIN)
    f.checked(Path(f.s.__file__), s6.S5_SCRIPT)
    f.checked(Path(f.__file__), FLEURS)
    return f.checked(
        path / "adapter.safetensors", report["checkpoints"]["adapter.safetensors"]
    )


def train_texts(path):
    """Read only the candidate's own training manifest. FLEURS is excluded."""
    texts = set()
    ids = set()
    samples = Counter()
    fields = (
        "id",
        "name",
        "source",
        "dataset",
        "corpus",
        "origin",
        "path",
        "wav",
        "audio",
    )
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r.get("split") != "train" or any(
                "fleurs" in str(r.get(key, "")).casefold() for key in fields
            ):
                raise ValueError("Expected non-FLEURS training rows only")
            key = (r.get("language"), str(r.get("id", "")).strip())
            if key[0] not in ("pt", "en") or not key[1] or key in ids:
                raise ValueError("Invalid or duplicate S7 training identity")
            if type(r["samples"]) is not int or r["samples"] <= 0:
                raise ValueError("Invalid training duration")
            text = f.normalize(r["normalized"])
            if not text:
                raise ValueError("Empty normalized training text")
            texts.add(text)
            ids.add(key)
            samples[key[0]] += r["samples"]
    hours = sum(samples.values()) / 16000 / 3600
    if hours <= 100:
        raise ValueError(f"Expected over 100 hours of training audio, found {hours:g}")
    return texts, {
        "training_rows": len(ids),
        "training_hours": hours,
        "training_samples": dict(samples),
    }


def noise(wave, name, db):
    if db is None:
        return wave
    if not math.isfinite(db):
        raise ValueError("Expected a finite SNR")
    seed = int.from_bytes(
        hashlib.sha256(("S7/" + name).encode("utf-8")).digest(), "big"
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    clean = wave.astype(np.float64)
    power = np.mean(clean**2)
    if not 0 < power < math.inf:
        raise ValueError("Cannot compute SNR for silent or invalid audio")
    error = rng.standard_normal(len(clean))
    error -= error.mean()
    error *= math.sqrt(power / np.mean(error**2)) * 10 ** (-db / 20)
    mixed = clean + error
    mixed /= max(1.0, float(np.abs(mixed).max()))
    if not np.isfinite(mixed).all():
        raise ValueError("Invalid noisy waveform")
    return mixed.astype(np.float32)


def pcm_sha(wave):
    return hashlib.sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest()


def folder_name(db):
    return "fleurs_s7" if db is None else f"fleurs_s7_noise{db:g}"


def mark_inputs(rows, texts, db):
    for row in rows:
        if f.normalize(row["ref"]) in texts or f.normalize(row["raw"]) in texts:
            raise ValueError("Test sentence overlaps a complete S7 training transcript")
        row["clean_sha256"] = pcm_sha(row["wave"])
        row["wave"] = noise(row["wave"], row["name"], db)
        row["pcm_sha256"] = pcm_sha(row["wave"])


def run(args, runner, locale, meta, texts):
    start = time.perf_counter()
    dst = args.out / (locale + ".jsonl")
    partial = args.out / (locale + ".partial.jsonl")
    if dst.exists() or dst.with_suffix(".json").exists():
        raise FileExistsError(dst)
    rows = f.load(args.data, locale)
    mark_inputs(rows, texts, args.noise_db)
    print(locale, "loaded", len(rows), flush=True)
    torch.cuda.reset_peak_memory_stats()
    totals = {"base": Counter(), "s7": Counter()}
    count = Counter(better=0, worse=0, same=0, changed=0)
    with partial.open("x", encoding="utf-8") as writer:
        for start_index in range(0, len(rows), 64):
            group = rows[start_index : start_index + 64]
            outputs = f.batches(args, runner, locale[:2], group)
            for row, pair in zip(group, outputs, strict=True):
                record = {
                    "sid": row["sid"],
                    "name": row["name"],
                    "samples": len(row["wave"]),
                    "clean_sha256": row["clean_sha256"],
                    "pcm_sha256": row["pcm_sha256"],
                }
                for arm, (text, chunks, capped) in zip(totals, pair, strict=True):
                    metrics = f.score(row["ref"], text)
                    metrics.update(chunks=chunks, capped=capped)
                    totals[arm].update(metrics)
                    record[arm] = {"text": text, **metrics}
                delta = record["s7"]["edits"] - record["base"]["edits"]
                count["better" if delta < 0 else "worse" if delta > 0 else "same"] += 1
                count["changed"] += int(pair[0][0] != pair[1][0])
                print(json.dumps(record, ensure_ascii=False), file=writer)
            writer.flush()
            print(
                locale,
                start_index + len(group),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    for m in totals.values():
        m["wer_pct"] = 100 * m["edits"] / m["words"]
        m["cer_pct"] = 100 * m["char_edits"] / m["chars"]
    partial.rename(dst)
    summary = {
        "locale": locale,
        "recordings": len(rows),
        "sentences": len({r["sid"] for r in rows}),
        "seconds": sum(len(r["wave"]) for r in rows) / 16000,
        "sample_count_mismatches": sum(len(r["wave"]) != r["ns"] for r in rows),
        "seconds_elapsed": time.perf_counter() - start,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "metadata": meta,
        "tsv_sha256": f.FILES[locale][1],
        "audio_sha256": f.FILES[locale][2],
        "predictions_sha256": t.sha(dst),
        "paired": count,
        **totals,
    }
    dst.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(locale, json.dumps({"paired": count, **totals}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    p.add_argument("--training", type=Path, default=Path("/workspace/s7output"))
    p.add_argument("--data", type=Path, default=Path("/workspace/fleurs"))
    p.add_argument("--out", type=Path)
    p.add_argument("--noise-db", type=float, help="White-noise SNR in dB, e.g. 12")
    p.add_argument(
        "--locale",
        "--locales",
        dest="locales",
        nargs="+",
        choices=[*f.FILES, "both"],
        default=list(f.FILES),
    )
    args = p.parse_args()
    if "both" in args.locales:
        args.locales = list(f.FILES)
    if len(set(args.locales)) != len(args.locales):
        p.error("Choose each locale once")
    if args.noise_db is not None and not math.isfinite(args.noise_db):
        p.error("Expected a finite SNR")
    if args.out is None:
        args.out = Path("/workspace") / folder_name(args.noise_db)
    args.out.mkdir(parents=True, exist_ok=True)
    texts, stats = train_texts(args.training / "train.jsonl")
    digest = verify(args.training)
    for loc in f.FILES:
        result = args.out / (loc + ".json")
        if result.exists():
            settings = json.loads(result.read_text())["metadata"]
            if (
                settings.get("noise_db") != args.noise_db
                or settings["adapter_sha256"] != digest
                or loc in args.locales
            ):
                raise ValueError(
                    "Use a separate output directory for each condition and repetition"
                )
    if t.transformers.__version__ != "5.27.1":
        raise RuntimeError("Expected Transformers 5.27.1")
    for name, sha in s6.BASE.items():
        f.checked(args.base / name, sha)
    meta = {
        "base_sha256": t.WEIGHTS,
        "adapter_sha256": digest,
        "train_sha256": f.s.TRAIN,
        "s5_sha256": s6.S5_SCRIPT,
        "s6_sha256": TRAIN_S6,
        "fleurs_sha256": FLEURS,
        "script_sha256": t.sha(Path(__file__)),
        "manifest_sha256": t.sha(args.training / "train.jsonl"),
        "s7_sha256": t.sha(TRAIN_S7),
        **stats,
        "noise_db": args.noise_db,
        "noise_method": None if args.noise_db is None else NOISE,
        "numpy": np.__version__,
        "config_sha256": s6.BASE["config.json"],
        "tokenizer_sha256": s6.BASE["tokenizer.json"],
        "processor_sha256": s6.BASE["processor_config.json"],
        "strength": 1,
        "batch": 64,
        "cap": f.CAP,
        "revision": f.REV,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": t.transformers.__version__,
        "cuda": torch.version.cuda,
    }
    print(json.dumps(meta), flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(f.s.SEED)
    tok = t.Tokenizer.from_file(str(args.base / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((args.base / "processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    fe.dither = 0.0
    model = (
        t.CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(args.base),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    switches, params = f.s.attach(model)
    weights = t.load_file(str(args.training / "adapter.safetensors"))
    if weights.keys() != params.keys():
        raise ValueError("Wrong adapter keys")
    with torch.no_grad():
        for key, tensor in weights.items():
            if tensor.shape != params[key].shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid adapter entry")
            params[key].copy_(tensor)
    failed = []
    for locale in args.locales:
        try:
            run(args, (model, switches, fe, tok), locale, meta, texts)
        except Exception:  # noqa: BLE001 - evaluate other languages before reporting failure
            traceback.print_exc()
            failed.append(locale)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed locales: {failed}")


if __name__ == "__main__":
    main()
